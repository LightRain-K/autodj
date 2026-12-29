"""Pretraining логики последовательностей на реальных DJ-миксах Raveform.

Учим маленькую модель «какой трек логично следующий после A» в пространстве
bge-m3 названий/жанров (то же пространство, что у локальной библиотеки).
Данные: 31k переходов A→B из 4.7k миксов, сплит по mix_id.
Выход: `data/pretrain/raveform_text_logic.pt` + метрики.

Это pretraining: потом голова/проекция переносится на AUTODJ-1 и дообучается
на парах вкуса пользователя (русская библиотека).
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import tempfile
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from autodj.torch_env import ensure_torch  # noqa: E402

torch = ensure_torch()
nn = torch.nn


def _load_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    out = []
    for ln in path.read_text(encoding="utf-8", errors="replace").splitlines():
        ln = ln.strip()
        if not ln:
            continue
        try:
            d = json.loads(ln)
        except Exception:  # noqa: BLE001
            continue
        if isinstance(d, dict):
            out.append(d)
    return out


def _norm_id(x) -> str:
    return str(x or "").strip()


def load_data(tracks_path: Path, splits_path: Path,
              emb_path: Path, transitions_path: Path) -> dict:
    tracks = {str(r["id"]): r for r in _load_jsonl(tracks_path)
              if r.get("id")}
    z = np.load(str(emb_path), allow_pickle=False)
    try:
        ids = [_norm_id(x) for x in z["ids"]]
        emb = np.asarray(z["emb"], np.float32)
    finally:
        z.close()
    pos = {tid: i for i, tid in enumerate(ids)}
    split_obj = json.loads(splits_path.read_text(encoding="utf-8"))
    splits = split_obj.get("splits") or {}
    mix_split = {}
    for name, mix_ids in splits.items():
        for mid in (mix_ids or []):
            mix_split[str(mid)] = name
    transitions = _load_jsonl(transitions_path)
    by_split: dict[str, list[tuple[int, int]]] = {
        "train": [], "val": [], "test": []}
    for r in transitions:
        mid = str(r.get("mix_id") or "")
        sp = mix_split.get(mid)
        if sp not in by_split:
            continue
        a = str(r.get("track_a") or "")
        b = str(r.get("track_b") or "")
        ia, ib = pos.get(a), pos.get(b)
        if ia is None or ib is None or ia == ib:
            continue
        by_split[sp].append((ia, ib))
    # жанровые группы среди треков с эмбеддингами
    genres = []
    bpm = []
    for tid in ids:
        t = tracks.get(tid) or {}
        genres.append(str(t.get("genre") or ""))
        try:
            bpm.append(float(t.get("bpm") or 0.0))
        except (TypeError, ValueError):
            bpm.append(0.0)
    by_genre: dict[str, list[int]] = defaultdict(list)
    for i, g in enumerate(genres):
        if g:
            by_genre[g].append(i)
    return {
        "ids": ids, "pos": pos, "emb": emb, "genres": genres,
        "bpm": np.asarray(bpm, np.float32), "by_genre": by_genre,
        "by_split": by_split, "mix_split": mix_split,
            "n_tracks": len(ids),
    }


def sample_negatives(data: dict, pos_a: int, pos_b: int, n_neg: int,
                     rng: random.Random) -> list[int]:
    """Сложные негативы: в основном тот же жанр (плюс немного случайных).

    Так жанр-одного-взгляда не решает задачу: модель должна учиться на
    названиях/смысле/темпе/контексте, а не просто «это Techno».
    """
    n_tracks = data["n_tracks"]
    by_genre = data["by_genre"]
    genres = data["genres"]
    gpool = by_genre.get(genres[pos_a] or "", [])
    hard = bool(len(gpool) >= n_neg + 4)
    out: list[int] = []
    used = {pos_a, pos_b}
    tries = 0
    while len(out) < n_neg and tries < n_neg * 80:
        tries += 1
        if hard and rng.random() < 0.85:
            cand = rng.choice(gpool)
        else:
            cand = rng.randrange(n_tracks)
        if cand in used:
            continue
        used.add(cand)
        out.append(cand)
    return out


def pair_meta(data: dict, ia: np.ndarray, ib: np.ndarray):
    bpm = data["bpm"]
    genres = data["genres"]
    ba = bpm[ia]
    bb = bpm[ib]
    diff = np.clip((bb - ba) / 40.0, -2.0, 2.0)
    valid = ((ba > 0) & (bb > 0)).astype(np.float32)
    same_g = np.asarray([1.0 if genres[int(a)] and genres[int(a)] == genres[int(b)]
                         else 0.0 for a, b in zip(ia, ib)], np.float32)
    ba_n = np.clip(ba / 200.0, 0.0, 1.5)
    bb_n = np.clip(bb / 200.0, 0.0, 1.5)
    return np.stack([diff, np.abs(diff), valid, same_g, ba_n, bb_n],
                    axis=1).astype(np.float32)


class TextLogicModel(nn.Module):
    def __init__(self, dim: int = 1024, d_model: int = 256,
                 meta_dim: int = 6, dropout: float = 0.2):
        super().__init__()
        self.config = {"dim": int(dim), "d_model": int(d_model),
                       "meta_dim": int(meta_dim), "dropout": float(dropout)}
        d = int(d_model)
        self.enc = nn.Sequential(
            nn.Linear(int(dim), d), nn.LayerNorm(d), nn.GELU(),
            nn.Dropout(float(dropout)), nn.Linear(d, d), nn.LayerNorm(d))
        self.head = nn.Sequential(
            nn.Linear(d * 4 + int(meta_dim), d), nn.GELU(),
            nn.Dropout(float(dropout)), nn.Linear(d, 1))

    def forward(self, ea, eb, meta):
        ha = self.enc(ea)
        hb = self.enc(eb)
        feat = torch.cat([ha, hb, ha * hb, (ha - hb).abs(), meta], dim=-1)
        return self.head(feat).squeeze(-1)


def _batch_tensors(data: dict, pairs: list[tuple[int, int, int]],
                   device) -> tuple:
    # pairs: (ia, ib, label) 1=positive, 0=negative
    ia = np.asarray([p[0] for p in pairs], np.int64)
    ib = np.asarray([p[1] for p in pairs], np.int64)
    y = np.asarray([p[2] for p in pairs], np.float32)
    meta = pair_meta(data, ia, ib)
    ea = torch.from_numpy(data["emb"][ia]).to(device)
    eb = torch.from_numpy(data["emb"][ib]).to(device)
    mt = torch.from_numpy(meta).to(device)
    yt = torch.from_numpy(y).to(device)
    return ea, eb, mt, yt


def make_candidates(data: dict, pos_pairs: list[tuple[int, int]],
                    neg: int, seed: int = 42) -> list[list[tuple[int, int, int]]]:
    """Собрать для каждой позитивной пары список (ia, ib, label)."""
    rng = random.Random(seed)
    out = []
    for a, b in pos_pairs:
        negs = sample_negatives(data, a, b, neg, rng)
        if len(negs) < neg:
            continue
        cand = [(a, b, 1)] + [(a, nb, 0) for nb in negs]
        out.append(cand)
    return out


def evaluate_candidates(model: nn.Module, data: dict,
                        cand_sets: list[list[tuple[int, int, int]]],
                        device, batch_size: int = 256) -> dict:
    model.eval()
    n = 0
    top1 = 0
    mrr = 0.0
    top1_bpm = 0
    top1_genre = 0
    top1_text = 0
    mrr_text = 0.0
    rng = random.Random(1)
    flat = []
    owner = []
    for ci, cand in enumerate(cand_sets):
        for item in cand:
            flat.append(item)
            owner.append(ci)
    with torch.no_grad():
        scores = np.zeros(len(flat), np.float64)
        for s in range(0, len(flat), batch_size):
            chunk = flat[s:s + batch_size]
            ia = [c[0] for c in chunk]
            ib = [c[1] for c in chunk]
            ea = torch.from_numpy(data["emb"][ia]).to(device)
            eb = torch.from_numpy(data["emb"][ib]).to(device)
            meta = torch.from_numpy(pair_meta(
                data, np.asarray(ia), np.asarray(ib))).to(device)
            sc = model(ea, eb, meta).detach().cpu().numpy()
            scores[s:s + len(chunk)] = sc
    # группируем обратно
    idx = 0
    for ci, cand in enumerate(cand_sets):
        k = len(cand)
        sc = scores[idx:idx + k]
        idx += k
        if k == 0:
            continue
        order = np.argsort(-sc)
        pos_rank = int(np.where(order == 0)[0][0]) + 1
        top1 += 1 if pos_rank == 1 else 0
        mrr += 1.0 / pos_rank
        n += 1
        # простые baseline-оценки того же кандидатного набора
        a = cand[0][0]
        bpm = data["bpm"]
        genres = data["genres"]
        b_scores = []
        g_scores = []
        t_scores = []
        for (ia, ib, _) in cand:
            ba = float(bpm[ia]) if bpm[ia] > 0 else 120.0
            bb = float(bpm[ib]) if bpm[ib] > 0 else 120.0
            b_scores.append(-abs(bb - ba))
            g_scores.append(1.0 if genres[ia] and genres[ia] == genres[ib] else 0.0)
            t_scores.append(float(np.dot(data["emb"][ia], data["emb"][ib])))
        if b_scores[0] == max(b_scores):
            top1_bpm += 1
        if g_scores[0] == 1.0 and sum(g_scores) == 1.0:
            top1_genre += 1
        t_order = np.argsort(-np.asarray(t_scores))
        t_rank = int(np.where(t_order == 0)[0][0]) + 1
        if t_rank == 1:
            top1_text += 1
        mrr_text += 1.0 / t_rank
    return {
        "n": n,
        "top1": round(top1 / n, 4) if n else 0.0,
        "mrr": round(mrr / n, 4) if n else 0.0,
        "random_expected_top1": round(1.0 / (1 + int(data.get(
            "neg", 4))), 4) if n else 0.0,
        "baseline_bpm": round(top1_bpm / n, 4) if n else 0.0,
        "baseline_genre": round(top1_genre / n, 4) if n else 0.0,
        "baseline_text_cosine": round(top1_text / n, 4) if n else 0.0,
        "baseline_text_mrr": round(mrr_text / n, 4) if n else 0.0,
    }


def _save_checkpoint(path: Path, model, extra: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"arch": "raveform_text_logic",
               "config": dict(getattr(model, "config", {}) or {}),
               "state_dict": model.state_dict(), "extra": extra}
    fd, tmp = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp",
                               dir=str(path.parent))
    os.close(fd)
    try:
        torch.save(payload, tmp)
        os.replace(tmp, str(path))
    finally:
        try:
            if os.path.exists(tmp):
                os.remove(tmp)
        except OSError:
            pass


def train_logic(args) -> dict:
    torch.manual_seed(int(args.seed))
    np.random.seed(int(args.seed))
    random.seed(int(args.seed))
    if str(args.device) == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(str(args.device))
    data = load_data(Path(args.tracks), Path(args.splits),
                     Path(args.embed), Path(args.transitions))
    data["neg"] = int(args.neg)
    tr_pairs = data["by_split"]["train"]
    va_pairs = data["by_split"]["val"]
    te_pairs = data["by_split"]["test"]
    if args.max_train_pairs:
        tr_pairs = tr_pairs[:int(args.max_train_pairs)]
    if not tr_pairs:
        print("Нет обучающих переходов: проверьте tracks/splits/embed/transitions",
              flush=True)
        return {}
    dim = int(data["emb"].shape[1])
    model = TextLogicModel(dim=dim, d_model=int(args.d_model),
                           meta_dim=6, dropout=float(args.dropout)).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=float(args.lr),
                            weight_decay=float(args.weight_decay))
    crit = torch.nn.BCEWithLogitsLoss()
    rng_np = np.random.default_rng(int(args.seed))
    print(f"Raveform logic: train_pairs={len(tr_pairs)} val_pairs={len(va_pairs)} "
          f"test_pairs={len(te_pairs)} tracks={data['n_tracks']} dim={dim} "
          f"device={device}", flush=True)
    # validation candidates фиксированы
    val_cands = make_candidates(data, va_pairs[:int(args.max_eval_pairs)],
                                int(args.neg), seed=int(args.seed) + 1)
    test_cands = make_candidates(data, te_pairs[:int(args.max_eval_pairs)],
                                 int(args.neg), seed=int(args.seed) + 2)
    best = None
    best_state = None
    for epoch in range(1, int(args.epochs) + 1):
        model.train()
        rng = random.Random(int(args.seed) + epoch * 101)
        order = list(tr_pairs)
        rng.shuffle(order)
        # каждый переход раскрываем в положительный + neg негативов
        loss_sum = 0.0
        steps = 0
        buf: list[tuple[int, int, int]] = []
        bs = int(args.batch_size)
        for a, b in order:
            buf.append((a, b, 1))
            for nb in sample_negatives(data, a, b, int(args.neg), rng):
                buf.append((a, nb, 0))
            if len(buf) >= bs:
                while len(buf) >= bs:
                    chunk, buf = buf[:bs], buf[bs:]
                    ea, eb, mt, yt = _batch_tensors(data, chunk, device)
                    opt.zero_grad(set_to_none=True)
                    logits = model(ea, eb, mt)
                    loss = crit(logits, yt)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                    opt.step()
                    loss_sum += float(loss.item())
                    steps += 1
        tr_loss = loss_sum / max(1, steps)
        val_m = evaluate_candidates(model, data, val_cands, device)
        score = (val_m["top1"], val_m["mrr"])
        if best is None or score > best:
            best = score
            best_state = {k: v.detach().cpu().clone()
                          for k, v in model.state_dict().items()}
            best_epoch = epoch
        print(f"epoch {epoch:02d}: loss {tr_loss:.4f} | val top1 "
              f"{val_m['top1']:.3f} mrr {val_m['mrr']:.3f} "
              f"(bpm {val_m['baseline_bpm']:.3f}, genre "
              f"{val_m['baseline_genre']:.3f}, text_cos "
              f"{val_m['baseline_text_cosine']:.3f})", flush=True)
    if best_state is not None:
        model.load_state_dict(best_state)
    val_best = evaluate_candidates(model, data, val_cands, device)
    test_best = evaluate_candidates(model, data, test_cands, device)
    metrics = {
        "arch": "raveform_text_logic",
        "created_iso": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "tracks": data["n_tracks"], "dim": dim,
        "train_pairs": len(tr_pairs), "val_pairs": len(val_cands),
        "test_pairs": len(test_cands), "negatives": int(args.neg),
        "best_epoch": best_epoch, "val": val_best, "test": test_best,
        "config": dict(model.config),
    }
    _save_checkpoint(Path(args.out), model, extra={"metrics": metrics})
    Path(args.metrics).parent.mkdir(parents=True, exist_ok=True)
    Path(args.metrics).write_text(json.dumps(metrics, ensure_ascii=False,
                                             indent=1), encoding="utf-8")
    print(f"BEST epoch {best_epoch}: val top1 {val_best['top1']:.3f} "
          f"mrr {val_best['mrr']:.3f} | test top1 {test_best['top1']:.3f} "
          f"mrr {test_best['mrr']:.3f} "
          f"(bpm {test_best['baseline_bpm']:.3f}, text_cos "
          f"{test_best['baseline_text_cosine']:.3f})", flush=True)
    print(f"Сохранено: {args.out} · {args.metrics}", flush=True)
    return metrics


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser("train_raveform_logic")
    p.add_argument("--tracks", default=str(ROOT / "data" / "pretrain" /
                                          "raveform_tracks.jsonl"))
    p.add_argument("--splits", default=str(ROOT / "data" / "pretrain" /
                                          "raveform_mix_splits.json"))
    p.add_argument("--embed", default=str(ROOT / "data" / "pretrain" /
                                         "raveform_text_bge.npz"))
    p.add_argument("--transitions", default=str(ROOT / "data" /
                                                "raveform_transitions.jsonl"))
    p.add_argument("--out", default=str(ROOT / "data" / "pretrain" /
                                        "raveform_text_logic.pt"))
    p.add_argument("--metrics", default=str(ROOT / "data" / "pretrain" /
                                            "raveform_text_logic_metrics.json"))
    p.add_argument("--epochs", type=int, default=8)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--neg", type=int, default=4)
    p.add_argument("--d-model", type=int, default=256)
    p.add_argument("--dropout", type=float, default=0.2)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="auto")
    p.add_argument("--max-train-pairs", type=int, default=0)
    p.add_argument("--max-eval-pairs", type=int, default=1500)
    args = p.parse_args(argv)
    res = train_logic(args)
    return 0 if res else 2


if __name__ == "__main__":
    raise SystemExit(main())
