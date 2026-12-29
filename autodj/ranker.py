"""Cross-attention ranker: слушает окна A/B и рецепт, а не 32 числа.

Архитектура маленькая (сотни тысяч параметров), но принципиально другая:
MERT-векторы окон уходящего и приходящего трека идут в transformer вместе с
CLS-токеном рецепта. Модель видит, что именно звучит в точке перехода, и
учится ранжировать варианты: синтетика даёт pretrain, человеческие
сравнения — fine-tune.

Выход — сырой логит; для показа переводится в проценты калибровкой.
"""

from __future__ import annotations

import json
import math
import random
from pathlib import Path

import numpy as np

from .windows import WindowIndex

NUM_FEATURES = (
    "bpm_rel", "key_score", "energy_delta", "fade", "point_rel",
    "next_in_rel", "duration",
    "a_bpm", "is_echo", "is_filter", "is_lowcut", "is_roll", "is_chop",
    "is_cut", "effect_count", "sec_breakdown", "sec_outro", "sec_high",
    "emb_sim", "filter_a_lo", "filter_a_hi", "filter_b_lo", "filter_b_hi",
    "echo_mix", "echo_feedback", "echo_lead", "fade_bars", "start_drop",
    "entry_plus4", "entry_plus8", "entry_plus16", "entry_drop", "entry_high",
    "entry_breakdown",
    "vocal_a", "vocal_b", "vocal_overlap", "vocal_gap",
    "vocal_a_peak", "vocal_b_peak",
)

# Набор без вокала/next_in_rel: на малых данных он показывал лучший AUC.
LEGACY_FEATURES = tuple(
    f for f in NUM_FEATURES if f != "next_in_rel" and not f.startswith("vocal")
)

# Ровно тот набор, на котором обучен production ranker.pt (27 признаков):
# legacy минус входные entry_*. Нужен, чтобы честно сравнивать «больше данных»
# при неизменных признаках.
V1_FEATURES = tuple(
    f for f in LEGACY_FEATURES if not f.startswith("entry")
)


def feature_vector(feats: dict, stats: dict | None = None,
                   names: tuple[str, ...] | list[str] | None = None) -> np.ndarray:
    names = tuple(names or NUM_FEATURES)
    out = np.zeros(len(names), dtype=np.float32)
    for i, name in enumerate(names):
        try:
            v = float(feats.get(name, 0.0) or 0.0)
        except (TypeError, ValueError):
            v = 0.0
        if stats is not None:
            mean, std = stats.get(name, (0.0, 1.0))
            v = (v - float(mean)) / max(1e-6, float(std))
        out[i] = v
    return out


def _jsonl(path: str | Path, limit: int = 0) -> list[dict]:
    p = Path(path)
    if not p.exists():
        return []
    rows = []
    with p.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
            if limit and len(rows) >= limit:
                break
    return rows


def _meta_by_basename(db_path: str | Path) -> dict[str, dict]:
    from . import db as dbmod

    conn = dbmod.connect(db_path)
    out = {}
    for r in conn.execute("SELECT * FROM tracks WHERE error IS NULL"):
        row = dict(r)
        out[Path(row["path"]).name] = row
    return out


def _resolve(row: dict, by_name: dict[str, dict]) -> tuple[str, str, dict, dict] | None:
    a_path = row.get("a_path") or ""
    b_path = row.get("b_path") or ""
    a_meta = by_name.get(Path(a_path).name) if a_path else None
    b_meta = by_name.get(Path(b_path).name) if b_path else None
    if not a_meta or not b_meta:
        a_meta = a_meta or by_name.get(str(row.get("a") or ""))
        b_meta = b_meta or by_name.get(str(row.get("b") or ""))
    if not a_meta or not b_meta:
        return None
    return a_meta["path"], b_meta["path"], a_meta, b_meta


def build_samples(rows: list[dict], index: WindowIndex,
                  by_name: dict[str, dict], k: int = 3,
                  human: bool = False) -> dict:
    feats, scores, votes, groups = [], [], [], []
    base_groups = []
    all_win, all_side, all_mask = [], [], []
    kept = 0
    for i, row in enumerate(rows):
        resolved = _resolve(row, by_name)
        if resolved is None:
            continue
        a_path, b_path, a_meta, b_meta = resolved
        point = float(row.get("point") or 0.0)
        if point <= 0.0:
            point = float(a_meta.get("mix_out") or 0.0)
        start_b = float(row.get("start_b") or 0.0)
        if start_b <= 0.0:
            start_b = float(b_meta.get("mix_in") or 0.0)
            if (row.get("recipe") or {}).get("start") == "drop":
                drop = float(b_meta.get("drop_at") or 0.0)
                if drop > 0.0:
                    start_b = drop
        vecs, sides, mask = index.tokens(a_path, b_path, point, start_b, k=k)
        if not mask.any():
            continue
        all_win.append(vecs)
        all_side.append(sides)
        all_mask.append(mask)
        feats.append(feature_vector(row.get("features") or {}))
        if human:
            scores.append(0.0)
            votes.append(int(row.get("y", 0)))
            g = str(row.get("cmp_group") or row.get("pair_id") or f"h{i}")
            groups.append(g)
            base_groups.append(g)
        else:
            scores.append(float(row.get("score") or 0.0))
            votes.append(int(row.get("y", 0)))
            groups.append(f"{row.get('pair', i)}:{row.get('pv', 0)}")
            base_groups.append(str(row.get("pair", i)))
        kept += 1
    if not kept:
        return {"n": 0}
    dim = max(w.shape[1] for w in all_win)
    if any(w.shape[1] != dim for w in all_win):
        all_win = [w if w.shape[1] == dim else
                   np.pad(w, ((0, 0), (0, dim - w.shape[1])))
                   for w in all_win]
    return {
        "n": kept,
        "win": np.stack(all_win).astype(np.float32),
        "side": np.stack(all_side).astype(np.int64),
        "mask": np.stack(all_mask).astype(bool),
        "feats": np.stack(feats).astype(np.float32),
        "score": np.array(scores, dtype=np.float32),
        "vote": np.array(votes, dtype=np.float32),
        "group": np.array(groups),
        "base_group": np.array(base_groups),
    }


def _norm_stats(synth: dict, human: dict,
                names: tuple[str, ...] = NUM_FEATURES) -> dict:
    parts = [x["feats"] for x in (synth, human) if x.get("n")]
    if not parts:
        return {}
    X = np.vstack(parts)
    mean = X.mean(axis=0)
    std = X.std(axis=0)
    std[std < 1e-4] = 1.0
    return {name: (float(mean[i]), float(std[i]))
            for i, name in enumerate(names)}


def _apply_stats(data: dict, stats: dict,
                 names: tuple[str, ...] = NUM_FEATURES) -> None:
    if not data.get("n") or not stats:
        return
    for i, name in enumerate(names):
        mean, std = stats[name]
        data["feats"][:, i] = (data["feats"][:, i] - mean) / max(1e-6, std)


def _torch():
    from .torch_env import ensure_torch

    return ensure_torch()


def _make_model(torch, config: dict):
    import torch.nn as nn

    class CrossAttentionRanker(nn.Module):
        def __init__(self):
            super().__init__()
            d = int(config["d_model"])
            self.proj = nn.Sequential(nn.Linear(config["emb_dim"], d),
                                      nn.LayerNorm(d))
            self.side = nn.Embedding(2, d)
            self.pos = nn.Embedding(int(config["max_tokens"]), d)
            self.recipe = nn.Sequential(nn.Linear(int(config["recipe_dim"]), d),
                                        nn.LayerNorm(d))
            self.cls = nn.Parameter(torch.zeros(1, 1, d))
            layer = nn.TransformerEncoderLayer(
                d_model=d, nhead=int(config["heads"]),
                dim_feedforward=int(config["ff"]),
                dropout=float(config["dropout"]), batch_first=True,
                norm_first=True, activation="gelu",
            )
            self.enc = nn.TransformerEncoder(layer, int(config["layers"]))
            self.head = nn.Sequential(
                nn.LayerNorm(d), nn.Linear(d, d), nn.GELU(),
                nn.Dropout(float(config["dropout"])), nn.Linear(d, 1),
            )

        def forward(self, win, side, pos_ids, recipe, mask):
            tokens = self.proj(win) + self.side(side) + self.pos(pos_ids)
            cls = self.cls.expand(win.shape[0], -1, -1) \
                + self.recipe(recipe).unsqueeze(1)
            seq = torch.cat([cls, tokens], dim=1)
            pad = torch.cat([
                torch.zeros((win.shape[0], 1), dtype=torch.bool,
                            device=win.device),
                ~mask,
            ], dim=1)
            h = self.enc(seq, src_key_padding_mask=pad)
            return self.head(h[:, 0]).squeeze(-1)

    return CrossAttentionRanker()


def _pos_ids(torch, sides):
    """Позиция окна внутри своей стороны (A/B): 0..k-1, 0..k-1."""
    ids = torch.zeros_like(sides)
    prev = torch.full((sides.shape[0],), -1, dtype=sides.dtype,
                      device=sides.device)
    counter = torch.zeros(sides.shape[0], dtype=sides.dtype,
                          device=sides.device)
    for t in range(sides.shape[1]):
        same = sides[:, t] == prev
        counter = torch.where(same, counter + 1, torch.zeros_like(counter))
        ids[:, t] = counter
        prev = sides[:, t]
    return ids


def _pair_accuracy(pred: np.ndarray, score: np.ndarray,
                   groups: np.ndarray) -> tuple[float, int]:
    right = total = 0
    for g in np.unique(groups):
        sel = groups == g
        if sel.sum() < 2:
            continue
        s = score[sel]
        if float(s.max() - s.min()) < 1e-6:
            continue
        p = pred[sel]
        best = int(np.argmax(s))
        total += 1
        right += int(p[best] >= float(p.max()) - 1e-9)
    return (right / total if total else 0.0), total


def _auc(labels, scores) -> float:
    """AUC Манна—Уитни без sklearn (robot-окружение его не содержит)."""
    y = np.asarray(labels, dtype=np.int64)
    p = np.asarray(scores, dtype=np.float64)
    n_pos = int((y == 1).sum())
    n_neg = int((y == 0).sum())
    if n_pos == 0 or n_neg == 0:
        return 0.0
    order = np.argsort(p)
    n = len(p)
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i
        while j + 1 < n and p[order[j + 1]] == p[order[i]]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2.0 + 1.0
        i = j + 1
    return float((ranks[y == 1].sum() - n_pos * (n_pos + 1) / 2.0)
                 / (n_pos * n_neg))


def train(synth_path: str | Path = "synth.jsonl",
          human_path: str | Path = "dataset.jsonl",
          db_path: str | Path = "library.db",
          windows_path: str | Path = "windows.npz",
          out_path: str | Path = "ranker.pt", epochs: int = 40,
          batch_size: int = 128, device: str = "auto", limit: int = 0,
          lr: float = 1e-3, seed: int = 7,
          human_weight: float = 2.0, pairwise_weight: float = 0.5,
          human_pair_weight: float = 0.0,
          feature_set: str = "full", synth_weight: float = 1.0,
          real_path: str | Path | None = "real_windows.npz",
          real_weight: float = 5.0,
          init_path: str | Path | None = None) -> dict:
    torch = _torch()
    import torch.nn.functional as F

    if device in ("", "auto"):
        device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)

    by_name = _meta_by_basename(db_path)
    index = WindowIndex(windows_path)
    synth = build_samples(_jsonl(synth_path, limit), index, by_name)
    human = build_samples(_jsonl(human_path), index, by_name, human=True)
    if not synth.get("n"):
        raise ValueError("нет синтетических записей с окнами — сначала `autodj windows`")

    names = (LEGACY_FEATURES if feature_set == "legacy"
             else V1_FEATURES if feature_set == "v1"
             else tuple(NUM_FEATURES))
    cols = [NUM_FEATURES.index(n) for n in names]
    synth["feats"] = synth["feats"][:, cols]
    if human.get("n"):
        human["feats"] = human["feats"][:, cols]

    stats = _norm_stats(synth, human, names)
    _apply_stats(synth, stats, names)
    _apply_stats(human, stats, names)

    emb_dim = int(synth["win"].shape[2])
    max_tokens = int(synth["win"].shape[1])
    config = {"emb_dim": emb_dim, "max_tokens": max_tokens + 2,
              "recipe_dim": len(names), "d_model": 128, "heads": 4,
              "ff": 256, "layers": 2, "dropout": 0.15, "k": 3}
    model = _make_model(torch, config).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))

    groups = synth["group"]
    base = synth["base_group"]
    uniq = np.unique(base)
    rng = np.random.RandomState(seed)
    rng.shuffle(uniq)
    cut = max(1, int(len(uniq) * 0.1))
    val_base = set(uniq[:cut].tolist())
    va_idx = np.array([i for i, g in enumerate(base) if g in val_base])
    tr_idx = np.array([i for i, g in enumerate(base) if g not in val_base])
    if len(tr_idx) == 0:
        tr_idx, va_idx = np.arange(len(groups)), np.arange(len(groups))

    X = {k: torch.tensor(v) for k, v in synth.items()
         if k in ("win", "side", "mask", "feats", "score", "vote")}
    H = {}
    Hva = {}
    if human.get("n"):
        H = {k: torch.tensor(v) for k, v in human.items()
             if k in ("win", "side", "mask", "feats", "score", "vote")}
        # валидация по группам сравнений, а не по строкам: иначе победитель
        # попадает в train, а проигравшие — в val, и AUC/точность врут
        hgroups = human["group"]
        uniq_h = np.unique(hgroups)
        rng.shuffle(uniq_h)
        cut_h = max(1, int(len(uniq_h) * 0.2))
        val_h = set(uniq_h[:cut_h].tolist())
        hva = np.array([i for i, g in enumerate(hgroups) if g in val_h])
        htr = np.array([i for i, g in enumerate(hgroups) if g not in val_h])
        if len(htr) == 0:
            htr = hva
        Htr = {k: v[torch.as_tensor(htr, dtype=torch.long)]
               for k, v in H.items()}
        Hva = {k: v[torch.as_tensor(hva, dtype=torch.long)]
               for k, v in H.items()}
        h_votes_tr = human["vote"][htr]
        h_groups_tr = human["group"][htr]
        pos_w = max(1.0, float((h_votes_tr <= 0.5).sum())
                    / max(1.0, float((h_votes_tr > 0.5).sum())))
        by_group: dict[str, list[int]] = {}
        for i, g in enumerate(h_groups_tr):
            by_group.setdefault(str(g), []).append(i)
        h_pairs: list[tuple[int, int]] = []
        for idxs in by_group.values():
            pos = [i for i in idxs if h_votes_tr[i] > 0.5]
            neg = [i for i in idxs if h_votes_tr[i] <= 0.5]
            for p in pos:
                for n in neg:
                    h_pairs.append((p, n))
    else:
        Htr = {}
        h_pairs = []
        pos_w = 1.6

    R = {}
    if real_path and Path(real_path).exists():
        d = np.load(str(real_path), allow_pickle=False)
        n_real = len(d["win"])
        if n_real:
            R = {
                "win": torch.tensor(np.asarray(d["win"], np.float32)),
                "side": torch.tensor(np.asarray(d["side"], np.int64)),
                "mask": torch.tensor(np.asarray(d["mask"], bool)),
                "feats": torch.zeros((n_real, len(names)), dtype=torch.float32),
                "score": torch.full((n_real,), 0.9, dtype=torch.float32),
                "vote": torch.ones(n_real, dtype=torch.float32),
            }

    def batch_tensors(src, idx):
        idx_t = torch.as_tensor(idx, dtype=torch.long)
        win = src["win"][idx_t].to(device)
        side = src["side"][idx_t].to(device)
        mask = src["mask"][idx_t].to(device)
        feats = src["feats"][idx_t].to(device)
        pos = _pos_ids(torch, side)
        return win, side, pos, feats, mask

    def predict(src, idx):
        model.eval()
        outs = []
        with torch.no_grad():
            for a in range(0, len(idx), 256):
                part = idx[a:a + 256]
                win, side, pos, feats, mask = batch_tensors(src, part)
                outs.append(model(win, side, pos, feats, mask).cpu())
        return torch.cat(outs).numpy() if outs else np.zeros(0)

    best = {"pair_acc": -1.0, "auc": 0.0, "score": -1.0}
    history = []
    for ep in range(1, max(1, epochs) + 1):
        model.train()
        order = np.array(tr_idx)
        rng.shuffle(order)
        total_loss = 0.0
        nb = 0
        for a in range(0, len(order), batch_size):
            idx = order[a:a + batch_size]
            win, side, pos, feats, mask = batch_tensors(X, idx)
            out = model(win, side, pos, feats, mask)
            target = X["score"][torch.as_tensor(idx)].to(device)
            loss = synth_weight * F.binary_cross_entropy_with_logits(out, target)

            # pairwise: лучший и худший вариант внутри одной пары/точки
            gsel = groups[idx]
            pairs = []
            for g in np.unique(gsel):
                sub = np.where(gsel == g)[0]
                if len(sub) < 2:
                    continue
                s = target.cpu().numpy()[sub]
                if float(s.max() - s.min()) < 1e-5:
                    continue
                pairs.append((sub[int(np.argmax(s))], sub[int(np.argmin(s))]))
            if pairs:
                bi = torch.as_tensor([p[0] for p in pairs], device=device)
                wi = torch.as_tensor([p[1] for p in pairs], device=device)
                loss = loss + synth_weight * pairwise_weight * F.margin_ranking_loss(
                    out[bi], out[wi], torch.ones(len(pairs), device=device),
                    margin=0.05,
                )

            if Htr:
                hb = min(len(Htr["win"]), max(16, batch_size // 2))
                hi = torch.randint(0, len(Htr["win"]), (hb,))
                win, side, pos, feats, mask = batch_tensors(Htr, hi)
                out = model(win, side, pos, feats, mask)
                y = Htr["vote"][hi].to(device)
                loss = loss + human_weight * F.binary_cross_entropy_with_logits(
                    out, y,
                    pos_weight=torch.tensor(pos_w, device=device))
                if h_pairs and human_pair_weight > 0:
                    n_p = min(len(h_pairs), max(4, batch_size // 8))
                    sel = rng.randint(0, len(h_pairs), n_p)
                    idx_pair = np.array([h_pairs[int(k)][j]
                                         for k in sel for j in (0, 1)])
                    win, side, pos, feats, mask = batch_tensors(Htr, idx_pair)
                    outp = model(win, side, pos, feats, mask)
                    loss = loss + human_weight * human_pair_weight * \
                        F.margin_ranking_loss(
                            outp[0::2], outp[1::2],
                            torch.ones(n_p, device=device), margin=0.05)

            if R:
                rb = min(len(R["win"]), max(16, batch_size // 2))
                ri = torch.randint(0, len(R["win"]), (rb,))
                win, side, pos, feats, mask = batch_tensors(R, ri)
                rout = model(win, side, pos, feats, mask)
                loss = loss + real_weight * F.binary_cross_entropy_with_logits(
                    rout, R["score"][ri].to(device))

            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total_loss += float(loss.detach())
            nb += 1
        sched.step()

        pred = predict(X, va_idx)
        score = X["score"].numpy()[va_idx]
        pg = groups[va_idx]
        pair_acc, pair_n = _pair_accuracy(pred, score, pg)
        auc = 0.0
        if Hva:
            hp = predict(Hva, np.arange(len(Hva["win"])))
            hy = Hva["vote"].numpy()
            if len(set(hy.tolist())) > 1:
                auc = _auc(hy, hp)
        real_mean = 0.0
        if R:
            real_mean = float(predict(R, np.arange(len(R["win"]))).mean())
        combined = pair_acc + 0.25 * auc
        history.append({"epoch": ep, "loss": total_loss / max(1, nb),
                        "pair_acc": pair_acc, "auc": auc,
                        "real_mean": real_mean})
        if combined > best["score"]:
            best = {"pair_acc": pair_acc, "auc": auc,
                    "score": combined, "epoch": ep,
                    "state": {k: v.detach().cpu() for k, v
                              in model.state_dict().items()}}
        if ep == 1 or ep % 5 == 0 or ep == epochs:
            print(f"эпоха {ep:2}: loss {total_loss / max(1, nb):.4f}  "
                  f"pair acc {pair_acc:.3f} (n={pair_n})  AUC {auc:.3f}  "
                  f"real {real_mean:.3f}", flush=True)

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "config": config,
        "state": best.get("state") or model.state_dict(),
        "stats": stats,
        "features": list(names),
        "metrics": {k: best[k] for k in ("pair_acc", "auc", "epoch")},
        "history": history,
        "n_synth": int(synth["n"]),
        "n_human": int(human.get("n") or 0),
        "n_real": int(len(R["win"]) if R else 0),
    }, out)
    return {
        "path": str(out), "n_synth": int(synth["n"]),
        "n_human": int(human.get("n") or 0),
        "n_real": int(len(R["win"]) if R else 0), "epochs": epochs,
        "pair_acc": best["pair_acc"], "auc": best["auc"],
        "best_epoch": best.get("epoch"), "history": history,
    }


class RankerScorer:
    """Инференс ranker-а: пара треков + точка + рецепт → качество."""

    def __init__(self, model_path: str | Path = "ranker.pt",
                 windows_path: str | Path | None = "windows.npz",
                 device: str = "auto"):
        self.onnx = None
        self.model = None
        self.torch = None
        self.device = "cpu"
        model_path = Path(model_path)
        onnx_path = model_path.with_suffix(".onnx")
        meta_path = model_path.with_name(model_path.stem + "_meta.json")
        if onnx_path.exists() and meta_path.exists():
            try:
                import onnxruntime as ort

                meta = json.loads(meta_path.read_text(encoding="utf-8"))
                self.config = meta["config"]
                self.stats = meta.get("stats") or {}
                self.metrics = meta.get("metrics") or {}
                self.feature_names = tuple(meta.get("features")
                                           or NUM_FEATURES)
                self.onnx = ort.InferenceSession(
                    str(onnx_path), providers=["CPUExecutionProvider"])
            except Exception as e:  # noqa: BLE001
                print(f"onnx ranker: {type(e).__name__}: {e} — пробую torch")
                self.onnx = None
        if self.onnx is None:
            torch = _torch()
            if device in ("", "auto"):
                device = "cuda" if torch.cuda.is_available() else "cpu"
            self.device = device
            ckpt = torch.load(str(model_path), map_location="cpu",
                              weights_only=False)
            self.config = ckpt["config"]
            self.stats = ckpt.get("stats") or {}
            self.metrics = ckpt.get("metrics") or {}
            self.feature_names = tuple(ckpt.get("features") or NUM_FEATURES)
            self.model = _make_model(torch, self.config)
            self.model.load_state_dict(ckpt["state"])
            self.model.to(device).eval()
            self.torch = torch
        self.index = None
        if windows_path and Path(windows_path).exists():
            self.index = WindowIndex(windows_path)
            dim = int(self.index.vectors.shape[2]) if self.index.vectors.size else 0
            if dim and dim != int(self.config["emb_dim"]):
                raise ValueError(
                    f"окна {dim}-мерные, а ranker ждёт {self.config['emb_dim']}"
                )

    @staticmethod
    def _start_b(b: dict, recipe: dict) -> float:
        try:
            v = float(b.get("mix_in") or 0.0)
        except (TypeError, ValueError):
            v = 0.0
        entry = str((recipe or {}).get("entry")
                    or (recipe or {}).get("start") or "mix_in")
        try:
            bar = 4 * 60.0 / max(1.0, float(b.get("bpm") or 120.0))
        except (TypeError, ValueError):
            bar = 2.0
        if entry == "mix_in+4":
            return v + 4.0 * bar
        if entry == "mix_in+8":
            return v + 8.0 * bar
        if entry == "mix_in+16":
            return v + 16.0 * bar
        if entry == "drop":
            try:
                drop = float(b.get("drop_at") or 0.0)
            except (TypeError, ValueError):
                drop = 0.0
            return drop if drop > 0.0 else v
        if entry in ("high", "breakdown", "outro"):
            try:
                sections = json.loads(b.get("sections_json") or "[]")
            except Exception:
                sections = []
            for s in sections:
                if str(s.get("label") or "") == entry:
                    return float(s.get("start") or 0.0)
        return v

    def score(self, a: dict, b: dict, point: float, recipe: dict,
              feats: dict) -> float | None:
        if self.index is None:
            return None
        a_path, b_path = a.get("path"), b.get("path")
        if not a_path or not b_path:
            return None
        vecs, sides, mask = self.index.tokens(
            str(a_path), str(b_path), float(point), self._start_b(b, recipe),
            k=int(self.config.get("k", 3)),
        )
        if not mask.any():
            return None
        if self.onnx is not None:
            return self._score_onnx(vecs, sides, mask, feats)
        torch = self.torch
        win = torch.tensor(vecs[None], device=self.device)
        side = torch.tensor(sides[None], device=self.device)
        mask_t = torch.tensor(mask[None], device=self.device)
        pos = _pos_ids(torch, side)
        f = feature_vector(feats, self.stats, self.feature_names)
        feats_t = torch.tensor(f[None], device=self.device)
        with torch.no_grad():
            logit = self.model(win, side, pos, feats_t, mask_t)
            p = float(torch.sigmoid(logit).cpu().item())
        return max(0.0, min(1.0, p))

    def _score_onnx(self, vecs, sides, mask, feats) -> float:
        import math

        pos = np.zeros_like(sides)
        prev = -1
        counter = 0
        for t in range(sides.shape[0]):
            if int(sides[t]) == prev:
                counter += 1
            else:
                counter = 0
                prev = int(sides[t])
            pos[t] = counter
        f = feature_vector(feats, self.stats, self.feature_names)
        out = self.onnx.run(None, {
            "win": vecs[None].astype(np.float32),
            "side": sides[None].astype(np.int64),
            "pos": pos[None].astype(np.int64),
            "feats": f[None].astype(np.float32),
            "mask": mask[None].astype(np.bool_),
        })[0]
        logit = float(np.reshape(out, -1)[0])
        return 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, logit))))
