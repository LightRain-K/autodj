"""Обучение AUTODJ-1 v0 (голова ранжирования пар) на собранных выборах.

Данные: `data/taste_pairs.jsonl` (или `--splits-dir` от `tools/taste_dataset.py split`).
Признаки: существующие `data/library_mert_audio.npz` (3 MERT-окна) +
`data/vibe_audio.npz` (CLAP) + метаданные трека.

Пример:
    python tools/train_autodj1.py --epochs 40
    python tools/train_autodj1.py --data data/taste_pairs.jsonl --out data/autodj1_v0.pt
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import random
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
TOOLS = ROOT / "tools"
for p in (ROOT, TOOLS):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from autodj.torch_env import ensure_torch  # noqa: E402

torch = ensure_torch()
nn = torch.nn
DataLoader = torch.utils.data.DataLoader

from autodj import paths as paths_mod  # noqa: E402
from autodj.autodj1 import (  # noqa: E402
    AudioFeatureBank, Autodj1PairRanker, TasteListwiseDataset,
    collate_listwise, load_checkpoint, save_checkpoint,
)
from autodj.taste_data import TasteStore  # noqa: E402


def _default_data() -> Path:
    env = os.environ.get("AUTODJ_TASTE_PATH")
    if env:
        return Path(env)
    return paths_mod.app_dir() / "data" / "taste_pairs.jsonl"


def _load_split_file(p: Path) -> list[dict]:
    return TasteStore(p).load() if p.exists() else []


def _move_batch(batch: dict, device: torch.device) -> dict:
    return {k: (v.to(device) if torch.is_tensor(v) else v)
            for k, v in batch.items()}


def apply_modalities(batch: dict, modality: str) -> dict:
    """Абляция: оставить только звук / только текст / только метаданные."""
    mode = str(modality or "both").lower()
    if mode == "both":
        return batch
    b = dict(batch)
    if mode in ("audio", "meta"):
        for k in ("a_text", "c_text"):
            if k in b:
                b[k] = torch.zeros_like(b[k])
    if mode in ("text", "meta"):
        for k in ("a_mert", "c_mert", "a_clap", "c_clap"):
            if k in b:
                b[k] = torch.zeros_like(b[k])
    return b


@torch.no_grad()
def evaluate_model(model: nn.Module, loader: DataLoader,
                   device: torch.device, modality: str = "both") -> dict:
    model.eval()
    n = 0
    top1 = 0
    mrr = 0.0
    loss_sum = 0.0
    loss_n = 0
    rand_top1 = 0.0
    crit = nn.CrossEntropyLoss()
    for batch in loader:
        b = _move_batch(batch, device)
        b = apply_modalities(b, modality)
        logits = model(b["a_mert"], b["a_clap"], b["a_text"], b["a_meta"],
                       b["c_mert"], b["c_clap"], b["c_text"], b["c_meta"],
                       b["mask"])
        labels = b["labels"]
        loss = crit(logits, labels)
        loss_sum += float(loss.item()) * labels.shape[0]
        loss_n += int(labels.shape[0])
        pred = logits.argmax(dim=1)
        top1 += int((pred == labels).sum().item())
        n += int(labels.shape[0])
        # MRR по маскированным кандидатам
        valid = b["mask"]
        for i in range(labels.shape[0]):
            order = torch.argsort(logits[i], descending=True).tolist()
            valid_idx = [j for j in order if bool(valid[i, j])]
            try:
                rank = valid_idx.index(int(labels[i].item())) + 1
            except ValueError:
                rank = len(valid_idx) + 1
            mrr += 1.0 / max(1, rank)
            cnt = int(valid[i].sum().item())
            if cnt > 0:
                rand_top1 += 1.0 / cnt
    return {
        "n": n,
        "top1": round(top1 / n, 4) if n else 0.0,
        "mrr": round(mrr / n, 4) if n else 0.0,
        "loss": round(loss_sum / max(1, loss_n), 4),
        "random_expected_top1": round(rand_top1 / n, 4) if n else 0.0,
    }


def _collate(batch):
    return collate_listwise(batch, max_options=4)


def init_text_proj_from_checkpoint(model: nn.Module,
                                   path: str | Path) -> bool:
    """Перенести текстовую проекцию из Raveform text-logic (bge-m3, 1024)."""
    p = Path(path)
    if not p.exists():
        return False
    try:
        ckpt = torch.load(str(p), map_location="cpu", weights_only=False)
    except Exception:  # noqa: BLE001
        return False
    sd = ckpt.get("state_dict") if isinstance(ckpt, dict) else None
    if not isinstance(sd, dict):
        return False
    w = b = None
    for kw, kb in (("text_proj.weight", "text_proj.bias"),
                   ("enc.0.weight", "enc.0.bias"),
                   ("text_enc.0.weight", "text_enc.0.bias")):
        if kw in sd:
            w = sd[kw]
            b = sd.get(kb)
            break
    if w is None:
        return False
    tp = getattr(model, "text_proj", None)
    if tp is None or tuple(w.shape) != tuple(tp.weight.shape):
        print(f"init text_proj: форма {tuple(w.shape)} != "
              f"{tuple(tp.weight.shape) if tp is not None else None} — пропуск",
              flush=True)
        return False
    with torch.no_grad():
        tp.weight.copy_(w.to(tp.weight.device, dtype=tp.weight.dtype))
        if b is not None and tp.bias is not None:
            tp.bias.copy_(b.to(tp.bias.device, dtype=tp.bias.dtype))
    return True


def build_alignment_tensors(bank: AudioFeatureBank, val_frac: float = 0.2,
                            seed: int = 42) -> dict | None:
    """Все треки с текстом и звуком -> train/val для audio↔text alignment."""
    paths = sorted(set(bank.text) & (set(bank.mert_win) | set(bank.clap)))
    if len(paths) < 8:
        return None
    rng = np.random.default_rng(int(seed))
    perm = rng.permutation(len(paths))
    paths = [paths[int(i)] for i in perm]
    n_val = max(1, int(round(len(paths) * float(val_frac)))) \
        if float(val_frac) > 0 else 0
    val_paths = paths[:n_val]
    train_paths = paths[n_val:]

    def pack(ps: list[str]) -> dict:
        ms, cs, ts = [], [], []
        for p in ps:
            f = bank.get(p)
            has_text = float(np.linalg.norm(f["text"])) > 1e-6
            has_audio = (float(np.linalg.norm(f["mert_win"])) > 1e-6
                         or float(np.linalg.norm(f["clap"])) > 1e-6)
            if not (has_text and has_audio):
                continue
            ms.append(f["mert_win"])
            cs.append(f["clap"])
            ts.append(f["text"])
        if not ms:
            return {}
        return {
            "mert": torch.from_numpy(np.stack(ms, axis=0)),
            "clap": torch.from_numpy(np.stack(cs, axis=0)),
            "text": torch.from_numpy(np.stack(ts, axis=0)),
        }

    tr = pack(train_paths)
    va = pack(val_paths)
    if not tr or not va:
        return None
    return {"train": tr, "val": va,
            "train_paths": [p for p in train_paths if p],
            "val_paths": [p for p in val_paths if p]}


def alignment_loss(model: nn.Module, batch: dict,
                   temp: float = 0.07) -> torch.Tensor:
    za, zt = model.alignment_embeddings(batch["mert"], batch["clap"],
                                        batch["text"])
    logits = (za @ zt.T) / max(1e-4, float(temp))
    labels = torch.arange(za.shape[0], device=za.device)
    return 0.5 * (torch.nn.functional.cross_entropy(logits, labels)
                  + torch.nn.functional.cross_entropy(logits.T, labels))


def _rank_metrics(order: torch.Tensor) -> dict:
    n = int(order.shape[0])
    if n == 0:
        return {"n": 0, "r@1": 0.0, "r@5": 0.0, "mrr": 0.0,
                "random_expected_mrr": 0.0}
    r1 = r5 = 0
    mrr = 0.0
    for i in range(n):
        pos = (order[i] == i).nonzero(as_tuple=False)
        rank = int(pos[0].item()) + 1 if pos.numel() else n + 1
        if rank <= 1:
            r1 += 1
        if rank <= 5:
            r5 += 1
        mrr += 1.0 / rank
    rand_mrr = sum(sum(1.0 / k for k in range(1, n + 1)) / n
                   for _ in range(1)) / 1
    return {"n": n, "r@1": round(r1 / n, 4), "r@5": round(r5 / n, 4),
            "mrr": round(mrr / n, 4),
            "random_expected_mrr": round(rand_mrr, 4)}


@torch.no_grad()
def evaluate_alignment(model: nn.Module, val_batch: dict,
                       device: torch.device, temp: float = 0.07) -> dict:
    model.eval()
    b = {k: v.to(device) for k, v in val_batch.items()}
    za, zt = model.alignment_embeddings(b["mert"], b["clap"], b["text"])
    logits = (za @ zt.T) / max(1e-4, float(temp))
    a2t = _rank_metrics(torch.argsort(logits, dim=1, descending=True))
    t2a = _rank_metrics(torch.argsort(logits.T, dim=1, descending=True))
    return {"audio_to_text": a2t, "text_to_audio": t2a,
            "n": int(za.shape[0]), "temp": float(temp)}


def train(args, train_records: list[dict], val_records: list[dict]) -> dict:
    torch.manual_seed(int(args.seed))
    np.random.seed(int(args.seed))
    random.seed(int(args.seed))
    if str(args.device) == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(str(args.device))

    modality = str(getattr(args, "modalities", "both") or "both").lower()
    if modality not in ("both", "audio", "text", "meta"):
        raise SystemExit("--modalities: both | audio | text | meta")
    bank = AudioFeatureBank.load(args.data_dir)
    train_ds = TasteListwiseDataset(train_records, bank)
    val_ds = TasteListwiseDataset(val_records, bank)
    if len(train_ds) == 0:
        raise SystemExit(
            "Нет валидных записей для обучения: соберите выборы в окне "
            "«🎓 Вкус DJ — пары» (нужны записи с choice >= 0).")
    val_eval_ds = val_ds if len(val_ds) > 0 else train_ds
    if len(val_ds) == 0:
        print("ВНИМАНИЕ: валидационная выборка пуста — оцениваю на train.",
              flush=True)

    cfg = dict(bank_dim=bank.mert_dim)
    model = Autodj1PairRanker(
        mert_dim=bank.mert_dim, clap_dim=bank.clap_dim,
        text_dim=bank.text_dim, meta_dim=8, n_windows=bank.n_windows,
        d_model=int(args.d_model), n_heads=int(args.heads),
        n_layers=int(args.layers), dropout=float(args.dropout)).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    init_tp_path = str(getattr(args, "init_text_proj", "") or "")
    init_tp_ok = False
    if init_tp_path:
        init_tp_ok = init_text_proj_from_checkpoint(model, init_tp_path)
        print(f"init text_proj from {init_tp_path}: "
              f"{'ok' if init_tp_ok else 'не перенесено'}", flush=True)

    gen = torch.Generator().manual_seed(int(args.seed))
    train_loader = DataLoader(
        train_ds, batch_size=min(int(args.batch_size), max(1, len(train_ds))),
        shuffle=True, collate_fn=_collate, generator=gen)
    val_loader = DataLoader(
        val_eval_ds,
        batch_size=min(int(args.batch_size), max(1, len(val_eval_ds))),
        shuffle=False, collate_fn=_collate)
    train_eval_loader = DataLoader(
        train_ds, batch_size=min(int(args.batch_size), max(1, len(train_ds))),
        shuffle=False, collate_fn=_collate)

    opt = torch.optim.AdamW(model.parameters(), lr=float(args.lr),
                            weight_decay=float(args.weight_decay))
    crit = nn.CrossEntropyLoss()
    align_w = float(getattr(args, "align_weight", 0.0) or 0.0)
    align_temp = float(getattr(args, "align_temp", 0.07) or 0.07)
    align_bs = max(4, int(getattr(args, "align_batch_size", 64) or 64))
    align_data = None
    align_train = None
    align_val = None
    if align_w > 0:
        align_data = build_alignment_tensors(
            bank, val_frac=float(getattr(args, "align_val_frac", 0.2)),
            seed=int(args.seed))
        if align_data:
            align_train = {k: v.to(device)
                           for k, v in align_data["train"].items()}
            align_val = align_data["val"]
            print("alignment: train_tracks="
                  f"{align_train['text'].shape[0]} val_tracks="
                  f"{align_val['text'].shape[0]} weight={align_w} "
                  f"temp={align_temp}", flush=True)
        else:
            print("alignment: нет общих треков audio+text — пропускаю",
                  flush=True)
    best_key = None
    best_state = None
    best_epoch = 0
    best_val = None
    val_align_last = None
    patience_left = int(args.patience)
    print(f"AUTODJ-1 v0: train={len(train_ds)} val={len(val_ds)} "
          f"skipped={train_ds.skipped + val_ds.skipped} params={n_params} "
          f"device={device} modality={modality} mert_dim={bank.mert_dim} "
          f"clap_dim={bank.clap_dim} text_dim={bank.text_dim}",
          flush=True)

    # Фаза 1 (self-supervised): прогрев audio↔text alignment на всех треках
    warm_epochs = int(getattr(args, "align_warmup_epochs", 0) or 0)
    if align_w > 0 and align_train is not None and warm_epochs > 0:
        ntr = int(align_train["text"].shape[0])
        bs_w = max(4, min(int(getattr(args, "align_batch_size", 64) or 64),
                          ntr))
        for we in range(1, warm_epochs + 1):
            model.train()
            perm = torch.randperm(ntr, generator=gen).to(device)
            wloss = 0.0
            wn = 0
            for start in range(0, ntr, bs_w):
                idx = perm[start:start + bs_w]
                if idx.numel() < 2:
                    continue
                ab = {k: v[idx] for k, v in align_train.items()}
                opt.zero_grad(set_to_none=True)
                al = alignment_loss(model, ab, align_temp)
                al.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
                wloss += float(al.item())
                wn += 1
            if we == 1 or we % max(1, int(args.log_every)) == 0 \
                    or we == warm_epochs:
                wl = wloss / max(1, wn)
                va = evaluate_alignment(model, align_val, device, align_temp)
                a2t = va["audio_to_text"]
                t2a = va["text_to_audio"]
                print(f"align warmup {we:03d}: loss {wl:.3f} | val a→t "
                      f"R@1 {a2t['r@1']:.3f} mrr {a2t['mrr']:.3f} | t→a "
                      f"R@1 {t2a['r@1']:.3f} mrr {t2a['mrr']:.3f}",
                      flush=True)
        # после прогрева — обычное совместное обучение; счётчик терпения
        # начинается заново по ранжированию

    for epoch in range(1, int(args.epochs) + 1):
        model.train()
        loss_sum = 0.0
        align_sum = 0.0
        align_steps = 0
        steps = 0
        for batch in train_loader:
            b = _move_batch(batch, device)
            b = apply_modalities(b, modality)
            opt.zero_grad(set_to_none=True)
            logits = model(b["a_mert"], b["a_clap"], b["a_text"],
                           b["a_meta"], b["c_mert"], b["c_clap"],
                           b["c_text"], b["c_meta"], b["mask"])
            loss = crit(logits, b["labels"])
            total = loss
            al_val = None
            if align_w > 0 and align_train is not None:
                ntr = int(align_train["text"].shape[0])
                if ntr >= 2:
                    bs = min(align_bs, ntr)
                    idx = torch.randperm(ntr, generator=gen)[:bs].to(device)
                    ab = {k: v[idx] for k, v in align_train.items()}
                    al = alignment_loss(model, ab, align_temp)
                    total = loss + align_w * al
                    al_val = float(al.item())
            total.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            loss_sum += float(loss.item())
            if al_val is not None:
                align_sum += al_val
                align_steps += 1
            steps += 1
        tr_loss = loss_sum / max(1, steps)
        tr_align = align_sum / max(1, align_steps) if align_steps else None
        val_m = evaluate_model(model, val_loader, device, modality)
        if align_w > 0 and align_val is not None:
            val_align_last = evaluate_alignment(model, align_val, device,
                                                align_temp)
        else:
            val_align_last = None
        key = (val_m["top1"], val_m["mrr"], -val_m["loss"])
        improved = best_key is None or key > best_key
        if improved:
            best_key = key
            best_state = copy.deepcopy(model.state_dict())
            best_epoch = epoch
            best_val = dict(val_m)
            patience_left = int(args.patience)
        else:
            patience_left -= 1
        if epoch == 1 or epoch % max(1, int(args.log_every)) == 0 or improved:
            al_txt = ""
            if tr_align is not None:
                al_txt = f" | align {tr_align:.3f}"
            if val_align_last is not None:
                a2t = val_align_last["audio_to_text"]
                al_txt += (f" (val a→t R@1 {a2t['r@1']:.3f} "
                           f"mrr {a2t['mrr']:.3f})")
            print(f"epoch {epoch:03d}: loss {tr_loss:.4f}{al_txt} | val "
                  f"top1 {val_m['top1']:.3f} (random "
                  f"{val_m['random_expected_top1']:.3f}) mrr {val_m['mrr']:.3f}"
                  + (" *" if improved else ""), flush=True)
        if patience_left <= 0:
            print(f"early stop: нет улучшений {args.patience} эпох", flush=True)
            break

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    val_best = evaluate_model(model, val_loader, device, modality)
    train_final = evaluate_model(model, train_eval_loader, device, modality)
    test_records = None
    try:
        sd = Path(args.splits_dir)
        tp = sd / "test.jsonl"
        if tp.exists():
            test_records = _load_split_file(tp)
    except Exception:  # noqa: BLE001
        test_records = None
    test_best = None
    if test_records:
        test_ds = TasteListwiseDataset(test_records, bank)
        if len(test_ds):
            test_loader = DataLoader(
                test_ds, batch_size=min(int(args.batch_size),
                                        max(1, len(test_ds))),
                shuffle=False, collate_fn=_collate)
            test_best = evaluate_model(model, test_loader, device, modality)
    align_final = None
    if align_val is not None and align_w > 0:
        align_final = evaluate_alignment(model, align_val, device, align_temp)
        if align_data is not None:
            align_final = dict(align_final)
            align_final.update({
                "train_tracks": int(align_data["train"]["text"].shape[0]),
                "val_tracks": int(align_data["val"]["text"].shape[0]),
                "weight": align_w, "temp": align_temp,
                "self_supervised_tracks_total":
                    int(align_data["train"]["text"].shape[0]
                        + align_data["val"]["text"].shape[0]),
            })

    # покрытие признаков по трекам из датасета
    all_paths = []
    for r in list(train_records) + list(val_records):
        a = r.get("anchor") or {}
        if a.get("path"):
            all_paths.append(str(a["path"]))
        for c in (r.get("candidates") or []):
            if c.get("path"):
                all_paths.append(str(c["path"]))
    cov = bank.coverage(all_paths)

    metrics = {
        "arch": "autodj1_pair_ranker_v0",
        "created_iso": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "device": str(device),
        "params": int(n_params),
        "records": {"train": len(train_records), "val": len(val_records),
                    "train_used": len(train_ds), "val_used": len(val_ds),
                    "skipped_train": train_ds.skipped,
                    "skipped_val": val_ds.skipped},
        "feature_coverage": cov,
        "config": dict(model.config),
        "modalities": modality,
        "init_text_proj": init_tp_path,
        "init_text_proj_applied": bool(init_tp_ok),
        "train_args": {"epochs": int(args.epochs),
                       "batch_size": int(args.batch_size),
                       "lr": float(args.lr), "seed": int(args.seed),
                       "dropout": float(args.dropout),
                       "weight_decay": float(args.weight_decay),
                       "modalities": modality},
        "best_epoch": best_epoch,
        "val": val_best,
        "train": train_final,
        **({"test": test_best} if test_best is not None else {}),
        **({"alignment": align_final} if align_final is not None else {}),
    }
    save_checkpoint(args.out, model, extra={
        "metrics": metrics,
        "created_iso": metrics["created_iso"],
        "source": "tools/train_autodj1.py",
    })
    mp = Path(args.metrics)
    mp.parent.mkdir(parents=True, exist_ok=True)
    mp.write_text(json.dumps(metrics, ensure_ascii=False, indent=1),
                  encoding="utf-8")
    test_txt = (f" | test top1={test_best['top1']:.3f} "
                f"mrr={test_best['mrr']:.3f}" if test_best is not None else "")
    align_txt = ""
    if align_final is not None:
        a2t = align_final["audio_to_text"]
        t2a = align_final["text_to_audio"]
        align_txt = (f" | align val a→t R@1 {a2t['r@1']:.3f} "
                     f"mrr {a2t['mrr']:.3f}; t→a R@1 {t2a['r@1']:.3f} "
                     f"mrr {t2a['mrr']:.3f}")
    print(f"ЛУЧШАЯ ЭПОХА {best_epoch} [{modality}]: val top1="
          f"{val_best['top1']:.3f} mrr={val_best['mrr']:.3f} (random "
          f"{val_best['random_expected_top1']:.3f}) | train top1="
          f"{train_final['top1']:.3f}{test_txt}{align_txt}", flush=True)
    print(f"Сохранено: {args.out} · метрики: {args.metrics}", flush=True)
    return metrics


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser("train_autodj1")
    p.add_argument("--data", default="")
    p.add_argument("--splits-dir", default="data/taste_splits")
    p.add_argument("--data-dir", default="")
    p.add_argument("--out", default="data/autodj1_v0.pt")
    p.add_argument("--metrics", default="data/autodj1_v0_metrics.json")
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--d-model", type=int, default=192)
    p.add_argument("--heads", type=int, default=4)
    p.add_argument("--layers", type=int, default=2)
    p.add_argument("--patience", type=int, default=10)
    p.add_argument("--log-every", type=int, default=5)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="auto")
    p.add_argument("--modalities", default="both",
                   choices=("both", "audio", "text", "meta"),
                   help="Абляция: both=звук+текст, audio, text, meta")
    p.add_argument("--align-weight", type=float, default=0.3,
                   help="Вес self-supervised audio↔text alignment (0 = выкл)")
    p.add_argument("--align-temp", type=float, default=0.07)
    p.add_argument("--align-batch-size", type=int, default=64)
    p.add_argument("--align-val-frac", type=float, default=0.2)
    p.add_argument("--align-warmup-epochs", type=int, default=0,
                   help="Эпохи self-supervised прогрева audio↔text до пар")
    p.add_argument("--init-text-proj", default="",
                   help="Чекпоинт (Raveform text-logic) для init text_proj")
    args = p.parse_args(argv)

    data_dir = Path(args.data_dir) if args.data_dir else (
        paths_mod.app_dir() / "data")
    args.data_dir = str(data_dir)
    sd = Path(args.splits_dir)
    train_p, val_p = sd / "train.jsonl", sd / "val.jsonl"
    if train_p.exists() and val_p.exists():
        train_recs = _load_split_file(train_p)
        val_recs = _load_split_file(val_p)
        print(f"сплиты: {sd} (train={len(train_recs)} val={len(val_recs)})",
              flush=True)
    else:
        data_path = Path(args.data) if args.data else _default_data()
        recs = TasteStore(data_path).load()
        import taste_dataset as tds

        parts = tds.split_records(recs, seed=int(args.seed))
        train_recs, val_recs = parts["train"], parts["val"]
        print(f"датасет: {data_path} (всего {len(recs)}, train="
              f"{len(train_recs)}, val={len(val_recs)})", flush=True)
    if not train_recs:
        print("Ошибка: нет данных для обучения. Соберите пары в окне "
              "«🎓 Вкус DJ — пары» или проверьте --data/--splits-dir.",
              flush=True)
        return 2
    train(args, train_recs, val_recs)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
