"""Претрейн единой AUTODJ-1 на Raveform + двусторонний audio<->text alignment.

Задачи в одной модели/одном чекпоинте:
1. next-track: якорь A -> реальный следующий B среди негативов того же
   жанра (опции до 5, текст — сырой токенизатор backbone, без bge);
2. alignment: аудио-эмбеддинг якоря <-> текст-эмбеддинг якоря (InfoNCE
   в обе стороны, вес --align-weight) на треках, где посчитан MERT.

Примеры:
  python tools/pretrain_autodj1_unified.py --tiny --limit 64 --max-steps 5
  python tools/pretrain_autodj1_unified.py --limit 6000 --lora \
      --align-weight 0.5 --out data/autodj1_unified_pretrain.pt
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "tools"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from autodj.torch_env import ensure_torch  # noqa: E402

torch = ensure_torch()
F = torch.nn.functional
nn = torch.nn
DataLoader = torch.utils.data.DataLoader

from autodj.autodj1.unified_data import (  # noqa: E402
    RaveformUnifiedDataset, collate_unified, load_raveform_mert)
from autodj.autodj1.unified_model import (  # noqa: E402
    UnifiedAutodj1, save_unified_checkpoint)


def _read_jsonl(p: Path) -> list[dict]:
    out = []
    for ln in p.read_text(encoding="utf-8", errors="replace").splitlines():
        ln = ln.strip()
        if ln:
            try:
                d = json.loads(ln)
            except Exception:  # noqa: BLE001
                continue
            if isinstance(d, dict):
                out.append(d)
    return out


def alignment_loss(model, batch, temp: float = 0.07) -> torch.Tensor:
    """Симметричный InfoNCE аудио<->текст по готовым тензорам батча."""
    za, zt = model.alignment_embeddings(
        batch["a_mert"], batch["a_text_ids"], batch["a_text_mask"])
    logits = za @ zt.T / float(temp)
    labels = torch.arange(za.shape[0], device=za.device)
    return 0.5 * (F.cross_entropy(logits, labels) +
                  F.cross_entropy(logits.T, labels))


def build_alignment_pool(tracks: dict, mert_by_id: dict, tokenizer=None,
                         vocab_size: int = 8192, max_text_len: int = 32):
    """Треки, у которых есть и MERT, и текст: [(win, text_ids), ...].
    Аудио есть лишь у ~3% Raveform-треков, поэтому alignment нельзя
    брать по случайным якорям батча — берём отдельную выборку пула."""
    from autodj.autodj1.unified_data import text_to_ids, track_text

    pool = []
    for tid in sorted(mert_by_id):
        t = tracks.get(str(tid))
        if t is None:
            continue
        w = mert_by_id[tid]
        if w is None or len(w) == 0:
            continue
        ids = text_to_ids(track_text(t), tokenizer, vocab_size,
                          max_text_len)
        if ids:
            pool.append((w, ids))
    return pool


def sample_alignment_batch(pool, rng: random.Random, size: int, device):
    import numpy as np

    idx = [rng.randrange(len(pool)) for _ in range(int(size))]
    wins = np.stack([pool[i][0] for i in idx]).astype(np.float32)
    text_len = max(1, max(len(pool[i][1]) for i in idx))
    ids = np.zeros((len(idx), text_len), dtype=np.int64)
    for r, i in enumerate(idx):
        t = pool[i][1]
        ids[r, :len(t)] = t
    return {"a_mert": torch.from_numpy(wins).to(device),
            "a_text_ids": torch.from_numpy(ids).to(device),
            "a_text_mask": torch.from_numpy(ids != 0).to(device)}


@torch.no_grad()
def _eval_rank(model, loader, device):
    model.eval()
    crit = nn.CrossEntropyLoss()
    corr = mrr_sum = loss_sum = 0.0
    n = 0
    for batch in loader:
        b = {k: (v.to(device) if torch.is_tensor(v) else v)
             for k, v in batch.items()}
        out = model(b)
        logits = out["rank_logits"]
        loss_sum += float(crit(logits, b["labels"]).item()) * len(b["labels"])
        corr += int((logits.argmax(1) == b["labels"]).sum().item())
        order = logits.argsort(dim=1, descending=True)
        for i in range(len(b["labels"])):
            pos = int((order[i] == int(b["labels"][i])).nonzero()[0].item())
            mrr_sum += 1.0 / (pos + 1)
        n += len(b["labels"])
    if n == 0:
        return {"n": 0, "top1": 0.0, "mrr": 0.0, "loss": 0.0}
    return {"n": n, "top1": corr / n, "mrr": mrr_sum / n,
            "loss": loss_sum / n}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser("pretrain_autodj1_unified")
    ap.add_argument("--tiny", action="store_true")
    ap.add_argument("--qwen-path", default="")
    ap.add_argument("--lora", action="store_true")
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--transitions", default="data/raveform_transitions.jsonl")
    ap.add_argument("--tracks", default="data/pretrain/raveform_tracks.jsonl")
    ap.add_argument("--split-map",
                    default="data/pretrain/raveform_mix_split_map.json")
    ap.add_argument("--mert", default="data/pretrain/raveform_mert_audio.npz")
    ap.add_argument("--out", default="data/autodj1_unified_pretrain.pt")
    ap.add_argument("--metrics",
                    default="data/autodj1_unified_pretrain_metrics.json")
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--limit", type=int, default=0,
                    help="обрезать train-переходы (0 = все)")
    ap.add_argument("--offset", type=int, default=0,
                    help="пропустить первые N train-переходов (чанки)")
    ap.add_argument("--init-from", default="",
                    help="продолжить с чекпоинта (чанки поверх таймаутов)")
    ap.add_argument("--save-every-steps", type=int, default=0,
                    help="сохранять чекпоинт каждые N шагов (страховка)")
    ap.add_argument("--val-limit", type=int, default=500)
    ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--align-weight", type=float, default=0.5)
    ap.add_argument("--align-every", type=int, default=4,
                    help="alignment-батч раз в N шагов (экономия времени)")
    ap.add_argument("--align-batch", type=int, default=32)
    ap.add_argument("--no-grad-checkpoint", action="store_true",
                    help="выключить gradient checkpointing (быстрее, больше VRAM)")
    ap.add_argument("--negatives", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device",
                    default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args(argv)

    torch.manual_seed(int(args.seed))
    random.seed(int(args.seed))
    device = torch.device(args.device)
    data_dir = Path(args.data_dir)
    pretrain_dir = data_dir / "pretrain"

    transitions = _read_jsonl(Path(args.transitions))
    tracks = {str(t.get("id")): t for t in _read_jsonl(Path(args.tracks))
              if t.get("id")}
    split_map = json.loads(Path(args.split_map).read_text(encoding="utf-8"))
    mrt_path = Path(args.mert)
    mert_by_id = load_raveform_mert(mrt_path) if mrt_path.exists() else {}
    in_mert = sum(1 for k in tracks if k in mert_by_id)

    def _split(rows, name, limit=0):
        out = [r for r in rows if split_map.get(str(r.get("mix_id"))) == name]
        return out[:int(limit)] if limit else out

    _all_train = _split(transitions, "train", 0)
    _off = int(args.offset)
    train_rows = _all_train[_off:_off + int(args.limit)] \
        if int(args.limit) else _all_train[_off:]
    val_rows = _split(transitions, "val", int(args.val_limit))

    tokenizer = None
    qpath = ""
    if not args.tiny:
        from transformers import AutoTokenizer

        from autodj.local_llm import base_dir as qwen_base_dir

        qpath = str(args.qwen_path or (qwen_base_dir() or ""))
        if not qpath:
            raise SystemExit("Qwen3-4B не найден: --qwen-path или D:/AutoDJModels")
        tokenizer = AutoTokenizer.from_pretrained(qpath, local_files_only=True)

    max_text = 32 if not args.tiny else 48
    align_pool = build_alignment_pool(tracks, mert_by_id, tokenizer,
                                      max_text_len=max_text)
    align_rng = random.Random(int(args.seed) + 777)
    print(f"alignment pool: {len(align_pool)} треков с аудио+текстом",
          flush=True)

    train_ds = RaveformUnifiedDataset(
        train_rows, tracks, mert_by_id=mert_by_id,
        negatives=int(args.negatives), seed=int(args.seed),
        tokenizer=tokenizer, max_text_len=max_text)
    val_ds = RaveformUnifiedDataset(
        val_rows, tracks, mert_by_id=mert_by_id,
        negatives=int(args.negatives), seed=int(args.seed) + 1,
        tokenizer=tokenizer, max_text_len=max_text)
    if len(train_ds) == 0:
        raise SystemExit("Нет train-переходов Raveform после фильтра сплита")

    if args.tiny:
        model = UnifiedAutodj1(backbone="tiny", d_model=256, n_heads=4,
                               n_layers=2)
    else:
        model = UnifiedAutodj1(
            backbone="qwen", qwen_path=qpath, use_lora=bool(args.lora),
            gradient_checkpointing=not bool(args.no_grad_checkpoint),
            pool="isolated", pool_norm=True)
    if str(getattr(args, "init_from", "") or ""):
        payload = torch.load(str(args.init_from), map_location="cpu",
                             weights_only=False)
        sd = payload.get("state_dict") or {}
        missing, unexpected = model.load_state_dict(sd, strict=False)
        real_missing = [m for m in missing
                        if not m.startswith("backbone.")]
        print(f"init from {args.init_from}: loaded={len(sd)} "
              f"missing_nonbackbone={len(real_missing)} "
              f"unexpected={len(unexpected)}", flush=True)
    model = model.to(device)
    counts = model.param_counts()
    trainable = [p for p in model.parameters() if p.requires_grad]
    print(f"AUTODJ-1 unified pretrain: backbone={model.backbone_kind} "
          f"lora={bool(args.lora)} train={len(train_ds)} val={len(val_ds)} "
          f"tracks={len(tracks)} with_mert={in_mert} "
          f"params total={counts['total']} trainable={counts['trainable']} "
          f"device={device}", flush=True)

    def collate(batch):
        return collate_unified(batch, max_options=int(args.negatives) + 1)

    gen = torch.Generator().manual_seed(int(args.seed))
    bs = max(1, min(int(args.batch_size), len(train_ds)))
    train_loader = DataLoader(train_ds, batch_size=bs, shuffle=True,
                              collate_fn=collate, generator=gen)
    val_loader = DataLoader(val_ds, batch_size=bs, shuffle=False,
                            collate_fn=collate)
    lora_params = [p for n, p in model.named_parameters()
                   if p.requires_grad and "lora_" in n]
    base_params = [p for p in trainable if all(p is not q for q in lora_params)]
    opt = torch.optim.AdamW(
        [{"params": base_params, "lr": float(args.lr)},
         {"params": lora_params, "lr": float(args.lr) * 0.2}],
        weight_decay=0.01)
    crit = nn.CrossEntropyLoss()
    metrics = {"arch": "autodj1_unified_v1", "stage": "raveform_pretrain",
               "backbone": model.backbone_kind, "lora": bool(args.lora),
               "counts": counts, "train_n": len(train_ds),
               "val_n": len(val_ds), "tracks_with_mert": in_mert,
               "align_weight": float(args.align_weight)}
    steps_done = 0
    last_align = 0.0
    t0 = time.time()
    stopped = False
    for epoch in range(1, int(args.epochs) + 1):
        if stopped:
            break
        model.train()
        loss_sum = rank_sum = align_sum = 0.0
        steps = 0
        for batch in train_loader:
            if int(args.max_steps) and steps_done >= int(args.max_steps):
                stopped = True
                break
            b = {k: (v.to(device) if torch.is_tensor(v) else v)
                 for k, v in batch.items()}
            opt.zero_grad(set_to_none=True)
            out = model(b)
            rank_loss = crit(out["rank_logits"], b["labels"])
            total = rank_loss
            al = torch.zeros((), device=device)
            every = max(1, int(args.align_every))
            if (float(args.align_weight) > 0 and len(align_pool) >= 2
                    and steps_done % every == 0):
                ab = sample_alignment_batch(
                    align_pool, align_rng,
                    max(2, min(int(args.align_batch), len(align_pool))),
                    device)
                al = alignment_loss(model, ab)
                total = rank_loss + float(args.align_weight) * al
            total.backward()
            torch.nn.utils.clip_grad_norm_(trainable, 5.0)
            opt.step()
            if int(args.save_every_steps) and \
                    (steps_done + 1) % int(args.save_every_steps) == 0:
                save_unified_checkpoint(
                    Path(args.out), model,
                    extra={"chunk_step": steps_done + 1,
                           "offset": int(args.offset),
                           "limit": int(args.limit)})
                print(f"  checkpoint saved at step {steps_done + 1}",
                      flush=True)
            loss_sum += float(total.item())
            rank_sum += float(rank_loss.item())
            align_sum += float(al.item())
            if float(al.item()) > 0:
                last_align = float(al.item())
            steps += 1
            steps_done += 1
            if steps == 1 or steps_done % 20 == 0:
                print(f"epoch {epoch} step {steps_done}: "
                      f"loss {float(total.item()):.4f} "
                      f"rank {float(rank_loss.item()):.4f} "
                      f"align {last_align:.4f}", flush=True)
        val = _eval_rank(model, val_loader, device)
        metrics[f"epoch{epoch}"] = {
            "loss": loss_sum / max(1, steps),
            "rank_loss": rank_sum / max(1, steps),
            "align_loss": align_sum / max(1, steps), "val": val}
        print(f"epoch {epoch}: loss {loss_sum / max(1, steps):.4f} | "
              f"val top1 {val['top1']:.3f} mrr {val['mrr']:.3f} "
              f"({val['n']}) | {time.time() - t0:.1f}s", flush=True)

    out_path = Path(args.out)
    save_unified_checkpoint(out_path, model, extra={
        "train_args": vars(args), "metrics": metrics})
    Path(args.metrics).write_text(
        json.dumps(metrics, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"saved {out_path} | metrics {args.metrics} | "
          f"{time.time() - t0:.1f}s", flush=True)
    if device.type == "cuda":
        print(f"cuda mem: {torch.cuda.max_memory_allocated() / 1e9:.2f} GB",
              flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
