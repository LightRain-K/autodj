"""Обучение единой AUTODJ-1 (unified) на вкусовых парах.

Одна модель: аудио-окна + текст токенами backbone + мета + датчики зала.
backbone=qwen: Qwen3-4B 4-bit заморожен, обучаются проекторы/головы
(и LoRA при --lora). backbone=tiny: маленький трансформер для smoke.

Примеры:
  # быстрый smoke на tiny
  python tools/train_autodj1_unified.py --tiny --limit 64 --epochs 2 --max-steps 20
  # настоящее обучение на Qwen3-4B
  python tools/train_autodj1_unified.py --epochs 6 --batch-size 2 --lora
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
nn = torch.nn
DataLoader = torch.utils.data.DataLoader

from autodj.autodj1 import AudioFeatureBank  # noqa: E402
from autodj.autodj1.unified_data import (  # noqa: E402
    UnifiedTasteDataset, collate_unified)
from autodj.autodj1.unified_model import (  # noqa: E402
    UnifiedAutodj1, save_unified_checkpoint)
from autodj.taste_data import TasteStore  # noqa: E402


def _load_records(splits_dir: Path, data_dir: Path, limit: int | None,
                  split_all: bool) -> tuple[list[dict], list[dict]]:
    train_p, val_p = splits_dir / "train.jsonl", splits_dir / "val.jsonl"
    if train_p.exists() and not split_all:
        tr = TasteStore(train_p).load()
        va = TasteStore(val_p).load() if val_p.exists() else []
    else:
        allr = TasteStore(data_dir / "taste_pairs.jsonl").load()
        rng = random.Random(42)
        rng.shuffle(allr)
        cut = int(len(allr) * 0.9)
        tr, va = allr[:cut], allr[cut:]
    if limit:
        tr, va = tr[:int(limit)], va[:max(1, int(limit) // 8)]
    return tr, va


def _move(batch, device):
    return {k: (v.to(device) if torch.is_tensor(v) else v)
            for k, v in batch.items()}


@torch.no_grad()
def _eval(model, loader, device):
    model.eval()
    crit = nn.CrossEntropyLoss()
    tot, corr, mrr_sum, loss_sum, n = 0, 0, 0.0, 0.0, 0
    for batch in loader:
        b = _move(batch, device)
        out = model(b)
        logits = out["rank_logits"]
        loss_sum += float(crit(logits, b["labels"]).item()) * len(b["labels"])
        pred = logits.argmax(dim=1)
        corr += int((pred == b["labels"]).sum().item())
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
    ap = argparse.ArgumentParser("train_autodj1_unified")
    ap.add_argument("--tiny", action="store_true",
                    help="маленький backbone вместо Qwen (smoke/лёгкое окружение)")
    ap.add_argument("--qwen-path", default="",
                    help="путь к Qwen3-4B (по умолчанию поиск local_llm)")
    ap.add_argument("--lora", action="store_true",
                    help="обучать LoRA-адаптеры Qwen вместе с проекторами")
    ap.add_argument("--init-from", default="",
                    help="инициализировать обучаемую часть из чекпоинта "
                         "(например, после Raveform-претрейна)")
    ap.add_argument("--pool", default="isolated",
                    choices=("sep", "mean", "isolated"),
                    help="режим представления трека (по умолчанию isolated)")
    ap.add_argument("--no-pool-norm", action="store_true",
                    help="выключить LayerNorm на пулинге")
    ap.add_argument("--clip", type=float, default=5.0,
                    help="grad clip norm (по умолчанию 5.0)")
    ap.add_argument("--heads-only", action="store_true",
                    help="обучать только rank-голову (+LoRA, если включена), "
                         "проекторы заморожены — бережный fine-tune")
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--splits-dir", default="data/taste_splits")
    ap.add_argument("--split-all", action="store_true",
                    help="игнорировать готовые сплиты, нарезать taste_pairs 90/10")
    ap.add_argument("--out", default="data/autodj1_unified.pt")
    ap.add_argument("--metrics", default="data/autodj1_unified_metrics.json")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--max-steps", type=int, default=0,
                    help="0 = без лимита; для smoke-проверки")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available()
                    else "cpu")
    args = ap.parse_args(argv)

    torch.manual_seed(int(args.seed))
    random.seed(int(args.seed))
    device = torch.device(args.device)
    data_dir = Path(args.data_dir)
    bank = AudioFeatureBank.load(data_dir)
    train_records, val_records = _load_records(
        Path(args.splits_dir), data_dir,
        int(args.limit) or None, bool(args.split_all))

    tokenizer = None
    if not args.tiny:
        from transformers import AutoTokenizer

        from autodj.local_llm import base_dir as qwen_base_dir

        qpath = str(args.qwen_path or (qwen_base_dir() or ""))
        if not qpath:
            raise SystemExit("Qwen3-4B не найден: --qwen-path или D:/AutoDJModels")
        tokenizer = AutoTokenizer.from_pretrained(
            qpath, local_files_only=True)

    max_text = 32 if not args.tiny else 48
    train_ds = UnifiedTasteDataset(train_records, bank, tokenizer=tokenizer,
                                   max_text_len=max_text)
    val_ds = UnifiedTasteDataset(val_records, bank, tokenizer=tokenizer,
                                 max_text_len=max_text)
    if len(train_ds) == 0:
        raise SystemExit("Нет валидных записей для обучения unified-модели")
    if len(val_ds) == 0:
        val_ds = train_ds
        print("ВНИМАНИЕ: val пуст — оцениваю на train", flush=True)

    if args.tiny:
        model = UnifiedAutodj1(backbone="tiny", mert_dim=bank.mert_dim,
                               d_model=256, n_heads=4, n_layers=2,
                               pool=str(args.pool),
                               pool_norm=not bool(args.no_pool_norm))
    else:
        model = UnifiedAutodj1(backbone="qwen", qwen_path=qpath,
                               use_lora=bool(args.lora),
                               mert_dim=bank.mert_dim, pool=str(args.pool),
                               pool_norm=not bool(args.no_pool_norm))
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
        if real_missing:
            print("missing:", real_missing[:10], flush=True)
    if bool(getattr(args, "heads_only", False)):
        for n_, p in model.named_parameters():
            if p.requires_grad and not (
                    n_.startswith("rank_head_iso") or "lora_" in n_):
                p.requires_grad_(False)
        print("heads-only: обучаются rank_head_iso (+LoRA)", flush=True)
    model = model.to(device)
    counts = model.param_counts()
    trainable = [p for p in model.parameters() if p.requires_grad]
    print(f"AUTODJ-1 unified: backbone={model.backbone_kind} "
          f"d={model.d_model} train={len(train_ds)} val={len(val_ds)} "
          f"skipped={train_ds.skipped + val_ds.skipped} "
          f"params total={counts['total']} trainable={counts['trainable']} "
          f"device={device}", flush=True)

    gen = torch.Generator().manual_seed(int(args.seed))
    bs = max(1, min(int(args.batch_size), len(train_ds)))
    train_loader = DataLoader(train_ds, batch_size=bs, shuffle=True,
                              collate_fn=collate_unified, generator=gen)
    val_loader = DataLoader(val_ds, batch_size=bs, shuffle=False,
                            collate_fn=collate_unified)
    opt = torch.optim.AdamW(trainable, lr=float(args.lr),
                            weight_decay=0.01)
    crit = nn.CrossEntropyLoss()
    steps_done = 0
    t0 = time.time()
    metrics = {"arch": "autodj1_unified_v1", "backbone": model.backbone_kind,
               "counts": counts, "train_n": len(train_ds),
               "val_n": len(val_ds)}
    stopped = False
    for epoch in range(1, int(args.epochs) + 1):
        if stopped:
            break
        model.train()
        loss_sum, steps = 0.0, 0
        for batch in train_loader:
            if int(args.max_steps) and steps_done >= int(args.max_steps):
                stopped = True
                break
            b = _move(batch, device)
            opt.zero_grad(set_to_none=True)
            out = model(b)
            loss = crit(out["rank_logits"], b["labels"])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, float(args.clip))
            opt.step()
            loss_sum += float(loss.item())
            steps += 1
            steps_done += 1
            if steps == 1 or steps_done % 20 == 0:
                print(f"epoch {epoch} step {steps_done}: "
                      f"loss {float(loss.item()):.4f}", flush=True)
        val = _eval(model, val_loader, device)
        metrics[f"epoch{epoch}"] = {"loss": loss_sum / max(1, steps),
                                    "val": val}
        print(f"epoch {epoch}: train_loss {loss_sum / max(1, steps):.4f} "
              f"| val top1 {val['top1']:.3f} mrr {val['mrr']:.3f} "
              f"({val['n']}) | {time.time() - t0:.1f}s", flush=True)
        if val["top1"] > metrics.get("best_val_top1", -1.0):
            metrics["best_val_top1"] = val["top1"]
            metrics["best_epoch"] = epoch
            _op = Path(args.out)
            _best = _op.with_name(_op.stem + "_best" + _op.suffix)
            save_unified_checkpoint(_best, model, extra={
                "epoch": epoch, "val": val, "init_from": str(
                    getattr(args, "init_from", "") or "")})
            print(f"  saved best {_best} (epoch {epoch})", flush=True)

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
