"""Masked-mel / iBOT Transformer энкодер для autodj.

Читает `data/mels_manifest.jsonl` + `data/mels/*.npy` (float16, (T,80)),
патчи 16x16 -> 105 токенов на окно 4 с.

v2 (по умолчанию):
  * блочное маскирование (прямоугольники время x частота, ratio ~0.6);
  * iBOT: студент видит замаскированные патчи и предсказывает эмбеддинги
    EMA-учителя (учитель видит полное окно);
  * вспомогательный pixel-loss по замаскированным патчам.

Чекпоинты в `data/enc/<name>.pt` (в "model" лежит EMA-учитель — он идёт в
пробы), лог в `data/enc_train.log`. Возобновляемый.

    python tools/train_encoder.py --name enc_v2 --d 640 --layers 12 --heads 8
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from autodj.torch_env import ensure_torch  # noqa: E402

PATCH_T = 16
PATCH_F = 16
N_FREQ = 5
CROP = 336
N_TOK = (CROP // PATCH_T) * N_FREQ
PATCH_DIM = PATCH_T * PATCH_F


class MelDataset:
    def __init__(self, items: list[dict], train: bool = True):
        self.items = items
        self.train = train
        self._mm: dict[str, np.ndarray] = {}
        self.rng = np.random.default_rng(1234)

    def _load(self, key: str) -> np.ndarray:
        mm = self._mm.get(key)
        if mm is None:
            mm = np.load(str(ROOT / "data" / "mels" / f"{key}.npy"),
                         mmap_mode="r")
            self._mm[key] = mm
        return mm

    def sample(self) -> np.ndarray:
        rng = self.rng
        it = self.items[int(rng.integers(0, len(self.items)))]
        mm = self._load(it["key"])
        n = int(mm.shape[0])
        if n <= CROP:
            x = np.zeros((CROP, 80), np.float16)
            x[:n] = mm[:n]
        else:
            st = int(rng.integers(0, n - CROP)) if self.train else \
                (n - CROP) // 2
            x = np.asarray(mm[st:st + CROP], dtype=np.float16)
        xf = x.astype(np.float32)
        if self.train:
            xf = xf + float(rng.uniform(-0.08, 0.08))
        xf = np.clip(xf, 0.0, 1.0)
        p = xf.reshape(CROP // PATCH_T, PATCH_T, N_FREQ, PATCH_F)
        return p.transpose(0, 2, 1, 3).reshape(N_TOK, PATCH_DIM)


def make_model(torch, args):
    import torch.nn as nn

    class MelViT(nn.Module):
        def __init__(self, d: int, layers: int, heads: int, dropout: float):
            super().__init__()
            self.patch = nn.Linear(PATCH_DIM, d)
            self.pos = nn.Parameter(torch.randn(1, N_TOK, d) * 0.02)
            self.cls = nn.Parameter(torch.randn(1, 1, d) * 0.02)
            self.mask = nn.Parameter(torch.randn(1, 1, d) * 0.02)
            layer = nn.TransformerEncoderLayer(
                d, heads, d * 4, dropout=dropout, activation="gelu",
                batch_first=True, norm_first=True)
            self.enc = nn.TransformerEncoder(layer, layers)
            self.norm = nn.LayerNorm(d)
            self.head = nn.Linear(d, PATCH_DIM)
            self.proj = nn.Linear(d, d)

        def tokens(self, x, mask=None):
            b, n, _ = x.shape
            tok = self.patch(x) + self.pos[:, :n]
            if mask is not None:
                tok = torch.where(mask.unsqueeze(-1),
                                  self.mask.expand(b, n, self.mask.shape[-1]),
                                  tok)
            cls = self.cls.expand(b, 1, self.cls.shape[-1])
            h = self.enc(torch.cat([cls, tok], 1))
            h = self.norm(h)
            return h[:, 1:], h[:, 0]

        def forward(self, x, mask):
            tok, cls = self.tokens(x, mask)
            return self.proj(tok), self.head(tok), cls

        def embed(self, x):
            tok, cls = self.tokens(x, None)
            return cls, tok

    return MelViT(args.d, args.layers, args.heads, args.dropout)


def block_mask(torch, b: int, nt: int, nf: int, ratio: float, dev) -> "tensor":
    m = np.zeros((b, nt, nf), dtype=bool)
    rng = np.random.default_rng(int(np.random.randint(0, 1 << 30)))
    target = max(1, int(ratio * nt * nf))
    for i in range(b):
        cnt = int(rng.integers(max(1, target // 3), target + 1)) \
            if ratio > 0 else 0
        cur = 0
        tries = 0
        while cur < cnt and tries < 200:
            tries += 1
            lt = int(rng.integers(2, 6))
            lf = int(rng.integers(2, 6))
            t0 = int(rng.integers(0, max(1, nt - lt + 1)))
            f0 = int(rng.integers(0, max(1, nf - lf + 1)))
            before = m[i, t0:t0 + lt, f0:f0 + lf].sum()
            m[i, t0:t0 + lt, f0:f0 + lf] = True
            cur += int(m[i, t0:t0 + lt, f0:f0 + lf].sum() - before)
    return torch.tensor(m.reshape(b, nt * nf), device=dev)


def _aug_view(torch, x, rng):
    """Аугментация окна для контрастива: сдвиг громкости + выпадение патчей."""
    b, n, _ = x.shape
    g = torch.tensor(rng.uniform(-0.10, 0.10, size=(b, 1, 1)).astype(np.float32),
                     device=x.device, dtype=x.dtype)
    keep = torch.tensor((rng.random((b, n)) > 0.10).astype(np.float32),
                        device=x.device)
    return torch.clamp((x + g) * keep.unsqueeze(-1), 0.0, 1.0)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser("train_encoder")
    p.add_argument("--name", default="enc_v2")
    p.add_argument("--d", type=int, default=640)
    p.add_argument("--layers", type=int, default=12)
    p.add_argument("--heads", type=int, default=8)
    p.add_argument("--dropout", type=float, default=0.05)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--steps", type=int, default=2500)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--lr", type=float, default=1.2e-4)
    p.add_argument("--mask", type=float, default=0.6)
    p.add_argument("--ema", type=float, default=0.996)
    p.add_argument("--pixel", type=float, default=0.25)
    p.add_argument("--contrast", type=float, default=0.0,
                   help="вес InfoNCE по двум аугментациям окна")
    p.add_argument("--no-ibot", action="store_true",
                   help="отключить iBOT-ветку (учитель/EMA)")
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args(argv)
    v2 = not args.smoke

    torch = ensure_torch()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    man = [json.loads(x) for x in (ROOT / "data" / "mels_manifest.jsonl")
           .read_text(encoding="utf-8").splitlines() if x.strip()]
    train_items = [r for r in man if r.get("split") == "train"
                   and r.get("frames", 0) > CROP]
    val_items = [r for r in man if r.get("split") == "val"
                 and r.get("frames", 0) > CROP]
    if not val_items:
        val_items = train_items[:32]
    kinds = {}
    for r in man:
        kinds[r.get("kind")] = kinds.get(r.get("kind"), 0) + 1
    print(f"tracks train={len(train_items)} val={len(val_items)} "
          f"hours={sum(r.get('seconds', 0) for r in man)/3600:.1f} "
          f"kinds={kinds} dev={dev}", flush=True)
    ds = MelDataset(train_items, train=True)
    student = make_model(torch, args).to(dev)
    nparam = sum(x.numel() for x in student.parameters())
    print(f"params={nparam/1e6:.1f}M", flush=True)
    teacher = copy.deepcopy(student).to(dev)
    for q in teacher.parameters():
        q.requires_grad_(False)
    opt = torch.optim.AdamW(student.parameters(), lr=args.lr,
                            betas=(0.9, 0.95), weight_decay=0.05)
    out_dir = ROOT / "data" / "enc"
    out_dir.mkdir(parents=True, exist_ok=True)
    ck = out_dir / f"{args.name}.pt"
    log = ROOT / "data" / "enc_train.log"
    start_epoch, global_step = 0, 0
    if ck.exists() and not args.smoke:
        st = torch.load(str(ck), map_location=dev, weights_only=False)
        student.load_state_dict(st.get("student") or st["model"])
        teacher.load_state_dict(st.get("model") or st["model"])
        opt.load_state_dict(st["opt"])
        start_epoch = int(st.get("epoch", 0)) + 1
        global_step = int(st.get("step", 0))
        print(f"resume from epoch {start_epoch} step {global_step}",
              flush=True)
    vds = MelDataset(val_items, train=False)
    val_np = np.stack([vds.sample() for _ in range(32)])
    epochs = 1 if args.smoke else args.epochs
    steps = 15 if args.smoke else args.steps
    total = epochs * steps
    warm = min(400, max(10, total // 20))
    t0 = time.time()
    c_rng = np.random.default_rng(99)
    for ep in range(start_epoch, start_epoch + epochs):
        student.train()
        teacher.train()
        run_i, run_p = 0.0, 0.0
        for st_i in range(steps):
            batch = np.stack([ds.sample() for _ in range(args.batch)])
            x = torch.tensor(batch, device=dev, dtype=torch.float32)
            nt = CROP // PATCH_T
            with torch.autocast("cuda", dtype=torch.bfloat16,
                                enabled=(dev.type == "cuda")):
                m = block_mask(torch, args.batch, nt, N_FREQ, args.mask, dev)
                s_tok, s_cls = student.tokens(x, m)
                if not args.no_ibot:
                    with torch.no_grad():
                        t_tok, _ = teacher.tokens(x, None)
                    ibot = ((student.proj(s_tok).float() - t_tok.float()) ** 2
                            * m.unsqueeze(-1)).sum() / (
                        m.sum().clamp(min=1) * s_tok.shape[-1])
                else:
                    ibot = torch.tensor(0.0, device=dev)
                pred_pix = student.head(s_tok).float()
                pix = ((pred_pix - x) ** 2 * m.unsqueeze(-1)).sum() / (
                    m.sum().clamp(min=1) * PATCH_DIM)
                loss_c = torch.tensor(0.0, device=dev)
                if args.contrast > 0:
                    x1 = _aug_view(torch, x, c_rng)
                    x2 = _aug_view(torch, x, c_rng)
                    t1, c1 = student.tokens(x1, None)
                    t2, c2 = student.tokens(x2, None)
                    e1 = torch.cat([c1.float(), t1.float().mean(1)], -1)
                    e2 = torch.cat([c2.float(), t2.float().mean(1)], -1)
                    e1 = torch.nn.functional.normalize(e1, dim=-1)
                    e2 = torch.nn.functional.normalize(e2, dim=-1)
                    logits = e1 @ e2.T / 0.1
                    labels = torch.arange(logits.shape[0], device=dev)
                    loss_c = 0.5 * (
                        torch.nn.functional.cross_entropy(logits, labels)
                        + torch.nn.functional.cross_entropy(logits.T, labels))
                loss = ibot + args.pixel * pix + args.contrast * loss_c
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
            opt.step()
            # EMA update
            if not args.no_ibot:
                with torch.no_grad():
                    ema = args.ema
                    for ps, pt in zip(student.parameters(),
                                      teacher.parameters()):
                        pt.mul_(ema).add_(ps, alpha=1.0 - ema)
            global_step += 1
            if global_step <= warm:
                lr = args.lr * global_step / warm
            else:
                k = (global_step - warm) / max(1, total - warm)
                lr = args.lr * (0.05 + 0.95 * 0.5 *
                                (1 + math.cos(math.pi * min(1.0, k))))
            for g in opt.param_groups:
                g["lr"] = lr
            run_i += float(ibot)
            run_p += float(pix)
            run_c = globals().get("_run_c", 0.0) + float(loss_c)
            globals()["_run_c"] = run_c
            if (st_i + 1) % 50 == 0 or args.smoke:
                msg = (f"ep {ep+1} step {st_i+1}/{steps} "
                       f"ibot={run_i/(st_i+1):.4f} "
                       f"pix={run_p/(st_i+1):.4f} "
                       f"con={run_c/(st_i+1):.4f} lr={lr:.2e} "
                       f"{time.time()-t0:.0f}s")
                print(msg, flush=True)
                with log.open("a", encoding="utf-8") as f:
                    f.write(msg + "\n")
            if (st_i + 1) % 250 == 0:
                torch.save({"model": (teacher if not args.no_ibot
                                      else student).state_dict(),
                            "student": student.state_dict(),
                            "opt": opt.state_dict(), "epoch": ep - 1,
                            "step": global_step, "args": vars(args)},
                           str(out_dir / f"{args.name}.last.pt"))
        # val: loss на фиксированном батче с фиксированной маской
        student.eval()
        teacher.eval()
        with torch.no_grad():
            vx = torch.tensor(val_np, device=dev, dtype=torch.float32)
            with torch.autocast("cuda", dtype=torch.bfloat16,
                                enabled=(dev.type == "cuda")):
                vm = block_mask(torch, vx.shape[0], CROP // PATCH_T,
                                N_FREQ, args.mask, dev)
                s_tok, _ = student.tokens(vx, vm)
                if not args.no_ibot:
                    t_tok, _ = teacher.tokens(vx, None)
                    vi = float(((student.proj(s_tok).float() - t_tok.float())
                                ** 2 * vm.unsqueeze(-1)).sum() /
                               (vm.sum().clamp(min=1) * s_tok.shape[-1]))
                else:
                    vi = 0.0
                vp = float(((student.head(s_tok).float() - vx) ** 2
                            * vm.unsqueeze(-1)).sum() /
                           (vm.sum().clamp(min=1) * PATCH_DIM))
        msg = f"EPOCH {ep+1} done ibot={run_i/steps:.4f} " \
              f"pix={run_p/steps:.4f} con={globals().get('_run_c',0.0)/steps:.4f} " \
              f"val_ibot={vi:.4f} val_pix={vp:.4f} {time.time()-t0:.0f}s"
        globals()["_run_c"] = 0.0
        print(msg, flush=True)
        with log.open("a", encoding="utf-8") as f:
            f.write(msg + "\n")
        if not args.smoke:
            torch.save({"model": (teacher if not args.no_ibot
                                  else student).state_dict(),
                        "student": student.state_dict(),
                        "opt": opt.state_dict(), "epoch": ep,
                        "step": global_step, "val_ibot": vi, "val_pix": vp,
                        "args": vars(args)}, str(ck))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
