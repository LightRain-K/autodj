"""Self-supervised DJ policy: policy → кривые → SpectralMixer → реальный микс.

Метки не нужны: loss — совпадение рендера A/B с реальным участком микса.
Оценка — grouped CV по миксам, сравнение с каноническим equal-power переходом.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from autodj.dj_render import SpectralMixer
from autodj.torch_env import ensure_torch

torch = ensure_torch()
torch.set_grad_enabled(True)
SR = 44100
HOP = 512
P = 12  # контрольных точек на клип


def load_cache() -> list[dict]:
    rows = []
    for p in sorted(Path("data/transition_cache").glob("*.npz")):
        z = np.load(p, allow_pickle=False)
        rows.append({
            "a": z["a"].astype(np.float32),
            "b": z["b"].astype(np.float32),
            "m": z["m"].astype(np.float32),
            "feat": z["feat"].astype(np.float32),
            "meta": json.loads(str(z["meta"])),
        })
    return rows


def features(row: dict, start_frac: float, len_frac: float) -> np.ndarray:
    m = row["meta"]
    a_rms = float(np.sqrt(np.mean(row["a"] ** 2)) + 1e-6)
    b_rms = float(np.sqrt(np.mean(row["b"] ** 2)) + 1e-6)
    ba = float(m.get("bpm_a") or 120)
    bb = float(m.get("bpm_b") or 120)
    bm = float(m.get("bpm_mix") or ba)
    scal = np.array([
        ba / 200.0, bb / 200.0, bm / 200.0,
        abs(ba / max(1.0, bb) - 1.0),
        float(m.get("point_frac") or 0.5),
        float(m.get("entry_frac") or 0.1),
        min(1.0, float(m.get("overlap") or 0) / 30.0),
        np.log(a_rms), np.log(b_rms),
        start_frac, len_frac,
    ], np.float32)
    return np.concatenate([row["feat"].reshape(-1), scal])


def interp(points: torch.Tensor, n: int) -> torch.Tensor:
    """(C,P) → (C,n) линейная интерполяция."""
    c, p = points.shape
    x = torch.linspace(0, p - 1, n, device=points.device)
    i0 = torch.floor(x).long().clamp(0, p - 2)
    f = (x - i0.float()).unsqueeze(0)
    out = points[:, i0] * (1 - f) + points[:, i0 + 1] * f
    return out


def pol_curves(raw: torch.Tensor, n_frames: int):
    g = torch.sigmoid(raw[:2 * P]).reshape(2, P)
    eq = torch.tanh(raw[2 * P:]).reshape(6, P) * 24.0
    gg = interp(g, n_frames)
    ee = interp(eq, n_frames)
    return gg[0], gg[1], ee[0:3], ee[3:6]


def baseline(n_frames: int, total_frames: int, offset_frames: int, dev) -> tuple:
    t = (torch.arange(n_frames, device=dev, dtype=torch.float32)
         + offset_frames) / max(1, total_frames)
    ga = torch.cos(t * np.pi / 2)
    gb = torch.sin(t * np.pi / 2)
    swap = torch.tanh((t - 0.5) * 8)
    za = torch.zeros(n_frames, device=dev)
    ega = -12.0 * (0.5 + 0.5 * swap)
    egb = -12.0 * (0.5 - 0.5 * swap)
    return (ga, gb, torch.stack([ega, za, za]),
            torch.stack([egb, za, za]))


class Policy(torch.nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.net = torch.nn.Sequential(
            torch.nn.Linear(dim, 256), torch.nn.GELU(),
            torch.nn.Dropout(0.2),
            torch.nn.Linear(256, 128), torch.nn.GELU(),
            torch.nn.Linear(128, 8 * P))

    def forward(self, x):
        return self.net(x)


def loss_fn(out, target, dev):
    L = 0.0
    for nfft in (512, 1024, 2048):
        so = torch.stft(out[0], nfft, nfft // 4,
                        window=torch.hann_window(nfft, device=dev),
                        center=True, return_complex=True).abs()
        st = torch.stft(target[0], nfft, nfft // 4,
                        window=torch.hann_window(nfft, device=dev),
                        center=True, return_complex=True).abs()
        k = min(so.shape[1], st.shape[1])
        so, st = so[:, :k], st[:, :k]
        L = L + (so - st).abs().mean() / (st.abs().mean() + 1e-6)
    L = L + 0.2 * (out - target).pow(2).mean()
    return L


def loss_fn_norm(out, target, dev):
    """Scale-invariant loss: громкость рендера подгоняется к цели.

    Без этого оптимизатор учится просто делать оба канала громче,
    а не форме перехода.
    """
    scale = (target.pow(2).mean().sqrt()
             / (out.pow(2).mean().sqrt() + 1e-9)).clamp(0.1, 10.0)
    return loss_fn(out * scale, target, dev)


def crop(row, start, n, dev):
    a = torch.tensor(row["a"][start:start + n], device=dev).unsqueeze(0)
    b = torch.tensor(row["b"][start:start + n], device=dev).unsqueeze(0)
    m = torch.tensor(row["m"][start:start + n], device=dev).unsqueeze(0)
    return a, b, m


def eval_fold(model, rows, dev, crop_sec=8.0):
    model.eval()
    mixer = SpectralMixer(sr=SR).to(dev)
    learned, base, shuffled = [], [], []
    with torch.no_grad():
        items = []
        for r in rows:
            n_full = min(len(r["a"]), len(r["b"]), len(r["m"]))
            n = min(n_full, int(crop_sec * SR))
            start = (n_full - n) // 2
            items.append((r, n_full, n, start,
                          features(r, start / n_full, n / n_full)))
        for i, (r, n_full, n, start, feat) in enumerate(items):
            a, b, m = crop(r, start, n, dev)
            nf = n // HOP + 1
            for tag, fv in (("learned", feat),
                            ("shuffled", items[(i + 1) % len(items)][4])):
                x = torch.tensor(fv, device=dev).unsqueeze(0)
                ga, gb, ea, eb = pol_curves(model(x)[0], nf)
                out = mixer(a, b, ga, gb, ea, eb)
                v = float(loss_fn_norm(out, m, dev))
                (learned if tag == "learned" else shuffled).append(v)
            bga, bgb, bea, beb = baseline(nf, n_full // HOP + 1,
                                          start // HOP, dev)
            bout = mixer(a, b, bga, bgb, bea, beb)
            base.append(float(loss_fn_norm(bout, m, dev)))
    return (float(np.mean(learned)), float(np.mean(base)),
            float(np.mean(shuffled)))


def main() -> int:
    import argparse

    p = argparse.ArgumentParser("train_policy_render")
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--steps", type=int, default=40)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--crop", type=float, default=8.0)
    p.add_argument("--limit-folds", type=int, default=0)
    p.add_argument("--out", default="data/policy_render_metrics.json")
    args = p.parse_args()

    rows = load_cache()
    print(f"clips={len(rows)}")
    if not rows:
        raise SystemExit("нет кэша")
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mixer = SpectralMixer(sr=SR).to(dev)
    mixes = sorted({str(r["meta"].get("mix_id")) for r in rows})
    fold_of = {m: i % args.folds for i, m in enumerate(mixes)}
    res = []
    folds = range(args.folds)
    if args.limit_folds:
        folds = list(folds)[:args.limit_folds]
    for k in folds:
        tr = [r for r in rows if fold_of[str(r["meta"].get("mix_id"))] != k]
        va = [r for r in rows if fold_of[str(r["meta"].get("mix_id"))] == k]
        if not tr or not va:
            continue
        dim = features(tr[0], 0.0, 0.2).size
        model = Policy(dim).to(dev)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3,
                                weight_decay=1e-2)
        crop_n = int(args.crop * SR)
        for ep in range(args.epochs):
            model.train()
            for _ in range(args.steps):
                idx = np.random.randint(0, len(tr), size=args.batch)
                X, outs, targets = [], [], []
                for i in idx:
                    r = tr[int(i)]
                    n_full = min(len(r["a"]), len(r["b"]), len(r["m"]))
                    n = min(crop_n, n_full)
                    start = int(np.random.randint(0, max(1, n_full - n)))
                    a, b, m = crop(r, start, n, dev)
                    x = torch.tensor(features(r, start / n_full, n / n_full),
                                     device=dev)
                    X.append(x)
                    outs.append((a, b, n))
                    targets.append(m)
                opt.zero_grad()
                batch_loss = 0.0
                for j, (a, b, n) in enumerate(outs):
                    raw = model(X[j].unsqueeze(0))[0]
                    ga, gb, ea, eb = pol_curves(raw, n // HOP + 1)
                    out = mixer(a, b, ga, gb, ea, eb)
                    batch_loss = batch_loss + loss_fn_norm(
                        out, targets[j], dev)
                batch_loss = batch_loss / len(outs)
                batch_loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                opt.step()
            print(f"fold {k} ep {ep + 1}/{args.epochs} "
                  f"loss={float(batch_loss):.4f}", flush=True)
        lm, bm, sm = eval_fold(model, va, dev, crop_sec=args.crop)
        res.append({"fold": k, "n_val": len(va), "learned": round(lm, 4),
                    "baseline": round(bm, 4),
                    "shuffled": round(sm, 4),
                    "gain_pct": round(100 * (1 - lm / max(1e-6, bm)), 1)})
        print(res[-1], flush=True)
    out = {
        "folds": res,
        "learned": round(float(np.mean([r["learned"] for r in res])), 4),
        "baseline": round(float(np.mean([r["baseline"] for r in res])), 4),
        "shuffled": round(float(np.mean([r["shuffled"] for r in res])), 4),
        "gain_pct": round(float(np.mean([r["gain_pct"] for r in res])), 1),
    }
    print(json.dumps(out, indent=1))
    Path(args.out).write_text(json.dumps(out, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
