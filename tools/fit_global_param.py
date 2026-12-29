"""Глобальная фазозависимая кривая перехода.

Одна параметрическая модель (A↓, B↑, bass swap) на все реальные клипы.
Обучение на случайных 6-секундных фрагментах по всей длине перехода,
scale-invariant loss. Сохраняет deployable кривую.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from autodj.dj_render import SpectralMixer
from autodj.torch_env import ensure_torch
from tools.refine_param import _params_to_curves, _norm_loss
from tools.train_policy_render import (HOP, baseline, crop, load_cache)

torch = ensure_torch()
SR = 44100


def init_params(dev):
    p = [0.0, -1.0, -2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    return torch.tensor(p, device=dev, requires_grad=True)


def main() -> int:
    import argparse

    ap = argparse.ArgumentParser("fit_global_param")
    ap.add_argument("--iters", type=int, default=60)
    ap.add_argument("--crop", type=float, default=6.0)
    ap.add_argument("--out", default="data/global_param_curve.json")
    args = ap.parse_args()
    rows = load_cache()
    print("clips", len(rows))
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mixer = SpectralMixer(sr=SR).to(dev)
    crop_n = int(args.crop * SR)
    p = init_params(dev)
    opt = torch.optim.Adam([p], lr=0.05)
    for it in range(args.iters):
        opt.zero_grad()
        L = 0.0
        base = 0.0
        for r in rows:
            n_full = min(len(r["a"]), len(r["b"]), len(r["m"]))
            n = min(crop_n, n_full)
            start = int(np.random.randint(0, max(1, n_full - n)))
            a, b, m = crop(r, start, n, dev)
            nf = n // HOP + 1
            ga, gb, ea, eb = _params_to_curves(p, nf, dev)
            L = L + _norm_loss(mixer(a, b, ga, gb, ea, eb), m, dev)
            bga, bgb, bea, beb = baseline(nf, n_full // HOP + 1,
                                          start // HOP, dev)
            with torch.no_grad():
                base += float(_norm_loss(
                    mixer(a, b, bga, bgb, bea, beb), m, dev))
        L = L / len(rows)
        L.backward()
        opt.step()
        if (it + 1) % 5 == 0:
            print(f"iter {it + 1}/{args.iters} loss={float(L):.4f} "
                  f"baseline={base / len(rows):.4f}", flush=True)
    with torch.no_grad():
        ga, gb, ea, eb = _params_to_curves(p, 32, dev)
        out = {
            "params": [round(float(x), 4) for x in p],
            "gain_a": [round(float(x), 4) for x in ga],
            "gain_b": [round(float(x), 4) for x in gb],
            "eq_low_a_db": [round(float(x), 2) for x in ea[0]],
            "eq_low_b_db": [round(float(x), 2) for x in eb[0]],
            "learned_loss": round(float(L), 4),
            "baseline_loss": round(float(base / len(rows)), 4),
            "gain_pct": round(100 * (1 - float(L) / (base / len(rows))), 1),
            "clips": len(rows),
        }
    Path(args.out).write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in out.items()
                      if not k.startswith("eq")}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
