"""РЈРЅРёРІРµСЂСЃР°Р»СЊРЅР°СЏ РєСЂРёРІР°СЏ РїРµСЂРµС…РѕРґР°: РѕРїС‚РёРјРёР·Р°С†РёСЏ РЅР° РІСЃРµС… СЂРµР°Р»СЊРЅС‹С… РєР»РёРїР°С….

8 РєР°РЅР°Р»РѕРІ Г— P С‚РѕС‡РµРє, РѕРґРЅР° РєСЂРёРІР°СЏ РЅР° РІСЃРµ РїРµСЂРµС…РѕРґС‹. Р­С‚Рѕ С‚Рѕ, С‡С‚Рѕ CNN РІС‹СѓС‡РёР»Р°
РєР°Рє В«РѕР±С‰РёР№ priorВ»; СЃРѕС…СЂР°РЅСЏРµРј РѕС‚РґРµР»СЊРЅРѕ РєР°Рє deployable default.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from autodj.dj_render import SpectralMixer
from autodj.torch_env import ensure_torch
from tools.train_policy_render import (HOP, P, baseline, crop, load_cache,
                                       loss_fn_norm, pol_curves)

torch = ensure_torch()
SR = 44100


def main() -> int:
    import argparse

    p = argparse.ArgumentParser("fit_global_curve")
    p.add_argument("--iters", type=int, default=50)
    p.add_argument("--crop", type=float, default=6.0)
    p.add_argument("--out", default="data/global_transition_curve.json")
    args = p.parse_args()
    rows = load_cache()
    print(f"clips={len(rows)}")
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mixer = SpectralMixer(sr=SR).to(dev)
    crop_n = int(args.crop * SR)
    items = []
    for r in rows:
        n_full = min(len(r["a"]), len(r["b"]), len(r["m"]))
        n = min(crop_n, n_full)
        start = (n_full - n) // 2
        items.append((crop(r, start, n, dev), n, n_full, start))
    raw = torch.zeros(8 * P, device=dev, requires_grad=True)
    opt = torch.optim.Adam([raw], lr=0.05)
    base_total = 0.0
    with torch.no_grad():
        for (a, b, m), n, n_full, start in items:
            nf = n // HOP + 1
            bga, bgb, bea, beb = baseline(nf, n_full // HOP + 1,
                                          start // HOP, dev)
            base_total += float(loss_fn_norm(
                mixer(a, b, bga, bgb, bea, beb), m, dev))
    base_mean = base_total / len(items)
    print(f"baseline={base_mean:.4f}")
    for it in range(args.iters):
        opt.zero_grad()
        total = 0.0
        for (a, b, m), n, _, _ in items:
            nf = n // HOP + 1
            ga, gb, ea, eb = pol_curves(raw, nf)
            total = total + loss_fn_norm(mixer(a, b, ga, gb, ea, eb), m, dev)
        total = total / len(items)
        total = total + 0.002 * (raw[1:] - raw[:-1]).pow(2).mean()
        total.backward()
        opt.step()
        if (it + 1) % 5 == 0:
            print(f"iter {it + 1}/{args.iters} loss={float(total):.4f}",
                  flush=True)
    with torch.no_grad():
        ga, gb, ea, eb = pol_curves(raw, P)
        out = {
            "points": P,
            "gain_a": [round(float(x), 4) for x in ga],
            "gain_b": [round(float(x), 4) for x in gb],
            "eq_a_db": [[round(float(v), 2) for v in row] for row in ea],
            "eq_b_db": [[round(float(v), 2) for v in row] for row in eb],
            "baseline_loss": round(base_mean, 4),
            "learned_loss": round(float(total), 4),
            "gain_pct": round(100 * (1 - float(total) / base_mean), 1),
            "clips": len(items),
        }
    Path(args.out).write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in out.items() if not k.startswith("eq")},
                     indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
