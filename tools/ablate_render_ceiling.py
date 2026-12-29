"""РџРѕС‚РѕР»РѕРє render-loss: РѕРїС‚РёРјР°Р»СЊРЅС‹Рµ РєСЂРёРІС‹Рµ РґР»СЏ РєРѕРЅРєСЂРµС‚РЅРѕРіРѕ РєР»РёРїР°.

Р•СЃР»Рё РґР°Р¶Рµ per-clip РѕРїС‚РёРјРёР·Р°С†РёСЏ 96 РїР°СЂР°РјРµС‚СЂРѕРІ РґР°С‘С‚ РјР°Р»Рѕ, С‚Рѕ РїСЂРѕР±Р»РµРјР° РІ
renderer/loss, Р° РЅРµ РІ policy. Р•СЃР»Рё РґР°С‘С‚ РјРЅРѕРіРѕ вЂ” policy РЅРµ С…РІР°С‚Р°РµС‚
Р»РѕРєР°Р»СЊРЅС‹С… РїСЂРёР·РЅР°РєРѕРІ.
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


def fit_clip(row, dev, mixer, crop_sec=8.0, iters=40):
    n_full = min(len(row["a"]), len(row["b"]), len(row["m"]))
    n = min(n_full, int(crop_sec * SR))
    start = (n_full - n) // 2
    a, b, m = crop(row, start, n, dev)
    nf = n // HOP + 1
    bga, bgb, bea, beb = baseline(nf, n_full // HOP + 1, start // HOP, dev)
    with torch.no_grad():
        base = float(loss_fn_norm(mixer(a, b, bga, bgb, bea, beb), m, dev))
    raw = torch.zeros(8 * P, device=dev, requires_grad=True)
    opt = torch.optim.Adam([raw], lr=0.05)
    best = None
    for _ in range(iters):
        opt.zero_grad()
        ga, gb, ea, eb = pol_curves(raw, nf)
        L = loss_fn_norm(mixer(a, b, ga, gb, ea, eb), m, dev)
        L = L + 0.002 * (raw[1:] - raw[:-1]).pow(2).mean()
        L.backward()
        opt.step()
        v = float(L)
        if best is None or v < best:
            best = v
    return base, float(best)


def main() -> int:
    import argparse

    p = argparse.ArgumentParser("ablate_ceiling")
    p.add_argument("--limit", type=int, default=24)
    p.add_argument("--iters", type=int, default=40)
    args = p.parse_args()
    rows = load_cache()
    if args.limit:
        # СЂР°РІРЅРѕРјРµСЂРЅРѕ РїРѕ РјРёРєСЃР°Рј
        by = {}
        for r in rows:
            by.setdefault(str(r["meta"].get("mix_id")), []).append(r)
        sel = []
        for k in sorted(by):
            sel.append(by[k][0])
        rows = sel[:args.limit]
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mixer = SpectralMixer(sr=SR).to(dev)
    res = []
    for i, r in enumerate(rows, 1):
        base, best = fit_clip(r, dev, mixer, iters=args.iters)
        gain = 100 * (1 - best / max(1e-6, base))
        res.append({"mix": r["meta"].get("mix_id"), "base": round(base, 3),
                    "best": round(best, 3), "gain_pct": round(gain, 1)})
        print(f"{i}/{len(rows)} {r['meta'].get('mix_id')} "
              f"base={base:.2f} best={best:.2f} gain={gain:+.1f}%",
              flush=True)
    out = {"n": len(res),
           "base": round(float(np.mean([x["base"] for x in res])), 4),
           "best": round(float(np.mean([x["best"] for x in res])), 4),
           "gain_pct": round(float(np.mean([x["gain_pct"] for x in res])), 1),
           "clips": res}
    print(json.dumps({k: v for k, v in out.items() if k != "clips"},
                     indent=1))
    Path("data/render_ceiling.json").write_text(
        json.dumps(out, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
