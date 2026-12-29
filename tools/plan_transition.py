"""CLI РїР»Р°РЅРёСЂРѕРІС‰РёРєР°: СЂРµРЅРґРµСЂ РїРµСЂРµС…РѕРґР° Рё С‚Р°Р±Р»РёС†Р° РєР°РЅРґРёРґР°С‚РѕРІ.

    python tools/plan_transition.py --mix-id mix0161 --out data/planned.wav
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import soundfile as sf

from autodj.transition_policy import (CriticScorer, candidates, curves_from_plan,
                            load_archetypes, plan)
from autodj.dj_render import SpectralMixer, torch
from tools.train_policy_render import load_cache

SR = 44100


def main() -> int:
    import argparse

    p = argparse.ArgumentParser("plan_transition")
    p.add_argument("--mix-id", default="")
    p.add_argument("--index", type=int, default=0)
    p.add_argument("--seconds", type=float, default=24.0)
    p.add_argument("--out", default="data/planned_transition.wav")
    p.add_argument("--json", default="data/planned_transition.json")
    p.add_argument("--prefer", default="mean_real")
    args = p.parse_args()
    rows = load_cache()
    rec = None
    for r in rows:
        if args.mix_id and str(r["meta"].get("mix_id")) != args.mix_id:
            continue
        rec = r
        break
    if rec is None:
        raise SystemExit("РЅРµС‚ РєР»РёРїР°")
    n = min(len(rec["a"]), len(rec["b"]), int(args.seconds * SR))
    a, b = rec["a"][:n], rec["b"][:n]
    bpm = float(rec["meta"].get("bpm_mix") or 120.0)
    scorer = CriticScorer()
    arch = load_archetypes()
    results = plan(a, b, bpm, scorer=scorer, archetypes=arch)
    for r in results:
        print(f"{r['name']:24s} critic={r['critic']:.3f} "
              f"seam={r['seam']:+.2f} total={r['total']:+.3f}")
    names = [r["name"] for r in results]
    pick = results[names.index(args.prefer)] if args.prefer in names else results[0]
    cv = candidates(arch)[pick["name"]]
    nf = n // 512 + 1
    ga, gb, ea, eb = curves_from_plan(cv, nf)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mixer = SpectralMixer(sr=SR).to(dev)
    with torch.no_grad():
        out = mixer(torch.tensor(a, device=dev).unsqueeze(0),
                    torch.tensor(b, device=dev).unsqueeze(0),
                    torch.tensor(ga, device=dev),
                    torch.tensor(gb, device=dev),
                    torch.tensor(ea, device=dev, dtype=torch.float32),
                    torch.tensor(eb, device=dev, dtype=torch.float32))
    y = out[0].detach().cpu().numpy()
    peak = float(np.abs(y).max()) + 1e-9
    y = y / peak * 0.89
    sf.write(args.out, y, SR)
    meta = {"mix_id": rec["meta"].get("mix_id"),
            "track_a": rec["meta"].get("track_a"),
            "track_b": rec["meta"].get("track_b"),
            "bpm": bpm, "seconds": round(n / SR, 2),
            "picked": pick, "candidates": results, "out": args.out}
    Path(args.json).write_text(json.dumps(meta, ensure_ascii=False, indent=1),
                               encoding="utf-8")
    print(f"saved {args.out} ({pick['name']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
