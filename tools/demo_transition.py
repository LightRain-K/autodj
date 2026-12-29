"""Демо: рендер перехода A→B выученной кривой.

    python tools/demo_transition.py --mix-id mix0161

Берёт A/B и параметры из первой/указанной реальной траектории, планирует
переход и сохраняет WAV.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import soundfile as sf

from autodj.audio import load_mono
from autodj.dj_render import SpectralMixer, curves_from_actions, torch
from autodj.transition_plan import plan
from tools.refine_actions import _align

SR = 44100


def main() -> int:
    import argparse

    p = argparse.ArgumentParser("demo_transition")
    p.add_argument("--trajectories", default="data/action_trajectories.jsonl")
    p.add_argument("--mix-id", default="")
    p.add_argument("--overlap", type=float, default=0.0)
    p.add_argument("--out", default="data/demo_transition.wav")
    args = p.parse_args()
    rows = [json.loads(l) for l in Path(args.trajectories).open(
        encoding="utf-8") if l.strip()]
    rec = None
    for r in rows:
        if args.mix_id and str(r.get("mix_id")) != args.mix_id:
            continue
        if Path("data/mixes", f"{r['mix_id']}.mp3").exists():
            rec = r
            break
    if rec is None:
        raise SystemExit("нет подходящей траектории")
    pa = Path("data/tracks") / f"{rec['track_a']}.mp3"
    pb = Path("data/tracks") / f"{rec['track_b']}.mp3"
    if not (pa.exists() and pb.exists()):
        raise SystemExit("нет треков A/B")
    ov = float(args.overlap or rec.get("overlap") or 16.0)
    ov = min(max(4.0, ov), 30.0)
    bpm = float(rec.get("bpm_mix") or rec.get("bpm_a") or 120.0)
    ra = bpm / max(1.0, float(rec.get("bpm_a") or bpm))
    rb = bpm / max(1.0, float(rec.get("bpm_b") or bpm))
    ya = load_mono(str(pa), SR)
    yb = load_mono(str(pb), SR)
    A = _align(ya, float(rec.get("a_pos_at_b") or 0.0), ov, ra)
    B = _align(yb, float(rec.get("b_in_pos") or 0.0), ov, rb)
    n = min(A.size, B.size)
    pl = plan(bpm, ov)
    ga, gb, ea, eb = curves_from_actions(pl["actions"], bpm, n,
                                         hop=512, sr=SR)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mixer = SpectralMixer(sr=SR).to(dev)
    with torch.no_grad():
        a = torch.tensor(A[:n], device=dev).unsqueeze(0)
        b = torch.tensor(B[:n], device=dev).unsqueeze(0)
        out = mixer(a, b, ga.to(dev), gb.to(dev), ea.to(dev), eb.to(dev))
    y = out[0].detach().cpu().numpy().astype(np.float32)
    peak = float(np.abs(y).max()) + 1e-9
    y = y / peak * 0.89
    sf.write(args.out, y, SR)
    print(json.dumps({"mix_id": rec["mix_id"], "track_a": rec["track_a"],
                      "track_b": rec["track_b"], "bpm": bpm,
                      "overlap": ov, "bars": pl["bars"],
                      "out": args.out, "peak": round(peak, 3),
                      "seconds": round(n / SR, 2)}, ensure_ascii=False,
                     indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
