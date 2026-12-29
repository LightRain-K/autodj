"""Рендер одного перехода с EQ архетипа и с оптимизированным EQ.

    python tools/render_curve_opt_demo.py --pairs 2
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from autodj import db  # noqa: E402
from autodj.anchor_align import best_near  # noqa: E402
from autodj.curve_opt import curves_from_joint, optimize_pair  # noqa: E402
from autodj.desktop.engine import Mixer  # noqa: E402
from autodj.live import schedule_anchor_transition  # noqa: E402
from autodj.planner import transition_point  # noqa: E402
from autodj.seamlessness import metrics  # noqa: E402

SR = 44100
BLOCK = 2048


def render(a: dict, b: dict, joint: dict, opt_eq: dict | None,
           at: float, out: Path) -> dict:
    m = Mixer(sr=SR, blocksize=BLOCK)
    m.load("A", a["path"], a)
    m.load("B", b["path"], b)
    m.A.pos = max(0.0, (at - 6.0)) * SR
    m.A.playing = True
    m.xfade = 0.0
    j = dict(joint)
    if opt_eq:
        j["opt_eq"] = opt_eq
    info = schedule_anchor_transition(m, a, b, j, which="A", at_seconds=at)
    fade = float(info.get("fade") or 4.0)
    total = at + fade + 2.0
    chunks = []
    while m.samples / SR < total:
        buf = np.zeros((BLOCK, 2), np.float32)
        m.callback(buf, BLOCK, None, None)
        chunks.append(buf.copy())
    y = np.concatenate(chunks)
    sf.write(str(out), y, SR)
    seg = y[int(max(0.0, at - 1.0) * SR):int((at + fade + 1.0) * SR)]
    mono = seg.mean(axis=1)
    mt = metrics(mono)
    return {"metrics": mt, "fade": round(fade, 2), "file": str(out)}


def main() -> int:
    p = argparse.ArgumentParser("render_curve_opt_demo")
    p.add_argument("--pairs", type=int, default=1)
    p.add_argument("--iters", type=int, default=500)
    args = p.parse_args()
    conn = db.connect("library.db")
    rows = [dict(r) for r in conn.execute(
        "SELECT * FROM tracks WHERE kind='track' AND grid_ok=1 "
        "AND duration>120 ORDER BY bpm LIMIT 200")]
    pairs = []
    for i, a in enumerate(rows):
        for b in rows[i + 1:]:
            if 0 < abs(float(b["bpm"]) - float(a["bpm"])) < 2.5:
                pairs.append((a, b))
                break
        if len(pairs) >= args.pairs:
            break
    out = []
    for k, (a, b) in enumerate(pairs, 1):
        point = transition_point(a, 0)
        j = best_near(a, b, around=point, tol=40.0)
        if not j:
            continue
        arch = str(j.get("archetype") or "smooth_bass_swap")
        ea, eb = curves_from_joint(a, b, j, arch)
        opt = optimize_pair(a, b, j, prior_eq=(ea, eb), iters=args.iters)
        base = Path("data") / f"curve_opt_{k}_arch.flac"
        optf = Path("data") / f"curve_opt_{k}_opt.flac"
        r1 = render(a, b, j, None, 6.0, base)
        r2 = render(a, b, j, {"a": opt["eq_a"], "b": opt["eq_b"]}, 6.0, optf)
        rec = {"pair": k, "arch": r1["metrics"], "opt": r2["metrics"],
               "fade": r1["fade"]}
        out.append(rec)
        print(json.dumps(rec, ensure_ascii=False))
    Path("data/curve_opt_render.json").write_text(
        json.dumps(out, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
