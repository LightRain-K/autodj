"""Сравнение EQ архетипа и оптимизированного под пару EQ.

    python tools/eval_curve_opt.py --pairs 20
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from autodj import db  # noqa: E402
from autodj.anchor_align import best_near  # noqa: E402
from autodj.curve_opt import costs, curves_from_joint, optimize_pair  # noqa: E402
from autodj.planner import transition_point  # noqa: E402


def score(c: dict) -> float:
    return 1.0 * c["vocal"] + 1.0 * c["clash"] + 1.0 * c["dip"]


def main() -> int:
    p = argparse.ArgumentParser("eval_curve_opt")
    p.add_argument("--pairs", type=int, default=20)
    p.add_argument("--iters", type=int, default=600)
    p.add_argument("--out", default="data/curve_opt_eval.json")
    args = p.parse_args()
    conn = db.connect("library.db")
    rows = [dict(r) for r in conn.execute(
        "SELECT * FROM tracks WHERE kind='track' AND grid_ok=1 "
        "AND duration>120 ORDER BY bpm LIMIT 500")]
    pairs = []
    for i, a in enumerate(rows):
        for b in rows[i + 1:]:
            if 0 < abs(float(b["bpm"]) - float(a["bpm"])) < 2.5:
                pairs.append((a, b))
                break
        if len(pairs) >= args.pairs:
            break
    res = []
    t0 = time.time()
    for a, b in pairs:
        point = transition_point(a, 0)
        j = best_near(a, b, around=point, tol=40.0)
        if not j:
            continue
        arch = str(j.get("archetype") or "smooth_bass_swap")
        ea, eb = curves_from_joint(a, b, j, arch)
        c_flat = costs(a, b, j)
        c_arch = costs(a, b, j, ea, eb)
        t1 = time.time()
        opt = optimize_pair(a, b, j, prior_eq=(ea, eb), iters=args.iters)
        dt = time.time() - t1
        c_opt = costs(a, b, j, opt["eq_a"], opt["eq_b"])
        res.append({"mix": a.get("path", "")[-40:], "arch": arch,
                    "flat": c_flat, "arch_cost": c_arch, "opt_cost": c_opt,
                    "seconds": round(dt, 2)})
        print(f"{len(res)}/{len(pairs)} {arch} flat={score(c_flat):.3f} "
              f"arch={score(c_arch):.3f} opt={score(c_opt):.3f} "
              f"({dt:.1f}s)", flush=True)
    out = {"pairs": len(res)}
    for name, key in (("flat", "flat"), ("arch", "arch_cost"),
                      ("opt", "opt_cost")):
        out[name] = {k: round(float(np.mean([r[key][k] for r in res])), 4)
                     for k in ("vocal", "clash", "dip")}
        out[name]["score"] = round(float(np.mean(
            [score(r[key]) for r in res])), 4)
    out["opt_wins"] = round(float(np.mean([
        score(r["opt_cost"]) < score(r["arch_cost"]) for r in res])), 3)
    out["mean_seconds"] = round(float(np.mean([r["seconds"] for r in res])), 2)
    print(json.dumps(out, indent=1))
    Path(args.out).write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"total {time.time() - t0:.0f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
