"""Оценка Anchor Alignment против старой точки/входа на библиотеке."""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from autodj import db
from autodj.anchor_align import best_near, cost_of
from autodj.candidates import _start_b
from autodj.planner import transition_point
from autodj.transition import decide


def main() -> int:
    import argparse

    p = argparse.ArgumentParser("eval_anchor")
    p.add_argument("--pairs", type=int, default=20)
    p.add_argument("--out", default="data/anchor_eval.json")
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
    old_scores, new_scores = [], []
    for a, b in pairs:
        point = transition_point(a, 0)
        rec = decide(a, b, point, 8, 0)
        sb = _start_b(b, rec)
        bars = int(rec.get("fade_bars") or 8)
        old = cost_of(a, b, point, sb, bars)
        j = best_near(a, b, around=point, tol=40.0)
        if not j:
            continue
        old_scores.append(old)
        new_scores.append(j)
    out = {"pairs": len(old_scores)}
    for key in ("vocal", "bass", "dip", "cost"):
        ov = float(np.mean([x.get(key, 0.0) for x in old_scores]))
        nv = float(np.mean([x.get(key, 0.0) for x in new_scores]))
        out[key] = {"old": round(ov, 4), "anchor": round(nv, 4)}
    out["anchor_better"] = round(float(np.mean([
        n["cost"] < o["cost"] for o, n in zip(old_scores, new_scores)])), 3)
    out["bars"] = {
        str(k): int(sum(1 for x in new_scores if x.get("bars") == k))
        for k in (2, 4, 8, 16)}
    out["archetypes"] = {
        k: int(sum(1 for x in new_scores if x.get("archetype") == k))
        for k in ("smooth_bass_swap", "filter_blend", "vocal_safe_short",
                  "echo_drop_cut")}
    print(json.dumps(out, indent=1))
    Path(args.out).write_text(json.dumps(out, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
