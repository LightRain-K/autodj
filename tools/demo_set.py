"""Демо set planner: собирает сет из N треков по energy arc и diversity."""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from autodj.context import SetContext, energy_arc
from autodj.set_planner import SetPlanner, _camelot_dist
from autodj.set_ranker import SetRanker

W = {"bpm": 0.55, "key": 0.15, "energy": 0.2, "mert": 0.05,
     "diversity": 0.05}


def main() -> int:
    import argparse

    p = argparse.ArgumentParser("demo_set")
    p.add_argument("--seed", default="")
    p.add_argument("--tracks", type=int, default=10)
    p.add_argument("--out", default="data/demo_set.json")
    args = p.parse_args()
    pl = SetPlanner(weights=W)
    ranker = SetRanker(pl.index, pl.mert)
    ctx = SetContext()
    ids = sorted(pl.index)
    if not ids:
        raise SystemExit("нет track_index")
    seed = args.seed if args.seed in pl.index else ids[0]
    if not args.seed:
        pool = [t for t in ids
                if 118 <= float(pl.index[t].get("bpm") or 0) <= 135]
        if pool:
            seed = min(pool, key=lambda t: abs(
                float(pl.index[t].get("energy") or 0) - energy_arc(0.0)))
    used = [seed]
    out = [{"id": seed, **pl.index[seed]}]
    for i in range(1, args.tracks):
        target = energy_arc(i / max(1, args.tracks - 1))
        last_bpm = float((pl.index.get(used[-1]) or {}).get("bpm") or 0)
        cands = [t for t in ids if t not in used]
        if last_bpm > 0:
            def close(t: str) -> bool:
                b = float(pl.index[t].get("bpm") or 0)
                if b <= 0:
                    return False
                return min(abs(np.log2((b * f) / last_bpm))
                           for f in (1, 2, 0.5)) < 0.06
            narrow = [t for t in cands if close(t)]
            if len(narrow) >= 3:
                cands = narrow
        ranked = ranker.rank(used[-1], cands, topk=64)
        if not ranked:
            ranked = pl.rank(used[-1], cands, history=used,
                             arc_target=target)
        best = None
        last = pl.index.get(used[-1]) or {}
        for r in ranked:
            c = r["id"]
            e = pl.index[c]
            arc_fit = 1.0 - abs(float(e.get("energy") or 0) - target)
            key_fit = float(np.exp(-_camelot_dist(
                str(last.get("camelot") or ""),
                str(e.get("camelot") or "")) / 2))
            total = 0.6 * float(r.get("score") or 0) + 0.3 * arc_fit \
                + 0.1 * key_fit
            if best is None or total > best[0]:
                best = (total, c, r)
        if best is None:
            break
        _, best_id, best_r = best
        used.append(best_id)
        out.append({"id": best_id, **pl.index[best_id],
                    "score": {**best_r, "hybrid": round(best[0], 4)}})
    ctx_out = ctx.compose(used)
    energies = [float(r.get("energy") or 0) for r in out]
    bpms = [float(r.get("bpm") or 0) for r in out]
    keys = [str(r.get("camelot") or "") for r in out]
    arc = [energy_arc(i / max(1, len(out) - 1)) for i in range(len(out))]

    metrics = {
        "arc_mae": round(float(np.mean(np.abs(
            np.array(energies) - np.array(arc)))), 3),
        "bpm_max_jump_log2": round(float(max(
            abs(np.log2(bpms[i] / max(1e-6, bpms[i - 1])))
            for i in range(1, len(bpms)))), 4),
        "key_mean_distance": round(float(np.mean([
            _camelot_dist(keys[i], keys[i - 1])
            for i in range(1, len(keys))])), 2),
        "genre_diversity": round(float(len({r.get("genre") for r in out})
                                       / max(1, len(out))), 2),
        "n": len(out),
    }
    Path(args.out).write_text(json.dumps(
        {"set": out, "context": ctx_out, "metrics": metrics},
        ensure_ascii=False, indent=1), encoding="utf-8")
    for k, r in enumerate(out, 1):
        print(f"{k:2d}. {r['id'][:12]:12s} bpm={r.get('bpm')} "
              f"key={r.get('camelot')} energy={r.get('energy')} "
              f"genre={str(r.get('genre'))[:18]}")
    print(f"saved {args.out}")
    print("metrics", json.dumps(metrics, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
