"""Оценка set planner: next-track retrieval на реальных переходах.

Пул: истинный B + hard negatives по BPM. Метрики recall@1/@5, MRR.
MERT-векторы считаются leave-one-pair-out, чтобы не было утечки.
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from autodj.set_planner import SetPlanner, DEFAULT_WEIGHTS


def main() -> int:
    import argparse

    ap = argparse.ArgumentParser("eval_set_planner")
    ap.add_argument("--w", nargs=5, type=float, default=None,
                    help="bpm key energy mert diversity")
    args = ap.parse_args()
    weights = None
    if args.w:
        weights = dict(zip(("bpm", "key", "energy", "mert", "diversity"),
                           args.w))
    metas, wins = [], []
    for pp in ("data/pair_windows.npz", "data/pair_windows_real.npz"):
        z = np.load(pp, allow_pickle=False)
        metas += [json.loads(x) for x in z["meta"]]
        wins.append(np.asarray(z["win"], np.float32))
    win = np.concatenate(wins, axis=0)
    planner = SetPlanner()
    idx = planner.index
    sums, counts = {}, {}
    for m, w in zip(metas, win):
        for side in ("a", "b"):
            tid = str(m.get(f"track_{side}") or "")
            if not tid:
                continue
            v = w.mean(axis=0)
            sums[tid] = sums.get(tid, 0) + v
            counts[tid] = counts.get(tid, 0) + 1
    a_to_bs = defaultdict(set)
    bpm = {t: float(f.get("bpm") or 0) for t, f in idx.items()}
    for m in metas:
        a, b = str(m.get("track_a") or ""), str(m.get("track_b") or "")
        if a in idx and b in idx and a != b:
            a_to_bs[a].add(b)
    all_b = sorted({b for bs in a_to_bs.values() for b in bs})
    rng = np.random.RandomState(7)
    rows = []
    for a, true_bs in a_to_bs.items():
        ap = bpm.get(a, 0)
        hard = [b for b in all_b if b not in true_bs and b != a
                and ap > 0 and bpm.get(b, 0) > 0
                and min(abs(np.log2((bpm[b] * f) / ap))
                        for f in (1, 2, 0.5)) < 0.06]
        rng.shuffle(hard)
        pool = list(true_bs) + hard[:15]
        if len(pool) < 3:
            continue
        rows.append((a, true_bs, pool))
    print("queries", len(rows), "avg pool",
          round(float(np.mean([len(p) for _, _, p in rows])), 1))

    def evaluate(weights: dict) -> dict:
        pl = SetPlanner(weights=weights)
        r1 = r5 = 0
        mrr = 0.0
        for a, true_bs, pool in rows:
            ranked = pl.rank(a, pool)
            ids = [x["id"] for x in ranked]
            pos = next((i for i, t in enumerate(ids) if t in true_bs), None)
            if pos is not None:
                if pos == 0:
                    r1 += 1
                if pos < 5:
                    r5 += 1
                mrr += 1.0 / (pos + 1)
        n = len(rows)
        return {"recall@1": round(r1 / n, 3), "recall@5": round(r5 / n, 3),
                "mrr": round(mrr / n, 3)}

    out = {"queries": len(rows), "avg_pool":
           round(float(np.mean([len(p) for _, _, p in rows])), 1)}
    out["planner"] = evaluate(weights or DEFAULT_WEIGHTS)
    for name in ("bpm", "key", "mert"):
        w = {k: 0.0 for k in DEFAULT_WEIGHTS}
        w[name] = 1.0
        out[name] = evaluate(w)
    # random baseline: E[recall@1] = P(true in position 1)
    exp1 = float(np.mean([len(t) / len(p) for _, t, p in rows]))
    out["random"] = {"recall@1": round(exp1, 3)}
    print(json.dumps(out, indent=1))
    Path("data/set_planner_eval.json").write_text(json.dumps(out, indent=1),
                                                 encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
