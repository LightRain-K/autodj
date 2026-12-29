"""Перенос set-ranker на библиотеку: ranker vs эвристика по anchor-cost."""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from autodj.anchor_align import best_near
from autodj.bands import BandIndex
from autodj.set_planner import SetPlanner
from autodj.set_ranker import SetRanker
from autodj.vocals import VocalIndex


def main() -> int:
    import argparse

    p = argparse.ArgumentParser("eval_library_ranker")
    p.add_argument("--queries", type=int, default=80)
    p.add_argument("--model", default="data/set_ranker.joblib")
    p.add_argument("--model2", default="")
    p.add_argument("--w1", type=float, default=0.55)
    p.add_argument("--out", default="data/library_ranker_eval.json")
    args = p.parse_args()
    index = json.loads(Path("data/library_index.json").read_text(
        encoding="utf-8"))
    z = np.load("data/library_mert.npz", allow_pickle=False)
    mert = {str(k): np.asarray(v, np.float32)
            for k, v in zip(z["ids"], z["vec"])}
    model_spec = ([(args.model, args.w1), (args.model2, 1.0 - args.w1)]
                  if args.model2 else args.model)
    ranker = SetRanker(index, mert, model_path=model_spec)
    if ranker.model is None:
        raise SystemExit("нет data/set_ranker.joblib")
    heur = SetPlanner(index_path="data/library_index.json",
                      mert_path="data/library_mert.npz",
                      weights={"bpm": 0.6, "key": 0.2, "energy": 0.2,
                               "mert": 0.0, "diversity": 0.0})
    vocab = VocalIndex("vocals.npz")
    bands = BandIndex("bands.npz")
    ids = sorted(index)
    bpm = {t: float(index[t].get("bpm") or 0) for t in ids}
    rng = np.random.RandomState(7)
    rng.shuffle(ids)
    rows = []
    for a in ids[:args.queries]:
        ap = bpm.get(a, 0)
        if ap <= 0:
            continue
        cands = [b for b in ids if b != a and bpm.get(b, 0) > 0
                 and min(abs(np.log2((bpm[b] * f) / ap))
                         for f in (1, 2, 0.5)) < 0.04]
        if len(cands) < 4:
            continue
        rng.shuffle(cands)
        pool = cands[:12]
        rb = ranker.rank(a, pool, topk=1)
        hb = heur.rank(a, pool)
        if not rb or not hb:
            continue
        rows.append((a, rb[0]["id"], hb[0]["id"]))
        if len(rows) >= args.queries:
            break
    res = {"ranker": [], "heuristic": []}
    for a, br, bh in rows:
        for tag, b in (("ranker", br), ("heuristic", bh)):
            j = best_near(index[a], index[b],
                          around=float(index[a].get("duration") or 0) * 0.7,
                          tol=40.0, vocals=vocab, bands=bands)
            if j:
                res[tag].append(j)
    out = {"pairs": len(rows)}
    for key in ("cost", "vocal", "bass", "dip"):
        vals = {}
        for tag in ("ranker", "heuristic"):
            arr = [float(x.get(key) or 0.0) for x in res[tag]]
            vals[tag] = round(float(np.mean(arr)), 4) if arr else None
        out[key] = vals
    out["ranker_better"] = round(float(np.mean([
        float(r.get("cost") or 0) < float(h.get("cost") or 0)
        for r, h in zip(res["ranker"], res["heuristic"])])), 3) \
        if res["ranker"] else None
    print(json.dumps(out, indent=1))
    Path(args.out).write_text(json.dumps(out, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
