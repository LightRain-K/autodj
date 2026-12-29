"""Обученный set-ranker: candidate features → вероятность быть следующим B.

Grouped CV по A. Сравнение с BPM-only / key-only.
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from autodj.set_planner import SetPlanner
from autodj.set_ranker import candidate_features


def main() -> int:
    metas, wins = [], []
    for pp in ("data/pair_windows.npz", "data/pair_windows_real.npz"):
        z = np.load(pp, allow_pickle=False)
        metas += [json.loads(x) for x in z["meta"]]
        wins.append(np.asarray(z["win"], np.float32))
    pl = SetPlanner()
    idx = pl.index
    a_to_bs = defaultdict(set)
    for m in metas:
        a, b = str(m.get("track_a") or ""), str(m.get("track_b") or "")
        if a in idx and b in idx and a != b:
            a_to_bs[a].add(b)
    bpm = {t: float(f.get("bpm") or 0) for t, f in idx.items()}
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

    def feats(a: str, b: str) -> np.ndarray:
        return candidate_features(a, b, idx, pl.mert)

    # grouped CV по A
    groups = [a for a, _, _ in rows]
    uniq = sorted(set(groups))
    fold_of = {g: i % 5 for i, g in enumerate(uniq)}
    r1 = r5 = 0
    mrr = 0.0
    n = 0
    for a, true_bs, pool in rows:
        k = fold_of[a]
        tr = [(x, t, p) for x, t, p in rows if fold_of[x] != k]
        if not tr:
            continue
        X, y = [], []
        for x, t, p in tr:
            for c in p:
                X.append(feats(x, c))
                y.append(1 if c in t else 0)
        clf = make_pipeline(StandardScaler(),
                            LogisticRegression(C=0.2, max_iter=3000,
                                               class_weight="balanced"))
        clf.fit(np.stack(X), np.array(y))
        Xq = np.stack([feats(a, c) for c in pool])
        p = clf.predict_proba(Xq)[:, 1]
        order = np.argsort(-p)
        ids = [pool[i] for i in order]
        pos = next((i for i, c in enumerate(ids) if c in true_bs), None)
        n += 1
        if pos is not None:
            if pos == 0:
                r1 += 1
            if pos < 5:
                r5 += 1
            mrr += 1.0 / (pos + 1)
    out = {"queries": n, "recall@1": round(r1 / max(1, n), 3),
           "recall@5": round(r5 / max(1, n), 3),
           "mrr": round(mrr / max(1, n), 3)}
    print(json.dumps(out, indent=1))
    Path("data/set_ranker_metrics.json").write_text(
        json.dumps(out, indent=1), encoding="utf-8")
    # финальная модель на всех данных
    X, y = [], []
    for a, true_bs, pool in rows:
        for c in pool:
            X.append(feats(a, c))
            y.append(1 if c in true_bs else 0)
    clf = make_pipeline(StandardScaler(),
                        LogisticRegression(C=0.2, max_iter=3000,
                                           class_weight="balanced"))
    clf.fit(np.stack(X), np.array(y))
    from joblib import dump

    dump(clf, "data/set_ranker.joblib")
    print("saved data/set_ranker.joblib")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
