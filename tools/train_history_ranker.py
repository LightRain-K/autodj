"""Set-ranker в домене библиотеки: реальные последовательности из history.

Позитивы — соседние треки в `history` (AUTO-цепочки и ваши ручные сеты),
фильтр по разрыву сессии <= 30 минут. Негативы — hard: треки библиотеки с
близким BPM, которые в этот момент не выбирались. Grouped CV по A.

Сохраняет `data/history_ranker.joblib` + `data/history_ranker_metrics.json`.
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np
from joblib import dump
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from autodj import db  # noqa: E402
from autodj.paths import to_rel  # noqa: E402
from autodj.set_ranker import candidate_features  # noqa: E402

MAX_GAP = 1800.0


def load_index():
    index = json.loads(Path("data/library_index.json").read_text(
        encoding="utf-8"))
    z = np.load("data/library_mert.npz", allow_pickle=False)
    mert = {str(k): np.asarray(v, np.float32)
            for k, v in zip(z["ids"], z["vec"])}
    return index, mert


def history_pairs(index: dict) -> tuple[list[tuple[str, str]], dict]:
    by_name = {}
    by_rel = {}
    for key in index:
        by_name[Path(key).name.lower()] = key
        by_rel[key.replace("\\", "/").lower()] = key
    conn = db.connect("library.db")
    rows = [dict(r) for r in conn.execute(
        "SELECT ts, path FROM history WHERE path IS NOT NULL ORDER BY ts")]
    mapped = []
    skipped = 0
    for r in rows:
        raw = str(r["path"] or "")
        rel = to_rel(raw).replace("\\", "/").lower()
        key = by_rel.get(rel) or by_name.get(Path(raw).name.lower())
        if key is None:
            skipped += 1
            continue
        try:
            ts = datetime.fromisoformat(str(r["ts"])).timestamp()
        except Exception:
            ts = 0.0
        mapped.append((ts, key))
    pairs = []
    gaps = 0
    for (t0, a), (t1, b) in zip(mapped, mapped[1:]):
        if a == b:
            continue
        if t1 and t0 and 0 < t1 - t0 <= MAX_GAP:
            pairs.append((a, b))
        else:
            gaps += 1
    stats = {"history_rows": len(rows), "mapped": len(mapped),
             "skipped": skipped, "gap_breaks": gaps, "pairs": len(pairs)}
    return pairs, stats


def main() -> int:
    index, mert = load_index()
    pairs, stats = history_pairs(index)
    print(json.dumps(stats, ensure_ascii=False), flush=True)
    if len(pairs) < 40:
        print("мало пар для обучения")
        return 1
    a_to_bs = defaultdict(set)
    for a, b in pairs:
        a_to_bs[a].add(b)
    ids = sorted(index)
    bpm = {t: float(index[t].get("bpm") or 0) for t in ids}
    rng = np.random.RandomState(7)
    rows = []
    for a, true_bs in a_to_bs.items():
        ap = bpm.get(a, 0)
        if ap <= 0:
            continue
        hard = [b for b in ids if b not in true_bs and b != a
                and bpm.get(b, 0) > 0
                and min(abs(np.log2((bpm[b] * f) / ap))
                        for f in (1, 2, 0.5)) < 0.06]
        rng.shuffle(hard)
        pool = list(true_bs) + hard[:15]
        if len(pool) >= 4:
            rows.append((a, true_bs, pool))

    def feats(a, b):
        return candidate_features(a, b, index, mert)

    fold_of = {a: i % 5 for i, a in enumerate(sorted(a_to_bs))}
    r1 = r5 = 0
    mrr = 0.0
    base1 = base5 = 0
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
        clf = make_pipeline(StandardScaler(), LogisticRegression(
            C=0.2, max_iter=3000, class_weight="balanced"))
        clf.fit(np.stack(X), np.array(y))
        Xq = np.stack([feats(a, c) for c in pool])
        prob = clf.predict_proba(Xq)[:, 1]
        order = np.argsort(-prob)
        ranked = [pool[i] for i in order]
        pos = next((i for i, c in enumerate(ranked) if c in true_bs), None)
        # BPM-only baseline в том же пуле
        border = sorted(pool, key=lambda c: -np.exp(-(
            min(abs(np.log2((bpm[c] * f) / max(1.0, bpm[a])))
                for f in (1, 2, 0.5)) / 0.08) ** 2))
        bpos = next((i for i, c in enumerate(border) if c in true_bs), None)
        n += 1
        if pos is not None:
            r1 += int(pos == 0)
            r5 += int(pos < 5)
            mrr += 1.0 / (pos + 1)
        if bpos is not None:
            base1 += int(bpos == 0)
            base5 += int(bpos < 5)
    out = {"queries": n, **stats,
           "recall@1": round(r1 / max(1, n), 3),
           "recall@5": round(r5 / max(1, n), 3),
           "mrr": round(mrr / max(1, n), 3),
           "bpm_recall@1": round(base1 / max(1, n), 3),
           "bpm_recall@5": round(base5 / max(1, n), 3)}
    print(json.dumps(out, indent=1), flush=True)
    Path("data/history_ranker_metrics.json").write_text(
        json.dumps(out, indent=1), encoding="utf-8")
    X, y = [], []
    for a, true_bs, pool in rows:
        for c in pool:
            X.append(feats(a, c))
            y.append(1 if c in true_bs else 0)
    clf = make_pipeline(StandardScaler(), LogisticRegression(
        C=0.2, max_iter=3000, class_weight="balanced"))
    clf.fit(np.stack(X), np.array(y))
    dump(clf, "data/history_ranker.joblib")
    print("saved data/history_ranker.joblib")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
