"""Классификатор макро-архетипа по аудио-контексту A/B.

Features: MERT-окна пары + BPM/overlap/point/entry. LOMO по миксам.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import tools.train_control_policy as T


def main() -> int:
    arch = json.loads(Path("data/archetypes.json").read_text(
        encoding="utf-8"))
    label_by_key = {(x["mix_id"], x["track_a"], x["track_b"]): x["archetype"]
                    for x in arch["labels"]}
    rows = [json.loads(l) for l in Path(
        "data/action_trajectories.jsonl").open(encoding="utf-8")
        if l.strip()]
    metas, wins = [], []
    for pp in ("data/pair_windows.npz", "data/pair_windows_real.npz"):
        z = np.load(pp, allow_pickle=False)
        metas += [json.loads(x) for x in z["meta"]]
        wins.append(np.asarray(z["win"], np.float32))
    win = np.concatenate(wins, axis=0)
    by_key, by_pair = {}, {}
    for i, m in enumerate(metas):
        by_key.setdefault((str(m.get("mix_id")), str(m.get("track_a")),
                           str(m.get("track_b"))), i)
        by_pair.setdefault((str(m.get("track_a")), str(m.get("track_b"))), i)
    X, y, groups = [], [], []
    for r in rows:
        key = (r.get("mix_id"), r.get("track_a"), r.get("track_b"))
        if key not in label_by_key:
            continue
        i = by_key.get(key)
        if i is None:
            i = by_pair.get((r.get("track_a"), r.get("track_b")))
        if i is None:
            continue
        overlap_bars = float(r.get("overlap") or 0) * max(
            1.0, float(r.get("bpm_mix") or r.get("bpm_a") or 120)) / 240.0
        scal = np.array([
            float(r.get("bpm_a") or 120) / 200.0,
            float(r.get("bpm_b") or 120) / 200.0,
            abs(float(r.get("bpm_a") or 120) / max(1.0, float(
                r.get("bpm_b") or 120)) - 1.0),
            min(1.0, overlap_bars / 32.0),
            float(r.get("point_frac_a") or 0.5),
            float(r.get("entry_frac_b") or 0.1),
        ], np.float32)
        X.append(np.concatenate([win[i].reshape(-1), scal]))
        y.append(int(label_by_key[key]))
        groups.append(str(r.get("mix_id") or ""))
    X = np.stack(X).astype(np.float32)
    y = np.array(y)
    groups = np.array(groups)
    print("samples", len(y), "classes", np.bincount(y).tolist())
    pred = np.zeros(len(y), dtype=int)
    for g in sorted(set(groups.tolist())):
        va = groups == g
        tr = ~va
        if va.sum() == 0 or tr.sum() < 12:
            continue
        clf = make_pipeline(
            StandardScaler(),
            PCA(n_components=min(48, tr.sum() - 1), random_state=7),
            LogisticRegression(C=0.3, max_iter=3000, class_weight="balanced"))
        clf.fit(X[tr], y[tr])
        pred[va] = clf.predict(X[va])
    majority = np.bincount(y).argmax()
    out = {
        "n": int(len(y)),
        "accuracy": round(float(accuracy_score(y, pred)), 3),
        "balanced_accuracy": round(float(balanced_accuracy_score(y, pred)), 3),
        "majority_baseline": round(float((y == majority).mean()), 3),
        "confusion": confusion_matrix(y, pred).tolist(),
        "classes": np.bincount(y).tolist(),
    }
    print(json.dumps(out, indent=1))
    Path("data/macro_classifier_metrics.json").write_text(
        json.dumps(out, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
