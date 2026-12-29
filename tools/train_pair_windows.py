"""Pair-модель v2: стемы + локальные MERT-окна A/B + метаданные.

Hard negatives: A_i + B_j с похожим BPM/жанром. Grouped CV по миксам.
Проверяем, добавляют ли локальные окна сигнал сверх стемов.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression


def load(pairs, stems):
    z = np.load(pairs, allow_pickle=False)
    meta = [json.loads(x) for x in z["meta"]]
    win = z["win"].astype(np.float32)
    s = np.load(stems, allow_pickle=False)
    return win, meta, s["feat_a"], s["feat_b"]


def pair_feat(win_i, win_j, fa_i, fb_j, mi, mj):
    a_pre = win_i[:3].mean(0)
    a_post = win_i[3:].mean(0)
    b_win = win_j[3:]
    b_mean = b_win.mean(0)
    b_first, b_last = b_win[0], b_win[-1]
    n = lambda v: v / (np.linalg.norm(v) + 1e-9)  # noqa: E731
    cos_pp = float(n(a_pre) @ n(b_first))
    cos_pt = float(n(a_pre) @ n(b_last))
    cos_tp = float(n(a_post) @ n(b_first))
    cos_tt = float(n(a_post) @ n(b_last))
    cos_mean = float(n(a_pre) @ n(b_mean))
    stem_cos = float(fa_i @ fb_j / (np.linalg.norm(fa_i)
                                    * np.linalg.norm(fb_j) + 1e-9))
    meta = np.array([
        float(mi.get("point_frac_a") or 0.5),
        float(mj.get("entry_frac_b") or 0.1),
        abs(float(mi.get("bpm_a") or 120)
            / max(1.0, float(mj.get("bpm_b") or 120)) - 1.0),
        min(1.0, float(mi.get("overlap") or 0) / 60.0),
    ], np.float32)
    return np.concatenate([
        fa_i, fb_j, np.abs(fa_i - fb_j),
        [stem_cos, cos_pp, cos_pt, cos_tp, cos_tt, cos_mean], meta,
    ]).astype(np.float32)


def build(win, meta, fa, fb, hard=True, neg_per=4, seed=7):
    rng = np.random.RandomState(seed)
    n = len(meta)
    X, y, groups = [], [], []
    for i in range(n):
        X.append(pair_feat(win[i], win[i], fa[i], fb[i], meta[i], meta[i]))
        y.append(1)
        groups.append(str(meta[i].get("mix_id") or ""))
    for i in range(n):
        mix = meta[i].get("mix_id")
        cand = [j for j in range(n)
                if j != i and meta[j].get("mix_id") != mix]
        if not cand:
            cand = [j for j in range(n) if j != i]
        if hard:
            ba = float(meta[i].get("bpm_a") or 120)
            genre = str(meta[i].get("genre") or "")
            cand = sorted(cand, key=lambda j: (
                abs(ba - float(meta[j].get("bpm_b") or 120))
                + (0.0 if str(meta[j].get("genre") or "") == genre else 8.0)))
        else:
            rng.shuffle(cand)
        for j in cand[:neg_per]:
            X.append(pair_feat(win[i], win[j], fa[i], fb[j],
                               meta[i], meta[j]))
            y.append(0)
            groups.append(str(meta[i].get("mix_id") or ""))
    return np.stack(X), np.array(y), groups


def evaluate(X, y, groups, kind="gbm"):
    folds = sorted(set(groups))
    rng = np.random.RandomState(7)
    rng.shuffle(folds)
    fold_of = {g: i % 5 for i, g in enumerate(folds)}
    pred = np.zeros(len(y))
    for k in range(5):
        va = np.array([fold_of[g] == k for g in groups])
        tr = ~va
        if len(set(y[tr])) < 2:
            continue
        if kind == "gbm":
            clf = GradientBoostingClassifier(
                n_estimators=300, max_depth=2, learning_rate=0.03,
                subsample=0.8, random_state=7).fit(X[tr], y[tr])
            pred[va] = clf.predict_proba(X[va])[:, 1]
        else:
            sc = StandardScaler().fit(X[tr])
            clf = LogisticRegression(C=0.1, max_iter=3000,
                                     class_weight="balanced")
            clf.fit(sc.transform(X[tr]), y[tr])
            pred[va] = clf.predict_proba(sc.transform(X[va]))[:, 1]
    return round(float(roc_auc_score(y, pred)), 4)


def main() -> int:
    win, meta, fa, fb = load("data/pair_windows.npz",
                             "data/pair_stem_features.npz")
    print(f"pairs={len(meta)}")
    out = {}
    for hard in (False, True):
        X, y, groups = build(win, meta, fa, fb, hard=hard)
        key = "hard" if hard else "random"
        out[key] = {"gbm": evaluate(X, y, groups, "gbm"),
                    "log": evaluate(X, y, groups, "log")}
        print(key, out[key], flush=True)
    Path("data/pair_windows_metrics.json").write_text(
        json.dumps(out, indent=1), encoding="utf-8")
    try:
        from joblib import dump

        X, y, _ = build(win, meta, fa, fb, hard=True)
        best = GradientBoostingClassifier(
            n_estimators=300, max_depth=2, learning_rate=0.03,
            subsample=0.8, random_state=7).fit(X, y)
        dump({"model": best, "features": "stem+local_mert+meta"},
             "data/pair_windows_model.joblib")
        print("saved data/pair_windows_model.joblib")
    except Exception as e:  # noqa: BLE001
        print(f"save skipped: {e}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
