"""Pair-модель на стемах: A/B vocal/bass/drum/other + метаданные.

Hard negatives: A_i + B_j с похожим BPM/жанром. Оценка — 5-fold по миксам.
Если AUC на hard negatives > 0.6, признаки стемов дают реальный сигнал.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

FEAT_A = [f"a_{n}" for n in ("vlog", "dlog", "blog", "olog",
                              "vratio", "dratio", "bratio", "oratio",
                              "total", "vpres", "bpres")]
FEAT_B = [f"b_{n}" for n in ("vlog", "dlog", "blog", "olog",
                              "vratio", "dratio", "bratio", "oratio",
                              "total", "vpres", "bpres")]


def load(pairs: str, stem: str):
    z = np.load(pairs, allow_pickle=False)
    meta = [json.loads(x) for x in z["meta"]]
    win = z["win"].astype(np.float32)
    s = np.load(stem, allow_pickle=False)
    fa, fb = s["feat_a"], s["feat_b"]
    return win, meta, fa, fb


def pair_feat(win_i, fa_i, fb_j, mi, mj) -> np.ndarray:
    pre = win_i[:3].mean(axis=0)
    post = win_i[3:].mean(axis=0)
    cos = float(pre @ post / (
        np.linalg.norm(pre) * np.linalg.norm(post) + 1e-9))
    meta = np.array([
        float(mi.get("point_frac_a") or 0.5),
        float(mj.get("entry_frac_b") or 0.1),
        abs(float(mi.get("bpm_a") or 120) / max(
            1.0, float(mj.get("bpm_b") or 120)) - 1.0),
        min(1.0, float(mi.get("overlap") or 0) / 60.0),
    ], np.float32)
    stem_cos = float(fa_i @ fb_j / (
        np.linalg.norm(fa_i) * np.linalg.norm(fb_j) + 1e-9))
    stem_diff = np.abs(fa_i - fb_j)
    return np.concatenate([fa_i, fb_j, stem_diff,
                           [stem_cos, cos], meta]).astype(np.float32)


def build(win, meta, fa, fb, hard=True, neg_per=4, seed=7):
    rng = np.random.RandomState(seed)
    n = len(meta)
    X, y, groups = [], [], []
    for i in range(n):
        X.append(pair_feat(win[i], fa[i], fb[i], meta[i], meta[i]))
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
            X.append(pair_feat(win[i], fa[i], fb[j], meta[i], meta[j]))
            y.append(0)
            groups.append(str(meta[i].get("mix_id") or ""))
    return np.stack(X), np.array(y), groups


def evaluate(X, y, groups, kind="log"):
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
        if kind == "log":
            sc = StandardScaler().fit(X[tr])
            clf = LogisticRegression(C=0.2, max_iter=3000,
                                     class_weight="balanced")
            clf.fit(sc.transform(X[tr]), y[tr])
            pred[va] = clf.predict_proba(sc.transform(X[va]))[:, 1]
        elif kind == "gbm":
            clf = GradientBoostingClassifier(
                n_estimators=250, max_depth=2, learning_rate=0.03,
                subsample=0.8, random_state=7)
            clf.fit(X[tr], y[tr])
            pred[va] = clf.predict_proba(X[va])[:, 1]
        else:
            from sklearn.ensemble import ExtraTreesClassifier

            clf = ExtraTreesClassifier(
                n_estimators=400, max_depth=8, min_samples_leaf=2,
                class_weight="balanced", n_jobs=-1, random_state=7)
            clf.fit(X[tr], y[tr])
            pred[va] = clf.predict_proba(X[va])[:, 1]
    auc = roc_auc_score(y, pred)
    acc = accuracy_score(y, (pred >= 0.5).astype(int))
    return round(float(auc), 3), round(float(acc), 3)


def main(argv: list[str] | None = None) -> int:
    import argparse

    p = argparse.ArgumentParser("train_pair_stem")
    p.add_argument("--pairs", default="data/pair_windows.npz")
    p.add_argument("--stems", default="data/pair_stem_features.npz")
    p.add_argument("--out", default="data/pair_stem_metrics.json")
    args = p.parse_args(argv)
    win, meta, fa, fb = load(args.pairs, args.stems)
    print(f"pairs={len(meta)} feat={fa.shape[1]}")
    res = {}
    hard_X = hard_y = None
    for hard in (False, True):
        X, y, groups = build(win, meta, fa, fb, hard=hard)
        if hard:
            hard_X, hard_y = X, y
        key = "hard" if hard else "random"
        res[key] = {}
        for kind in ("log", "gbm", "et"):
            auc, acc = evaluate(X, y, groups, kind=kind)
            res[key][kind] = {"auc": auc, "acc": acc, "n": int(len(y))}
            print(key, kind, res[key][kind], flush=True)
    # сохраняем лучший GBM на hard negatives
    try:
        from joblib import dump
        from sklearn.ensemble import GradientBoostingClassifier

        best = GradientBoostingClassifier(
            n_estimators=250, max_depth=2, learning_rate=0.03,
            subsample=0.8, random_state=7).fit(hard_X, hard_y)
        dump({"model": best, "features": "stem+meta"}, "data/pair_stem_model.joblib")
        print("saved data/pair_stem_model.joblib")
    except Exception as e:  # noqa: BLE001
        print(f"model save skipped: {e}")
    Path(args.out).write_text(json.dumps(res, ensure_ascii=False, indent=1),
                              encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
