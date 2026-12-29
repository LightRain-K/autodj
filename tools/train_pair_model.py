"""Первая pair-модель: реальная пара A→B vs испорченная.

Positives — 6 MERT-окон реального перехода (3 A + 3 B).
Negatives — pre от A_i, post от B_j. Фичи: pre/post/diff/cosine +
метаданные точки, входа, BPM и длительностей.

Групповая CV по миксам. Модель линейная и экспортируемая в JSON/NPZ,
чтобы потом использовать без sklearn.
"""

from __future__ import annotations

import itertools
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

FEATURES = [
    "pre", "post", "diff", "cos",
    "point_frac_a", "entry_frac_b", "bpm_diff",
    "log_dur_ratio", "overlap_norm",
]


def _load(path: str):
    z = np.load(path, allow_pickle=False)
    win = z["win"].astype(np.float32)
    side = z["side"].astype(np.int64)
    meta = [json.loads(x) for x in z["meta"]]
    pre = np.stack([w[s == 0].mean(axis=0) for w, s in zip(win, side)])
    post = np.stack([w[s == 1].mean(axis=0) for w, s in zip(win, side)])
    return pre, post, meta


def _pair_features(pre_a, post_b, ma: dict, mb: dict) -> np.ndarray:
    diff = post_b - pre_a
    cos = float((pre_a * post_b).sum() / (
        np.linalg.norm(pre_a) * np.linalg.norm(post_b) + 1e-9))
    da = float(ma.get("duration_a_audio") or ma.get("duration_a") or 1.0)
    db = float(mb.get("duration_b_audio") or mb.get("duration_b") or 1.0)
    bpm_a = float(ma.get("bpm_a") or 120.0)
    bpm_b = float(mb.get("bpm_b") or 120.0)
    return np.concatenate([
        pre_a, post_b, diff, [cos,
                              float(ma.get("point_frac_a") or 0.0),
                              float(mb.get("entry_frac_b") or 0.0),
                              abs(bpm_a / max(1.0, bpm_b) - 1.0),
                              np.log(max(1e-3, da / max(1e-3, db))),
                              min(1.0, float(ma.get("overlap") or 0.0) / 60.0)],
    ]).astype(np.float32)


def build_dataset(pre, post, meta, neg_per=4, seed=7):
    rng = np.random.RandomState(seed)
    X, y, groups, pos_idx, neg_post = [], [], [], [], []
    for i in range(len(pre)):
        X.append(_pair_features(pre[i], post[i], meta[i], meta[i]))
        y.append(1)
        groups.append(str(meta[i].get("mix_id") or ""))
        pos_idx.append(i)
    for i in range(len(pre)):
        cand = [j for j in range(len(post)) if j != i]
        # сначала отрицательные из других миксов
        other = [j for j in cand
                 if meta[j].get("mix_id") != meta[i].get("mix_id")]
        pool = other if other else cand
        rng.shuffle(pool)
        for j in pool[:neg_per]:
            X.append(_pair_features(pre[i], post[j], meta[i], meta[j]))
            y.append(0)
            groups.append(str(meta[i].get("mix_id") or ""))
    return np.stack(X), np.array(y), groups


def _retrieval(pre, post, meta, model, scaler, simple: bool):
    # для каждого A ранжируем все B; считаем R@1/R@5
    ranks = []
    for i in range(len(pre)):
        scores = []
        for j in range(len(post)):
            x = _pair_features(pre[i], post[j], meta[i], meta[j])[None, :]
            if simple:
                x = x[:, -6:]
            p = model.predict_proba(scaler.transform(x))[0, 1]
            scores.append(p)
        order = np.argsort(scores)[::-1]
        rank = int(np.where(order == i)[0][0]) + 1
        ranks.append(rank)
    ranks = np.array(ranks)
    return {"r@1": round(float((ranks <= 1).mean()), 3),
            "r@5": round(float((ranks <= 5).mean()), 3),
            "mrr": round(float((1.0 / ranks).mean()), 3)}


def main(argv: list[str] | None = None) -> int:
    import argparse

    p = argparse.ArgumentParser("train_pair_model")
    p.add_argument("--pairs", default="data/pair_windows.npz")
    p.add_argument("--out", default="data/pair_model.npz")
    p.add_argument("--metrics", default="data/pair_model_metrics.json")
    p.add_argument("--neg-per", type=int, default=4)
    p.add_argument("--full", action="store_true",
                   help="использовать полные pre/post/diff (склонно к переобучению)")
    args = p.parse_args(argv)

    pre, post, meta = _load(args.pairs)
    X, y, groups = build_dataset(pre, post, meta, neg_per=args.neg_per)
    simple = not args.full
    if simple:
        X = X[:, -6:]
        names = ["cos", "point_frac_a", "entry_frac_b", "bpm_diff",
                 "log_dur_ratio", "overlap_norm"]
    else:
        names = FEATURES
    print(f"pairs={len(pre)} samples={len(y)} pos={int(y.sum())} "
          f"mixes={len(set(groups))} feat={X.shape[1]} simple={simple}")

    # leave-one-mix-out
    pred = np.zeros(len(y))
    aucs, accs = [], []
    for g in sorted(set(groups)):
        va = np.array([x == g for x in groups])
        tr = ~va
        if (y[tr] == 1).sum() < 2 or (y[tr] == 0).sum() < 2:
            pred[va] = 0.5
            continue
        sc = StandardScaler().fit(X[tr])
        clf = LogisticRegression(C=0.5, max_iter=2000, class_weight="balanced")
        clf.fit(sc.transform(X[tr]), y[tr])
        pred[va] = clf.predict_proba(sc.transform(X[va]))[:, 1]
        if len(set(y[va])) > 1:
            aucs.append(roc_auc_score(y[va], pred[va]))
            accs.append(accuracy_score(y[va], (pred[va] >= 0.5).astype(int)))
    auc = float(roc_auc_score(y, pred)) if len(set(y)) > 1 else 0.0
    acc = float(accuracy_score(y, (pred >= 0.5).astype(int)))
    metrics = {"pairs": len(pre), "samples": int(len(y)),
               "pos": int(y.sum()), "mixes": len(set(groups)),
               "auc": round(auc, 3), "acc": round(acc, 3),
               "features": "simple" if simple else "full",
               "fold_auc_mean": round(float(np.mean(aucs)), 3) if aucs else None}

    # финальная модель
    sc = StandardScaler().fit(X)
    clf = LogisticRegression(C=0.5, max_iter=2000, class_weight="balanced")
    clf.fit(sc.transform(X), y)
    metrics["retrieval"] = _retrieval(pre, post, meta, clf, sc, simple)
    print(json.dumps(metrics, ensure_ascii=False, indent=1))

    np.savez_compressed(
        args.out, mean=sc.mean_.astype(np.float32),
        scale=sc.scale_.astype(np.float32),
        coef=clf.coef_.reshape(-1).astype(np.float32),
        intercept=np.array([clf.intercept_[0]], np.float32),
        features=np.array(names),
    )
    Path(args.metrics).write_text(json.dumps(metrics, ensure_ascii=False,
                                             indent=1), encoding="utf-8")
    print(f"saved {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
