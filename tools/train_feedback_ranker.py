"""Обучение preference-ранкера на оценках 👍/👎 (`feedback`).

Данные: чистые `compare`-группы (в одной паре/точке один 👍 и ≥1 👎) —
winner−loser. Модель: логистическая регрессия без intercept на симметричных
разницах d / −d (pairwise / RankNet-постановка) поверх признаков
`feedback_ranker.FEATURES` (рецепт + пара + вокал/стемы + интро B).
Оценка — grouped CV по паре треков (без утечки между одинаковыми парами):
главная метрика — точность ранжирования winner > loser внутри группы.

    python tools/train_feedback_ranker.py
"""

from __future__ import annotations

import json
import sqlite3
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from autodj import db  # noqa: E402
from autodj.dataset import collect  # noqa: E402
from autodj.feedback_ranker import FEATURES, enrich, vector  # noqa: E402

OUT = ROOT / "data" / "feedback_ranker.json"
METRICS = ROOT / "data" / "feedback_ranker_metrics.json"


def load_raw(conn: sqlite3.Connection) -> tuple[list[dict], list[dict]]:
    """Сырые строки feedback (без point_bad) + признаки dataset.collect."""
    conn.row_factory = sqlite3.Row
    raw = [dict(r) for r in conn.execute(
        "SELECT * FROM feedback WHERE COALESCE(note,'') <> 'point_bad' "
        "ORDER BY id")]
    rows = collect(conn, emb_path=None, vocals_path="vocals.npz")
    if len(raw) != len(rows):
        # выравниваем по порядку, отбрасывая хвосты при расхождении
        n = min(len(raw), len(rows))
        raw, rows = raw[:n], rows[:n]
    return raw, rows


def build_matrix(raw: list[dict], rows: list[dict]) -> tuple[np.ndarray, np.ndarray]:
    X, y = [], []
    for fbr, r in zip(raw, rows):
        try:
            ctx = json.loads(fbr.get("context") or "{}")
        except Exception:
            ctx = {}
        b_bpm = float(fbr.get("b_bpm") or ctx.get("target_bpm") or 120.0)
        b_mix_in = float(ctx.get("b_mix_in") or 0.0)
        b_drop = float(ctx.get("b_drop") or 0.0)
        ef = enrich(r["features"], str(fbr.get("track_a") or ""),
                    str(fbr.get("track_b") or ""),
                    float(fbr.get("point") or 0.0),
                    float(r.get("start_b") or 0.0),
                    b_bpm=b_bpm, b_mix_in=b_mix_in, b_drop=b_drop)
        X.append(vector(ef))
        y.append(int(r["y"]))
    return np.stack(X).astype(np.float32), np.array(y, np.int32)


def clean_groups(rows: list[dict], y: np.ndarray) -> list[list[int]]:
    by: dict[str, list[int]] = defaultdict(list)
    for i, r in enumerate(rows):
        if r.get("cmp_group"):
            by[r["cmp_group"]].append(i)
    return [ids for ids in by.values()
            if len(ids) >= 2 and int(y[ids].sum()) == 1]


def group_kind(rows: list[dict], ids: list[int]) -> str:
    pts = {round(float(rows[i]["point"]), 1) for i in ids}
    return "same" if len(pts) == 1 else "diff"


def pair_accuracy(rows: list[dict], y: np.ndarray, scores: np.ndarray,
                  groups: list[list[int]]) -> dict:
    out: dict[str, dict] = {}
    for tag in ("all", "same", "diff"):
        ok, top1 = [], []
        for ids in groups:
            if tag != "all" and group_kind(rows, ids) != tag:
                continue
            win = next(i for i in ids if y[i] == 1)
            lose = [i for i in ids if y[i] == 0]
            ok.append(float(scores[win] > float(np.mean(scores[lose]))))
            top1.append(float(scores[win] > max(scores[i] for i in lose)))
        if ok:
            out[tag] = {"acc": round(float(np.mean(ok)), 4),
                        "top1": round(float(np.mean(top1)), 4),
                        "n": len(ok)}
    return out


def fit_weights(Z: np.ndarray, rows: list[dict], y: np.ndarray,
                groups: list[list[int]], C: float = 0.2) -> np.ndarray:
    """Pairwise LR на стандартизованных разницах winner−loser (d и −d).

    C=0.2 — лучший по повторной GroupKFold(5)×10 CV (0.7243 vs 0.7190 при
    C=0.1); см. data/RESULTS_AND_NEXT.md §0e.
    """
    dz = []
    for ids in groups:
        win = next(i for i in ids if y[i] == 1)
        for j in ids:
            if y[j] == 0:
                dz.append(Z[win] - Z[j])
    if not dz:
        return np.zeros(Z.shape[1], np.float32)
    D = np.stack(dz)
    Xd = np.concatenate([D, -D], 0)
    yd = np.concatenate([np.ones(len(D)), np.zeros(len(D))])
    clf = LogisticRegression(C=C, max_iter=3000, fit_intercept=False)
    clf.fit(Xd, yd)
    return clf.coef_[0].astype(np.float32)


def evaluate_cv(X: np.ndarray, rows: list[dict], y: np.ndarray,
                raw: list[dict], groups: list[list[int]], C: float = 0.2) -> dict:
    # GroupKFold по паре треков: одинаковые пары не расщепляются между фолдами
    pair_keys = sorted({(r[0], r[1]) for r in
                        ((str(x.get("track_a")), str(x.get("track_b")))
                         for x in raw)})
    gidx = {k: i for i, k in enumerate(pair_keys)}
    g = np.array([gidx[(str(fr.get("track_a") or ""),
                        str(fr.get("track_b") or ""))]
                  for fr in raw])
    pred = np.zeros(len(y), np.float64)
    for tr, va in GroupKFold(n_splits=5).split(X, y, g):
        sc = StandardScaler().fit(X[tr])
        Ztr, Zva = sc.transform(X[tr]), sc.transform(X[va])
        pos = {int(orig): k for k, orig in enumerate(tr)}
        ytr = y[tr]
        tr_groups = []
        for ids in groups:
            sub = [pos[i] for i in ids if i in pos]
            if len(sub) >= 2 and int(ytr[sub].sum()) == 1:
                tr_groups.append(sub)
        w = fit_weights(Ztr, rows, ytr, tr_groups, C)
        pred[va] = Zva @ w
    prob = 1.0 / (1.0 + np.exp(-np.clip(pred, -20.0, 20.0)))
    return {
        "cv_pairs": pair_accuracy(rows, y, pred, groups),
        "auc_pointwise": round(float(roc_auc_score(y, pred)), 4),
        "n_rows": int(len(y)),
        "n_pos": int(y.sum()),
        "n_clean_groups": len(groups),
        "n_pairs": len(pair_keys),
    }


def main() -> int:
    conn = sqlite3.connect(str(ROOT / "library.db"), timeout=10.0)
    raw, rows = load_raw(conn)
    n_clean_raw = len(clean_groups(rows, np.array([r["y"] for r in rows])))
    # чистые compare-группы можно взять и по сырым note == compare
    X, y = build_matrix(raw, rows)
    groups = clean_groups(rows, y)
    print(f"rows={len(y)} pos={int(y.sum())} clean_groups={len(groups)} "
          f"features={len(FEATURES)}", flush=True)
    # baseline: правило «больше эффектов»
    ec = X[:, FEATURES.index("effect_count")]
    rules = {"effect_count": pair_accuracy(rows, y, ec, groups)}
    cv = evaluate_cv(X, rows, y, raw, groups, C=0.2)
    print(json.dumps({"cv": cv, "rule_effect_count": rules["effect_count"]},
                     ensure_ascii=False, indent=1), flush=True)

    # финальная модель на всех данных
    scaler = StandardScaler().fit(X)
    Z = scaler.transform(X)
    coef = fit_weights(Z, rows, y, groups, C=0.2)
    order = np.argsort(-np.abs(coef))
    top = [(FEATURES[k], round(float(coef[k]), 3)) for k in order[:12]]
    print("top weights:", top, flush=True)

    OUT.write_text(json.dumps({
        "features": FEATURES,
        "mean": [float(v) for v in scaler.mean_],
        "scale": [float(v) for v in scaler.scale_],
        "coef": [float(v) for v in coef],
        "meta": {"C": 0.2, "type": "pairwise_logreg",
                 "n_rows": int(len(y)), "n_pos": int(y.sum()),
                 "n_clean_groups": len(groups),
                 "cv": cv},
    }, ensure_ascii=False), encoding="utf-8")
    metrics = {
        "cv": cv,
        "rule_effect_count": rules["effect_count"],
        "top_weights": top,
        "artifact": str(OUT.name),
    }
    METRICS.write_text(json.dumps(metrics, ensure_ascii=False, indent=1),
                       encoding="utf-8")
    print(f"saved {OUT} and {METRICS}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
