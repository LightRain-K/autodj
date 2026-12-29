"""Символический prior: точка A, вход B, overlap из 31k реальных переходов.

Grouped CV по миксам. Модель сохраняется для будущего планировщика; приложение
сейчас не меняется.
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, r2_score

ROOT = Path("data")


def load():
    rows = [json.loads(l) for l in (ROOT / "raveform_transitions.jsonl").open(
        encoding="utf-8") if l.strip()]
    genres = Counter(str(r.get("genre") or "?") for r in rows)
    top = [g for g, _ in genres.most_common(16)]
    gix = {g: i for i, g in enumerate(top)}
    X, Y, groups = [], [], []
    for r in rows:
        a = float(r.get("bpm_a") or 0)
        b = float(r.get("bpm_b") or 0)
        da = float(r.get("duration_a") or 0)
        db = float(r.get("duration_b") or 0)
        if not (a and b and da and db):
            continue
        g = np.zeros(len(top) + 1, np.float32)
        g[gix.get(str(r.get("genre") or "?"), len(top))] = 1.0
        X.append(np.concatenate([
            [a / 200.0, b / 200.0, abs(a / b - 1.0),
             np.log(da), np.log(db)],
            g,
        ]))
        Y.append([
            float(r.get("a_frac_at_b") or 0.0),
            float(r.get("b_frac_in") or 0.0),
            np.log1p(max(0.0, float(r.get("bars") or 0.0))),
        ])
        groups.append(str(r.get("mix_id") or ""))
    return np.stack(X), np.stack(Y), groups


def main() -> int:
    X, Y, groups = load()
    print(f"rows={len(X)} features={X.shape[1]}")
    uniq = sorted(set(groups))
    fold_of = {g: i % 5 for i, g in enumerate(uniq)}
    folds = np.array([fold_of[g] for g in groups])
    pred = np.zeros_like(Y)
    for k in range(5):
        va = folds == k
        tr = ~va
        for t in range(Y.shape[1]):
            m = HistGradientBoostingRegressor(
                max_iter=160, max_depth=4, learning_rate=0.08,
                l2_regularization=1.0, random_state=7)
            m.fit(X[tr], Y[tr, t])
            pred[va, t] = m.predict(X[va])
    metrics = {}
    for i, name in enumerate(("a_frac", "b_frac_in", "log_overlap_bars")):
        metrics[name] = {
            "mae": round(float(mean_absolute_error(Y[:, i], pred[:, i])), 4),
            "r2": round(float(r2_score(Y[:, i], pred[:, i])), 4),
            "baseline_mae": round(float(mean_absolute_error(
                Y[:, i], np.full(len(Y), Y[:, i].mean()))), 4),
        }
    print(json.dumps(metrics, ensure_ascii=False, indent=1))
    # финальная модель на всём
    models = {}
    for t, name in enumerate(("a_frac", "b_frac_in", "log_overlap_bars")):
        m = HistGradientBoostingRegressor(
            max_iter=160, max_depth=4, learning_rate=0.08,
            l2_regularization=1.0, random_state=7).fit(X, Y[:, t])
        models[name] = m
    try:
        from joblib import dump

        dump({"models": models, "features": "bpm+dur+genre",
              "genre_top": list(Counter(str(r.get("genre") or "?")
                                        for r in [json.loads(l) for l in (
                                            ROOT / "raveform_transitions.jsonl"
                                        ).open(encoding="utf-8") if l.strip()]
                                        ).most_common(16))},
             "data/raveform_symbolic_prior.joblib")
        print("saved data/raveform_symbolic_prior.joblib")
    except Exception as e:  # noqa: BLE001
        print(f"save skipped: {e}")
    (ROOT / "symbolic_prior_metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
