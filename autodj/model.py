"""Первая модель: предсказывает 👍/👎 по признакам перехода.

Маленький RandomForest на 100–300 оценках. Это не «мозг диджея», а проверка
того, что данные вообще что-то объясняют. Дальше — эмбеддинги и ранжирование.
"""

from __future__ import annotations

import json
import pickle
from pathlib import Path

import numpy as np


def load_rows(path: str | Path) -> list[dict]:
    rows = []
    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return rows


def matrix(rows: list[dict]) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    names = sorted({
        k for r in rows for k in (r.get("features") or {})
        if k not in ("quality", "score")
    })
    X = np.zeros((len(rows), len(names)), dtype=np.float32)
    y = np.zeros(len(rows), dtype=np.int32)
    score = np.zeros(len(rows), dtype=np.float32)
    for i, r in enumerate(rows):
        feats = r.get("features") or {}
        for j, name in enumerate(names):
            try:
                X[i, j] = float(feats.get(name, 0.0))
            except (TypeError, ValueError):
                X[i, j] = 0.0
        y[i] = int(r.get("y", 0))
        score[i] = float(r.get("score", 0.0))
    return X, y, score, names


def train(data_path: str | Path, out_path: str | Path) -> dict:
    from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
    from sklearn.model_selection import KFold, StratifiedKFold, cross_val_score

    rows = load_rows(data_path)
    if len(rows) < 30:
        raise ValueError(f"мало записей: {len(rows)}")
    X, y, score, names = matrix(rows)
    has_score = all("score" in r for r in rows)
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    if has_score:
        model = RandomForestRegressor(
            n_estimators=400, max_depth=6, min_samples_leaf=3,
            random_state=7, n_jobs=-1,
        )
        n_splits = min(5, max(2, len(rows) // 200))
        cv = KFold(n_splits=n_splits, shuffle=True, random_state=7)
        r2 = mae = None
        try:
            r2 = float(cross_val_score(model, X, score, cv=cv,
                                       scoring="r2").mean())
            mae = float(-cross_val_score(model, X, score, cv=cv,
                                         scoring="neg_mean_absolute_error").mean())
        except Exception:
            pass
        model.fit(X, score)
        imp = sorted(
            ((name, float(v)) for name, v in zip(names, model.feature_importances_)),
            key=lambda x: -x[1],
        )
        with out.open("wb") as f:
            pickle.dump({
                "kind": "regressor", "model": model, "features": names,
                "n": len(rows), "r2": r2, "mae": mae, "importances": imp,
            }, f)
        return {
            "n": len(rows), "good": 0, "bad": 0, "r2": r2, "mae": mae,
            "accuracy": None, "auc": None, "importances": imp[:12],
            "path": str(out), "kind": "regressor",
        }

    if len(set(y.tolist())) < 2:
        raise ValueError("в датасете только один класс")
    model = RandomForestClassifier(
        n_estimators=400, max_depth=4, min_samples_leaf=3,
        class_weight="balanced", random_state=7, n_jobs=-1,
    )
    n_splits = min(5, int(min((y == 0).sum(), (y == 1).sum())))
    acc = auc = None
    if n_splits >= 2:
        cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=7)
        acc = float(cross_val_score(model, X, y, cv=cv,
                                    scoring="accuracy").mean())
        try:
            auc = float(cross_val_score(model, X, y, cv=cv,
                                        scoring="roc_auc").mean())
        except Exception:
            auc = None
    model.fit(X, y)
    imp = sorted(
        ((name, float(v)) for name, v in zip(names, model.feature_importances_)),
        key=lambda x: -x[1],
    )
    with out.open("wb") as f:
        pickle.dump({
            "kind": "classifier", "model": model, "features": names,
            "n": len(rows), "good": int(y.sum()),
            "bad": int(len(y) - y.sum()),
            "accuracy": acc, "auc": auc, "importances": imp,
        }, f)
    return {
        "n": len(rows), "good": int(y.sum()), "bad": int(len(y) - y.sum()),
        "accuracy": acc, "auc": auc, "r2": None, "mae": None,
        "importances": imp[:12], "path": str(out), "kind": "classifier",
    }
