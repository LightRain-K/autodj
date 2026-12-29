"""Transition detector: реальный стык vs случайное место в миксе.

Без ручной разметки: positives — Raveform-переходы, negatives — случайные
окна тех же миксов. Групповая CV по миксам, чтобы не было утечки.

Использование:
    python tools/train_detector.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

POS = ["data/real_windows_rf.npz", "real_windows.npz"]
NEG = "data/negative_windows.npz"
OUT = "data/transition_detector.npz"
METRICS = "data/transition_detector_metrics.json"


def _load(path: str, label: int):
    p = Path(path)
    if not p.exists():
        return None
    d = np.load(str(p), allow_pickle=False)
    win = d["win"].astype(np.float32)
    side = d["side"].astype(np.int64)
    mix = np.array([str(x) for x in d["mix_id"]])
    return {
        "win": win, "side": side, "mix": mix,
        "y": np.full(len(win), label, np.int64),
    }


def features(win: np.ndarray, side: np.ndarray) -> np.ndarray:
    pre = np.stack([w[s == 0].mean(axis=0) for w, s in zip(win, side)])
    post = np.stack([w[s == 1].mean(axis=0) for w, s in zip(win, side)])
    diff = post - pre
    cos = (pre * post).sum(axis=1) / (
        np.linalg.norm(pre, axis=1) * np.linalg.norm(post, axis=1) + 1e-9)
    return np.concatenate([pre, post, diff, cos[:, None]], axis=1)


def main() -> int:
    parts = []
    for p in POS:
        d = _load(p, 1)
        if d is not None:
            parts.append(d)
    neg = _load(NEG, 0)
    if neg is None:
        raise SystemExit(f"нет {NEG}")
    parts.append(neg)
    win = np.concatenate([d["win"] for d in parts])
    side = np.concatenate([d["side"] for d in parts])
    mix = np.concatenate([d["mix"] for d in parts])
    y = np.concatenate([d["y"] for d in parts])
    X = features(win, side)
    print(f"samples={len(y)} pos={int(y.sum())} neg={int((y == 0).sum())} "
          f"mixes={len(set(mix))} feat={X.shape[1]}")

    # групповая CV по миксам
    pred = np.zeros(len(y))
    for m in sorted(set(mix)):
        va = mix == m
        tr = ~va
        if va.sum() == 0 or (y[tr] == 1).sum() == 0 or (y[tr] == 0).sum() == 0:
            pred[va] = 0.5
            continue
        sc = StandardScaler().fit(X[tr])
        clf = LogisticRegression(C=0.3, max_iter=2000, class_weight="balanced")
        clf.fit(sc.transform(X[tr]), y[tr])
        pred[va] = clf.predict_proba(sc.transform(X[va]))[:, 1]
    auc = float(roc_auc_score(y, pred))
    acc = float(accuracy_score(y, (pred >= 0.5).astype(int)))
    metrics = {"n": int(len(y)), "pos": int(y.sum()),
               "neg": int((y == 0).sum()), "auc": round(auc, 3),
               "acc": round(acc, 3), "groups": len(set(mix))}
    print(json.dumps(metrics, ensure_ascii=False))

    # финальная модель на всём
    sc = StandardScaler().fit(X)
    clf = LogisticRegression(C=0.3, max_iter=2000, class_weight="balanced")
    clf.fit(sc.transform(X), y)
    coef = clf.coef_.reshape(-1).astype(np.float32)
    np.savez_compressed(
        OUT, mean=sc.mean_.astype(np.float32),
        scale=sc.scale_.astype(np.float32),
        coef=coef, intercept=np.array([clf.intercept_[0]], np.float32),
    )
    Path(METRICS).write_text(json.dumps(metrics, ensure_ascii=False, indent=1),
                             encoding="utf-8")
    print(f"saved {OUT}")
    return 0


def score(windows: np.ndarray, side: np.ndarray) -> float:
    d = np.load(OUT, allow_pickle=False)
    x = features(windows[None, ...], side[None, ...])[0]
    z = ((x - d["mean"]) / d["scale"]) @ d["coef"] + float(d["intercept"][0])
    return float(1.0 / (1.0 + np.exp(-z)))


if __name__ == "__main__":
    raise SystemExit(main())
