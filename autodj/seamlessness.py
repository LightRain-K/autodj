"""Физические метрики бесшовности перехода.

Не учатся на данных: ловят провалы уровня, щелчки, рассинхрон фазы,
клиппинг. Используются планировщиком вместе с критиком.
"""

from __future__ import annotations

import numpy as np

SR = 44100
FRAME = 2048
HOP = 512


def _rms_frames(y: np.ndarray) -> np.ndarray:
    win = np.hanning(FRAME).astype(np.float32)
    if len(y) < FRAME:
        y = np.pad(y, (0, FRAME - len(y)))
    fr = np.lib.stride_tricks.sliding_window_view(y, FRAME)[::HOP]
    return np.sqrt((fr ** 2 * win).mean(axis=1) + 1e-12)


def _onset_env(y: np.ndarray) -> np.ndarray:
    r = _rms_frames(y)
    d = np.diff(r, prepend=r[:1])
    return np.maximum(d, 0.0)


def phase_alignment(a: np.ndarray, b: np.ndarray,
                    max_lag_ms: float = 60.0) -> dict:
    """Корреляция onset-огибающих A и B и лучший сдвиг."""
    ea, eb = _onset_env(a), _onset_env(b)
    n = min(len(ea), len(eb))
    ea, eb = ea[:n], eb[:n]
    ea = ea - ea.mean()
    eb = eb - eb.mean()
    max_lag = int(max_lag_ms / 1000.0 * SR / HOP) + 1
    best = (-2.0, 0)
    for lag in range(-max_lag, max_lag + 1):
        if lag >= 0:
            x, y = ea[:n - lag], eb[lag:]
        else:
            x, y = ea[-lag:], eb[:n + lag]
        m = min(len(x), len(y))
        if m < 8:
            continue
        denom = np.sqrt((x[:m] ** 2).sum() * (y[:m] ** 2).sum()) + 1e-9
        c = float((x[:m] * y[:m]).sum() / denom)
        if c > best[0]:
            best = (c, lag)
    return {"corr": round(float(best[0]), 3),
            "lag_ms": round(float(best[1] * HOP / SR * 1000), 1)}


def metrics(y: np.ndarray, a: np.ndarray | None = None,
            b: np.ndarray | None = None) -> dict:
    y = np.asarray(y, np.float32).reshape(-1)
    r = _rms_frames(y)
    med = float(np.median(r[r > 0])) if np.any(r > 0) else 1e-9
    dip = float(r.min() / (med + 1e-9)) if r.size else 0.0
    clip = float(np.mean(np.abs(y) > 0.995))
    edge = 0.5 * SR
    e0 = int(min(edge, len(y)))
    diff = np.abs(np.diff(y))
    click = float(diff[:e0].max() / (np.abs(y).max() + 1e-9)) if diff.size else 0.0
    out = {
        "dip": round(dip, 3),
        "click": round(click, 3),
        "clip_ratio": round(clip, 5),
        "rms": round(float(np.sqrt(np.mean(y ** 2))), 4),
    }
    if a is not None and b is not None:
        n = min(len(a), len(b))
        out.update(phase_alignment(a[:n], b[:n]))
    # штраф: чем меньше, тем лучше; >0 — хорошо
    score = (-2.0 * max(0.0, 0.45 - dip)
             - min(1.0, click * 20.0)
             - 10.0 * clip
             - 0.5 * max(0.0, 0.35 - out.get("corr", 0.35)))
    out["score"] = round(float(score), 3)
    return out
