"""Аудит готового перехода: дырка, щелчок, скачок громкости.

Модель выбирает до рендера; этот модуль проверяет, что реально получилось,
и мягко штрафует только явные поломки. Не заменяет уши и не штрафует
музыкальные брейкдауны.
"""

from __future__ import annotations

import numpy as np
import soundfile as sf


def metrics(path: str, split: float = 8.0) -> dict:
    y, sr = sf.read(str(path), dtype="float32", always_2d=True)
    y = y.mean(axis=1)
    if y.size == 0:
        return {"dip_db": 0.0, "click": 0.0, "rms_jump": 0.0,
                "penalty": 0.0}
    i = max(0, min(y.size - 1, int(split * sr)))
    a, b = y[:i], y[i:]
    def rms(x: np.ndarray) -> float:
        return float(np.sqrt(np.mean(x ** 2) + 1e-12)) if x.size else 0.0
    ra, rb = rms(a), rms(b)
    hop = max(1, int(0.05 * sr))
    env = []
    for j in range(max(0, i - int(0.5 * sr)), min(y.size, i + int(0.5 * sr)), hop):
        seg = y[j:j + hop]
        if seg.size:
            env.append(rms(seg))
    peak = float(np.max(np.abs(y))) + 1e-9
    click = float(np.max(np.abs(np.diff(y[max(0, i - 5):i + 5])))) / peak
    dip_db = 20 * np.log10((min(env) + 1e-9) / (max(env) + 1e-9)) if env else 0.0
    rms_jump = abs(rb - ra) / max(1e-9, max(ra, rb))
    penalty = 0.0
    if dip_db < -40.0:
        penalty -= 0.25
    if click > 0.35:
        penalty -= 0.15
    if rms_jump > 0.45:
        penalty -= 0.08
    return {"dip_db": round(float(dip_db), 1),
            "click": round(float(click), 3),
            "rms_jump": round(float(rms_jump), 3),
            "penalty": round(float(penalty), 3)}
