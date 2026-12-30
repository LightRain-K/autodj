"""Аудит готового перехода: дырка, щелчок, скачок громкости.

Модель выбирает до рендера; этот модуль проверяет, что реально получилось,
и мягко штрафует только явные поломки. Не заменяет уши и не штрафует
музыкальные брейкдауны.
"""

from __future__ import annotations

import math

import numpy as np
import soundfile as sf


def _k_weighted(x: np.ndarray, sr: int) -> np.ndarray:
    """K-взвешивание BS.1770 (pre-filter shelf + RLB high-pass), float32."""
    from scipy.signal import lfilter

    # pre-filter (shelf): коэффициенты по формулам pyloudnorm/ITU
    f0 = 1681.974450955533
    g_db = 3.999843853973347
    q = 0.7071752369554196
    k = math.tan(math.pi * f0 / sr)
    vh = 10.0 ** (g_db / 20.0)
    vb = vh ** 0.4996667741545416
    a0 = 1.0 + k / q + k * k
    b = np.array([(vh + vb * (k / q) + k * k) / a0,
                  2.0 * (k * k - vh) / a0,
                  (vh - vb * (k / q) + k * k) / a0])
    a = np.array([1.0, 2.0 * (k * k - 1.0) / a0,
                  (1.0 - k / q + k * k) / a0])
    y = lfilter(b, a, x, axis=0)
    # RLB high-pass (RBJ cookbook)
    f0h = 38.13547087602444
    qh = 0.5003270373238773
    w0 = 2.0 * math.pi * f0h / sr
    alpha = math.sin(w0) / (2.0 * qh)
    cosw = math.cos(w0)
    a0h = 1.0 + alpha
    bh = np.array([(1.0 + cosw) / 2.0, -(1.0 + cosw),
                   (1.0 + cosw) / 2.0]) / a0h
    ah = np.array([1.0, -2.0 * cosw / a0h, (1.0 - alpha) / a0h])
    return lfilter(bh, ah, y, axis=0).astype(np.float64)


def integrated_lufs(y2: np.ndarray, sr: int) -> float:
    """Интегрированная громкость BS.1770 с абсолютным и относительным гейтингом."""
    if y2.size == 0 or sr <= 0:
        return -70.0
    if y2.ndim == 1:
        y2 = y2[:, None]
    z = _k_weighted(np.asarray(y2, dtype=np.float64), sr)
    block = max(1, int(0.400 * sr))
    hop = max(1, int(0.100 * sr))
    n_blocks = 1 + max(0, (z.shape[0] - block) // hop) \
        if z.shape[0] >= block else 0
    if n_blocks == 0:
        m = float(np.mean(np.sum(z ** 2, axis=1))) if z.size else 0.0
        return -0.691 + 10.0 * math.log10(m) if m > 0 else -70.0
    vals = []
    for i in range(n_blocks):
        seg = z[i * hop:i * hop + block]
        vals.append(float(np.mean(np.sum(seg ** 2, axis=1))))
    vals_arr = np.array(vals)
    loud = -0.691 + 10.0 * np.log10(np.maximum(vals_arr, 1e-12))
    keep = loud > -70.0
    if not np.any(keep):
        return -70.0
    prelim = -0.691 + 10.0 * math.log10(float(np.mean(vals_arr[keep])))
    keep2 = keep & (loud > prelim - 10.0)
    if not np.any(keep2):
        return float(prelim)
    return -0.691 + 10.0 * math.log10(float(np.mean(vals_arr[keep2])))


def true_peak_db(y: np.ndarray, sr: int) -> float:
    """True peak 4x оверсэмплингом (dBTP)."""
    if y.size == 0:
        return -70.0
    try:
        from scipy.signal import resample_poly

        up = resample_poly(y, 4, 1)
        peak = float(np.max(np.abs(up))) if up.size else 0.0
    except Exception:  # noqa: BLE001
        peak = float(np.max(np.abs(y)))
    return 20.0 * math.log10(peak) if peak > 1e-9 else -70.0


def metrics(path: str, split: float = 8.0) -> dict:
    y2, sr = sf.read(str(path), dtype="float32", always_2d=True)
    y = y2.mean(axis=1)
    if y.size == 0:
        return {"dip_db": 0.0, "click": 0.0, "rms_jump": 0.0,
                "penalty": 0.0, "lufs": -70.0, "lufs_jump": 0.0,
                "true_peak_dbtp": -70.0}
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
    lufs_all = integrated_lufs(y2, sr)
    lufs_a = integrated_lufs(y2[:i], sr) if i > sr // 2 else lufs_all
    lufs_b = integrated_lufs(y2[i:], sr) if y.size - i > sr // 2 else lufs_all
    lufs_jump = abs(lufs_b - lufs_a)
    tp_db = true_peak_db(y, sr)
    if lufs_jump > 3.0:
        penalty -= 0.08
    if tp_db > -1.0:
        penalty -= 0.05
    return {"dip_db": round(float(dip_db), 1),
            "click": round(float(click), 3),
            "rms_jump": round(float(rms_jump), 3),
            "lufs": round(float(lufs_all), 1),
            "lufs_a": round(float(lufs_a), 1),
            "lufs_b": round(float(lufs_b), 1),
            "lufs_jump": round(float(lufs_jump), 1),
            "true_peak_dbtp": round(float(tp_db), 1),
            "penalty": round(float(penalty), 3)}
