"""Стили перехода: не просто кроссфейд.

Каждый стиль — это обработка хвоста уходящего трека (и иногда точки входа
входящего). Все эффекты считаются офлайн, в лайве их крутить не нужно.

* blend — equal-power + своп баса (базовый)
* filter — низкочастотный свип по уходящему: уезжает в «бочку»
* echo   — дилей в долю, хвост тает уже поверх нового трека
* roll   — статтер последней доли (beat repeat)
* slam   — уходящий обрезается, входящий влетает сразу с припева
"""

from __future__ import annotations

import numpy as np

try:
    from numba import njit
except Exception:  # pragma: no cover
    njit = None

STYLES = ("blend", "filter", "echo", "roll", "slam", "vocal")


def _onepole_lp_py(x: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    y = np.empty_like(x)
    s = 0.0
    for i in range(x.size):
        s += alpha[i] * (x[i] - s)
        y[i] = s
    return y


_onepole_lp = njit(cache=True)(_onepole_lp_py) if njit else _onepole_lp_py


def lowpass_sweep(seg: np.ndarray, sr: int,
                  f_start: float = 18000.0, f_end: float = 250.0) -> np.ndarray:
    """Однополюсный ФНЧ с бегущей частотой среза (без щелчков)."""
    n = seg.shape[0]
    if n < 8:
        return seg
    fc = np.geomspace(f_start, f_end, n)
    alpha = 1.0 - np.exp(-2.0 * np.pi * fc / sr)
    out = np.empty_like(seg)
    for ch in range(seg.shape[1]):
        out[:, ch] = _onepole_lp(
            seg[:, ch].astype(np.float64), alpha.astype(np.float64)
        ).astype(np.float32)
    return out


def echo(seg: np.ndarray, sr: int, delay_s: float,
         feedback: float = 0.55, taps: int = 4) -> np.ndarray:
    """Дилей с затухающими повторами (хвост уходит в следующий трек)."""
    d = max(1, int(delay_s * sr))
    out = seg.copy()
    n = seg.shape[0]
    for k in range(1, taps + 1):
        s = d * k
        if s >= n:
            break
        out[s:] += seg[: n - s] * (feedback ** k)
    return out


def beat_roll(seg_tail: np.ndarray, last_beat: np.ndarray,
              repeats: int = 4, decay: float = 0.18) -> np.ndarray:
    """Статтер: последняя доля повторяется и затухает."""
    n = seg_tail.shape[0]
    b = last_beat.shape[0]
    if b == 0 or n == 0:
        return np.zeros_like(seg_tail)
    out = np.zeros_like(seg_tail)
    pos, k = 0, 0
    while pos < n and k < repeats:
        take = min(b, n - pos)
        out[pos:pos + take] = last_beat[:take] * (1.0 - decay * k)
        pos += take
        k += 1
    return out


def _ramp(n: int, a: float, b: float) -> np.ndarray:
    return np.linspace(a, b, max(1, n), dtype=np.float32)
