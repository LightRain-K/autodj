"""Параметрические архетипы перехода.

4 канонических кривых, которые реально исполняет движок:
  smooth_bass_swap, filter_blend, vocal_safe_short, echo_drop_cut.
"""

from __future__ import annotations

import numpy as np


def _smooth(t: np.ndarray) -> np.ndarray:
    t = np.clip(t, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _eq(s: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Equal-power пара: ga^2 + gb^2 = 1."""
    s = np.clip(s, 0.0, 1.0)
    ga = np.cos(s * np.pi / 2)
    gb = np.sin(s * np.pi / 2)
    return ga, gb


def _db(x: np.ndarray) -> np.ndarray:
    return 20.0 * np.log10(np.clip(x, 0.02, 1.0))


def _swap(t: np.ndarray, at: float = 0.5, width: float = 0.12) -> np.ndarray:
    return _smooth((t - (at - width / 2)) / max(1e-6, width))


def smooth_bass_swap(n: int) -> tuple[np.ndarray, ...]:
    t = np.linspace(0, 1, n)
    s = _smooth(t)
    ga, gb = _eq(s)
    ea = np.stack([_db(ga), -3.0 * s, np.zeros(n)])
    eb = np.stack([_db(gb), np.zeros(n), np.zeros(n)])
    return ga, gb, ea, eb


def filter_blend(n: int) -> tuple[np.ndarray, ...]:
    t = np.linspace(0, 1, n)
    s = _smooth(t)
    ga, gb = _eq(s)
    ea = np.stack([np.zeros(n), -3.0 * s, -18.0 * s])
    eb = np.stack([np.zeros(n), np.zeros(n), -12.0 * (1.0 - s)])
    return ga, gb, ea, eb


def vocal_safe_short(n: int) -> tuple[np.ndarray, ...]:
    t = np.linspace(0, 1, n)
    s = _smooth(np.clip(t * 1.2, 0, 1))
    ga, gb = _eq(s)
    ea = np.stack([_db(ga), -18.0 * s, -6.0 * s])
    eb = np.stack([_db(gb), -6.0 * (1.0 - s), np.zeros(n)])
    return ga, gb, ea, eb


def echo_drop_cut(n: int) -> tuple[np.ndarray, ...]:
    t = np.linspace(0, 1, n)
    s = _smooth(t * 2.2)
    ga = 1.0 - s
    gb = _smooth(t * 1.4)
    ea = np.stack([-24.0 * s, -18.0 * s, -12.0 * s])
    eb = np.stack([-9.0 * (1.0 - gb), -3.0 * (1.0 - gb), np.zeros(n)])
    return ga, gb, ea, eb


ARCHETYPES = {
    "smooth_bass_swap": smooth_bass_swap,
    "filter_blend": filter_blend,
    "vocal_safe_short": vocal_safe_short,
    "echo_drop_cut": echo_drop_cut,
}


def curve(name: str, n: int) -> tuple[np.ndarray, ...]:
    return ARCHETYPES.get(name, smooth_bass_swap)(max(2, int(n)))


def choose_archetype(bars: int, vocal: float, key_dist: int,
                     bpm_pen: float) -> str:
    if bpm_pen >= 0.08:
        return "echo_drop_cut"
    if vocal >= 0.30 or bars <= 2:
        return "vocal_safe_short"
    if key_dist >= 3 or bpm_pen >= 0.04:
        return "filter_blend"
    return "smooth_bass_swap"
