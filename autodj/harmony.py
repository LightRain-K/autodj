"""Гармоническая совместимость окон перехода (chroma + оценка ключа, без librosa).

Логика: для каждого окна считается профиль питч-классов (L2-нормированный),
по нему — тоника/лад (корреляция с шаблонами Кумаля-Шмуклер), и совместимость
вычисляется при РЕАЛЬНОМ питче деки (keylock выключен, ±2.5% ≈ ±0.4 полутона),
а не по максимуму на всех 12 транспозициях — трек никто на полтона-другой не
перекручивает, поэтому тритон остаётся тритоном.
"""

from __future__ import annotations

import math

import numpy as np

# профили Кумаля-Кесслера (12 питч-классов от тоники)
_MAJOR = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52,
                   5.19, 2.39, 3.66, 2.29, 2.88], np.float64)
_MINOR = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54,
                   4.75, 3.98, 2.69, 3.34, 3.17], np.float64)


def _corr(a: np.ndarray, b: np.ndarray) -> float:
    a = a - a.mean()
    b = b - b.mean()
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na < 1e-9 or nb < 1e-9:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def chroma(y, sr: int, t0: float, dur: float):
    """L2-нормированный профиль питч-классов окна (12,) или None."""
    if y is None or len(y) == 0:
        return None
    a = max(0, int(t0 * sr))
    b = min(len(y), int((t0 + dur) * sr))
    seg = np.asarray(y[a:b], dtype=np.float32)
    if seg.size < 2 * sr:  # меньше 2 секунд — ключ не определить
        return None
    if seg.ndim > 1:
        seg = seg.mean(axis=1)
    # 8192 @ 22-48 кГц: ~2.7-5.8 Гц/бин — иначе соседние полутоны
    # (C 261 vs C# 277) утекают друг в друга и ключ определяется неверно
    n, hop = 8192, 4096
    win = np.hanning(n).astype(np.float32)
    freqs = np.fft.rfftfreq(n, 1.0 / sr)
    mask = (freqs >= 65.0) & (freqs <= 5000.0)
    if not mask.any():
        return None
    pc = np.round(69.0 + 12.0 * np.log2(freqs[mask] / 440.0)).astype(int) % 12
    out = np.zeros(12, np.float64)
    frames = 0
    for i in range(0, len(seg) - n, hop):
        sp = np.abs(np.fft.rfft(seg[i:i + n] * win))[mask]
        np.add.at(out, pc, sp)
        frames += 1
    if frames < 8:
        return None
    # убираем постоянную составляющую (общий «шум» всех классов)
    out = np.maximum(out - 0.35 * out.mean(), 0.0)
    norm = float(np.linalg.norm(out))
    if norm <= 1e-9:
        return None
    return out / norm


def estimate_key(c) -> tuple[int, int, float] | None:
    """(тоника 0..11, лад 0=мажор/1=минор, уверенность) или None."""
    if c is None:
        return None
    best = None
    for mode, tmpl in ((0, _MAJOR), (1, _MINOR)):
        for root in range(12):
            r = _corr(c, np.roll(tmpl, root))
            if best is None or r > best[2]:
                best = (root, mode, r)
    if best is None or best[2] < 0.55:  # слишком плоский профиль
        return None
    return best


def _candidates(c, margin: float = 0.04) -> list[tuple[int, int]]:
    """Ключи в пределах margin от лучшего: трезвучие двусмысленно
    (мажор ≈ его относительный минор), берём оба варианта."""
    if c is None:
        return []
    scored = []
    for mode, tmpl in ((0, _MAJOR), (1, _MINOR)):
        for root in range(12):
            scored.append(((root, mode), _corr(c, np.roll(tmpl, root))))
    scored.sort(key=lambda x: -x[1])
    if not scored or scored[0][1] < 0.55:
        return []
    out = [k for k, r in scored if r >= scored[0][1] - margin]
    return out[:4]


def _pair(a: tuple[int, int], b: tuple[int, int]) -> float:
    ra, ma = a
    rb, mb = b
    ivl = (rb - ra) % 12
    if ma == mb:
        if ivl == 0:
            return 1.0    # тот же ключ
        if ivl in (5, 7):
            return 0.75   # субдоминанта / доминанта
        if ivl in (2, 10):
            return 0.55   # ступень II
        if ivl in (4, 8):
            return 0.45   # терции: заметно, но терпимо
        if ivl in (3, 9):
            return 0.40
        return 0.15       # ±1, ±6, ±11
    # разные лады: ок, только тоника общая или относительная пара
    if ivl == 0:
        return 0.9        # параллельные (C-dur / c-moll)
    if (ma == 0 and mb == 1 and ivl == 9) or (ma == 1 and mb == 0
                                              and ivl == 3):
        return 0.9        # относительные (C-dur / a-moll)
    if ivl in (5, 7):
        return 0.50
    if ivl in (2, 10):
        return 0.45
    return 0.25


def compat(ca, cb, rate_b: float = 1.0) -> tuple[float, int] | None:
    """Совместимость при реальном питче: (score 0..1, интервал тоники B−A).

    None — окна слишком шумные/короткие или ключ не уверенный,
    решение не принимаем (лучше не вмешиваться, чем портить ложным свипом).
    """
    if ca is None or cb is None:
        return None
    if estimate_key(ca) is None or estimate_key(cb) is None:
        return None
    # сдвиг питча деки B (keylock выключен): ±2.5% ≈ ±0.43 полутона
    st = int(round(12.0 * math.log2(max(0.5, float(rate_b)))))
    ka = _candidates(ca)
    kb = _candidates(np.roll(cb, st))
    if not ka or not kb:
        return None
    best_s, best_i = 0.0, 0
    for a in ka:
        for b in kb:
            s = _pair(a, b)
            ivl = (b[0] - a[0]) % 12
            if s > best_s:
                best_s, best_i = s, ivl
    return float(best_s), int(best_i)


def pitch_shift_semitones(rate: float) -> int:
    return int(round(12.0 * math.log2(max(0.5, float(rate)))))
