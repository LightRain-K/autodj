"""Гармония окон перехода: compat обязана работать при РЕАЛЬНОМ питче.

Старая версия брала максимум по всем 12 транспозициям и «прощала» тритон,
который никто не оттрансоцировал. Здесь: аккорды синтетикой, проверка
таблицы совместимости и реакции на rate деки B.
"""

import numpy as np

from autodj.harmony import chroma, compat, estimate_key

SR = 22050


def _midi(m: float) -> float:
    return 440.0 * 2.0 ** ((m - 69.0) / 12.0)


def _chord(midis, dur=6.0) -> np.ndarray:
    t = np.arange(int(SR * dur), dtype=np.float32) / SR
    y = np.zeros_like(t)
    for m in midis:
        f = _midi(m)
        # основной тон + 1-2 гармоники, чтобы профиль был музыкальным
        y += 0.5 * np.sin(2 * np.pi * f * t)
        y += 0.18 * np.sin(2 * np.pi * 2 * f * t)
    y /= max(1, len(midis))
    return y.astype(np.float32)


C_MAJ = _chord([60, 64, 67])          # до мажор
A_MIN = _chord([57, 60, 64])          # ля минор (относительный)
G_MAJ = _chord([67, 71, 74])          # соль мажор (доминанта)
F_MAJ = _chord([65, 69, 72])          # фа мажор (субдоминанта)
FS_MAJ = _chord([66, 70, 73])         # фа-диез (тритон)
CS_MAJ = _chord([61, 65, 68])         # до-диез (полутон)


def _sc(b, rate=1.0):
    r = compat(chroma(C_MAJ, SR, 0, 6.0), chroma(b, SR, 0, 6.0), rate)
    assert r is not None
    return r


def test_same_key():
    s, ivl = _sc(C_MAJ)
    assert s >= 0.9 and ivl == 0


def test_relative_minor_ok():
    s, _ = _sc(A_MIN)
    assert s >= 0.85


def test_dominant_and_subdominant_ok():
    s1, _ = _sc(G_MAJ)
    s2, _ = _sc(F_MAJ)
    assert s1 >= 0.7 and s2 >= 0.7


def test_tritone_clash():
    s, ivl = _sc(FS_MAJ)
    assert s <= 0.25 and ivl == 6


def test_semitone_clash():
    s, _ = _sc(CS_MAJ)
    assert s <= 0.25


def test_no_transposition_cheat():
    """Тритон не должен «прощаться» максимумом по роллам: он и играет без ролла."""
    s, _ = _sc(FS_MAJ)
    # старая реализация (max по 12 транспозициям) давала бы здесь ~1.0
    assert s < 0.5


def test_rate_shift_compensated():
    # B на октаву выше (rate=2.0) — питч-классы не меняются, вердикт тот же
    s_oct, _ = _sc(FS_MAJ, rate=2.0)
    s_pl, _ = _sc(FS_MAJ, rate=1.0)
    assert abs(s_oct - s_pl) < 1e-9
    # +-полутон питча превращает фа-диез в соль/фа → конфликт снимается
    s_up, _ = _sc(FS_MAJ, rate=2.0 ** (1 / 12))
    assert s_up >= 0.7


def test_short_window_returns_none():
    # окно < 2 секунд — ключ не определяем, решение не принимаем
    assert chroma(C_MAJ, SR, 0, 1.0) is None
    assert compat(None, chroma(C_MAJ, SR, 0, 6.0)) is None
    assert compat(chroma(C_MAJ, SR, 0, 6.0), None) is None
