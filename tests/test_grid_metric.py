"""Порог `grid_ok`: сетка годится, если удары сидят на долях/восьмых."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from autodj.beats import BeatGrid  # noqa: E402


def grid(bpm: float, stab: float, fit: float, ratio: float) -> BeatGrid:
    return BeatGrid(
        bpm=bpm, offset=0.0,
        beat_times=np.zeros(1), downbeats=np.zeros(1),
        stability_ms=stab, fit_ratio=fit, line_ratio=ratio,
    )


def test_dance_track_is_rhythmic():
    assert grid(124.0, 6.0, 0.92, 4.0).rhythmic


def test_dense_poptrack_on_eighths_is_rhythmic():
    # бочка на каждой восьмой: дрожание ~7 мс, половина ударов между долями
    assert grid(115.0, 7.0, 0.70, 2.5).rhythmic


def test_ambient_is_not_rhythmic():
    # ровного бита нет: удары размазаны по всей доле
    assert not grid(110.0, 90.0, 0.30, 1.0).rhythmic


def test_inverted_phase_is_not_rhythmic():
    # сетка перевёрнута на полдоли: между линиями энергии больше
    assert not grid(128.0, 4.0, 0.95, 0.4).rhythmic


def test_strong_phase_contrast_saves_sparse_bass():
    # удары трекера размазаны, но бочка чётко стоит на линии (контраст 6×)
    assert grid(93.0, 120.0, 0.30, 6.0).rhythmic


def test_sparse_bass_lattice_saves_track():
    # трекер стоит на синкопе (fit 0.3), а низкие удары — ровно на сетке
    g = grid(120.0, 80.0, 0.30, 1.5)
    g.fit_bass, g.stab_bass = 0.80, 12.0
    assert g.rhythmic


def test_weak_everything_is_not_rhythmic():
    # ни плотной решётки, ни контраста фазы
    assert not grid(110.0, 80.0, 0.35, 1.2).rhythmic


def test_tempo_drift_is_not_rhythmic():
    g = grid(124.0, 6.0, 0.9, 3.0)
    g.tempo_err = 0.05
    assert not g.rhythmic


def test_out_of_range_tempo_is_not_rhythmic():
    assert not grid(205.0, 2.0, 1.0, 5.0).rhythmic
    assert not grid(65.0, 2.0, 1.0, 5.0).rhythmic


def test_stability_scale_with_tempo():
    # 40 мс — это 8% доли на 120 BPM (проходит), но 20% на 60 BPM (нет:
    # там такой сдвиг = больше 60 мс-потолка не нужен, проверяем долю)
    assert grid(120.0, 40.0, 0.8, 3.0).rhythmic
    assert not grid(70.0, 80.0, 0.8, 3.0).rhythmic
