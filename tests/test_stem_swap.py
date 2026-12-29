"""Стем-режим движка: вокалы A и B не должны звучать одновременно."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from autodj.desktop.engine import Mixer  # noqa: E402
from autodj.live import schedule_anchor_transition  # noqa: E402

SR = 44100
BLOCK = 2048
A_VOC, A_INS = 440.0, 220.0
B_VOC, B_INS = 660.0, 330.0


def _tone(freq: float, sec: float = 14.0, amp: float = 0.12):
    t = np.arange(int(SR * sec), dtype=np.float32) / SR
    y = amp * np.sin(2 * np.pi * freq * t)
    return np.ascontiguousarray(np.stack([y, y], axis=1), np.float32)


def _energy(chunk: np.ndarray, freq: float) -> float:
    mono = chunk.mean(axis=1)
    spec = np.abs(np.fft.rfft(mono * np.hanning(mono.size)))
    fr = np.fft.rfftfreq(mono.size, 1 / SR)
    band = (fr > freq - 20) & (fr < freq + 20)
    return float(spec[band].max()) if band.any() else 0.0


def test_vocal_swap_no_overlap() -> None:
    m = Mixer(sr=SR, blocksize=BLOCK)
    m.A.buf = _tone(A_VOC) + _tone(A_INS)
    m.A.n = m.A.buf.shape[0]
    m.A.set_stems(_tone(A_VOC), _tone(A_INS))
    m.A.playing = True
    m.B.buf = _tone(B_VOC) + _tone(B_INS)
    m.B.n = m.B.buf.shape[0]
    m.B.set_stems(_tone(B_VOC), _tone(B_INS))
    m.xfade = 0.0
    joint = {"point": 3.0, "start_b": 3.0, "bars": 4,
             "archetype": "smooth_bass_swap", "vocal_swap": True}
    info = schedule_anchor_transition(m, {"bpm": 128}, {"bpm": 128},
                                      joint, which="A", at_seconds=3.0)
    assert info.get("vocal_swap") is True
    fade = float(info["fade"])
    total = 3.0 + fade + 1.0
    ea, eb = [], []
    for _ in range(int(total * SR / BLOCK)):
        buf = np.zeros((BLOCK, 2), np.float32)
        m.callback(buf, BLOCK, None, None)
        ea.append(_energy(buf, A_VOC))
        eb.append(_energy(buf, B_VOC))
    ea, eb = np.array(ea), np.array(eb)
    n = len(ea)
    q = int(n * 0.75)
    # на хвосте перехода вокал A уже ушёл, вокал B звучит
    assert ea[q:].mean() < 0.15 * ea[:10].mean(), (ea[q:].mean(), ea[:10].mean())
    # максимум одновременного вокала в середине заметно ниже, чем у обоих сразу
    mid = slice(int(n * 0.35), int(n * 0.65))
    both = (ea[mid] * eb[mid])
    assert both.max() < 0.5 * (ea[:10].mean() * eb[-10:].mean()), both.max()
