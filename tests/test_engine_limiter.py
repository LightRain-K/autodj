# -*- coding: utf-8 -*-
"""Защита мастер-цепи: лимитер не пропускает клиппинг даже на резком транзиенте."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from autodj.desktop.engine import BLOCK, LIMIT_CEILING, Mixer  # noqa: E402


def _render(m: Mixer, blocks: int) -> list[np.ndarray]:
    out = []
    for _ in range(blocks):
        buf = np.zeros((BLOCK, 2), dtype=np.float32)
        m.callback(buf, BLOCK, None, None)
        out.append(buf.copy())
    return out


def test_limiter_never_exceeds_ceiling_on_hot_signal():
    m = Mixer()
    m.master = 20.0
    y = np.full((m.sr * 3, 2), 0.35, dtype=np.float32)
    m.A.set_buffer(y, {"bpm": 120})
    m.A.playing = True
    mx = 0.0
    peak_seen = 0.0
    for buf in _render(m, 40):
        assert np.all(np.isfinite(buf))
        mx = max(mx, float(np.max(np.abs(buf))))
        peak_seen = max(peak_seen, float(m.peak))
    assert mx <= LIMIT_CEILING + 1e-4, f"limiter let through {mx:.4f}"
    assert m._lim < 0.999, "limiter did not engage"
    assert m.limiter_hits > 0, "limiter counter did not see hot pre-limiter peak"
    assert m.clip == 0, "output should not actually clip with limiter"
    assert peak_seen > 0.1


def test_limiter_catches_abrupt_transient_inside_block():
    # тихий старт, затем резкий скачок: рампа не должна пропустить первые сэмплы
    m = Mixer()
    m.master = 20.0
    y = np.concatenate([
        np.full((m.sr // 4, 2), 0.01, dtype=np.float32),
        np.full((m.sr // 2, 2), 0.45, dtype=np.float32),
    ])
    m.A.set_buffer(y, {"bpm": 120})
    m.A.playing = True
    for buf in _render(m, 35):
        assert np.all(np.isfinite(buf))
        assert float(np.max(np.abs(buf))) <= LIMIT_CEILING + 1e-4
    assert m.limiter_hits > 0
    assert m.clip == 0


def test_normal_signal_not_limited():
    m = Mixer()
    m.master = 0.9
    m.A.set_buffer(np.full((m.sr, 2), 0.2, dtype=np.float32), {"bpm": 120})
    m.A.playing = True
    bufs = _render(m, 20)
    mx = max(float(np.max(np.abs(b))) for b in bufs)
    assert mx < LIMIT_CEILING and mx > 0.02
    assert m.clip == 0
