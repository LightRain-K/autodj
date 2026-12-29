# -*- coding: utf-8 -*-
"""Wave 1 audio regressions: FX reset, echo decay, equal-power, NaN, timing."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from autodj.align_fix import fix_timing  # noqa: E402
from autodj.desktop.engine import BLOCK, LIMIT_CEILING, Mixer, load_audio  # noqa: E402
from autodj.live import schedule_anchor_transition, schedule_transition  # noqa: E402


def _tone(freq, sec, sr, amp=0.2):
    t = np.arange(int(sec * sr), dtype=np.float32) / sr
    return np.stack([np.sin(2 * np.pi * freq * t) * amp,
                     np.sin(2 * np.pi * freq * t) * amp], axis=1).astype(np.float32)


def _run(m, seconds):
    sr = m.sr
    buf = np.zeros((BLOCK, 2), dtype=np.float32)
    out = []
    n = int(seconds * sr / BLOCK) + 1
    for _ in range(n):
        m.callback(buf, BLOCK, None, None)
        out.append(buf.copy())
    return np.concatenate(out)


def test_fx_reset_on_set_buffer_cancel_deck_seek_and_cancel_pending():
    m = Mixer(sr=8000)
    m.A.set_buffer(_tone(220, 4.0, m.sr), {"bpm": 120})
    m.A.filter = 0.9
    m.A.eq = [-12.0, 5.0, -3.0]
    m.A.echo_mix = 0.6
    m.A.dirty = True
    m.cancel_deck("A")
    assert m.A.filter == 0.0 and m.A.eq == [0.0, 0.0, 0.0]
    assert m.A.echo_mix == 0.0 and m.A.echo_fb == 0.45
    # после seek эффекты не залипают
    m.A.filter = 0.8
    m.A.echo_mix = 0.5
    m.A.seek(1.0)
    assert m.A.filter == 0.0 and m.A.echo_mix == 0.0
    # cancel_pending отменяет запланированный переход и чистит FX
    m.A.filter = 0.7
    m.A.echo_mix = 0.4
    m.schedule_fade(5.0, 1.0, 2.0)
    m.schedule_echo("A", 1.0, 1.0, 0.0, 0.6)
    assert m.cancel_pending() is True
    assert m.A.filter == 0.0 and m.A.echo_mix == 0.0
    assert not m.fade_active()


def test_echo_does_not_stick_after_echo_transition():
    m = Mixer(sr=8000)
    a = _tone(220, 30.0, m.sr)
    b = _tone(440, 30.0, m.sr)
    m.A.set_buffer(a, {"bpm": 120})
    m.B.set_buffer(b, {"bpm": 120})
    m.A.playing = True
    m.xfade = 0.0
    m.A.pos = 2.0 * m.sr
    recipe = schedule_anchor_transition(
        m, {"bpm": 120}, {"bpm": 120},
        {"point": 2.5, "start_b": 2.0, "bars": 4,
         "archetype": "echo_drop_cut"},
        which="A", at_seconds=0.1)
    assert recipe and recipe["archetype"] == "echo_drop_cut"
    fade = float(recipe["fade"])
    seen_echo = 0.0
    for _ in range(int((fade + 1.2) * m.sr / BLOCK) + 2):
        m.callback(np.zeros((BLOCK, 2), np.float32), BLOCK, None, None)
        seen_echo = max(seen_echo, float(m.A.echo_mix))
    assert seen_echo > 0.1, "echo never engaged"
    assert m.A.echo_mix < 0.02, f"echo stuck at {m.A.echo_mix}"
    # перезагрузка деки тоже не сохраняет эхо
    m.cancel_deck("A")
    m.A.set_buffer(a, {"bpm": 120})
    assert m.A.echo_mix == 0.0


def test_crossfade_gains_equal_power():
    m = Mixer(sr=8000)
    for x in (0.25, 0.5, 0.75):
        m.xfade = x
        ga, gb = m.gains()
        assert ga * ga + gb * gb == pytest.approx(1.0, abs=1e-6)
    m.xfade = 0.5
    ga, gb = m.gains()
    assert ga == pytest.approx(0.7071, abs=1e-3)
    assert gb == pytest.approx(0.7071, abs=1e-3)


def test_nan_inf_audio_sanitized(tmp_path):
    import soundfile as sf

    sr = 8000
    y = _tone(440, 1.0, sr, 0.2)
    y[100, 0] = np.nan
    y[200, 1] = np.inf
    p = tmp_path / "bad_float.wav"
    sf.write(str(p), y, sr, subtype="FLOAT")
    loaded = load_audio(str(p), sr=sr)
    assert np.all(np.isfinite(loaded))
    m = Mixer(sr=sr)
    m.A.set_buffer(loaded, {"bpm": 120})
    m.A.playing = True
    out = _run(m, 0.3)
    assert np.all(np.isfinite(out))
    # прямой буфер с NaN/Inf тоже не отравляет движок
    m.B.set_buffer(np.full((sr, 2), np.nan, np.float32), {"bpm": 120})
    assert np.all(np.isfinite(m.B.buf))
    assert m.B.norm_gain <= 50.0 + 1e-6


def test_near_silent_noise_not_amplified():
    m = Mixer(sr=8000)
    rng = np.random.default_rng(0)
    noise = (rng.standard_normal((m.sr * 2, 2)) * 5e-7).astype(np.float32)
    m.A.set_buffer(noise, {"bpm": 120})
    assert m.A.norm_gain <= 50.0 + 1e-6
    m.A.playing = True
    out = _run(m, 0.5)
    rms = float(np.sqrt(np.mean(out ** 2)))
    assert rms < 1e-3, f"near-silence amplified to {rms}"


def test_pending_start_ignores_stale_st_on():
    sr = 8000
    m = Mixer(sr=sr)
    t = np.arange(int(4.0 * sr), dtype=np.float32) / sr
    y = np.where(t < 2.0, 0.2 * np.sin(2 * np.pi * 220 * t),
                 0.2 * np.sin(2 * np.pi * 880 * t))
    m.B.set_buffer(np.stack([y, y], axis=1).astype(np.float32), {"bpm": 120})
    m.B._st_on = True          # как будто осталось от прошлой keylock-игры
    m.B.rate = 1.03
    m.schedule_start("B", 0.0, 2.0, 1.03)
    m.schedule_fade(0.0, 1.0, 0.5)
    _run(m, 0.3)
    assert m.B.playing
    assert m.B.pos / sr > 2.15, f"stale keylock played from {m.B.pos / sr:.2f}s"
    assert m.B.rate == pytest.approx(1.03)


def test_fix_timing_rate_a_keeps_bar_grid():
    fixed = fix_timing({"bpm": 120, "grid_offset": 0.0},
                       {"bpm": 120, "grid_offset": 0.0, "duration": 200.0},
                       point=31.3, start_b=10.0, at_seconds=0.5,
                       bpm_a=124.8, bpm_b=120.0, rate_a=1.04, now=0.0)
    # точка должна попасть на такт трека (2.0 с при 120 BPM)
    assert abs(fixed["point"] / 2.0 - round(fixed["point"] / 2.0)) < 0.01
    assert fixed["point"] == pytest.approx(32.0, abs=0.02)


def test_schedule_transition_clamps_pos_b_and_fade_to_b():
    sr = 8000
    m = Mixer(sr=sr)
    m.A.set_buffer(_tone(220, 40.0, sr), {"bpm": 128})
    m.B.set_buffer(_tone(440, 20.0, sr), {"bpm": 128})
    m.A.playing = True
    m.xfade = 0.0
    b_meta = {"bpm": 128, "duration": 20.0, "mix_in": 18.5,
              "grid_offset": 0.0}
    rec = schedule_transition(
        m, {"bpm": 128, "duration": 40.0}, b_meta,
        point=20.0, at_seconds=0.2, xfade_bars=8, which="A",
        entry="mix_in+8")
    assert rec
    assert rec["pos_b"] <= 20.0 - rec["fade"] - 1.0
    rem_b = (20.0 - rec["pos_b"]) / max(0.01, rec["rate_b"])
    assert rec["fade"] <= max(0.2, rem_b * 0.95) + 1e-6
    assert rem_b >= rec["fade"] + 1.0
    out = _run(m, float(rec["fade"]) + 0.8)
    assert m.B.playing
    # после фейда не полная тишина
    tail = out[-int(0.4 * sr):]
    assert float(np.sqrt(np.mean(tail ** 2))) > 0.01


def test_anchor_fallback_near_end_does_not_cut_a_early():
    sr = 8000
    m = Mixer(sr=sr)
    m.A.set_buffer(_tone(220, 60.0, sr, 0.25), {"bpm": 128})
    m.B.set_buffer(_tone(440, 60.0, sr, 0.25), {"bpm": 128})
    m.A.playing = True
    m.xfade = 0.0
    m.A.pos = 57.0 * sr
    rec = schedule_anchor_transition(
        m, {"bpm": 128, "duration": 60.0}, {"bpm": 128, "duration": 60.0},
        {"point": 45.0, "start_b": 12.5, "bars": 4},   # устаревший joint
        which="A", at_seconds=m.samples / sr + 0.4)
    assert rec
    assert rec["fade"] <= (60.0 - 57.0) * 0.95 + 1e-6
    assert rec["point"] >= 57.0
    _run(m, float(rec["fade"]) + 0.8)
    assert m.B.playing and not m.A.playing
    # уровень B после перехода не провален
    out = _run(m, 0.3)
    assert float(np.sqrt(np.mean(out ** 2))) > 0.02
    assert float(np.max(np.abs(out))) <= LIMIT_CEILING + 1e-3
