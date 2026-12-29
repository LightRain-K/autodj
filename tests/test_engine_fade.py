"""Регрессия: AUTO-переход в реальном движке не теряет звук.

Проверяем не вызовы планировщика, а сам аудио-выход callback():
A слышно до перехода, B реально появляется, A уходит, провала нет,
каналы A/B остаются 1.0, кроссфейдер доезжает до целевой деки.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from autodj.desktop.engine import Mixer  # noqa: E402
from autodj.live import schedule_anchor_transition  # noqa: E402

SR = 44100
BLOCK = 2048
TONE_A = 220.0
TONE_B = 330.0


def _tone(freq: float, seconds: float = 12.0) -> np.ndarray:
    t = np.arange(int(SR * seconds), dtype=np.float32) / SR
    y = 0.25 * np.sin(2.0 * np.pi * freq * t)
    return np.ascontiguousarray(np.stack([y, y], axis=1), np.float32)


def _tone_energy(chunk: np.ndarray, freq: float) -> float:
    mono = chunk.mean(axis=1)
    spec = np.abs(np.fft.rfft(mono * np.hanning(mono.size)))
    freqs = np.fft.rfftfreq(mono.size, 1.0 / SR)
    band = (freqs > freq - 25.0) & (freqs < freq + 25.0)
    return float(spec[band].max()) if band.any() else 0.0


def _run_transition(which: str) -> dict:
    m = Mixer(sr=SR, blocksize=BLOCK)
    m.A.buf = _tone(TONE_A)
    m.A.n = m.A.buf.shape[0]
    m.A.playing = which == "A"
    m.A.pos = 0.0
    m.B.buf = _tone(TONE_B)
    m.B.n = m.B.buf.shape[0]
    m.B.playing = which == "B"
    m.B.pos = 0.0
    m.xfade = 0.0 if which == "A" else 1.0
    joint = {"point": 1.0, "start_b": 0.0, "bars": 4,
             "archetype": "smooth_bass_swap", "vocal": 0.1}
    info = schedule_anchor_transition(
        m, {"bpm": 128.0}, {"bpm": 128.0}, joint, which=which,
        at_seconds=1.0)
    fade = float(info.get("fade") or 0.0)
    assert fade > 0.5, info
    total = 1.0 + fade + 2.0
    out, ea, eb = [], [], []
    for _ in range(int(total * SR / BLOCK) + 1):
        buf = np.zeros((BLOCK, 2), dtype=np.float32)
        m.callback(buf, BLOCK, None, None)
        out.append(buf.copy())
        ea.append(_tone_energy(buf, TONE_A))
        eb.append(_tone_energy(buf, TONE_B))
    return {
        "mixer": m, "fade": fade, "info": info,
        "audio": np.concatenate(out), "ea": np.array(ea), "eb": np.array(eb),
        "block_s": BLOCK / SR,
    }


def _check(which: str) -> None:
    r = _run_transition(which)
    m = r["mixer"]
    ea, eb = r["ea"], r["eb"]
    sec = r["block_s"]
    pre = ea[:int(0.8 / sec)].mean() + eb[:int(0.8 / sec)].mean()
    assert pre > 1.0, "до перехода тишина"
    other_before = eb[:int(0.8 / sec)].mean() if which == "A" else \
        ea[:int(0.8 / sec)].mean()
    assert other_before < 0.25 * pre, "вторая дека звучит до перехода"

    start = int(1.0 / sec) + 1
    end = int((1.0 + r["fade"]) / sec) - 1
    new = eb[start:end + 1] if which == "A" else ea[start:end + 1]
    old = ea[start:end + 1] if which == "A" else eb[start:end + 1]
    assert new.mean() > 0.15 * pre, "новая дека не появилась"
    assert new[-3:].mean() > 0.7 * pre, "новая дека не доехала до полного уровня"
    assert new[-3:].mean() > 4 * old[-3:].mean(), "уходящая дека не ушла"
    # equal-power держит уходящую деку громкой до поздней фазы:
    # сравниваем на 85% перехода, а не по среднему
    k85 = max(1, int(0.85 * new.size)) - 1
    assert new[k85] > old[k85], "на поздней фазе новая дека не громче"
    tail = eb[-int(0.5 / sec):] if which == "A" else ea[-int(0.5 / sec):]
    gone = ea[-int(0.5 / sec):] if which == "A" else eb[-int(0.5 / sec):]
    assert tail.mean() > 10 * gone.mean(), "после перехода звучит не та дека"

    rms = np.sqrt(np.mean(r["audio"] ** 2, axis=1))
    win = max(1, int(0.25 * SR))
    k = rms.size // win
    if k >= 3:
        env = rms[:k * win].reshape(k, win).mean(axis=1)
        peak = float(env.max())
        assert env.min() > 0.25 * peak, f"провал в переходе: {env.min():.4f}"

    assert abs(m.A.channel - 1.0) < 1e-6 and abs(m.B.channel - 1.0) < 1e-6, \
        "переход не должен трогать каналы A/B"
    assert m.xfade == (1.0 if which == "A" else 0.0), m.xfade
    assert np.all(np.isfinite(r["audio"]))
    assert float(np.max(np.abs(r["audio"]))) <= 1.0


def test_anchor_from_a() -> None:
    _check("A")


def test_anchor_from_b() -> None:
    _check("B")


def test_rate_ramp_returns_to_original() -> None:
    """Подгонка темпа не должна накапливаться: дека возвращается к 1.0."""
    m = Mixer(sr=SR, blocksize=BLOCK)
    m.A.buf = _tone(TONE_A)
    m.A.n = m.A.buf.shape[0]
    m.A.playing = True
    m.A.rate = 1.04
    m.schedule_rate("A", 0.5, 2.0, 1.04, 1.0)
    for _ in range(int(4.0 * SR / BLOCK)):
        buf = np.zeros((BLOCK, 2), dtype=np.float32)
        m.callback(buf, BLOCK, None, None)
    assert abs(m.A.rate - 1.0) < 1e-3, m.A.rate
    assert np.all(np.isfinite(buf))


def test_cancel_deck_drops_scheduled_rate() -> None:
    """При загрузке нового трека старые рэмпы скорости не должны срабатывать."""
    m = Mixer(sr=SR, blocksize=BLOCK)
    m.A.buf = _tone(TONE_A)
    m.A.n = m.A.buf.shape[0]
    m.A.playing = True
    m.schedule_rate("A", 1.0, 0.5, 1.0, 1.05)
    m.cancel_deck("A")
    for _ in range(int(3.0 * SR / BLOCK)):
        buf = np.zeros((BLOCK, 2), dtype=np.float32)
        m.callback(buf, BLOCK, None, None)
    assert abs(m.A.rate - 1.0) < 1e-6, m.A.rate


def test_clear_ramps_keeps_rate_return() -> None:
    """clear_ramps после перехода не должен отменять возврат темпа."""
    m = Mixer(sr=SR, blocksize=BLOCK)
    m.A.buf = _tone(TONE_A)
    m.A.n = m.A.buf.shape[0]
    m.A.playing = True
    m.A.rate = 1.02
    m.schedule_rate("A", 1.0, 1.0, 1.02, 1.0)
    m.clear_ramps()
    for _ in range(int(3.0 * SR / BLOCK)):
        buf = np.zeros((BLOCK, 2), dtype=np.float32)
        m.callback(buf, BLOCK, None, None)
    assert abs(m.A.rate - 1.0) < 1e-3, m.A.rate
