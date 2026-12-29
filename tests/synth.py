"""Генератор синтетического тестового трека с известной разметкой.

Структура: intro 8 / verse 16 / chorus 16 / break 8 / chorus 16 / outro 8 тактов.
124 BPM, A minor (8A). Kick на 1 и 3 (на 1 акцент), снейр на 2 и 4.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import soundfile as sf

SR = 44100
BPM = 124.0
BEAT = 60.0 / BPM
BAR = 4.0 * BEAT
START = 0.25

SECTIONS = [
    ("intro", 8), ("verse", 16), ("chorus", 16),
    ("break", 8), ("chorus", 16), ("outro", 8),
]

CHORDS = {
    "Am": (110.00, [220.00, 261.63, 329.63]),
    "F":  (87.31,  [174.61, 220.00, 261.63]),
    "C":  (130.81, [261.63, 329.63, 392.00]),
    # E-dur с G# — классический поп-оборот Am-F-C-E, снимает неоднозначность
    # относительного до-мажора и делает тональность ля-минор однозначной
    "E":  (82.41,  [164.81, 207.65, 246.94]),
}
PROG = ["Am", "F", "C", "E"]

PAD_AMP = {"intro": 0.22, "verse": 0.16, "chorus": 0.20,
           "break": 0.10, "outro": 0.16}


def kick() -> np.ndarray:
    n = int(0.22 * SR)
    t = np.arange(n) / SR
    f = 150.0 * np.exp(-t * 28.0) + 48.0
    ph = 2.0 * np.pi * np.cumsum(f) / SR
    return (np.sin(ph) * np.exp(-t * 16.0)).astype(np.float32)


def snare(rng) -> np.ndarray:
    n = int(0.18 * SR)
    t = np.arange(n) / SR
    noise = rng.standard_normal(n)
    body = np.sin(2.0 * np.pi * 185.0 * t) * np.exp(-t * 30.0)
    return (0.55 * noise * np.exp(-t * 40.0) + 0.7 * body).astype(np.float32)


def hat(rng) -> np.ndarray:
    n = int(0.045 * SR)
    t = np.arange(n) / SR
    noise = np.diff(rng.standard_normal(n), prepend=0.0)
    return (noise * np.exp(-t * 120.0) * 0.35).astype(np.float32)


def tone(freq: float, dur: float, harm=(1.0, 0.35, 0.15)) -> np.ndarray:
    n = max(1, int(dur * SR))
    t = np.arange(n) / SR
    w = np.zeros(n, dtype=np.float64)
    for i, a in enumerate(harm):
        w += a * np.sin(2.0 * np.pi * freq * (i + 1) * t)
    w /= sum(harm)
    env = np.minimum(1.0, t / 0.01) * np.minimum(1.0, (dur - t) / 0.02)
    return (w * np.clip(env, 0.0, 1.0)).astype(np.float32)


def add(buf: np.ndarray, sig: np.ndarray, at: float) -> None:
    i = int(at * SR)
    if i >= buf.size or i < 0:
        return
    n = min(sig.size, buf.size - i)
    buf[i:i + n] += sig[:n]


def build(path: Path) -> dict:
    rng = np.random.default_rng(1234)
    total_bars = sum(b for _, b in SECTIONS)
    total_beats = total_bars * 4
    dur = START + total_beats * BEAT + 1.5
    buf = np.zeros(int(dur * SR), dtype=np.float32)

    k_sig, s_sig = kick(), snare(rng)
    h_sigs = [hat(rng) for _ in range(4)]

    beat_i = 0
    outro_start_time = None
    for name, nbars in SECTIONS:
        if name == "outro":
            outro_start_time = START + beat_i * BEAT
        for b in range(nbars):
            bar_start = START + beat_i * BEAT
            root, triad = CHORDS[PROG[b % 4]]

            for f in triad:
                add(buf, tone(f, BAR * 0.95) * PAD_AMP[name], bar_start)

            for k in range(4):
                tb = bar_start + k * BEAT
                if name in ("verse", "chorus"):
                    if k in (0, 2):
                        add(buf, k_sig * (1.0 if k == 0 else 0.62), tb)
                    if k in (1, 3):
                        add(buf, s_sig * 0.8, tb)
                if name != "break":
                    amp = 0.7 if name == "chorus" else 0.45
                    for h in (0.0, 0.5):
                        add(buf, h_sigs[(b * 4 + k + int(h * 2)) % 4] * amp, tb + h * BEAT)
                if name in ("verse", "chorus"):
                    for e in range(2):
                        add(buf, tone(root, BEAT * 0.42, harm=(1.0, 0.5, 0.25)) * 0.5,
                            tb + e * 0.5 * BEAT)
            if name == "chorus":
                melody = [440.00, 523.25, 493.88, 392.00]
                for k in range(4):
                    add(buf, tone(melody[k], BEAT * 0.8, harm=(1.0, 0.3, 0.08)) * 0.3,
                        bar_start + k * BEAT)

            beat_i += 4

    if outro_start_time is not None:
        i0 = int(outro_start_time * SR)
        ramp = np.linspace(1.0, 0.0, buf.size - i0, dtype=np.float32)
        buf[i0:] *= ramp

    buf /= max(1e-9, float(np.max(np.abs(buf))) / 0.89)
    stereo = np.stack([buf, buf * 0.985], axis=1)
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), stereo, SR)

    return {
        "bpm": BPM,
        "key_name": "A minor",
        "camelot": "8A",
        "offset": START,
        "n_bars": total_bars,
        "duration": dur,
        "sections": [{"label": n, "bars": b} for n, b in SECTIONS],
    }


if __name__ == "__main__":
    out = Path(__file__).parent / "_synth_124_Am.wav"
    gt = build(out)
    print(f"написал {out}")
    print(gt)
