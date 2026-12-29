"""Keylock: при смене темпа тон должен оставаться на месте."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from autodj.desktop.engine import BLOCK, SR, Deck  # noqa: E402


def peak_hz(deck: Deck, blocks: int = 30) -> float:
    outs = []
    for _ in range(blocks):
        b = deck.render(BLOCK)
        if b is not None:
            outs.append(b[:, 0])
    x = np.concatenate(outs)
    spec = np.abs(np.fft.rfft(x))
    freq = np.fft.rfftfreq(len(x), 1 / SR)
    return float(freq[np.argmax(spec)])


def make_tone(hz: float = 440.0, seconds: float = 5.0) -> np.ndarray:
    t = np.arange(int(SR * seconds)) / SR
    y = np.sin(2 * np.pi * hz * t).astype(np.float32) * 0.3
    return np.stack([y, y], axis=1)


def main() -> int:
    tone = make_tone()

    d = Deck()
    d.set_buffer(tone, meta={"bpm": 120})
    d.playing = True
    d.rate = 1.05
    locked = peak_hz(d)

    d2 = Deck()
    d2.set_buffer(tone, meta={"bpm": 120})
    d2.playing = True
    d2.rate = 1.05
    d2.keylock = False
    shifted = peak_hz(d2)

    print(f"keylock: {locked:.1f} Гц (ждём 440)")
    print(f"без keylock: {shifted:.1f} Гц (ждём ~462)")
    assert abs(locked - 440.0) < 6.0, locked
    assert 455.0 < shifted < 470.0, shifted
    print("OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
