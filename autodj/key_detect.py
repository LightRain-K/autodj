"""Определение тональности (Krumhansl-Schmuckler) и Camelot-кода."""

from __future__ import annotations

import librosa
import numpy as np

# Профили Крумхансля-Кесслера
MAJOR_PROFILE = np.array(
    [6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88]
)
MINOR_PROFILE = np.array(
    [6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17]
)

NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]

# Camelot: 1A..12A минор, 1B..12B мажор
CAMELOT_MAJOR = ["8B", "3B", "10B", "5B", "12B", "7B",
                 "2B", "9B", "4B", "11B", "6B", "1B"]
CAMELOT_MINOR = ["5A", "12A", "7A", "2A", "9A", "4A",
                 "11A", "6A", "1A", "8A", "3A", "10A"]


def _z(v: np.ndarray) -> np.ndarray:
    s = float(np.std(v))
    return (v - float(np.mean(v))) / s if s > 1e-9 else v


def _chroma(y: np.ndarray, sr: int) -> np.ndarray:
    """Усреднённая хрома на окне из середины трека (тональность там стабильнее)."""
    dur = y.size / sr
    if dur > 120.0:
        start = int(0.15 * y.size)
        y = y[start:start + int(120.0 * sr)]
    chroma = librosa.feature.chroma_cqt(y=y, sr=sr, hop_length=1024)
    return chroma.mean(axis=1)


def detect_key(y: np.ndarray, sr: int) -> dict:
    raw = _chroma(y, sr)
    # «ровная» хрома (шум, стук, речь) — тональности нет, не выдумываем её
    flat = float(np.std(raw) / (float(np.mean(raw)) + 1e-9))
    chroma = _z(raw)

    best = (-np.inf, 0, "major")
    scores: list[float] = []
    for root in range(12):
        for mode, profile in (("major", MAJOR_PROFILE), ("minor", MINOR_PROFILE)):
            score = float(np.dot(chroma, _z(np.roll(profile, root))))
            scores.append(score)
            if score > best[0]:
                best = (score, root, mode)

    score, root, mode = best
    ordered = sorted(scores, reverse=True)
    margin = ordered[0] - ordered[1]
    confidence = float(np.clip(margin / 2.0, 0.0, 1.0))

    # «ровная» хрома бывает только у шума/стука (у танцевальных треков
    # перкуссия тоже поднимает все бины — порог должен быть низким,
    # иначе половина библиотеки потеряет тональность)
    if flat < 0.10:
        return {
            "root": None,
            "mode": None,
            "name": None,
            "camelot": None,
            "confidence": round(confidence, 3),
            "unknown": True,
        }

    camelot = (CAMELOT_MAJOR if mode == "major" else CAMELOT_MINOR)[root]
    return {
        "root": root,
        "mode": mode,
        "name": f"{NOTE_NAMES[root]} {mode}",
        "camelot": camelot,
        "confidence": round(confidence, 3),
        "unknown": False,
    }
