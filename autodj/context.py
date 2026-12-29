"""Иерархия контекста сета.

- local: последние 30 с (энергия/полосы по кадрам, если передано аудио);
- recent: 2 последних трека полными summary;
- past: 3–8 треков абстрактными 4-мерными токенами;
- set_state: сжатое среднее/дисперсия по 8–32 трекам.

Модуль только собирает токены; модель контекста появится позже.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

N_LOCAL = 30


def energy_arc(pos: float) -> float:
    """Целевая энергия по позиции в сете 0..1."""
    pos = float(np.clip(pos, 0.0, 1.0))
    if pos < 0.2:
        return 0.35 + 0.25 * (pos / 0.2)
    if pos < 0.6:
        return 0.60 + 0.30 * ((pos - 0.2) / 0.4)
    if pos < 0.8:
        return 0.90 - 0.10 * ((pos - 0.6) / 0.2)
    return 0.80 - 0.30 * ((pos - 0.8) / 0.2)


def local_features(y: np.ndarray, sr: int = 44100) -> dict:
    """30-секундный локальный контекст: RMS/полосы по 1 с."""
    y = np.asarray(y, np.float32)[-int(N_LOCAL * sr):]
    win = int(sr)
    feats = []
    for i in range(0, len(y) - win + 1, win):
        seg = y[i:i + win]
        rms = float(np.sqrt(np.mean(seg ** 2)))
        spec = np.abs(np.fft.rfft(seg * np.hanning(len(seg))))
        f = np.fft.rfftfreq(len(seg), 1 / sr)
        lo = float(spec[(f < 200)].mean())
        mid = float(spec[(f >= 200) & (f < 2000)].mean())
        hi = float(spec[(f >= 2000)].mean())
        feats.append([rms, lo, mid, hi])
    return {"frames": feats, "seconds": len(feats)}


def track_token(entry: dict) -> np.ndarray:
    """Полный summary одного трека."""
    return np.array([
        float(entry.get("bpm") or 0) / 200.0,
        float(np.log1p(float(entry.get("duration") or 0))),
        float(entry.get("energy") or 0),
        float(entry.get("vocal") or 0) * 10.0,
        float(entry.get("centroid") or 0),
        float(entry.get("flux") or 0) * 10.0,
        float(entry.get("has_stems") or 0),
    ], np.float32)


def phrase_token(entry: dict) -> np.ndarray:
    """Абстрактный токен для 3–8 треков назад."""
    return np.array([
        float(entry.get("bpm") or 0) / 200.0,
        float(entry.get("energy") or 0),
        float(entry.get("vocal") or 0) * 10.0,
        float(entry.get("has_stems") or 0),
    ], np.float32)


class SetContext:
    def __init__(self, index_path="data/track_index.json"):
        self.index = json.loads(Path(index_path).read_text(
            encoding="utf-8"))

    def compose(self, history: list[str],
                local_audio: np.ndarray | None = None,
                sr: int = 44100) -> dict:
        hist = [t for t in history if t in self.index]
        recent_ids = hist[-2:]
        past_ids = hist[-8:-2]
        state_ids = hist[-32:]
        tokens = []
        if local_audio is not None:
            lf = local_features(local_audio, sr)
            tokens.append({"kind": "local", "n": lf["seconds"],
                           "frames": lf["frames"]})
        for tid in recent_ids:
            tokens.append({"kind": "recent", "id": tid,
                           "vec": track_token(self.index[tid]).tolist()})
        for tid in past_ids:
            tokens.append({"kind": "past", "id": tid,
                           "vec": phrase_token(self.index[tid]).tolist()})
        if state_ids:
            vs = np.stack([phrase_token(self.index[t]) for t in state_ids])
            tokens.append({"kind": "set_state",
                           "mean": vs.mean(0).round(4).tolist(),
                           "std": vs.std(0).round(4).tolist(),
                           "n": len(state_ids)})
        return {"tokens": tokens,
                "counts": {"recent": len(recent_ids), "past": len(past_ids),
                           "state": len(state_ids)}}
