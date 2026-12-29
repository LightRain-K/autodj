"""Тайминг перехода по фразам: вокал + низ/верх/onset + сетка.

Не требует нового demucs: использует готовые `vocals.npz` и `bands.npz`.
Отвечает на вопросы, которых не было в старых признаках:

- кончился ли вокал A к точке ухода;
- входит ли бочка/низ B сразу после входа;
- попадает ли уход/вход в 16-тактовую фразу;
- overlapping bass/vocal в момент наложения.
"""
from __future__ import annotations

import json
from pathlib import Path

from .bands import BandIndex
from .vocals import VocalIndex


def _bar(meta: dict) -> float:
    try:
        bpm = float(meta.get("bpm") or 120.0)
    except (TypeError, ValueError):
        bpm = 120.0
    return 4.0 * 60.0 / max(1.0, bpm)


def _offset(meta: dict) -> float:
    try:
        return float(meta.get("grid_offset") or meta.get("offset") or 0.0)
    except (TypeError, ValueError):
        return 0.0


def phrase_closeness(t: float, offset: float, bar: float,
                     bars: int = 16) -> float:
    """1.0 — ровно на границе фразы, 0.0 — дальше двух тактов от неё."""
    step = max(0.1, bars * bar)
    phase = (float(t) - offset) % step
    dist = min(phase, step - phase)
    return max(0.0, 1.0 - dist / (2.0 * bar))


def entry_start(b: dict, recipe: dict | None) -> float:
    """Секунда входа B с учётом entry (+4/+8/+16/drop/секция)."""
    recipe = recipe or {}
    try:
        mix_in = float(b.get("mix_in") or 0.0)
    except (TypeError, ValueError):
        mix_in = 0.0
    entry = str(recipe.get("entry") or recipe.get("start") or "mix_in")
    bar = _bar(b)
    if entry == "mix_in+4":
        return mix_in + 4.0 * bar
    if entry == "mix_in+8":
        return mix_in + 8.0 * bar
    if entry == "mix_in+16":
        return mix_in + 16.0 * bar
    if entry in ("drop", "high", "breakdown", "outro"):
        try:
            sections = json.loads(b.get("sections_json") or "[]")
        except Exception:
            sections = []
        want = "drop" if entry == "drop" else entry
        for s in sections:
            if str(s.get("label") or "") == want:
                try:
                    return float(s.get("start") or 0.0)
                except (TypeError, ValueError):
                    break
        try:
            drop = float(b.get("drop_at") or 0.0)
        except (TypeError, ValueError):
            drop = 0.0
        return drop if drop > 0.0 else mix_in
    return mix_in


class TimingIndex:
    def __init__(self, vocals_path: str | Path = "vocals.npz",
                 bands_path: str | Path = "bands.npz"):
        self.voc = None
        self.bands = None
        if Path(vocals_path).exists():
            try:
                self.voc = VocalIndex(vocals_path)
            except Exception:
                self.voc = None
        if Path(bands_path).exists():
            try:
                self.bands = BandIndex(bands_path)
            except Exception:
                self.bands = None

    def _mean(self, path: str, t0: float, t1: float, which: str) -> float:
        if t1 <= t0:
            return 0.0
        if which == "vocal" and self.voc is not None:
            return self.voc.mean(path, t0, t1)
        if self.bands is not None:
            arr = {"low": self.bands.low, "high": self.bands.high,
                   "flux": self.bands.flux}.get(which)
            if arr is not None:
                return self.bands.mean(path, arr, t0, t1)
        return 0.0

    def features(self, a: dict, b: dict, point: float,
                 start_b: float) -> dict:
        a_path = str(a.get("path") or "")
        b_path = str(b.get("path") or "")
        bar_a = _bar(a)
        bar_b = _bar(b)
        try:
            mix_in = float(b.get("mix_in") or 0.0)
        except (TypeError, ValueError):
            mix_in = 0.0
        point = float(point)
        start_b = float(start_b)

        a0 = max(0.0, point - 2.0 * bar_a)
        a_vocal = self._mean(a_path, a0, point, "vocal")
        a_low = self._mean(a_path, a0, point, "low")
        a_high = self._mean(a_path, a0, point, "high")
        a_flux = self._mean(a_path, a0, point, "flux")

        b0 = start_b
        b1 = start_b + 4.0 * bar_b
        b_vocal = self._mean(b_path, b0, b1, "vocal")
        b_low = self._mean(b_path, b0, start_b + 2.0 * bar_b, "low")
        b_high = self._mean(b_path, b0, start_b + 2.0 * bar_b, "high")
        b_flux = self._mean(b_path, b0, start_b + 2.0 * bar_b, "flux")
        before = self._mean(b_path, mix_in, max(mix_in, start_b), "low")
        b_entry_bars = (start_b - mix_in) / bar_b if bar_b > 0 else 0.0

        return {
            "a_vocal_tail": a_vocal,
            "a_low_tail": a_low,
            "a_high_tail": a_high,
            "a_flux_tail": a_flux,
            "b_vocal_start": b_vocal,
            "b_low_start": b_low,
            "b_high_start": b_high,
            "b_flux_start": b_flux,
            "b_kick_rise": b_low - before,
            "b_entry_bars": min(32.0, max(0.0, b_entry_bars)),
            "bass_overlap": min(a_low, b_low),
            "vocal_overlap_tail": min(a_vocal, b_vocal),
            "a_phrase16": phrase_closeness(point, _offset(a), bar_a),
            "b_phrase16": phrase_closeness(start_b, _offset(b), bar_b),
        }


def section_labels(meta: dict, t: float) -> str:
    try:
        sections = json.loads(meta.get("sections_json") or "[]")
    except Exception:
        sections = []
    for s in sections:
        try:
            if float(s.get("start", 0)) <= t < float(s.get("end", 0)):
                return str(s.get("label") or "")
        except (TypeError, ValueError):
            continue
    return ""
