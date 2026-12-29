"""Доступ к символьному prior'у переходов (data/symbolic_prior.json).

Модуль маленький и безопасный: если файла нет — возвращает None,
планировщик работает как раньше.
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

PATHS = (Path("data/symbolic_prior.json"),
         Path(__file__).resolve().parents[1] / "data" / "symbolic_prior.json")


@lru_cache(maxsize=1)
def load() -> dict | None:
    for p in PATHS:
        if p.exists():
            try:
                return json.loads(p.read_text(encoding="utf-8"))
            except Exception:  # noqa: BLE001
                return None
    return None


def _pick(bpm: float, genre: str | None) -> dict | None:
    d = load()
    if not d:
        return None
    if genre:
        g = str(genre).split("(")[0].strip()
        if g in d.get("genre", {}):
            return d["genre"][g]
    bucket = str(int(float(bpm) // 8) * 8)
    return d.get("bpm", {}).get(bucket) or d.get("global")


def bars_hint(bpm: float, genre: str | None = None) -> int | None:
    """Медиана длины перехода в тактах, если данных достаточно."""
    r = _pick(bpm, genre)
    try:
        v = r["bars"]["p50"]
    except (TypeError, KeyError):
        return None
    if not v or v <= 0:
        return None
    return max(2, int(round(float(v))))


def entry_hint(bpm: float, genre: str | None = None) -> float | None:
    r = _pick(bpm, genre)
    try:
        return float(r["entry_frac"]["p50"])
    except (TypeError, KeyError):
        return None


def exit_hint(bpm: float, genre: str | None = None) -> float | None:
    r = _pick(bpm, genre)
    try:
        return float(r["exit_frac"]["p50"])
    except (TypeError, KeyError):
        return None
