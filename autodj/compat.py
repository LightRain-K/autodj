"""Единый критерий совместимости соседних треков (BPM, Camelot, энергия).

Используется планировщиком сета (`autodj.planner`), очередью и библиотекой
UI, чтобы «подходит / условно / плохо» везде считалось по одним правилам.

Порог темпа повторяет движок (`live.schedule_anchor_transition`): темп B
подгоняется, только если |bpm_b / bpm_a - 1| <= 5%, а питч ограничен ±2.5%.
Поэтому:
  green  — BPM в пределах ±2.5% (синхронизация точная) и совместимый ключ;
  yellow — BPM до ±5% (на границе синхронизации) или ключ «через шаг»;
  red    — BPM дальше ±5% (без синхронизации) или далёкий ключ.
"""
from __future__ import annotations

import math

BPM_GREEN = 0.025
BPM_YELLOW = 0.05
ENERGY_GOOD = 0.10
ENERGY_OK = 0.20

LEVEL_COLORS = {"green": "#22C55E", "yellow": "#F59E0B", "red": "#EF4444"}
LEVEL_BADGES = {"green": "●", "yellow": "●", "red": "✕"}

__all__ = [
    "BPM_GREEN", "BPM_YELLOW", "ENERGY_GOOD", "ENERGY_OK",
    "LEVEL_COLORS", "LEVEL_BADGES",
    "camelot_parts", "wheel_dist",
    "bpm_metrics", "key_metrics", "energy_metrics",
    "bpm_compat", "key_compat", "energy_compat",
    "transition_compat", "compat_color", "compat_badge",
]


def _num(value) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        x = float(value)
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) else None


def _field(row: dict, *names):
    for name in names:
        if name in row and row[name] is not None:
            return row[name]
    return None


def camelot_parts(value) -> tuple[int, str] | None:
    s = str(value or "").strip().upper()
    if len(s) < 2:
        return None
    letter = s[-1]
    if letter not in ("A", "B"):
        return None
    try:
        n = int(s[:-1])
    except ValueError:
        return None
    if not 1 <= n <= 12:
        return None
    return n, letter


def wheel_dist(a: int, b: int) -> int:
    d = abs(int(a) - int(b)) % 12
    return min(d, 12 - d)


# --- числовые компоненты (без строк/словарей — для горячих циклов) ---------

def bpm_metrics(ba, bb) -> tuple[str, float | None, float]:
    """(level, diff=|bb/ba-1|, score 0..1) для пары темпов."""
    a, b = _num(ba), _num(bb)
    if not a or not b or a <= 0 or b <= 0:
        return "yellow", None, 0.5
    diff = abs(b / a - 1.0)
    if diff <= BPM_GREEN:
        return "green", diff, 1.0 - 0.25 * (diff / BPM_GREEN)
    if diff <= BPM_YELLOW:
        u = (diff - BPM_GREEN) / (BPM_YELLOW - BPM_GREEN)
        return "yellow", diff, 0.75 - 0.40 * u
    return "red", diff, max(0.0, 0.35 - 1.5 * (diff - BPM_YELLOW))


def key_metrics(pa, pb) -> tuple[str, float, float, int | None]:
    """(level, raw 0..2, score 0..1, wheel_dist) по распарсенным ключам."""
    if pa is None or pb is None:
        return "yellow", 1.0, 0.5, None
    (na, la), (nb, lb) = pa, pb
    d = wheel_dist(na, nb)
    same_num = na == nb
    same_letter = la == lb
    if same_num and same_letter:
        return "green", 2.0, 1.0, 0
    if same_num and not same_letter:
        # параллельный / относительный ключ (8A <-> 8B)
        return "green", 1.6, 0.92, 0
    if d == 1 and same_letter:
        return "green", 1.5, 0.88, 1
    if d == 1 and not same_letter:
        return "yellow", 1.0, 0.55, 1
    if d == 2 and same_letter:
        return "yellow", 1.0, 0.50, 2
    if d == 2:
        return "red", 0.5, 0.25, 2
    return "red", 0.0, max(0.0, 0.20 - 0.03 * d), d


def energy_metrics(ea, eb) -> tuple[str, float | None, float]:
    """(level, diff, score 0..1) по средним энергиям."""
    a, b = _num(ea), _num(eb)
    if a is None or b is None:
        return "yellow", None, 0.5
    d = abs(b - a)
    if d <= ENERGY_GOOD:
        return "green", d, 0.80 + 0.20 * (1.0 - d / ENERGY_GOOD)
    if d <= ENERGY_OK:
        u = (d - ENERGY_GOOD) / (ENERGY_OK - ENERGY_GOOD)
        return "yellow", d, 0.50 + 0.30 * (1.0 - u)
    return "red", d, max(0.0, 0.50 - 1.5 * (d - ENERGY_OK))


# --- публичные dict-обёртки с подписями ------------------------------------

def bpm_compat(a, b) -> dict:
    level, diff, score = bpm_metrics(a, b)
    if diff is None:
        lbl = "темп неизвестен"
    elif level == "green":
        lbl = f"темп {diff * 100:.1f}% — синхронизируется"
    elif level == "yellow":
        lbl = f"темп {diff * 100:.1f}% — на границе синхронизации"
    else:
        lbl = f"темп {diff * 100:.1f}% — без синхронизации"
    return {"level": level, "score": float(score), "diff": diff,
            "known": diff is not None, "label": lbl}


def key_compat(a, b) -> dict:
    pa, pb = camelot_parts(a), camelot_parts(b)
    level, raw, score, dist = key_metrics(pa, pb)
    if pa is None or pb is None:
        lbl = "тональность неизвестна"
    else:
        (na, la), (nb, lb) = pa, pb
        d = dist or 0
        if raw >= 2.0:
            what = "тот же ключ"
        elif na == nb:
            what = "параллельный ключ (A↔B)"
        elif raw >= 1.5:
            what = "сосед по колесу"
        elif d == 1:
            what = "диагональ по колесу"
        elif d == 2 and la == lb:
            what = "±2 по колесу"
        elif d == 2:
            what = "дальний ключ (шаг 2)"
        else:
            what = f"ключ далеко (шаг {d})"
        lbl = f"{na}{la} → {nb}{lb}: {what}"
    return {"level": level, "score": float(score), "raw": float(raw),
            "dist": dist, "known": pa is not None and pb is not None,
            "label": lbl}


def energy_compat(a, b) -> dict:
    level, diff, score = energy_metrics(a, b)
    if diff is None:
        lbl = "энергия неизвестна"
    elif level == "green":
        lbl = f"энергия Δ{diff:.2f} — ровно"
    elif level == "yellow":
        lbl = f"энергия Δ{diff:.2f} — терпимо"
    else:
        lbl = f"энергия Δ{diff:.2f} — перепад"
    return {"level": level, "score": float(score), "diff": diff,
            "known": diff is not None, "label": lbl}


def transition_compat(a: dict | None, b: dict | None) -> dict:
    """Совместимость перехода a (уходит) -> b (входит).

    Возвращает dict с `level` ('green'|'yellow'|'red'), `score` 0..1,
    `label`, `reasons` и разделами `bpm`, `key`, `energy`.
    """
    a = a or {}
    b = b or {}
    bp = bpm_compat(a.get("bpm"), b.get("bpm"))
    ky = key_compat(a.get("camelot"), b.get("camelot"))
    en = energy_compat(_field(a, "energy_mean", "energy"),
                       _field(b, "energy_mean", "energy"))

    if bp["level"] == "red" or ky["level"] == "red":
        level = "red"
    elif bp["level"] == "green" and ky["level"] == "green" and en["level"] != "red":
        level = "green"
    else:
        level = "yellow"

    score = 0.45 * bp["score"] + 0.35 * ky["score"] + 0.20 * en["score"]
    if level == "red":
        score = min(score, 0.34)
    elif level == "yellow":
        score = min(max(score, 0.35), 0.74)
    else:
        score = max(score, 0.75)

    return {
        "level": level,
        "score": round(float(score), 4),
        "label": {"green": "совместимо", "yellow": "условно совместимо",
                  "red": "плохо совместимо"}[level],
        "reasons": [bp["label"], ky["label"], en["label"]],
        "bpm": bp,
        "key": ky,
        "energy": en,
    }


def compat_color(level: str) -> str:
    return LEVEL_COLORS.get(str(level), "#6B7280")


def compat_badge(level: str) -> str:
    return LEVEL_BADGES.get(str(level), "?")
