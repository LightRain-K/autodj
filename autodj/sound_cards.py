"""Доступ к Sound Card 2.0 (`data/sound_cards.json`).

Карточка = объективные признаки звука трека: LUFS/пик/динамика/клиппинг,
вокал по стемам, огибающие энергии/спектра/флюкса, пульс, dance_proxy,
BPM/ключ, флаги качества. Используется Director (контекст/чат/бонусы),
Transition Critic и переобучением роли.
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CARDS_PATH = ROOT / "data" / "sound_cards.json"
META_PATH = ROOT / "data" / "sound_cards_meta.json"

_CACHE: dict = {"mtime": None, "cards": {}}


def norm_key(x) -> str:
    p = x.get("path") if isinstance(x, dict) else x
    return str(p or "").replace("\\", "/").lower()


def load_cards(force: bool = False) -> dict[str, dict]:
    try:
        mt = CARDS_PATH.stat().st_mtime if CARDS_PATH.exists() else None
    except OSError:
        mt = None
    if force or _CACHE.get("mtime") != mt:
        cards: dict[str, dict] = {}
        if mt is not None:
            try:
                raw = json.loads(CARDS_PATH.read_text(encoding="utf-8"))
                if isinstance(raw, dict):
                    cards = {norm_key(k): v for k, v in raw.items()
                             if isinstance(v, dict)}
            except Exception:  # noqa: BLE001
                cards = {}
        _CACHE["cards"] = cards
        _CACHE["mtime"] = mt
    return _CACHE["cards"]


def get_card(row) -> dict | None:
    """Карточка по dict-треку (path) или строке пути."""
    k = norm_key(row)
    if not k:
        return None
    return load_cards().get(k)


def metadata() -> dict:
    try:
        return json.loads(META_PATH.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return {}


def features_for_model(row) -> list[float]:
    """Числовые признаки для классификаторов (всегда фиксированной длины)."""
    c = get_card(row) or {}
    bpm = float(c.get("bpm") or (row.get("bpm") if isinstance(row, dict) else 0.0) or 0.0)
    def _f(v, d=0.0):
        try:
            return float(v)
        except (TypeError, ValueError):
            return float(d)
    import math as _m

    return [
        _m.log2(max(bpm, 40.0) / 120.0) if bpm > 0 else 0.0,
        _f(c.get("energy_index"), 0.2),
        _f(c.get("dance_proxy"), 0.0),
        _f(c.get("vocal_frac"), 0.0),
        _f(c.get("vocal_index"), 0.0),
        _f(c.get("low_share"), 0.0),
        _f(c.get("high_share"), 0.0),
        _f(c.get("flux_mean"), 0.0),
        _f(c.get("pulse_clarity"), 0.0),
        _f(c.get("lufs"), -10.0) / 10.0,
        _f(c.get("dyn_db"), 5.0) / 10.0,
    ]


FEATURE_NAMES = [
    "log_bpm", "energy", "dance", "vocal_frac", "vocal_index", "low_share",
    "high_share", "flux", "pulse", "lufs10", "dyn10",
]


def descriptor(card: dict | None) -> str:
    """Короткое описание звука для карточки/чата (на русском)."""
    if not card:
        return ""
    bits = []
    voc = card.get("vocal_frac")
    if voc is not None:
        v = float(voc)
        bits.append("вокал" if v >= 0.35 else ("мало вокала" if v >= 0.10 else "инструментал"))
    dance = card.get("dance_proxy")
    if dance is not None:
        d = float(dance)
        bits.append("танцевальность " + ("высокая" if d >= 0.78 else
                                         ("средняя" if d >= 0.62 else "низкая")))
    lufs = card.get("lufs")
    if lufs is not None:
        bits.append(f"громкость {float(lufs):.1f} LUFS")
    flags = (card.get("quality") or {}).get("flags") or []
    if flags:
        ru = {"hot_peak": "пик на пределе", "clipped": "есть клиппинг",
              "quiet": "тихий исходник", "very_loud": "очень громкий мастер",
              "overcompressed": "перекомпрессия"}
        bits.append(", ".join(ru.get(f, f) for f in flags[:2]))
    return " · ".join(bits)
