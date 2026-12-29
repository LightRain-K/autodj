"""Тематическая семантика шаблонов: «Новый год», «Детский», «Русская попса» и т.д.

Проблема: у шаблона нет темы, поэтому bge-запрос строится только из описания
(или пуст), а планировщик добирает треки по BPM/энергии/роли — в новогодний
сет попадают случайные песни из папки `тематические`.

Решение: у шаблона есть `theme_query` (смысловой запрос) и `theme_strict`
(0..1). Для строгих тем (new_year/kids) считаем z-оценку bge по теме и даём
сильный бонус совпавшим трекам + штраф несовпавшим; совместимость остаётся
в планировщике, но несовпадающий трек выбирается только как крайний fallback.
"""
from __future__ import annotations

import re
import sqlite3
from pathlib import Path

from .sound_cards import norm_key as _norm_key

ROOT = Path(__file__).resolve().parents[1]
_TEXT_CACHE: dict = {"key": None, "data": {}}


def _clamp(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, float(v)))


def _text_blob(row: dict, db_path: str | Path | None = None) -> str:
    """Название + смысл/темы/текст трека для проверки темы (кэш из library.db)."""
    dbp = Path(db_path) if db_path else (ROOT / "library.db")
    try:
        st = dbp.stat()
        key = (str(dbp), int(st.st_mtime_ns), int(st.st_size))
    except OSError:
        key = (str(dbp), 0, 0)
    if _TEXT_CACHE.get("key") != key:
        cache: dict[str, str] = {}
        try:
            conn = sqlite3.connect(
                f"file:{dbp.as_posix()}?mode=ro", uri=True)
            q = ("SELECT t.path, l.summary_ru, l.themes_json, l.plain "
                 "FROM tracks t LEFT JOIN track_lyrics l ON l.track_id = t.id "
                 "WHERE t.error IS NULL AND t.kind='track' AND t.grid_ok=1 "
                 "AND t.duration > 45")
            for path, sm, th, plain in conn.execute(q):
                k = str(path or "").replace("\\", "/").lower()
                raw = " ".join(str(x or "") for x in (
                    path, sm, th, str(plain or "")[:1200]))
                cache[k] = raw.lower()
            conn.close()
        except Exception:  # noqa: BLE001
            cache = {}
        _TEXT_CACHE["key"] = key
        _TEXT_CACHE["data"] = cache
    k = _norm_key(row)
    return (_TEXT_CACHE.get("data") or {}).get(k) or str(
        (row or {}).get("path") or "").lower()


def _template_regex(key: str) -> str:
    try:
        from .set_templates import TEMPLATES

        return str((TEMPLATES.get(str(key or "")) or {}).get("theme_regex") or "")
    except Exception:  # noqa: BLE001
        return ""


def z_map(query: str, rows: list[dict]) -> dict[str, float]:
    """z-оценки bge-сходства всех треков с запросом (0 при отсутствии индекса)."""
    q = str(query or "").strip()
    if not q or not rows:
        return {}
    try:
        from .vibe import _text_bonus_slots

        tz = _text_bonus_slots(q, rows, 1) or {}
    except Exception:  # noqa: BLE001
        return {}
    if not tz:
        return {}
    out: dict[str, float] = {}
    for r in rows:
        k = _norm_key(r)
        if k:
            try:
                out[k] = float(tz.get(k, 0.0) or 0.0)
            except (TypeError, ValueError):
                out[k] = 0.0
    return out


def template_meta(template_key: str) -> tuple[str, float, str]:
    try:
        from .set_templates import TEMPLATES

        t = TEMPLATES.get(str(template_key or "")) or {}
        return (str(t.get("theme_query") or "").strip(),
                float(t.get("theme_strict") or 0.0),
                str(t.get("theme_avoid") or "").strip())
    except Exception:  # noqa: BLE001
        return "", 0.0, ""


def template_theme(template_key: str) -> tuple[str, float]:
    tq, strict, _av = template_meta(template_key)
    return tq, strict


def theme_match_keys(template_key: str, rows: list[dict],
                     user_query: str = "", min_bonus: float = 0.5,
                     db_path: str | Path | None = None) -> set[str]:
    """Ключи треков, уверенно попадающих в тему шаблона."""
    tb = theme_bonus_map(template_key, rows, user_query=user_query,
                         db_path=db_path)
    return {k for k, v in tb.items() if float(v) >= float(min_bonus)}


def theme_bonus_map(template_key: str, rows: list[dict],
                    user_query: str = "",
                    db_path: str | Path | None = None) -> dict[str, float]:
    """Бонусы трекам по теме шаблона (для plan_set / plan_template)."""
    tq, strict, avoid_q = template_meta(template_key)
    if not tq or not rows:
        return {}
    zt = z_map(tq, rows)
    if not zt:
        return {}
    uq = str(user_query or "").strip()
    zu = z_map(uq, rows) if (uq and uq.lower() != tq.lower()) else {}
    za = z_map(avoid_q, rows) if avoid_q else {}
    rx = _template_regex(template_key)
    out: dict[str, float] = {}
    for r in rows:
        k = _norm_key(r)
        if not k or k not in zt:
            continue
        z = float(zt.get(k, 0.0))
        if strict >= 0.6 and rx:
            # строгая тема: без смыслового свидетельства (новогодних/зимних
            # слов в названии/смысле/тексте) трек не считается тематическим
            if not re.search(rx, _text_blob(r, db_path), flags=re.I | re.U):
                out[k] = round(_clamp(-2.4 * strict, -2.5, -1.0), 4)
                continue
        if strict >= 0.6:
            # тематический вечер: совпадение темы решает, несовпадение — штраф
            if z >= 1.2:
                b = 1.85 * min(1.0, 0.55 + 0.22 * z)
            elif z >= 0.6:
                b = 0.70 * strict
            elif z >= 0.15:
                b = 0.05 * strict
            elif z >= -0.4:
                b = -0.95 * strict
            else:
                b = -1.4 * strict
            if zu:
                b += 0.08 * float(zu.get(k, 0.0))
            if za:
                z_a = float(za.get(k, 0.0))
                if z_a > 1.0 and z_a > z + 0.3:
                    # тема-«самозванец» (напр. «День рождения» под Новый год)
                    b -= min(2.0, 1.8 * strict * min(
                        1.0, 0.5 + 0.25 * (z_a - z)))
                elif z_a > 1.5:
                    b -= min(0.5, 0.15 * strict * (z_a - 1.5))
        else:
            b = 0.95 * strict * _clamp(z, -2.0, 3.0)
            if zu:
                b += 0.22 * float(zu.get(k, 0.0))
        if abs(b) > 1e-6:
            out[k] = round(_clamp(b, -2.5, 2.5), 4)
    return out
