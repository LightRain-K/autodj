"""Решение о переходе: что уместно именно в этой паре и в этой точке.

Не «стиль по кругу», а набор примитивов под ситуацию: темп, тональность,
секция уходящего трека, энергия приходящего, есть ли у него дроп и интро.
Один и тот же рецепт потом умеет играть и живой движок, и офлайн-рендер.
"""

from __future__ import annotations

import json

from .planner import key_score


def _sections(meta: dict) -> list[dict]:
    try:
        secs = json.loads(meta.get("sections_json") or "[]")
    except Exception:
        return []
    return secs if isinstance(secs, list) else []


def section_at(meta: dict, t: float) -> dict | None:
    for s in _sections(meta):
        try:
            if float(s.get("start", 0)) <= t < float(s.get("end", 0)):
                return s
        except (TypeError, ValueError):
            continue
    return None


def _f(x, default: float = 0.0) -> float:
    try:
        return float(x)
    except (TypeError, ValueError):
        return default


def decide(meta_a: dict, meta_b: dict, point: float,
           xfade_bars: int = 8, variant: int = 0) -> dict:
    """Возвращает рецепт перехода и человеческое объяснение."""
    bpm_a = _f(meta_a.get("bpm"), 120.0) or 120.0
    bpm_b = _f(meta_b.get("bpm"), 120.0) or 120.0
    dev = abs(bpm_a / bpm_b - 1.0) if bpm_b else 0.0
    ks = key_score(meta_a.get("camelot"), meta_b.get("camelot"))

    e_a = _f(meta_a.get("energy_mean"), 0.35)
    e_b = _f(meta_b.get("energy_mean"), 0.35)
    drop_b = _f(meta_b.get("drop_at") or meta_b.get("drop"), 0.0)
    mix_in_b = _f(meta_b.get("mix_in"), 0.0)
    sec = section_at(meta_a, point)
    label = (sec or {}).get("label") or ""

    max_bars = max(2, int(xfade_bars))
    r = {
        "fade_bars": max_bars,
        "start": "mix_in",
        "low_cut_a": False,
        "filter_a": None,
        "filter_b": None,
        "echo": None,          # (mix, feedback, lead_bars)
        "cut": False,
        "roll": False,
        "chop": False,
        "why": [],
    }

    # 1. темп
    if dev > 0.20:
        r.update(cut=True, fade_bars=0, start="drop",
                 echo=(0.45, 0.55, 2.0))
        r["why"].append("темпы слишком разные — только обрыв с эхом")
    elif dev > 0.08:
        r["fade_bars"] = 2
        r["low_cut_a"] = True
        r["start"] = "drop" if 0.0 < drop_b < 45.0 else "mix_in"
        r["why"].append("темп не подгоняется в ±8% — короткий своп")
    else:
        r["fade_bars"] = max_bars

    # 2. тональность: не эхо, а короткий фильтр/своп по ситуации
    if ks < 0.40:
        r["fade_bars"] = min(r["fade_bars"], 4)
        if label == "breakdown":
            r["filter_b"] = (0.72, 0.0)
            r["why"].append("тональности далеки, уходим из брейкдауна — фильтр")
        elif label == "outro":
            if variant % 2 == 0:
                r["low_cut_a"] = True
                r["why"].append("тональности далеки, аутро — короткий своп баса")
            else:
                r["filter_a"] = (0.0, 0.45)
                r["why"].append("тональности далеки, аутро — уводим фильтром")
        elif e_b - e_a > 0.10:
            r["filter_b"] = (0.60, 0.0)
            if variant % 4 == 3:
                r["echo"] = (0.40, 0.50, 1.0)
                r["why"].append("тональности далеки, рост — эхо + фильтр")
            else:
                r["why"].append("тональности далеки, энергия растёт — впускаем фильтром")
        elif e_a > 0.30:
            r["filter_a"] = (0.0, 0.62)
            if variant % 4 == 2:
                r["echo"] = (0.38, 0.50, 1.0)
                r["why"].append("тональности далеки, плотный трек — эхо + фильтр")
            else:
                r["why"].append("тональности далеки, трек плотный — уводим фильтром")
        else:
            mode = variant % 3
            if mode == 0:
                r["low_cut_a"] = True
                r["why"].append("тональности далеки — короче стык со свопом баса")
            elif mode == 1:
                r["filter_a"] = (0.0, 0.50)
                r["why"].append("тональности далеки — короткий уход фильтром")
            else:
                r["why"].append("тональности далеки — короткий бленд")
        if 0.0 < drop_b < 45.0 and e_b - e_a > 0.10:
            r["start"] = "drop"
    elif ks >= 0.85 and r["fade_bars"] >= 4:
        mode = variant % 3
        if mode == 0:
            r["low_cut_a"] = True
            r["why"].append("тональности совпадают — длинный своп баса")
        elif mode == 1:
            r["filter_a"] = (0.0, 0.55)
            r["why"].append("тональности совпадают — уводим фильтром")
        else:
            r["why"].append("тональности совпадают — чистый длинный бленд")

    # 3. что происходит в уходящем треке
    if label == "breakdown":
        r["filter_b"] = r["filter_b"] or (0.75, 0.0)
        r["fade_bars"] = max(4, min(8, r["fade_bars"]))
        r["why"].append("уходим из брейкдауна — впускаем фильтром")
    elif label == "outro":
        if variant % 3 == 0:
            r["low_cut_a"] = True
            r["why"].append("аутро — мягкий своп баса")
        else:
            r["filter_a"] = r["filter_a"] or (0.0, 0.45)
            r["why"].append("аутро — уводим фильтром")

    # 3b. редкая комбинация: брейкдаун + рост, эхо вместе с фильтром
    if (label == "breakdown" and e_b - e_a > 0.05
            and variant % 4 == 2 and not r["cut"]):
        r["echo"] = (0.40, 0.5, 1.0)
        r["filter_a"] = (0.0, 0.50)
        r["why"].append("брейкдаун и рост энергии — эхо + фильтр")

    # 4. энергия приходящего
    if e_b - e_a > 0.10:
        r["filter_b"] = r["filter_b"] or (0.55, 0.0)
        if 0.0 < drop_b < 40.0 and dev <= 0.08 and not r["cut"]:
            r["start"] = "drop"
            r["why"].append("приходящий энергичнее — влетаем в дроп")
        else:
            r["why"].append("приходящий энергичнее — открываем фильтром")
    elif e_a - e_b > 0.12:
        r["fade_bars"] = max(r["fade_bars"], min(16, max_bars + 4))
        r["why"].append("энергия падает — длинный плавный переход")

    if (e_b - e_a > 0.18 and 0.0 < drop_b < 25.0
            and not r["cut"] and not r["roll"]):
        r.update(cut=True, start="drop", fade_bars=0,
                 filter_b=None, echo=None)
        r["why"].append("сильный скачок энергии — обрыв в дроп")

    # рубка: ключи не сходятся, но трек плотный и есть дроп
    if (ks < 0.40 and e_a >= 0.26 and dev <= 0.06
            and 0.0 < drop_b < 50.0 and variant % 4 == 2
            and not r["cut"]):
        r.update(cut=True, start="drop", chop=True, fade_bars=0,
                 echo=None, filter_a=None, filter_b=None, low_cut_a=False)
        r["why"].append("тональности далеки, но трек плотный — рубка в дроп")

    if (r["fade_bars"] >= 6 and ks >= 0.70
            and not (r["chop"] or r["roll"] or r["cut"])
            and variant % 3 == 0):
        r["low_cut_a"] = True

    # 5. ролл: оба трека уже энергичные и темп совпадает — короткий повтор
    #    последней доли и влёт в дроп приходящего.
    if (e_a >= 0.27 and e_b >= 0.27 and dev <= 0.03
            and 0.0 < drop_b < 55.0 and label != "breakdown"
            and ks >= 0.65 and not r["cut"]):
        if variant % 2 == 0:
            r["roll"] = True
            r["why"].append("оба трека энергичные — ролл и влёт в дроп")
        else:
            r["chop"] = True
            r["why"].append("оба трека энергичные — рубка и влёт в дроп")
        r.update(cut=True, start="drop", fade_bars=0,
                 echo=None, filter_b=None, low_cut_a=False)

    # 6. редкий «диджейский» приём: чаще, но всё ещё не каждый переход
    if not (r["cut"] or r["roll"] or r["chop"]):
        if (ks >= 0.60 and dev <= 0.04 and 0.0 < drop_b < 55.0
                and label != "breakdown" and variant % 4 == 2):
            r.update(cut=True, start="drop", fade_bars=0,
                     filter_a=None, filter_b=None, low_cut_a=False)
            if (variant // 4) % 2 == 0:
                r["roll"] = True
            else:
                r["chop"] = True
            r["why"].append("редкий приём: ролл/рубка и влёт в дроп")
        elif ks < 0.40 and variant % 6 == 1:
            r["echo"] = (0.40, 0.50, 1.0)
            r["filter_a"] = (0.0, 0.55)
            r["why"].append("ключи далеки — эхо вместе с фильтром")

    # 6. свободные комбинации: больше эффектов сразу
    if variant >= 6:
        combo = variant % 6
        r.update(cut=False, roll=False, chop=False, echo=None,
                 filter_a=None, filter_b=None, low_cut_a=False,
                 fade_bars=max_bars)
        labels = []
        if combo in (0, 2, 3):
            r["filter_a"] = (0.0, 0.45 if combo != 3 else 0.35)
            labels.append("фильтр")
        if combo in (1, 3, 4):
            r["filter_b"] = (0.55, 0.0)
            labels.append("фильтр-in")
        if combo in (0, 2, 4, 5):
            r["echo"] = (0.38, 0.50, 1.0)
            labels.append("эхо")
        if combo in (1, 3):
            r["chop"] = True
            labels.append("рубка")
        if combo in (4, 5):
            r["roll"] = True
            labels.append("ролл")
        if combo in (1, 2, 3, 5):
            r["low_cut_a"] = True
            labels.append("своп баса")
        if combo in (3, 4) and 0.0 < drop_b < 45.0:
            r["cut"] = True
            r["fade_bars"] = 0
            labels.append("обрыв")
        if (r["chop"] or r["roll"]) and not (0.0 < drop_b < 45.0):
            r["chop"] = r["roll"] = False
        if r["chop"] or r["roll"]:
            r["cut"] = True
            r["fade_bars"] = 0
        r["start"] = "drop" if 0.0 < drop_b < 45.0 else "mix_in"
        r["why"] = ["свободная комбинация: " + ", ".join(labels or ["бленд"])]

    # 7. безопасные простые рецепты: без комбинаций, чтобы было с чем сравнить
    if variant >= 12:
        safe = (variant - 12) % 6
        r.update(cut=False, roll=False, chop=False, echo=None,
                 filter_a=None, filter_b=None, low_cut_a=False,
                 fade_bars=max_bars, start="mix_in")
        labels = []
        if safe == 0:
            r["echo"] = (0.40, 0.50, 1.0)
            labels.append("эхо")
        elif safe == 1:
            labels.append("бленд")
        elif safe == 2:
            r["roll"] = True
            r["cut"] = True
            r["start"] = "drop" if 0.0 < drop_b < 45.0 else "mix_in"
            r["fade_bars"] = 0
            labels.append("ролл")
        elif safe == 3:
            r["filter_a"] = (0.0, 0.45)
            labels.append("фильтр")
        elif safe == 4:
            r["low_cut_a"] = True
            labels.append("своп баса")
        else:
            r["echo"] = (0.40, 0.50, 1.0)
            r["filter_a"] = (0.0, 0.45)
            labels.append("эхо + фильтр")
        r["why"] = ["простой рецепт: " + ", ".join(labels)]

    # 8. имя рецепта
    parts = []
    if r["roll"]:
        parts.append("ролл")
    if r["chop"]:
        parts.append("рубка")
    if r["echo"]:
        parts.append("эхо")
    if r["filter_a"] or r["filter_b"]:
        parts.append("фильтр")
    if r["low_cut_a"]:
        parts.append("своп баса")
    if r["cut"] and not (r["roll"] or r["chop"]):
        parts.append("обрыв")
    if not parts:
        parts.append("бленд")
    r["style"] = " + ".join(parts)
    if not r["why"]:
        r["why"].append("темп и ключ близко — обычный бленд")
    return r
