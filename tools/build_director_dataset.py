"""SFT-датасет для 9B-Дирижёра (self-supervised, без ручной разметки).

Синтетические, но реалистичные контексты из реальной библиотеки: фаза/время/
энергия/история/очередь + карточки текущего и следующих треков (смысл, темы,
звуковой паспорт, MERT-архетип). Команды и вопросы диджея → эталонный строгий
JSON `{"say": "...", "actions": [...]}`.

Метки действий детерминированы правилами (intent → action), тексты say
собраны из фактических данных трека (название/смысл/темы/звук/фаза), поэтому
модель учится отвечать по смыслу и не выдумывать. Формат user-сообщения
совпадает с `Director._llm_ask` (КОНТЕКСТ / ИСТОРИЯ / СООБЩЕНИЕ).

Запуск:
  .venv\\Scripts\\python.exe -X utf8 tools\\build_director_dataset.py \\
      --n-train 1800 --n-eval 220
"""
from __future__ import annotations

import argparse
import json
import math
import random
import re
import sqlite3
import sys
import time
from collections import defaultdict
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from autodj import compat, director, music_archetypes, planner, roles, sound_cards  # noqa: E402
from autodj.set_templates import TEMPLATES, phase_counts  # noqa: E402


def clean_name(path: str) -> str:
    s = Path(str(path or "")).stem
    s = re.sub(r"^\d{1,3}[\.\-\_\)]\s*", "", s)
    s = re.sub(r"\s*[\(\[]\s*(?:www\.|zaycev|hitmo|muzmo|galamp3|muztron|"
               r"lightaudio|vk\.com|promodj|radio\.lol|mp3flamingo|pesnimp3|"
               r"hotplayer)[^)\]]*[\)\]]", "", s, flags=re.I)
    s = re.sub(r"[_\s]+\d{5,}\s*$", "", s)
    s = s.replace("_", " ")
    s = re.sub(r"\s{2,}", " ", s).strip(" -_.")
    return s or Path(str(path or "")).stem


def load_pool():
    conn = sqlite3.connect("file:library.db?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    rows = [dict(r) for r in conn.execute(
        "SELECT * FROM tracks WHERE error IS NULL AND kind='track' "
        "AND grid_ok=1 AND duration>45 ORDER BY id")]
    lyr = {}
    for r in conn.execute(
            "SELECT track_id, summary_ru, themes_json FROM track_lyrics "
            "WHERE length(trim(summary_ru))>0"):
        themes = []
        try:
            raw = json.loads(r["themes_json"] or "[]")
            if isinstance(raw, list):
                themes = [str(x).strip() for x in raw if str(x).strip()]
        except Exception:  # noqa: BLE001
            themes = []
        lyr[int(r[0])] = (str(r[1] or "").strip(), themes)
    conn.close()
    ai = music_archetypes.get_archetype_index()
    pool = []
    for r in rows:
        k = str(r["path"]).replace("\\", "/").lower()
        card = sound_cards.get_card(r) or {}
        sm, th = lyr.get(int(r["id"]), ("", []))
        arch = ai.name(r) if ai is not None else ""
        rec = {
            "id": r["id"], "path": k, "name": clean_name(r["path"]),
            "bpm": float(r.get("bpm") or 0.0),
            "camelot": r.get("camelot") or "",
            "energy_mean": float(r.get("energy_mean") or 0.0),
            "energy_index": float(card.get("energy_index")
                                  if card.get("energy_index") is not None
                                  else r.get("energy_mean") or 0.0),
            "duration": float(r.get("duration") or 200.0),
            "role": roles.folder_role(r["path"]),
            "summary": sm[:180],
            "themes": th[:5],
            "archetype": arch,
            "sound": {
                "dance_proxy": card.get("dance_proxy"),
                "vocal_frac": card.get("vocal_frac"),
                "pulse_clarity": card.get("pulse_clarity"),
                "lufs": card.get("lufs"),
                "low_share": card.get("low_share"),
                "high_share": card.get("high_share"),
                "energy_index": card.get("energy_index"),
                "descriptor": sound_cards.descriptor(card),
            },
        }
        pool.append(rec)
    return pool


def _phase_role_match(rec, roles_allowed) -> bool:
    r = rec.get("role")
    return (not r) or (r in roles_allowed)


def _pick_tracks(pool, rng, phase, k, exclude_ids):
    roles_allowed = set(phase.get("roles") or ["main"])
    lo = float(phase.get("bpm_min") or 70.0)
    hi = float(phase.get("bpm_max") or 180.0)
    good = [p for p in pool if p["id"] not in exclude_ids
            and _phase_role_match(p, roles_allowed)
            and lo - 4 <= p["bpm"] <= hi + 4]
    if len(good) < k:
        good = [p for p in pool if p["id"] not in exclude_ids
                and _phase_role_match(p, roles_allowed)]
    if len(good) < k:
        good = [p for p in pool if p["id"] not in exclude_ids]
    rng.shuffle(good)
    return good[:k]


def brief(rec, phase_label, role_first, why=""):
    c = {
        "name": rec["name"], "bpm": round(rec["bpm"], 1),
        "camelot": rec["camelot"],
        "energy_mean": round(rec["energy_mean"], 3),
        "phase": phase_label, "phase_role": role_first,
        "why": why[:180],
    }
    if rec.get("summary"):
        c["summary"] = rec["summary"]
    if rec.get("themes"):
        c["themes"] = rec["themes"]
    snd = {k: v for k, v in (rec.get("sound") or {}).items() if v is not None}
    if snd:
        c["sound"] = snd
    if rec.get("archetype"):
        c["archetype"] = rec["archetype"]
    return c


QUERY_POOL = [
    "русская попса и диско, танцевально", "романтика и нежность, лето",
    "новогоднее настроение, праздник", "весёлые хиты 2000-х, ностальгия",
    "клубная электроника, драйв, без вокала", "лирика о любви и расставании",
    "детские весёлые песни", "тёплый лаунж для фона",
]
AVOID_POOL = [
    "тяжёлый рэп и агрессия", "грустные и депрессивные песни",
    "слишком медленные треки", "электроника без вокала", "жёсткий рок",
]
EXTEND_PHRASES = [
    "продли вечер на {m} минут", "давай добавим ещё {m} минут",
    "вечер идёт дольше, продли на {m} мин", "останемся ещё на {m} минут",
    "сдвинь финиш на {m} минут вперёд",
]
DELAY_PHRASES = [
    "гости опаздывают на {m} минут, что делать с планом?",
    "начало задержалось на {m} минут — сдвинь план",
    "все придут на {m} минут позже, поправь таймлайн",
    "мы стартуем на {m} минут позже, учти это",
    "гости задерживаются на {m} минут, пересчитай вечер",
]
MORE_PHRASES = [
    "сделай энергичнее", "давай побадрее", "добавь драйва и темпа",
    "подними энергию", "хочу больше движа на танцполе",
    "сделай пожарче и быстрее", "нужно взбодрить зал",
    "добавь энергии, а то как-то скучно",
]
CALM_PHRASES = [
    "сделай спокойнее", "сбавь немного темп", "давай потише и мягче",
    "слишком энергично, притормози", "сделай более лирично и спокойно",
    "убавь жару, хочется отдохнуть", "понизь энергию на пару шагов",
]
NEXT_PHASE_PHRASES = [
    "переходи к следующей фазе", "пора менять фазу, давай дальше",
    "переключай на следующую фазу", "заканчивай этот блок, идём дальше",
    "давай уже следующую фазу вечера", "пора двигаться к следующей части",
]
SET_PHASE_PHRASES = [
    "переключись на фазу «{label}»", "давай перейдём в фазу «{label}»",
    "сделай текущей фазу «{label}»", "хочу сейчас фазу «{label}»",
]
DELAY_PHRASES_SHORT = DELAY_PHRASES
SET_QUERY_PHRASES = [
    "добавь больше {q}", "хочу побольше {q}",
    "сделай упор на {q}", "давай больше {q} в подборе",
    "нужно больше настроения: {q}", "поменяй настроение — добавь {q}",
]
AVOID_PHRASES = [
    "убери из подбора {a}", "не ставь {a}", "давай без {a}",
    "избегай {a}", "убери {a}, не надо",
]
BLOCK_PHRASES = [
    "убери трек «{name}» из очереди", "не ставь «{name}»",
    "замени «{name}», он не в тему", "убери «{name}» и поставь что-то другое",
    "«{name}» не подходит — замени",
]
PAUSE_PHRASES = [
    "поставь план на паузу", "придержи пока продление",
    "не пересобирай очередь, зафиксируй план", "поставь вечер на паузу",
]
RESUME_PHRASES = [
    "продолжай вести вечер", "снимаем паузу с плана", "возобнови подбор",
    "можно снова двигать план дальше",
]
REPLAN_PHRASES = [
    "пересобери ближайшие треки", "поменяй план на следующие пару треков",
    "пересмотри очередь, хочу другой расклад", "переиграй ближайшие треки",
]
WHY_PHRASES = [
    "почему ты выбрал этот трек?", "почему играет именно он?",
    "объясни, почему сейчас этот трек", "чем этот трек подходит моменту?",
    "что это за трек и зачем он тут?",
]
NEXT_PHRASES = [
    "что дальше?", "какие треки сейчас пойдут?", "что в очереди дальше?",
    "кто следующий? расскажи про следующие треки",
    "что поставим после этого?",
]
ABOUT_NEXT_PHRASES = [
    "о чём следующий трек?", "про что будет следующая песня?",
    "расскажи про следующий трек", "какой смысл у следующего трека?",
]
TIME_PHRASES = [
    "сколько осталось времени?", "когда финиш вечера?",
    "сколько ещё играем?", "успеваем по времени?",
]
STATE_PHRASES = [
    "какая сейчас фаза?", "что за вечер и где мы находимся?",
    "расскажи, как идёт вечер", "как у нас с энергией и временем?",
]
COMPARE_PHRASES = [
    "чем отличаются следующие два трека?",
    "какой из двух следующих треков энергичнее?",
    "сравни следующие треки по звуку",
]
ABOUT_CURRENT_PHRASES = [
    "что это за песня сейчас?", "о чём сейчас играет трек?",
    "расскажи про текущую песню",
]
GREET_PHRASES = [
    "привет", "как ты?", "добрый вечер", "ну что, работаем?",
    "как дела с вечером?",
]
HELP_PHRASES = [
    "что ты умеешь?", "чем можешь помочь ведущему?",
    "какие команды ты понимаешь?",
]


def _sound_snippet(rec):
    snd = rec.get("sound") or {}
    bits = []
    d = snd.get("dance_proxy")
    if d is not None:
        bits.append("танцевальность " + ("высокая" if float(d) >= 0.78 else
                                            ("средняя" if float(d) >= 0.62 else "невысокая")))
    v = snd.get("vocal_frac")
    if v is not None:
        bits.append("вокал" if float(v) >= 0.35 else
                    ("мало вокала" if float(v) >= 0.1 else "инструментал"))
    return ", ".join(bits)


def _short_meaning(rec):
    sm = str(rec.get("summary") or "").strip().rstrip(".")
    if sm:
        return sm
    if rec.get("themes"):
        return "темы: " + ", ".join(rec["themes"][:3])
    if rec.get("archetype"):
        return rec["archetype"].split(" · ")[0]
    return "настроение совпадает с фазой и темпом"


def _say_for_action(kind: str, val, ctx: dict, cur: dict, up: list[dict],
                    hist=None) -> str:
    ph = ctx["phase"]
    nxt = up[0] if up else None
    nm = nxt["name"] if nxt else "следующий трек"
    if kind == "more_energy":
        base = (f"Поднимаю энергию и темп в фазе «{ph['label']}»: дальше будет "
                f"больше драйва, начнём с «{nm}».")
    elif kind == "calmer":
        base = (f"Снижаю энергию и делаю звучание мягче в фазе «{ph['label']}»: "
                f"следом пойдёт более спокойная «{nm}».")
    elif kind == "next_phase":
        base = ("Переходим к следующей фазе вечера и пересобираю ближайшие "
                "треки под её настроение.")
    elif kind == "set_phase":
        base = f"Переключаюсь на фазу «{val}» и подстраиваю очередь под неё."
    elif kind == "extend_time":
        base = (f"Продлеваю вечер на {int(float(val))} минут — добавлю треки "
                f"под оставшееся время.")
    elif kind == "delay_start":
        base = (f"Гости опаздывают на {int(float(val))} минут — сдвигаю старт "
                f"и таймлайн фаз вперёд, чтобы всё успели.")
    elif kind == "pause":
        base = ("Ставлю план на паузу: очередь продолжит играть, но новые "
                "перестановки не вношу, пока не скажешь.")
    elif kind == "resume":
        base = "Снимаю паузу и продолжаю вести вечер по фазам."
    elif kind == "set_query":
        base = (f"Усиливаю смысловой подбор в сторону «{val}» — планировщик "
                f"подберёт треки под это настроение.")
    elif kind == "avoid":
        base = (f"Убираю из подбора «{val}» — буду избегать такого звучания "
                f"и смысла в следующих треках.")
    elif kind == "block":
        base = f"Убираю «{val}» из очереди и не ставлю его в этом вечере."
    elif kind == "plan_now":
        base = ("Пересобираю ближайшие треки с учётом текущей фазы, энергии "
                "и времени.")
    else:
        base = "Принял, учитываю в плане."
    if kind in ("more_energy", "calmer") and nxt and nxt.get("summary"):
        base += f" У «{nm}» {_short_meaning(nxt)}"
    return base.strip()


def _say_why_current(cur, ctx):
    sm = str(cur.get("summary") or "").strip().rstrip(".")
    why = str(cur.get("why") or "").strip()
    snd = _sound_snippet(cur)
    bits = [f"Сейчас играет «{cur['name']}»"]
    if sm:
        bits.append(f"о чём песня: {sm}")
    if cur.get("themes"):
        bits.append("темы: " + ", ".join(cur["themes"][:3]))
    if snd:
        bits.append(f"по звуку: {snd}")
    bits.append(f"трек выбран под фазу «{ctx['phase']['label']}»"
                + (f" ({why})" if why else ""))
    return ". ".join(bits)[:420] + "."


def _say_next(up, ctx):
    if not up:
        return "Очередь пока пуста — нажми «Ещё треков», и я соберу следующие под эту фазу."
    bits = []
    for i, t in enumerate(up[:2], 1):
        sm = str(t.get("summary") or "").strip().rstrip(".")
        bits.append(f"{i}) «{t['name']}» — " + (sm if sm else "подходит по темпу и настроению"))
    return (f"Дальше в фазе «{ctx['phase']['label']}»: " + "; ".join(bits))[:420] + "."


def _say_about_next(up):
    if not up:
        return "Следующего трека пока нет в очереди."
    t = up[0]
    sm = str(t.get("summary") or "").strip().rstrip(".")
    bits = [f"Следующей будет «{t['name']}»"]
    if sm:
        bits.append(f"песня о том, что {sm}" if not sm.lower().startswith(("о ", "про ")) else sm)
    if t.get("themes"):
        bits.append("ключевые темы: " + ", ".join(t["themes"][:3]))
    if t.get("archetype"):
        bits.append("по звучанию это " + t["archetype"].split(" · ")[0])
    return ". ".join(bits)[:420] + "."


def _say_about_current(cur):
    sm = str(cur.get("summary") or "").strip().rstrip(".")
    bits = [f"Сейчас играет «{cur['name']}»"]
    if sm:
        bits.append(f"о чём: {sm}")
    if cur.get("themes"):
        bits.append("темы: " + ", ".join(cur["themes"][:3]))
    snd = _sound_snippet(cur)
    if snd:
        bits.append(snd)
    return ". ".join(bits)[:400] + "."


def _say_time(ctx):
    eve = ctx["evening"]
    rem = eve.get("remaining_min")
    if rem is None:
        return "Финиш по времени не задан — ориентируюсь по числу треков в фазах."
    if rem <= 0:
        return (f"Плановое время вечера уже вышло (идём с опозданием на "
                f"{abs(float(rem)):.0f} мин). Сейчас фаза «{ctx['phase']['label']}», "
                f"могу продлить вечер или сократить финал.")
    return (f"До финиша около {float(rem):.0f} минут. Сейчас фаза "
            f"«{ctx['phase']['label']}», энергия {float(ctx['phase']['energy_target']):.2f}.")


def _say_state(ctx):
    eve, ph, w = ctx["evening"], ctx["phase"], ctx["world"]
    return (f"Идёт «{eve['template']}», сейчас {w['part_of_day']} "
            f"({w['weekday']}). Фаза «{ph['label']}»: {ph['consumed']}/"
            f"{ph['planned']} треков, целевая энергия "
            f"{float(ph['energy_target']):.2f}, режим Director — "
            f"{ {'auto':'Авто','advisor':'Советник','manual':'Вручную'}.get(eve['mode'], eve['mode']) }.")


def _say_compare(up):
    if len(up) < 2:
        return "В очереди меньше двух треков, сравнивать пока нечего."
    a, b = up[0], up[1]
    def short(t):
        bits = [t["name"]]
        if t.get("summary"):
            bits.append(str(t["summary"]).rstrip(".")[:90])
        if t.get("archetype"):
            bits.append(t["archetype"].split(" · ")[0])
        return " — ".join(bits)
    return (f"Первый: {short(a)}. Второй: {short(b)}.")[:420] + "."


def build_user_prompt(ctx: dict, history: list[dict], text: str) -> str:
    hist_lines = []
    for h in (history or [])[-8:]:
        who = "Диджей" if h.get("role") == "user" else "Director"
        hist_lines.append(f"{who}: {str(h.get('text') or '')[:280]}")
    hist_txt = "\n".join(hist_lines) or "(начало разговора)"
    return ("КОНТЕКСТ (JSON):\n"
            + json.dumps(ctx, ensure_ascii=False, separators=(",", ":"))
            + "\n\nИСТОРИЯ ДИАЛОГА:\n" + hist_txt
            + "\n\nСООБЩЕНИЕ ДИДЖЕЯ:\n" + text)


def _world(rng: random.Random) -> dict:
    base = datetime(2026, 11, 1) + timedelta(days=rng.randint(0, 120))
    hour = rng.choice([18, 19, 20, 21, 22, 23, 0, 1, 2, 3])
    dt = base.replace(hour=hour, minute=rng.choice([0, 15, 30, 45]))
    ts = dt.timestamp()
    w = director.world_context(ts)
    return {
        "local": w["local"], "date": w["date_ru"], "weekday": w["weekday"],
        "part_of_day": w["part_of_day"], "holiday": w["holiday"],
        "is_weekend": w["is_weekend"], "season": w["season"],
    }


def make_scenario(pool, rng: random.Random, template_key: str | None = None):
    key = template_key or rng.choice(list(TEMPLATES.keys()))
    tmpl = TEMPLATES[key]
    n_tracks = rng.choice([6, 8, 10, 12, 16, 20, 24, 30])
    counts = phase_counts(tmpl, n_tracks)
    phases = []
    for ph, k in zip(tmpl["phases"], counts):
        rl = ph.get("roles") or ["main"]
        if isinstance(rl, str):
            rl = [rl]
        phases.append({
            "label": ph.get("label"), "roles": list(rl), "arc": ph.get("arc"),
            "bpm_min": ph.get("bpm_min"), "bpm_max": ph.get("bpm_max"),
            "planned": int(k), "share": float(ph.get("share") or 0.0),
        })
    phase_idx = rng.randrange(0, len(phases))
    # постепенно растущий прогресс по фазам
    for i, ph in enumerate(phases):
        if i < phase_idx:
            ph["consumed"] = ph["planned"]
            ph["status"] = "done"
        elif i == phase_idx:
            ph["consumed"] = rng.randint(0, max(0, ph["planned"] - 1))
            ph["status"] = "active"
        else:
            ph["consumed"] = 0
            ph["status"] = "pending"
    phase = phases[phase_idx]
    shift = rng.choice([0.0, 0.0, 0.12, -0.12, 0.24, -0.24])
    peak = min(1.0, max(0.0, float((phase["arc"] or {}).get("peak", 0.7)) + shift))
    ph_ctx = {
        "index": phase_idx, "label": phase["label"],
        "roles": phase["roles"], "consumed": phase["consumed"],
        "planned": phase["planned"],
        "energy_target": round(
            float(planner._energy_arc(
                min(1.0, phase["consumed"] / max(1, phase["planned"])),
                {**{k: max(0.0, min(1.0, float((phase["arc"] or {}).get(k, dv)) + shift))
                    for k, dv in (("start", 35), ("peak", 85), ("end", 40))},
                 "peak_pos": float((phase["arc"] or {}).get("peak_pos", 0.6))})), 3),
        "energy_shift": shift, "paused": rng.random() < 0.08,
    }
    go = 1 if rng.random() > 0.15 else 0
    consume = _pick_tracks(pool, rng, phase, 1 + rng.randint(2, 4), set())
    cur_rec = consume[0]
    up_recs = consume[1:]
    why_cur = (f"фаза «{phase['label']}» · темп {cur_rec['bpm']:.0f} BPM · "
               f"энергия {cur_rec['energy_mean']:.2f}")
    cur = brief(cur_rec, phase["label"], phase["roles"][0], why_cur)
    bpm_center = cur_rec["bpm"]
    up = []
    for rec in up_recs:
        why = (f"фаза «{phase['label']}» · стык с «{cur_rec['name'][:22]}» "
               f"по темпу/ключу · энергия {rec['energy_mean']:.2f}")
        up.append(brief(rec, phase["label"], phase["roles"][0], why))
    mode = rng.choice(["advisor", "advisor", "auto", "manual"])
    total_min = rng.choice([120, 180, 240, 300, 360])
    elapsed = rng.randint(0, total_min)
    rem = total_min - elapsed
    start_dt = datetime(2026, 12, 19, 16, 0) + timedelta(hours=rng.choice([0, 4, 6]))
    end_dt = start_dt + timedelta(minutes=total_min)
    eve = {
        "description": rng.choice([
            f"{tmpl['name']}: {tmpl.get('desc', '')}",
            f"{tmpl.get('desc', tmpl['name'])}, гостей {rng.choice([12, 20, 30, 40, 50])}+",
            f"{tmpl['name'].lower()}, {start_dt.strftime('%H:%M')}–{end_dt.strftime('%H:%M')}",
        ]),
        "template": tmpl["name"], "key": key, "mode": mode,
        "learn_from_user": rng.random() > 0.15,
        "start": start_dt.strftime("%H:%M"), "ends": end_dt.strftime("%H:%M"),
        "remaining_min": float(rem),
        "overtime": False,
        "time_progress": round(elapsed / max(1, total_min), 3),
    }
    ctx = {
        "world": _world(rng), "evening": eve, "phase": ph_ctx,
        "phases": [{"label": p["label"], "roles": p["roles"],
                    "consumed": p["consumed"], "planned": p["planned"],
                    "status": p["status"]} for p in phases],
        "played_count": rng.randint(0, 25), "current": cur, "upcoming": up[:5],
        "queries": {
            "text_query": rng.choice(QUERY_POOL[:4]) if rng.random() < 0.4 else "",
            "extra_query": "", "avoid_query": "",
        },
        "blocked_count": rng.choice([0, 0, 1]), "liked_count": rng.choice([0, 1, 2]),
        "disliked_count": rng.choice([0, 0, 1]),
        "rules": rng.sample([
            "на корпоративах без тяжёлого рэпа",
            "после 01:00 только спокойное",
            "больше русской попсы и диско",
            "в финале — лирика и медляки",
        ], k=rng.randint(0, 2)),
        "past_experience": [],
        "recent_events": [],
    }
    return ctx, tmpl, phase, cur_rec, up_recs, up


def _history(rng, kind=None):
    hist = []
    if rng.random() < 0.28:
        prevs = [
            ("добавь больше романтики и лета", "Усилил смысловой подбор в сторону романтики и лета."),
            ("что дальше?", "Дальше в очереди треки под текущую фазу."),
            ("сделай энергичнее", "Поднимаю энергию и темп в текущей фазе."),
        ]
        u, d = rng.choice(prevs)
        hist = [{"role": "user", "text": u},
                {"role": "director", "text": d}]
        if rng.random() < 0.35:
            hist += [{"role": "user", "text": "спасибо, а теперь спокойнее"},
                     {"role": "director", "text": "Снижаю энергию и делаю звучание мягче."}]
    return hist


def make_example(pool, rng: random.Random, idx: int, mode: str = "train"):
    ctx, tmpl, phase, cur_rec, up_recs, up = make_scenario(pool, rng)
    hist = _history(rng)
    kinds = ["action", "action", "action", "qa"]
    # распределение интентов
    if idx % 11 == 0:
        kinds = ["multi"]
    elif idx % 11 in (1, 4, 6):
        kinds = ["qa"]
    if kinds[0] == "multi" and len(up) >= 2:
        return _make_multi(ctx, up, cur_rec, up_recs, rng, hist)
    if kinds[0] == "qa":
        return _make_qa(ctx, up, cur_rec, up_recs, rng, hist, tmpl, phase)
    return _make_action(ctx, up, cur_rec, up_recs, rng, hist, tmpl, phase)


def _pack(ctx, hist, user, say, actions, meta):
    return {
        "system": director.AGENT_SYSTEM,
        "user": build_user_prompt(ctx, hist, user),
        "answer": json.dumps({"say": say, "actions": actions},
                             ensure_ascii=False),
        "meta": meta,
    }


def _make_action(ctx, up, cur_rec, up_recs, rng, hist, tmpl, phase):
    choices = ["more", "calm", "extend", "delay", "query", "avoid", "block",
               "why", "whatnext", "aboutnext", "time", "state", "compare",
               "aboutcur", "replan", "pause", "resume", "pause", "resume"]
    if ctx["phase"]["index"] < len(tmpl["phases"]) - 1:
        choices += ["next_phase"] * 5 + ["set_phase"] * 4
    kind = rng.choice(choices)
    ph = ctx["phase"]
    cur = ctx["current"]
    if kind == "more":
        user = rng.choice(MORE_PHRASES)
        acts = [{"type": "more_energy", "value": None}]
        say = _say_for_action("more_energy", None, ctx, cur, up)
    elif kind == "calm":
        user = rng.choice(CALM_PHRASES)
        acts = [{"type": "calmer", "value": None}]
        say = _say_for_action("calmer", None, ctx, cur, up)
    elif kind == "next_phase":
        user = rng.choice(NEXT_PHASE_PHRASES)
        acts = [{"type": "next_phase", "value": None}]
        nxt = tmpl["phases"][ph["index"] + 1]
        say = (f"Переходим к фазе «{nxt.get('label')}» и пересобираю ближайшие "
               f"треки под её энергию и настроение.")
    elif kind == "set_phase":
        opts = [p for i, p in enumerate(ctx["phases"]) if i != ph["index"]]
        tgt = rng.choice(opts)
        user = rng.choice(SET_PHASE_PHRASES).format(label=tgt["label"])
        acts = [{"type": "set_phase", "value": tgt["label"]}]
        say = _say_for_action("set_phase", tgt["label"], ctx, cur, up)
    elif kind == "extend":
        m = rng.choice([15, 20, 30, 30, 45, 60])
        user = rng.choice(EXTEND_PHRASES).format(m=m)
        acts = [{"type": "extend_time", "value": m}]
        say = _say_for_action("extend_time", m, ctx, cur, up)
    elif kind == "delay":
        m = rng.choice([10, 15, 20, 30, 30, 45])
        user = rng.choice(DELAY_PHRASES).format(m=m)
        acts = [{"type": "delay_start", "value": m}]
        say = _say_for_action("delay_start", m, ctx, cur, up)
    elif kind == "query":
        q = rng.choice(QUERY_POOL)
        user = rng.choice(SET_QUERY_PHRASES).format(q=q)
        acts = [{"type": "set_query", "value": q}]
        say = _say_for_action("set_query", q, ctx, cur, up)
    elif kind == "avoid":
        a = rng.choice(AVOID_POOL)
        user = rng.choice(AVOID_PHRASES).format(a=a)
        acts = [{"type": "avoid", "value": a}]
        say = _say_for_action("avoid", a, ctx, cur, up)
    elif kind == "block":
        target = rng.choice(up[:2]) if len(up) >= 2 else up[0]
        user = rng.choice(BLOCK_PHRASES).format(name=target["name"])
        acts = [{"type": "block", "value": target["name"]}]
        say = _say_for_action("block", target["name"], ctx, cur, up)
    elif kind == "replan":
        user = rng.choice(REPLAN_PHRASES)
        acts = [{"type": "plan_now", "value": None}]
        say = _say_for_action("plan_now", None, ctx, cur, up)
    elif kind == "pause":
        user = rng.choice(PAUSE_PHRASES)
        acts = [{"type": "pause", "value": None}]
        say = _say_for_action("pause", None, ctx, cur, up)
    elif kind == "resume":
        user = rng.choice(RESUME_PHRASES)
        acts = [{"type": "resume", "value": None}]
        say = _say_for_action("resume", None, ctx, cur, up)
    elif kind == "why":
        user = rng.choice(WHY_PHRASES)
        acts = []
        say = _say_why_current(cur, ctx)
    elif kind == "whatnext":
        user = rng.choice(NEXT_PHRASES)
        acts = []
        say = _say_next(up, ctx)
    elif kind == "aboutnext":
        user = rng.choice(ABOUT_NEXT_PHRASES)
        acts = []
        say = _say_about_next(up)
    elif kind == "time":
        user = rng.choice(TIME_PHRASES)
        acts = []
        say = _say_time(ctx)
    elif kind == "state":
        user = rng.choice(STATE_PHRASES)
        acts = []
        say = _say_state(ctx)
    elif kind == "compare":
        user = rng.choice(COMPARE_PHRASES)
        acts = []
        say = _say_compare(up)
    elif kind == "aboutcur":
        user = rng.choice(ABOUT_CURRENT_PHRASES)
        acts = []
        say = _say_about_current(cur)
    else:
        user = rng.choice(WHY_PHRASES)
        acts = []
        say = _say_why_current(cur, ctx)
    return _pack(ctx, hist, user, say, acts, {"intent": kind})


def _make_multi(ctx, up, cur_rec, up_recs, rng, hist):
    not_last = ctx["phase"]["index"] < len(ctx["phases"]) - 1
    first_opts = ["more", "calm", "extend", "query", "avoid", "delay"]
    if not_last:
        first_opts.append("next_phase")
    first = rng.choice(first_opts)
    # комбинируем с независимым вторым действием (без конфликтующих дублей)
    opts2 = [x for x in ("extend", "query", "avoid", "delay", "next_phase")
             if x != first and (x != "next_phase" or not_last)]
    if not opts2:
        opts2 = ["query", "avoid", "extend"]
    second = rng.choice(opts2)
    ph = ctx["phase"]
    parts, acts, says = [], [], []
    def add(kind):
        if kind == "more":
            parts.append(rng.choice(MORE_PHRASES))
            acts.append({"type": "more_energy", "value": None})
            says.append("поднимаю энергию и темп")
        elif kind == "calm":
            parts.append(rng.choice(CALM_PHRASES))
            acts.append({"type": "calmer", "value": None})
            says.append("снижаю энергию")
        elif kind == "next_phase":
            parts.append(rng.choice(NEXT_PHASE_PHRASES))
            acts.append({"type": "next_phase", "value": None})
            says.append("перехожу к следующей фазе")
        elif kind == "extend":
            m = rng.choice([20, 30, 45])
            parts.append(f"продли на {m} минут")
            acts.append({"type": "extend_time", "value": m})
            says.append(f"продлеваю вечер на {m} минут")
        elif kind == "delay":
            m = rng.choice([15, 30])
            parts.append(f"гости опаздывают на {m} минут")
            acts.append({"type": "delay_start", "value": m})
            says.append(f"сдвигаю старт на {m} минут")
        elif kind == "query":
            q = rng.choice(QUERY_POOL)
            parts.append(rng.choice(SET_QUERY_PHRASES).format(q=q))
            acts.append({"type": "set_query", "value": q})
            says.append(f"усиливаю подбор в сторону «{q}»")
        elif kind == "avoid":
            a = rng.choice(AVOID_POOL)
            parts.append(rng.choice(AVOID_PHRASES).format(a=a))
            acts.append({"type": "avoid", "value": a})
            says.append(f"убираю из подбора «{a}»")
    add(first)
    if second == first:
        second = "avoid" if first != "avoid" else "query"
    add(second)
    user = ", и ".join(parts) + ". Сделай это."
    say = "Понял: " + ", ".join(says) + "."
    if up:
        say += f" Следующий трек — «{up[0]['name']}»."
    return _pack(ctx, hist, user, say, acts, {"intent": "multi"})


def _make_qa(ctx, up, cur_rec, up_recs, rng, hist, tmpl, phase):
    kind = rng.choice(["greet", "help", "where", "aboutnext", "compare",
                       "time", "why"])
    if kind == "greet":
        user = rng.choice(GREET_PHRASES)
        acts = []
        say = (f"На связи! Ведём «{ctx['evening']['template']}», сейчас фаза "
               f"«{ctx['phase']['label']}» — готов подсказать, что дальше, "
               f"или поменять настроение.")
    elif kind == "help":
        user = rng.choice(HELP_PHRASES)
        acts = []
        say = ("Я веду вечер по фазам: могу сделать энергичнее или спокойнее, "
               "перейти к следующей фазе, продлить вечер или сдвинуть старт, "
               "добавить/убрать настроение, убрать конкретный трек. Спроси "
               "«что дальше?», «о чём следующий трек?» или «почему этот трек?».")
    elif kind == "where":
        user = rng.choice(["где мы по плану?", "мы по графику?",
                           "как идём по времени?"])
        acts = []
        say = _say_time(ctx) + " " + _say_state(ctx)
    elif kind == "aboutnext":
        user = rng.choice(ABOUT_NEXT_PHRASES)
        acts = []
        say = _say_about_next(up)
    elif kind == "compare":
        user = rng.choice(COMPARE_PHRASES)
        acts = []
        say = _say_compare(up)
    elif kind == "time":
        user = rng.choice(TIME_PHRASES)
        acts = []
        say = _say_time(ctx)
    else:
        user = rng.choice(WHY_PHRASES)
        acts = []
        say = _say_why_current(ctx["current"], ctx)
    return _pack(ctx, hist, user, say, acts, {"intent": "qa_" + kind})


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-train", type=int, default=1800)
    ap.add_argument("--n-eval", type=int, default=220)
    ap.add_argument("--seed", type=int, default=20261219)
    ap.add_argument("--out-dir", default=str(ROOT / "data"))
    args = ap.parse_args()
    t0 = time.time()
    pool = load_pool()
    print("pool", len(pool), "tracks", flush=True)
    rng_tr = random.Random(args.seed)
    rng_ev = random.Random(args.seed + 777)
    train, eval_rows = [], []
    seen = set()
    for i in range(args.n_train):
        ex = make_example(pool, rng_tr, i, "train")
        key = (ex["user"][-160:], ex["answer"][:80])
        if key in seen:
            continue
        seen.add(key)
        train.append(ex)
        if (i + 1) % 300 == 0:
            print(f"train {i+1}/{args.n_train} ({time.time()-t0:.1f}s)",
                  flush=True)
    for i in range(args.n_eval):
        ex = make_example(pool, rng_ev, i, "eval")
        eval_rows.append(ex)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    tr_path = out / "director_sft.jsonl"
    ev_path = out / "director_sft.eval.jsonl"
    with tr_path.open("w", encoding="utf-8") as f:
        for ex in train:
            f.write(json.dumps(ex, ensure_ascii=False) + "\n")
    with ev_path.open("w", encoding="utf-8") as f:
        for ex in eval_rows:
            f.write(json.dumps(ex, ensure_ascii=False) + "\n")
    # статистика по интентам
    from collections import Counter
    ctr = Counter((ex.get("meta") or {}).get("intent") for ex in train)
    cev = Counter((ex.get("meta") or {}).get("intent") for ex in eval_rows)
    stats = {
        "generated": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "n_train": len(train), "n_eval": len(eval_rows),
        "train_intents": dict(ctr), "eval_intents": dict(cev),
        "avg_user_chars": round(sum(len(ex["user"]) for ex in train)
                                / max(1, len(train)), 1),
        "elapsed_s": round(time.time() - t0, 1),
    }
    (out / "director_sft_meta.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=1), encoding="utf-8")
    print("saved", tr_path, len(train), "|", ev_path, len(eval_rows), flush=True)
    print(json.dumps(stats, ensure_ascii=False)[:900], flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
