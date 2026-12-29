"""Director — ML-дирижёр вечера (агент поверх планировщика и локальной LLM).

Director не сводит треки (это отлаженный движок live/align_fix/stems) и не
подменяет планировщик: он ведёт вечер — понимает запрос/время/фазы, решает,
что и с какой энергией играть дальше, адаптируется к контролам и оценкам,
помнит вечер и общается с диджеем.

Слои:
- State: таймлайн фаз (шаблон), старт/финиш по реальным часам ОС, прогресс
  «сыграно/в очереди», энергия/сдвиг, запреты, 👍/👎, запросы.
- Reflexes (детерминированные, без LLM): фазовый beam-search `planner.plan_set`
  с ролями, дугой, BPM-коридором, bge-смыслом; границы фаз по слотам/времени;
  запрет повторов; guardrails совместимости — всё в планировщике.
- Tools: `progress`, `plan_next`, `extend_queue`, `on_track_started`,
  `feedback`, `apply_actions`.
- Brain (LLM, модель-агностично): Qwen3.5-9B через `llama_runtime`, фолбэк —
  4B `local_llm`; понимает свободные команды в чате и возвращает JSON-действия
  (`{"say": ..., "actions": [...]}`). Без LLM Director продолжает вести вечер
  на рефлексах/последнем плане.
- Memory: события вечера (`data/director_events.jsonl`) и вкус/правила
  (`data/director_memory.json`), которые влияют на следующий выбор треков.
"""
from __future__ import annotations

import json
import functools
import os
import re
import threading
import time
import uuid
from dataclasses import asdict, dataclass, field
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Callable

ROOT = Path(__file__).resolve().parents[1]
MEMORY_PATH = ROOT / "data" / "director_memory.json"
EVENTS_PATH = ROOT / "data" / "director_events.jsonl"

DEFAULT_N_TRACKS = 14
ENERGY_STEP = 0.12
MAX_ENERGY_SHIFT = 0.6
MIN_SKIP_PHASE_CONSUMED = 1

_RU_WEEKDAYS = ("понедельник", "вторник", "среда", "четверг", "пятница",
                "суббота", "воскресенье")
_RU_MONTHS = ("января", "февраля", "марта", "апреля", "мая", "июня", "июля",
              "августа", "сентября", "октября", "ноября", "декабря")

_HOLIDAYS = {
    (1, 1): "Новый год", (1, 2): "новогодние праздники",
    (1, 3): "новогодние праздники", (1, 4): "новогодние праздники",
    (1, 5): "новогодние праздники", (1, 6): "новогодние праздники",
    (1, 7): "Рождество", (1, 8): "новогодние праздники",
    (2, 14): "День святого Валентина", (2, 23): "23 февраля",
    (3, 8): "8 Марта", (5, 1): "Праздник Весны и Труда",
    (5, 9): "День Победы", (6, 12): "День России",
    (9, 1): "День знаний", (11, 4): "День народного единства",
    (12, 31): "Новый год (канун)",
}

_TIME_RANGE_RE = re.compile(
    r"(?<!\d)(\d{1,2})[:.](\d{2})\s*(?:-|–|—|до)\s*(\d{1,2})[:.](\d{2})(?!\d)",
    re.I)
_COUNT_RE = re.compile(r"(\d{1,2})\s*(?:трек|песн|tracks?)", re.I)


# ---------------------------------------------------------------------------
# Время и расписание
# ---------------------------------------------------------------------------

def _now() -> float:
    return time.time()


def _clip(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, float(v)))


def _key(x) -> str:
    if isinstance(x, dict):
        p = x.get("path") or x.get("key") or ""
        return str(p).replace("\\", "/").lower()
    return str(x or "").replace("\\", "/").lower()


def _artist_of(row: dict | None) -> str:
    """Грубое имя исполнителя из имени файла «Artist - Title»."""
    if not isinstance(row, dict):
        return ""
    stem = Path(str(row.get("path") or "")).stem.lower()
    parts = re.split(r"\s+-\s+", stem, maxsplit=1)
    if len(parts) == 2:
        a = re.sub(r"^\d{1,3}[\.\-\_\)]\s*", "", parts[0]).strip()
        a = re.sub(r"[^a-zа-яё0-9]+", " ", a).strip()
        if a and len(a) < 40:
            return a
    return ""


def _season(month: int) -> str:
    if month in (12, 1, 2):
        return "зима"
    if month in (3, 4, 5):
        return "весна"
    if month in (6, 7, 8):
        return "лето"
    return "осень"


def _part_of_day(hour: int) -> str:
    if hour < 5:
        return "ночь"
    if hour < 11:
        return "утро"
    if hour < 17:
        return "день"
    if hour < 23:
        return "вечер"
    return "ночь"


def _holiday_of(d: date) -> str | None:
    name = _HOLIDAYS.get((d.month, d.day))
    if name:
        return name
    # канун Нового года/новогодние каникулы
    if d.month == 12 and d.day >= 29:
        return "Новогодние праздники"
    if d.month == 1 and d.day <= 8:
        return "Новогодние праздники"
    return None


def world_context(ts: float | None = None, tz=None) -> dict:
    """Реальное время/дата/праздник устройства для контекста Director."""
    ts = float(_now() if ts is None else ts)
    dt = (datetime.fromtimestamp(ts, tz) if tz is not None
          else datetime.fromtimestamp(ts).astimezone())
    d = dt.date()
    holiday = _holiday_of(d)
    return {
        "ts": ts,
        "iso": dt.isoformat(timespec="seconds"),
        "local": dt.strftime("%Y-%m-%d %H:%M"),
        "time": dt.strftime("%H:%M"),
        "date": dt.strftime("%d.%m.%Y"),
        "date_ru": f"{d.day} {_RU_MONTHS[d.month - 1]} {d.year}",
        "weekday": _RU_WEEKDAYS[dt.weekday()],
        "weekday_idx": int(dt.weekday()),
        "is_weekend": dt.weekday() >= 5,
        "month": int(d.month),
        "year": int(d.year),
        "season": _season(d.month),
        "part_of_day": _part_of_day(dt.hour),
        "is_evening": dt.hour >= 17 or dt.hour < 4,
        "holiday": holiday,
    }


def world_summary(ts: float | None = None) -> str:
    w = world_context(ts)
    parts = [f"{w['weekday']}, {w['date_ru']}, {w['time']}",
             f"{w['part_of_day']}"]
    if w["is_weekend"]:
        parts.append("выходной")
    if w["holiday"]:
        parts.append("праздник: " + w["holiday"])
    return " · ".join(parts)


def parse_schedule(text: str, now_ts: float | None = None
                   ) -> tuple[float, float | None, float | None]:
    """Время старта/финиша вечера из описания.

    Возвращает (start_ts, end_ts|None, duration_min|None). Понимает
    «22:00–02:00», «с 16:00 до 23:00», «на 2 часа», «90 минут».
    """
    now_ts = float(_now() if now_ts is None else now_ts)
    t = str(text or "")
    now_dt = datetime.fromtimestamp(now_ts).astimezone()
    tz = now_dt.tzinfo

    m = _TIME_RANGE_RE.search(t)
    if m:
        h1, m1, h2, m2 = (int(g) for g in m.groups())
        if (0 <= h1 <= 23 and 0 <= h2 <= 23
                and 0 <= m1 <= 59 and 0 <= m2 <= 59):
            day = now_dt.date()
            s0 = datetime.combine(day, datetime.min.time(), tzinfo=tz).replace(
                hour=h1, minute=m1)
            e0 = datetime.combine(day, datetime.min.time(), tzinfo=tz).replace(
                hour=h2, minute=m2)
            if e0 <= s0:
                e0 += timedelta(days=1)
            sy = s0 - timedelta(days=1)
            ey = e0 - timedelta(days=1)
            start_ts, end_ts = s0.timestamp(), e0.timestamp()
            # сейчас раннее утро после начавшегося вчера вечера
            if (now_ts < start_ts - 12 * 3600
                    and sy.timestamp() - 2 * 3600 <= now_ts <= ey.timestamp()):
                start_ts, end_ts = sy.timestamp(), ey.timestamp()
            # окно сегодня уже давно прошло — вероятно, речь о следующем дне
            elif now_ts > end_ts + 2 * 3600:
                while end_ts < now_ts - 2 * 3600:
                    start_ts += 86400.0
                    end_ts += 86400.0
            dur_min = round((end_ts - start_ts) / 60.0, 1)
            if 15.0 <= dur_min <= 16 * 60:
                return start_ts, end_ts, dur_min

    try:
        from .vibe import _explicit_duration_min

        dur = _explicit_duration_min(t)
    except Exception:  # noqa: BLE001
        dur = None
    if dur:
        return now_ts, now_ts + float(dur) * 60.0, float(dur)
    return now_ts, None, None


# ---------------------------------------------------------------------------
# State
# ---------------------------------------------------------------------------

def _default_phases(tmpl: dict, n_tracks: int) -> list[dict]:
    from .set_templates import phase_counts

    counts = phase_counts(tmpl, int(n_tracks))
    out: list[dict] = []
    for ph, k in zip(tmpl.get("phases") or [], counts):
        roles = ph.get("roles") or ["main"]
        if isinstance(roles, str):
            roles = [roles]
        out.append({
            "label": str(ph.get("label") or roles[0]),
            "roles": [str(r) for r in roles],
            "arc": dict(ph.get("arc") or {}),
            "bpm_min": int(ph.get("bpm_min") or 0),
            "bpm_max": int(ph.get("bpm_max") or 220),
            "share": float(ph.get("share") or 0.0),
            "planned": int(k),
            "consumed": 0,
            "status": "pending",
        })
    if out:
        out[0]["status"] = "active"
    return out


def _director_phases_for_event(tmpl: dict, n_tracks: int, text: str,
                                dur_min: float | None) -> list[dict]:
    """Однофазный шаблон на длинном/многофазном вечере разворачиваем в этапы."""
    import copy

    phases = _default_phases(tmpl, n_tracks)
    defs = tmpl.get("phases") or []
    if len(phases) != 1 or len(defs) != 1:
        return phases
    low = str(text or "").lower()
    cue = bool(re.search(
        r"нескольк\w*\s+фаз|по\s+фазам|весь\s+вечер|сначала|потом|"
        r"в\s+конце|разогрев|препати|постпати|afterparty|"
        r"танцпол.*(?:финал|конец)|финал\b|постепенно", low))
    if not (cue or (dur_min and float(dur_min) >= 120.0) or int(n_tracks) >= 24):
        return phases
    base = defs[0]
    orig_label = str(base.get("label") or "Основной блок")
    orig_roles = list(base.get("roles") or ["main"])
    if isinstance(orig_roles, str):
        orig_roles = [orig_roles]
    arc = dict(base.get("arc") or {"start": 0.35, "peak": 0.8,
                                   "peak_pos": 0.6, "end": 0.4})
    lo = int(base.get("bpm_min") or 90)
    hi = int(base.get("bpm_max") or 140)

    def _ph_def(label: str, share: float, roles: list[str],
                a_start: float, a_peak: float, a_pos: float, a_end: float,
                b_lo: int, b_hi: int) -> dict:
        d = copy.deepcopy(base)
        d["label"] = label
        d["share"] = share
        d["roles"] = list(dict.fromkeys(list(roles)))
        d["arc"] = {"start": max(0.05, min(1.0, a_start)),
                    "peak": max(0.05, min(1.0, a_peak)),
                    "peak_pos": max(0.08, min(0.92, a_pos)),
                    "end": max(0.0, min(1.0, a_end))}
        d["bpm_min"] = max(60, int(b_lo))
        d["bpm_max"] = max(int(b_lo) + 12, int(b_hi))
        return d

    p1 = _ph_def("Разогрев", 0.22, orig_roles + ["preparty", "main"],
                 float(arc.get("start", 0.35)) * 0.7,
                 float(arc.get("peak", 0.8)) * 0.85, 0.5,
                 float(arc.get("end", 0.4)) * 0.9,
                 max(70, lo - 10), hi)
    p2 = _ph_def(orig_label, 0.50, orig_roles,
                 float(arc.get("start", 0.35)),
                 float(arc.get("peak", 0.8)),
                 float(arc.get("peak_pos", 0.6)),
                 float(arc.get("end", 0.4)), lo, hi)
    p3 = _ph_def("Финал", 0.28, orig_roles + ["postparty", "main"],
                 min(0.5, float(arc.get("start", 0.35)) + 0.08),
                 max(0.35, float(arc.get("peak", 0.8)) * 0.7), 0.35,
                 max(0.2, float(arc.get("end", 0.4)) * 0.85),
                 max(70, lo - 12), hi)
    t2 = dict(tmpl)
    t2["phases"] = [p1, p2, p3]
    return _default_phases(t2, n_tracks)


@dataclass
class DirectorState:
    version: int = 1
    session_id: str = ""
    description: str = ""
    template_key: str = ""
    template_name: str = ""
    template_auto: bool = False
    mode: str = "advisor"          # auto | advisor | manual
    learn_from_user: bool = True
    adaptive: bool = True          # реагировать на отклик/пропуски/оценки
    auto_horizon: int = 4          # сколько треков держать впереди
    n_tracks: int = DEFAULT_N_TRACKS
    target_bpm: float | None = None
    start_ts: float = 0.0
    ends_at_ts: float | None = None
    created_ts: float = 0.0
    updated_ts: float = 0.0
    phase_idx: int = 0
    phases: list[dict] = field(default_factory=list)
    played: list[str] = field(default_factory=list)
    queued: list[str] = field(default_factory=list)
    queued_phases: list[int] = field(default_factory=list)
    blocked: list[str] = field(default_factory=list)
    liked: list[str] = field(default_factory=list)
    disliked: list[str] = field(default_factory=list)
    # ключ трека -> [индексы фаз], где трек не вписался в контекст (не «нелюбимый»)
    context_skips: dict = field(default_factory=dict)
    energy_shift: float = 0.0
    diversify: float = 0.0
    current: str | None = None
    current_meta: dict = field(default_factory=dict)
    current_started_ts: float | None = None
    elapsed_audio_s: float = 0.0
    text_query: str = ""
    extra_query: str = ""
    avoid_query: str = ""
    reason: str = ""
    paused: bool = False
    needs_replan: bool = False
    last_action: dict = field(default_factory=dict)
    events_count: int = 0
    input_extra: str = ""
    chat_history: list[dict] = field(default_factory=list)
    chat_summary: str = ""
    reactions: list[dict] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict | None) -> "DirectorState":
        d = dict(data or {})
        names = {f.name for f in cls.__dataclass_fields__.values()}
        clean = {k: v for k, v in d.items() if k in names}
        return cls(**clean)


# ---------------------------------------------------------------------------
# LLM (модель-агностично)
# ---------------------------------------------------------------------------

def default_llm(system: str, user: str, max_new_tokens: int = 500) -> str:
    """9B через наш llama-server, фолбэк — локальная 4B в процессе."""
    from . import llama_runtime

    if llama_runtime.available():
        return llama_runtime.generate(system, user,
                                      max_new_tokens=max_new_tokens,
                                      temperature=0.2)
    from . import local_llm

    if local_llm.available():
        return local_llm.generate(system, user, max_new_tokens=max_new_tokens,
                                  use_adapter=False, temperature=0.2)
    raise RuntimeError("локальная LLM недоступна (нет 9B-рантайма и 4B-модели)")


AGENT_SYSTEM = (
    "Ты — Director, ML-диджей и распорядитель вечера. Ты НЕ сводишь треки "
    "(это делает отлаженный аудио-движок) и НЕ выбираешь конкретные треки "
    "вручную: треки подбирает фазовый планировщик с ролями, BPM/ключом, "
    "энергетической дугой и смысловым поиском по описаниям песен.\n"
    "Твоя работа — вести вечер и быть осмысленным музыкальным собеседником: "
    "понимать мероприятие, время суток и праздник, текущую фазу и её цель по "
    "энергии, что уже сыграно и что в очереди, о чём песни (summary/themes), "
    "реагировать на сообщения диджея и давать понятные музыкальные советы и "
    "команды.\n"
    "У тебя есть контекст устройства (реальное время/дата/день недели/праздник), "
    "таймлайн фаз (start/peak/end энергии), прогресс по трекам и времени, "
    "карточки текущего и следующих треков с описанием смысла/тем, звуковым "
    "паспортом (sound: вокал %, танцевальность, громкость, качество) и "
    "звуковым архетипом (archetype: жанр/темп/вайб), память, правила, "
    "история диалога и опыт прошлых вечеров (past_experience: что заходило, "
    "что убирали).\n"
    "Как отвечать (say):\n"
    "- говори по СМЫСЛУ и ЗВУЧАНИЮ: о настроении и теме песен, о характере "
    "звука (танцевальность, вокал, плотность/бас), о том, почему трек уместен "
    "сейчас (время, фаза, гости, запрос), а не просто перечисляй BPM/ключи;\n"
    "- если спрашивают «почему этот трек» — используй summary/themes и why, "
    "объясни музыкально и человеческим языком;\n"
    "- если спрашивают «что дальше» — назови конкретные следующие треки (из "
    "upcoming) и коротко объясни, зачем они и какой у них смысл/настроение;\n"
    "- если просят совет («гости опаздывают», «хочу романтики», «сделай "
    "бодрее») — дай конкретный совет и при необходимости action;\n"
    "- держи нить разговора по истории диалога, не повторяйся и не "
    "пересказывай весь JSON; 1–3 живых предложения на русском.\n"
    "Верни СТРОГО один JSON-объект без markdown:\n"
    '{"say": "короткий осмысленный ответ/пояснение на русском, 1–3 предложения", '
    '"actions": [ {"type": "...", "value": ...} ]}\n'
    "Допустимые действия (если менять ничего не нужно — пустой список):\n"
    '- {"type": "more_energy"} — добавить энергии и темпа текущей/следующей фазе;\n'
    '- {"type": "calmer"} — снизить энергию и темп;\n'
    '- {"type": "diversify", "value": 0.7} — разбавить подборку/вечер другими '
    "песнями, добавить разнообразия, снизить однообразие темы/жанра во ВСЕХ "
    "фазах (0 — вернуть строгую тему, 0.5–0.8 — заметно разбавить); "
    "используй для «разбавь плейлист», «другие песни», «не только X», "
    "«одно и то же», «разнообразнее» вместо more_energy;\n"
    '- {"type": "next_phase"} — принудительно перейти к следующей фазе;\n'
    '- {"type": "set_phase", "value": индекс_фазы_или_название} — выбрать фазу;\n'
    '- {"type": "phase_planned", "value": {"phase": "название или индекс", '
    '"planned": 2}} — изменить число треков в фазе (уменьшить/увеличить фазу; '
    "например «в препати оставь 2 песни», «уменьши препати», «увеличь "
    "танцпол»); лишние/недостающие треки перераспределяются с соседней фазой;\n"
    '- {"type": "reject", "value": "название/фрагмент пути трека"} — заменить '
    "трек, который не в тему / не сочетается с текущим моментом или фазой "
    "(контекстный пропуск для этой фазы, НЕ «нелюбимый» и без глобального "
    "негатива к треку);\n"
    '- {"type": "extend_time", "value": минуты} — продлить вечер;\n'
    '- {"type": "delay_start", "value": минуты} — сдвинуть старт/таймлайн '
    "вперёд (гости опаздывают, начало задержалось); укажи число минут;\n"
    '- {"type": "pause"} / {"type": "resume"} — держать/продолжить план;\n'
    '- {"type": "set_query", "value": "русская фраза"} — усилить смысловой '
    "поиск (например «русская попса и диско, танцевально» или «нежность, "
    "романтика, лето»);\n"
    '- {"type": "avoid", "value": "русская фраза"} — избегать подобного '
    "звучания/смысла (например «тяжёлый рэп, агрессия»);\n"
    '- {"type": "block", "value": "название/фрагмент пути трека"} — убрать '
    "трек из очереди и не ставить в этом вечере;\n"
    '- {"type": "plan_now"} — пересобрать ближайшие следующие треки;\n'
    '- {"type": "none"} — только ответить, ничего не менять.\n'
    "Правила: не выдумывай BPM, смысл песен и время — используй только "
    "контекст; не предлагай ручное сведение и эффекты; действия должны точно "
    "следовать просьбе диджея. Если просят «больше X» — set_query; если "
    "«убери/не ставь X» — avoid или block (если это конкретный трек); если "
    "трек не подходит к моменту/фазе/соседям, но сам по себе не плохой — "
    "reject (не dislike); если "
    "просят разбавить/разнообразить/добавить другие песни или жалуются что "
    "«только X»/«одно и то же» — diversify, НЕ more_energy. Запрос «весь "
    "плейлист/весь вечер/все фазы» относится ко всему вечеру, а не только к "
    "текущей фазе. На вопрос «что ты сделал?» перечисляй реальные применённые "
    "действия из истории, не выдумывай."
)


# ---------------------------------------------------------------------------
# Director
# ---------------------------------------------------------------------------

def _locked_method(fn):
    @functools.wraps(fn)
    def wrap(self, *args, **kwargs):
        with self._lock:
            return fn(self, *args, **kwargs)
    return wrap


class Director:
    def __init__(self, conn, state: DirectorState | None = None,
                 llm: Callable[..., str] | None = None,
                 now_fn: Callable[[], float] | None = None,
                 memory_path: str | Path | None = None,
                 events_path: str | Path | None = None,
                 db_path: str | Path | None = None):
        self.conn = conn
        if db_path is None and conn is not None:
            try:
                row = conn.execute("PRAGMA database_list").fetchone()
                if row and len(row) > 2 and row[2]:
                    db_path = row[2]
            except Exception:  # noqa: BLE001
                pass
        self.db_path = str(db_path) if db_path else None
        self.state = state or DirectorState()
        self._llm = llm if llm is not None else default_llm
        self._now = now_fn or _now
        self.memory_path = Path(memory_path) if memory_path else MEMORY_PATH
        self.events_path = Path(events_path) if events_path else EVENTS_PATH
        self._memory: dict | None = None
        self._rows_cache: list[dict] | None = None
        self.last_apply_warnings: list[str] = []
        self._lock = threading.RLock()
        if not self.state.session_id:
            self.state.session_id = uuid.uuid4().hex[:10]

    # --- фабрики -----------------------------------------------------------

    @classmethod
    def start_from_template(cls, conn, template_key: str,
                            description: str = "", n_tracks: int = 0,
                            target_bpm: float | None = None,
                            mode: str = "advisor",
                            learn_from_user: bool = True,
                            now: float | None = None,
                            **kwargs) -> "Director":
        from .set_templates import DEFAULT_TEMPLATE, TEMPLATES

        now_ts = float(_now() if now is None else now)
        key = template_key if template_key in TEMPLATES else DEFAULT_TEMPLATE
        tmpl = TEMPLATES[key]
        text = str(description or "").strip()
        sched_start, sched_end, dur_min = parse_schedule(text, now_ts)
        n = int(n_tracks or 0)
        if n <= 0:
            if text:
                m = _COUNT_RE.search(text)
                if m:
                    try:
                        n = int(m.group(1))
                    except ValueError:
                        n = 0
            if n <= 0 and dur_min:
                n = int(round(float(dur_min) / 4.3))
            if n <= 0:
                n = DEFAULT_N_TRACKS
        n = max(2, min(40, n))
        start_ts = sched_start if text else now_ts
        state = DirectorState(
            session_id=uuid.uuid4().hex[:10],
            description=text, template_key=key,
            template_name=str(tmpl.get("name") or key),
            mode=str(mode or "advisor"),
            learn_from_user=bool(learn_from_user),
            n_tracks=n,
            target_bpm=(float(target_bpm) if target_bpm else None),
            start_ts=float(start_ts), ends_at_ts=sched_end,
            created_ts=now_ts, updated_ts=now_ts,
            phase_idx=0,
            phases=_director_phases_for_event(tmpl, n, text, dur_min),
        )
        obj = cls(conn, state, now_fn=(lambda: now_ts) if now is not None else None,
                  **kwargs)
        obj._log_event("start", now=now_ts, template=key, n_tracks=n,
                       description=text[:200], ends_at_ts=sched_end)
        return obj

    @classmethod
    def start_from_description(cls, conn, description: str,
                               n_tracks: int = 0,
                               target_bpm: float | None = None,
                               mode: str = "advisor",
                               learn_from_user: bool = True,
                               now: float | None = None,
                               interpreter=None, **kwargs) -> "Director":
        """Описание → conductor (9B/4B) понимает шаблон → Director-сессия."""
        text = str(description or "").strip()
        if not text:
            raise ValueError("пустое описание вечера")
        spec: dict = {}
        try:
            if interpreter is None:
                from .conductor import interpret as interpreter
            spec = interpreter(text) or {}
        except Exception as e:  # noqa: BLE001
            try:
                from .conductor import heuristic_spec

                spec = heuristic_spec(text)
                spec["reason"] = (str(spec.get("reason") or "")
                                  + f" (LLM: {e})")[:240]
            except Exception:  # noqa: BLE001
                spec = {}
        key = str(spec.get("template") or "")
        n = int(n_tracks or 0) or int(spec.get("n_tracks") or 0)
        obj = cls.start_from_template(
            conn, key, description=text, n_tracks=n,
            target_bpm=target_bpm, mode=mode,
            learn_from_user=learn_from_user, now=now, **kwargs)
        obj.state.template_auto = True
        obj.state.text_query = str(spec.get("text_query") or "")
        obj.state.reason = str(spec.get("reason") or "")
        obj.state.last_action = {"action": "interpret", "spec": spec}
        obj._log_event("interpret", now=obj._now(), spec=spec)
        return obj

    @classmethod
    def from_dict(cls, conn, data: dict, **kwargs) -> "Director":
        payload = data.get("state") if isinstance(data, dict) and "state" in data else data
        return cls(conn, DirectorState.from_dict(payload), **kwargs)

    def to_dict(self) -> dict:
        return {"state": self.state.to_dict()}

    # --- память и события --------------------------------------------------

    def memory(self) -> dict:
        if self._memory is not None:
            return self._memory
        mem: dict = {"track_bias": {}, "rules": [], "updated": None}
        try:
            if self.memory_path.exists():
                raw = json.loads(self.memory_path.read_text(encoding="utf-8"))
                if isinstance(raw, dict):
                    mem.update(raw)
        except Exception:  # noqa: BLE001
            pass
        if not isinstance(mem.get("track_bias"), dict):
            mem["track_bias"] = {}
        if not isinstance(mem.get("rules"), list):
            mem["rules"] = []
        self._memory = mem
        return mem

    @_locked_method
    def save_memory(self) -> None:
        try:
            mem = self.memory()
            mem["updated"] = datetime.fromtimestamp(
                self._now()).astimezone().isoformat(timespec="seconds")
            self.memory_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.memory_path.with_name(self.memory_path.name + ".tmp")
            tmp.write_text(json.dumps(mem, ensure_ascii=False, indent=1),
                           encoding="utf-8")
            for attempt in range(5):
                try:
                    os.replace(tmp, self.memory_path)
                    break
                except PermissionError:
                    if attempt >= 4:
                        raise
                    time.sleep(0.1 * (attempt + 1))
        except Exception:  # noqa: BLE001
            pass

    def _log_event(self, kind: str, now: float | None = None, **payload) -> None:
        rec = {"ts": round(float(self._now() if now is None else now), 3),
               "iso": datetime.fromtimestamp(
                   float(self._now() if now is None else now)).astimezone()
               .isoformat(timespec="seconds"),
               "session": self.state.session_id, "kind": str(kind)}
        rec.update(payload)
        self.state.events_count = int(self.state.events_count or 0) + 1
        try:
            self.events_path.parent.mkdir(parents=True, exist_ok=True)
            with self.events_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        except Exception:  # noqa: BLE001
            pass

    def recent_events(self, limit: int = 6) -> list[dict]:
        try:
            if not self.events_path.exists():
                return []
            lines = self.events_path.read_text(
                encoding="utf-8", errors="replace").splitlines()[-int(limit):]
            out = []
            for ln in lines:
                try:
                    rec = json.loads(ln)
                    if isinstance(rec, dict):
                        out.append({k: rec[k] for k in
                                    ("iso", "kind", "session", "say", "phase",
                                     "label") if k in rec})
                except Exception:  # noqa: BLE001
                    continue
            return out
        except Exception:  # noqa: BLE001
            return []

    # --- прогресс/время ----------------------------------------------------

    def active_phase(self) -> dict:
        st = self.state
        if not st.phases:
            return {"label": "Основа", "roles": ["main"], "arc": {},
                    "bpm_min": 0, "bpm_max": 220, "share": 1.0,
                    "planned": 1, "consumed": 0, "status": "active"}
        st.phase_idx = max(0, min(st.phase_idx, len(st.phases) - 1))
        return st.phases[st.phase_idx]

    def _skip_empty_phases(self) -> None:
        """Пропустить фазы с planned=0 (маленькое n на многфазном шаблоне)."""
        st = self.state
        while (st.phases and st.phase_idx < len(st.phases) - 1
               and int(st.phases[st.phase_idx].get("planned") or 0) <= 0):
            st.phases[st.phase_idx]["status"] = "done"
            st.phase_idx += 1
            st.phases[st.phase_idx]["status"] = "active"

    def shifted_arc(self, phase: dict | None = None) -> dict:
        ph = phase or self.active_phase()
        arc = dict(ph.get("arc") or
                   {"start": 0.35, "peak": 0.85, "peak_pos": 0.6, "end": 0.4})
        sh = float(self.state.energy_shift or 0.0)
        out = {}
        for k, default in (("start", 0.35), ("peak", 0.85), ("end", 0.4)):
            try:
                base = float(arc.get(k, default))
            except (TypeError, ValueError):
                base = default
            out[k] = _clip(base + sh, 0.0, 1.0)
        try:
            out["peak_pos"] = _clip(float(arc.get("peak_pos", 0.6)), 0.08, 0.92)
        except (TypeError, ValueError):
            out["peak_pos"] = 0.6
        out["peak"] = max(out["peak"], out["start"], out["end"])
        return out

    def target_energy(self, now: float | None = None) -> float:
        from .planner import _energy_arc

        ph = self.active_phase()
        arc = self.shifted_arc(ph)
        planned = max(1, int(ph.get("planned") or 1))
        consumed = int(ph.get("consumed") or 0)
        count_frac = _clip(consumed / planned, 0.0, 1.0)
        frac = count_frac
        # если задано время фазы — берём долю внутри временного окна фазы
        st = self.state
        if st.ends_at_ts and st.ends_at_ts > st.start_ts:
            now_ts = float(self._now() if now is None else now)
            total = st.ends_at_ts - st.start_ts
            shares = [max(0.0, float(p.get("share") or 0.0)) for p in st.phases]
            tot = sum(shares) or 1.0
            p_start = sum(shares[:st.phase_idx]) / tot
            p_len = shares[st.phase_idx] / tot if st.phases else 1.0
            p = (now_ts - st.start_ts) / total
            if p_len > 1e-6:
                if p < p_start:
                    # фаза уже началась по счёту треков раньше времени —
                    # не откатываем дугу в самое начало
                    frac = count_frac
                else:
                    frac = _clip((p - p_start) / p_len, 0.0, 1.0)
        return float(_energy_arc(frac, arc))

    @_locked_method
    def sync_time(self, now: float | None = None) -> None:
        """Передвигает фазу по реальному времени (опоздание/затяжка вечера)."""
        now_ts = float(self._now() if now is None else now)
        st = self.state
        if not st.phases:
            return
        if not (st.start_ts and st.ends_at_ts and st.ends_at_ts > st.start_ts):
            return
        total = st.ends_at_ts - st.start_ts
        p = _clip((now_ts - st.start_ts) / total, 0.0, 1.0)
        shares = [max(0.0, float(ph.get("share") or 0.0)) for ph in st.phases]
        tot = sum(shares) or 1.0
        cum = 0.0
        expected = 0
        for i, s in enumerate(shares):
            cum += s / tot
            if p >= cum - 1e-9 and i < len(st.phases) - 1:
                expected = i + 1
        cur = st.phases[st.phase_idx]
        prev_idx = st.phase_idx
        if expected > st.phase_idx and int(cur.get("consumed") or 0) >= MIN_SKIP_PHASE_CONSUMED:
            while st.phase_idx < expected:
                st.phases[st.phase_idx]["status"] = "done"
                st.phase_idx += 1
                st.phases[st.phase_idx]["status"] = "active"
                self._log_event("phase_time", now=now_ts,
                                phase=st.phase_idx,
                                label=st.phases[st.phase_idx].get("label"))
        if int(st.phase_idx) != int(prev_idx):
            self._drop_queued_other_phase(keep_from=int(st.phase_idx))
            st.needs_replan = True
        self._advance_by_count(now=now_ts)
        self._skip_empty_phases()

    def _advance_by_count(self, now: float | None = None) -> bool:
        st = self.state
        moved = False
        while (st.phase_idx < len(st.phases) - 1
               and int(st.phases[st.phase_idx].get("consumed") or 0)
               >= max(1, int(st.phases[st.phase_idx].get("planned") or 1))):
            st.phases[st.phase_idx]["status"] = "done"
            st.phase_idx += 1
            st.phases[st.phase_idx]["status"] = "active"
            moved = True
            self._log_event("phase_done", now=now,
                            phase=st.phase_idx,
                            label=st.phases[st.phase_idx].get("label"))
        if moved:
            self._drop_queued_other_phase(keep_from=int(st.phase_idx))
            st.needs_replan = True
        if st.phases:
            st.phases[st.phase_idx]["status"] = "active"
        return moved

    def _phase_time_bounds(self) -> list[dict]:
        st = self.state
        out = []
        if not (st.start_ts and st.ends_at_ts and st.ends_at_ts > st.start_ts):
            return out
        shares = [max(0.0, float(ph.get("share") or 0.0)) for ph in st.phases]
        tot = sum(shares) or 1.0
        total = st.ends_at_ts - st.start_ts
        acc = 0.0
        for ph in st.phases:
            frac = shares[len(out)] / tot if shares else 1.0 / max(1, len(st.phases))
            a = st.start_ts + acc * total
            acc += frac
            b = st.start_ts + acc * total
            out.append({"start_ts": a, "end_ts": b})
        return out

    @_locked_method
    def progress(self, now: float | None = None) -> dict:
        now_ts = float(self._now() if now is None else now)
        st = self.state
        ph = self.active_phase()
        bounds = self._phase_time_bounds()
        world = world_context(now_ts)
        remaining_min = None
        time_progress = None
        overtime = False
        start_local = end_local = ""
        if st.start_ts:
            start_local = datetime.fromtimestamp(st.start_ts).strftime("%H:%M")
        if st.ends_at_ts:
            end_local = datetime.fromtimestamp(st.ends_at_ts).strftime("%H:%M")
            remaining_min = round((st.ends_at_ts - now_ts) / 60.0, 1)
            overtime = remaining_min < 0
        if st.start_ts and st.ends_at_ts and st.ends_at_ts > st.start_ts:
            time_progress = _clip((now_ts - st.start_ts) /
                                  (st.ends_at_ts - st.start_ts), 0.0, 1.0)
        planned = max(1, int(ph.get("planned") or 1))
        consumed = int(ph.get("consumed") or 0)
        phases_out = []
        for i, p in enumerate(st.phases):
            d = {"index": i, "label": p.get("label"),
                 "roles": list(p.get("roles") or []),
                 "planned": int(p.get("planned") or 0),
                 "consumed": int(p.get("consumed") or 0),
                 "status": p.get("status") or "pending",
                 "share": float(p.get("share") or 0.0)}
            if i < len(bounds):
                d["start_local"] = datetime.fromtimestamp(
                    bounds[i]["start_ts"]).strftime("%H:%M")
                d["end_local"] = datetime.fromtimestamp(
                    bounds[i]["end_ts"]).strftime("%H:%M")
            phases_out.append(d)
        return {
            "session_id": st.session_id,
            "mode": st.mode,
            "template_key": st.template_key,
            "template_name": st.template_name,
            "description": st.description,
            "phase_idx": st.phase_idx,
            "phase_label": ph.get("label"),
            "phase_roles": list(ph.get("roles") or []),
            "phase_consumed": consumed,
            "phase_planned": planned,
            "phase_progress": _clip(consumed / planned, 0.0, 1.0),
            "phases": phases_out,
            "time_progress": time_progress,
            "time_start": start_local,
            "time_end": end_local,
            "remaining_min": remaining_min,
            "overtime": overtime,
            "energy_target": round(self.target_energy(now_ts), 3),
            "energy_shift": round(float(st.energy_shift), 3),
            "played_count": len(st.played),
            "n_tracks": st.n_tracks,
            "paused": bool(st.paused),
            "current": dict(st.current_meta or {}),
            "world": world,
            "world_summary": world_summary(now_ts),
            "phase_bpm_min": int(ph.get("bpm_min") or 0),
            "phase_bpm_max": int(ph.get("bpm_max") or 220),
            "phase_arc": self.shifted_arc(ph),
            "adaptive": bool(getattr(st, "adaptive", True)),
            "learn_from_user": bool(st.learn_from_user),
            "diversify": round(float(getattr(st, "diversify", 0.0) or 0.0), 2),
            "auto_horizon": int(getattr(st, "auto_horizon", 4) or 4),
            "target_bpm": st.target_bpm,
            "context_skips_count": len(self._context_skip_keys(int(st.phase_idx))),
            "reactions": [dict(x) for x in (st.reactions or [])[-8:]
                          if isinstance(x, dict)],
        }

    # --- выбор треков ------------------------------------------------------

    def _open_conn(self):
        """Соединение для текущего потока (sqlite3 нельзя шарить между потоками)."""
        if self.db_path:
            from . import db as dbmod

            return dbmod.connect(self.db_path), True
        return self.conn, False

    @staticmethod
    def _close_conn(conn, own: bool) -> None:
        if own and conn is not None:
            try:
                conn.close()
            except Exception:  # noqa: BLE001
                pass

    def _rows(self) -> list[dict]:
        from . import planner

        if self._rows_cache is not None:
            return self._rows_cache
        conn, own = self._open_conn()
        try:
            return planner._rows(conn)
        finally:
            self._close_conn(conn, own)

    def _bonuses(self, rows: list[dict], phase: dict) -> dict[str, float]:
        from . import planner
        from .set_templates import _phase_bonus

        try:
            sem = dict(_semantic_bonus_map(self.state, rows) or {})
        except Exception:  # noqa: BLE001
            sem = {}
        # тематическая семантика шаблона (Новый год/дети/попса/...): строгие
        # темы получают приоритет над общим описанием, иначе в новогодний сет
        # попадают случайные треки из папки «тематические»
        tmpl_info = {}
        try:
            from .set_templates import TEMPLATES

            tmpl_info = TEMPLATES.get(self.state.template_key) or {}
        except Exception:  # noqa: BLE001
            tmpl_info = {}
        theme_strict = float(tmpl_info.get("theme_strict") or 0.0)
        tb: dict[str, float] = {}
        try:
            if tmpl_info.get("theme_query"):
                from .theme_semantics import theme_bonus_map

                uq = " ".join(x for x in (self.state.extra_query,
                                          self.state.text_query) if x)
                tb = theme_bonus_map(self.state.template_key, rows,
                                     user_query=uq, db_path=self.db_path)
        except Exception:  # noqa: BLE001
            tb = {}
        if tb:
            div = _clip(float(getattr(self.state, "diversify", 0.0) or 0.0),
                        0.0, 1.0)
            if div > 0.01:
                # «разбавить подборку»: ослабляем тему и убираем штраф за
                # не-тематические треки, чтобы в очередь шли другие песни
                tb2: dict[str, float] = {}
                for k, v in tb.items():
                    v = float(v)
                    if theme_strict >= 0.6:
                        if v > 0:
                            v *= max(0.08, 1.0 - 0.95 * div)
                        else:
                            v *= max(0.0, 1.0 - 1.3 * div)
                    else:
                        v *= max(0.2, 1.0 - 0.7 * div)
                    tb2[k] = v
                tb = tb2
            if theme_strict >= 0.6:
                bonus = {k: 0.18 * float(v) for k, v in sem.items()}
                for k, v in tb.items():
                    bonus[k] = float(bonus.get(k, 0.0)) + float(v)
            else:
                bonus = dict(sem)
                for k, v in tb.items():
                    bonus[k] = float(bonus.get(k, 0.0)) + float(v)
        else:
            bonus = sem
        # вайб-фасеты (романтика/лето/грусть/танцы/клуб/ретро/...): мягкий
        # приоритет по смыслу + перенос вайба по звучанию (MERT/CLAP)
        try:
            from .vibe_facets import facet_bonus_map

            qtext = " ".join(x for x in (self.state.description,
                                         self.state.text_query) if x)
            fb = facet_bonus_map(self.state.template_key, text=qtext,
                                 extra_query=self.state.extra_query, rows=rows)
            if fb:
                fscale = 0.25 if theme_strict >= 0.6 else 1.0
                for k, v in fb.items():
                    bonus[k] = float(bonus.get(k, 0.0)) + fscale * float(v)
        except Exception:  # noqa: BLE001
            pass
        try:
            pb = _phase_bonus(rows, phase, planner)
            for k, v in pb.items():
                bonus[k] = bonus.get(k, 0.0) + float(v)
        except Exception:  # noqa: BLE001
            pass
        # явный вклад энергии/темпа: more_energy/calmer реально смещают выбор
        # в сторону более энергичных/спокойных треков, а не только цифру в UI
        try:
            er = planner._energy_ranks(rows)
            te = float(self.target_energy())
            for r in rows:
                k = planner._track_key(r)
                e = er.get(k)
                if e is None:
                    continue
                bonus[k] = float(bonus.get(k, 0.0)) - 0.65 * abs(
                    float(e) - te)
        except Exception:  # noqa: BLE001
            pass
        # мягкий, но заметный штраф за выход BPM за коридор фазы (плавность
        # перехода фаза→фаза: постпати не должно улетать в 150+ BPM)
        try:
            lo = float(phase.get("bpm_min") or 0.0)
            hi = float(phase.get("bpm_max") or 240.0)
            if lo > 0 and hi > lo:
                import math as _math

                for r in rows:
                    try:
                        bpm = float(r.get("bpm") or 0.0)
                    except (TypeError, ValueError):
                        bpm = 0.0
                    if bpm <= 0:
                        continue
                    if bpm < lo - 2.0:
                        excess = _math.log2((lo - 2.0) / max(1.0, bpm))
                    elif bpm > hi + 2.0:
                        excess = _math.log2(bpm / (hi + 2.0))
                    else:
                        excess = 0.0
                    if excess > 0:
                        k = planner._track_key(r)
                        bonus[k] = bonus.get(k, 0.0) - min(2.2, 2.5 * excess)
        except Exception:  # noqa: BLE001
            pass
        mem_bias = self.memory().get("track_bias") or {}
        disliked = {_key(k) for k in self.state.disliked}
        blocked = {_key(k) for k in self.state.blocked}
        for r in rows:
            k = planner._track_key(r)
            b = 0.0
            try:
                b += 0.35 * float(mem_bias.get(k, 0.0) or 0.0)
            except (TypeError, ValueError):
                pass
            if k in disliked:
                b -= 2.0
            if k in blocked:
                b -= 3.0
            if b:
                bonus[k] = bonus.get(k, 0.0) + b
        # контекстная несочетаемость пары: «после этого трека такой не ставить»
        try:
            prev_k = _key(self.state.current or (
                self.state.played[-1] if self.state.played else ""))
            pm = self.memory().get("pair_mismatch") or {}
            mrow = pm.get(prev_k) if isinstance(pm, dict) else None
            if isinstance(mrow, dict) and mrow:
                for r in rows:
                    k = planner._track_key(r)
                    w = mrow.get(k)
                    if not w:
                        continue
                    try:
                        wv = float(w)
                    except (TypeError, ValueError):
                        wv = 0.0
                    if wv:
                        bonus[k] = float(bonus.get(k, 0.0)) + max(-2.0, wv)
        except Exception:  # noqa: BLE001
            pass
        # звуковые признаки (Sound Card / MERT-архетип): мягко, совместимость
        # важнее. На танцполе/пике тянем танцевальные треки, в спокойной фазе —
        # менее «долбёжные»; избегаем двух треков одного архетипа подряд.
        try:
            from . import music_archetypes, sound_cards

            ai = music_archetypes.get_archetype_index()
            seed_key = _key(self.state.current or (
                self.state.played[-1] if self.state.played else ""))
            seed_arch = None
            if ai is not None and seed_key:
                for r in rows:
                    if planner._track_key(r) == seed_key:
                        inf = ai.info(r)
                        seed_arch = inf.get("id") if inf else None
                        break
            arc = dict(phase.get("arc") or {})
            peak = float(arc.get("peak", 0.65)) + float(
                self.state.energy_shift or 0.0)
            peak = _clip(peak, 0.0, 1.0)
            for r in rows:
                k = planner._track_key(r)
                b = 0.0
                card = sound_cards.get_card(r)
                if card:
                    dance = float(card.get("dance_proxy") or 0.0)
                    if peak >= 0.70:
                        b += 0.34 * (dance - 0.62)
                    elif peak <= 0.45:
                        b += 0.22 * (0.58 - dance)
                    flags = set((card.get("quality") or {}).get("flags") or [])
                    if "clipped" in flags:
                        b -= 0.08
                    if "overcompressed" in flags:
                        b -= 0.05
                    vocal = float(card.get("vocal_frac") or 0.0)
                    prefs = {
                        "club_peak": (0.22, 0.75), "club_night": (0.32, 0.45),
                        "lounge_fon": (0.32, 0.38), "lounge_final": (0.32, 0.38),
                        "postparty_spad": (0.40, 0.20),
                    }.get(str(self.state.template_key))
                    if prefs:
                        b += prefs[1] * (prefs[0] - vocal)
                if ai is not None and seed_arch is not None:
                    inf = ai.info(r)
                    if inf and inf.get("id") is not None \
                            and int(inf["id"]) == int(seed_arch):
                        b -= 0.18
                if b:
                    bonus[k] = bonus.get(k, 0.0) + b
        except Exception:  # noqa: BLE001
            pass
        # контекстный фидбек-ранкер: фаза × звуковой архетип (память прошлых
        # вечеров/текущего вечера: 👍/👎/«не то»)
        try:
            ab = (self.memory().get("archetype_bias") or {}).get(
                str(phase.get("label") or "")) or {}
            if ab:
                from . import music_archetypes

                ai = music_archetypes.get_archetype_index()
                if ai is not None:
                    for r in rows:
                        inf = ai.info(r)
                        if not inf or inf.get("id") is None:
                            continue
                        sc = float(ab.get(str(inf["id"]), 0.0) or 0.0)
                        if abs(sc) > 1e-6:
                            k = planner._track_key(r)
                            bonus[k] = bonus.get(k, 0.0) + _clip(
                                0.25 * sc, -0.5, 0.5)
        except Exception:  # noqa: BLE001
            pass
        return {k: _clip(v, -2.5, 2.5) for k, v in bonus.items()}

    def _pick_start(self, rows: list[dict], phase: dict, role_of: dict,
                    allowed_roles: set[str], exclude: set[str], arc: dict,
                    bonus: dict[str, float], allow_off: bool,
                    now: float | None = None,
                    role_penalty: float = 2.2) -> dict | None:
        """Стартовый трек фазы (когда нет seed): BPM-коридор + целевая энергия."""
        import math
        import random

        from . import compat, planner

        lo = float(phase.get("bpm_min") or 0.0)
        hi = float(phase.get("bpm_max") or 240.0)
        target_e = self.target_energy(now)
        erank = planner._energy_ranks(rows)
        base_rows: list[dict] = []
        for r in rows:
            k = planner._track_key(r)
            if k in exclude:
                continue
            try:
                bpm = float(r.get("bpm") or 0.0)
            except (TypeError, ValueError):
                bpm = 0.0
            if bpm <= 0:
                continue
            if lo > 0 and hi > lo and not (lo - 2.0 <= bpm <= hi + 2.0):
                continue
            role = role_of.get(k)
            off = 1 if (role and role not in allowed_roles) else 0
            if off and not allow_off:
                continue
            base_rows.append(r)
        weights: list[tuple[float, dict]] = []
        for r in base_rows:
            k = planner._track_key(r)
            role = role_of.get(k)
            off = 1 if (role and role not in allowed_roles) else 0
            b = float(bonus.get(k, 0.0))
            e = float(erank.get(k, 0.5))
            # старт вечера не должен быть «одиноким» по BPM/ключу: иначе второй
            # трек вынужденно получит красный стык
            nb = 0
            for o in base_rows:
                if o is r:
                    continue
                try:
                    if compat.transition_compat(r, o)["level"] != "red":
                        nb += 1
                except Exception:  # noqa: BLE001
                    pass
                if nb >= 4:
                    break
            support = 0.25 + 0.75 * min(1.0, nb / 4.0)
            w = math.exp(-abs(e - target_e) / 0.18
                         + max(-1.8, min(1.8, b))
                         - (role_penalty if off else 0.0)) * support
            if w > 0:
                weights.append((w, r))
        if not weights:
            return None
        total = sum(w for w, _ in weights)
        x = random.random() * total
        acc = 0.0
        for w, r in weights:
            acc += w
            if x <= acc:
                return r
        return weights[-1][1]

    def _explain(self, r: dict, prev: dict | None, phase: dict,
                 bonus: float, target_e: float) -> str:
        from . import compat

        roles = phase.get("roles") or ["main"]
        role = str(roles[0]) if roles else "main"
        bits = [f"фаза «{phase.get('label')}»", f"роль {role}"]
        if prev is not None:
            try:
                c = compat.transition_compat(prev, r)
                bits.append(f"стык {c['label'].lower()} ({c['score']:.2f})")
            except Exception:  # noqa: BLE001
                pass
        try:
            bits.append(f"энергия {float(r.get('energy_mean') or 0.0):.2f}"
                        f" → цель {target_e:.2f}")
        except (TypeError, ValueError):
            pass
        if bonus >= 0.35:
            bits.append(f"смысл/вайб +{bonus:.1f}")
        elif bonus <= -0.5:
            bits.append(f"штраф {bonus:.1f}")
        try:
            from . import music_archetypes, sound_cards

            card = sound_cards.get_card(r)
            if card:
                line = []
                if card.get("dance_proxy") is not None:
                    line.append(f"танц {float(card['dance_proxy']):.2f}")
                if card.get("vocal_frac") is not None:
                    line.append(f"вокал {float(card['vocal_frac']) * 100:.0f}%")
                if line:
                    bits.append(", ".join(line))
            ai = music_archetypes.get_archetype_index()
            if ai is not None:
                name = ai.name(r)
                if name:
                    short = name.split(" · ")[0]
                    if short and short not in bits:
                        bits.append("звук: " + short)
        except Exception:  # noqa: BLE001
            pass
        gap = _library_gap_note(self.state.template_key)
        if gap:
            bits.append("без реальных детских песен — светлый семейный фолбэк")
        return " · ".join(bits)

    @_locked_method
    def plan_next(self, horizon: int = 4, now: float | None = None) -> list[dict]:
        """Спланировать следующие треки от текущего/последнего сыгранного."""
        from . import planner
        from .roles import role_map_for_rows
        from .set_templates import TEMPLATES

        now_ts = float(self._now() if now is None else now)
        self.sync_time(now_ts)
        st = self.state
        if not st.phases:
            return []
        self._skip_empty_phases()
        ph = self.active_phase()
        rows = self._rows()
        if not rows:
            return []
        role_of = role_map_for_rows(rows, key_fn=planner._track_key)
        tmpl = TEMPLATES.get(st.template_key) or {}
        overlap = max(0.0, float(tmpl.get("overlap", 0.10)))
        theme_strict = float(tmpl.get("theme_strict") or 0.0)
        diversify = _clip(float(getattr(st, "diversify", 0.0) or 0.0),
                          0.0, 1.0)
        exclude = {_key(k) for k in st.played} | {_key(k) for k in st.queued} \
            | {_key(k) for k in st.blocked}
        # та же песня в другом файле/написании не должна вернуться в другой фазе
        # или при доборе очереди (dedupe внутри одного plan_set не ловит это)
        try:
            from . import dedupe as _dedupe

            _grp = {_dedupe.group_key(r) for r in rows
                    if planner._track_key(r) in exclude}
            if _grp:
                exclude |= {planner._track_key(r) for r in rows
                            if _dedupe.group_key(r) in _grp}
        except Exception:  # noqa: BLE001
            pass
        # контекстные пропуски текущей фазы: трек не вписался в этот момент,
        # значит замену подбираем без него (но в другой фазе он доступен)
        ctx_skip: set[str] = set()
        try:
            ctx_skip = self._context_skip_keys(int(st.phase_idx))
        except Exception:  # noqa: BLE001
            ctx_skip = set()
        if ctx_skip:
            exclude |= ctx_skip
        # строгая тема (Новый год и т.п.): если в библиотеке достаточно
        # тематических треков, не даём планировщику добирать несовпадающие
        # песни только ради BPM/совместимости.
        # якорный вайб-пул шаблона: для стилевых/настроенческих шаблонов
        # (клуб, лаунж, попса/диско, ретро, медляки...) не даём планировщику
        # уходить в чужой вайб под видом «разнообразия»/ролей. Если диджей
        # задал явный запрос (extra_query/text_query), пул не ограничиваем —
        # запрос важнее шаблона.
        anchored = False
        try:
            from .vibe_facets import TEMPLATE_ANCHORS, template_pool

            if (TEMPLATE_ANCHORS.get(st.template_key)
                    and diversify < 0.35
                    and not (st.extra_query or st.text_query)):
                pool_n = max(int(horizon), int(getattr(st, "n_tracks", 0) or 0))
                pool = template_pool(st.template_key, rows, n_tracks=pool_n)
                if pool:
                    rest = [r for r in rows
                            if planner._track_key(r) in pool
                            and planner._track_key(r) not in exclude]
                    if len(rest) >= max(24, int(horizon) * 3):
                        exclude |= {planner._track_key(r) for r in rows
                                    if planner._track_key(r) not in pool}
                        anchored = True
                    else:
                        # пул почти исчерпан (длинный вечер/перебор) — оставляем
                        # только мягкие вайб-бонусы, чтобы не было красных стыков
                        pool = None
        except Exception:  # noqa: BLE001
            anchored = False
        strict_exclude: set[str] = set()
        if theme_strict >= 0.6 and diversify < 0.35:
            try:
                from .theme_semantics import theme_match_keys

                uq_t = " ".join(x for x in (st.extra_query, st.text_query) if x)
                strong = theme_match_keys(st.template_key, rows, user_query=uq_t,
                                          min_bonus=1.0, db_path=self.db_path)
                if strong:
                    strict_exclude = {planner._track_key(r) for r in rows
                                      if planner._track_key(r) not in strong}
                    exclude |= strict_exclude
            except Exception:  # noqa: BLE001
                pass
        seed = st.current or (st.played[-1] if st.played else None)
        seed_key = _key(seed) if seed else None
        arc = self.shifted_arc(ph)
        bonus = self._bonuses(rows, ph)
        roles = set(str(x) for x in (ph.get("roles") or ["main"]))
        h = max(1, int(horizon))
        # сколько треков подходящей роли и в BPM-коридоре фазы реально есть:
        # если роль — крошечная папка (например постпати из 12 треков), роли
        # становятся мягким приоритетом, а не жёсткой стеной.
        lo = float(ph.get("bpm_min") or 0.0)
        hi = float(ph.get("bpm_max") or 240.0)
        role_good = 0
        for r in rows:
            k = planner._track_key(r)
            if k in exclude:
                continue
            role = role_of.get(k)
            if role and role not in roles:
                continue
            try:
                bpm = float(r.get("bpm") or 0.0)
            except (TypeError, ValueError):
                bpm = 0.0
            if bpm <= 0 or (lo - 2.0) <= bpm <= (hi + 2.0):
                role_good += 1
        is_last_phase = st.phase_idx >= len(st.phases) - 1
        if anchored:
            # вайб-пул уже ограничен; роли — мягкий приор, а не жёсткий лимит
            # (иначе при доборе 1–2 треков фазы планировщик упирается в max_off).
            # В финальной фазе роль важнее вайба: не забиваем её мейном.
            if is_last_phase:
                max_off = max(h, int(ph.get("planned") or h))
                role_pen = 0.55
            else:
                max_off = max(len(rows), h)
                role_pen = 0.28
        elif theme_strict >= 0.2:
            max_off = max(h, int(ph.get("planned") or h))
            role_pen = 1.4
        elif role_good < h:
            max_off = h
            role_pen = 2.2
        else:
            max_off = max(1, int(round(h * overlap)))
            role_pen = 2.2
        if diversify >= 0.35:
            # разбавление: роли и тема — мягкие ориентиры, а не стена
            role_pen = min(float(role_pen), 0.7)
            max_off = max(int(max_off), max(h, int(ph.get("planned") or h)))
        n_req = h + (1 if seed else 0)
        target_bpm = (float(st.target_bpm)
                      if st.target_bpm else None)
        start_row = None
        seed_arg = seed if seed else None
        if not seed:
            # старт сета/фазы без сида: выбираем стартовый трек внутри
            # BPM-коридора фазы и около целевой энергии (с элементой
            # случайности среди подходящих), чтобы не улетать на 170 BPM
            start_row = self._pick_start(
                rows, ph, role_of, roles, exclude, arc, bonus,
                allow_off=bool(role_good < h or anchored or theme_strict >= 0.2),
                now=now_ts, role_penalty=role_pen)
            if start_row is not None:
                seed_arg = (start_row.get("id")
                            if start_row.get("id") is not None
                            else start_row.get("path"))
                n_req = h
        def _run_plan(bmap: dict[str, float], excl: set[str] | None = None):
            ex = exclude if excl is None else excl
            conn, own = self._open_conn()
            try:
                _t, planned = planner.plan_set(
                    conn, n_tracks=n_req, target_bpm=target_bpm,
                    seed=seed_arg, exclude=ex,
                    shuffle=True, arc=arc, track_bonus=(bmap or None),
                    role_of=role_of, allow_roles=roles,
                    max_offrole=max_off, role_penalty=role_pen,
                )
            finally:
                self._close_conn(conn, own)
            if seed and planned and planner._track_key(planned[0]) == seed_key:
                pp = planned[1:]
            else:
                pp = list(planned)
            blocked_keys = {_key(k) for k in st.blocked}
            pp = [r for r in pp
                  if planner._track_key(r) not in ex
                  and planner._track_key(r) not in blocked_keys]
            return pp[:h]

        # «Уши»: Transition Critic проверяет стыки; при avoid — штрафуем
        # проблемный трек и перепланируем (до 2 попыток), выбираем лучший план.
        from . import transition_critic as _tc

        prev_row = None
        if seed:
            for r in rows:
                if planner._track_key(r) == seed_key:
                    prev_row = r
                    break
        if prev_row is None and st.current_meta.get("bpm"):
            prev_row = st.current_meta
        bonus_cur = dict(bonus)
        from . import music_archetypes as _ma

        _ai = _ma.get_archetype_index()

        def _diversity_issues(pp):
            """Локальные повторы: один артист в окне 2, один архетип подряд.

            Не считаем «повтором» весь сет (иначе клубный/лаунж-пул из одного
            архетипа полностью выдавливается ремонтом в чужой вайб).
            """
            dup = 0
            bad: list[str] = []
            hist_a: list[str] = []
            hist_arch: list = []
            if prev_row is not None:
                pa = _artist_of(prev_row)
                if pa:
                    hist_a.append(pa)
                if _ai is not None:
                    inf = _ai.info(prev_row)
                    if inf and inf.get("id") is not None:
                        hist_arch.append(inf.get("id"))
            for r in pp:
                a = _artist_of(r)
                arch = None
                if _ai is not None:
                    inf = _ai.info(r)
                    arch = inf.get("id") if inf else None
                hit_a = bool(a) and a in hist_a[-2:]
                hit_arch = (arch is not None and bool(hist_arch)
                            and arch == hist_arch[-1])
                if hit_a or hit_arch:
                    dup += 1
                    bad.append(planner._track_key(r))
                hist_a.append(a or "")
                hist_arch.append(arch)
            return dup, bad

        best = None
        theme_relaxed = False
        ctx_relaxed = False
        for attempt in range(3):
            picks = _run_plan(bonus_cur)
            if not picks and strict_exclude and theme_strict >= 0.6:
                # строгий тематический пул исчерпан — мягкий откат: оставляем
                # тематические бонусы, но не блокируем весь вечер
                relaxed_exclude = exclude - strict_exclude
                picks = _run_plan(bonus_cur, excl=relaxed_exclude)
                if picks:
                    theme_relaxed = True
            if not picks and ctx_skip:
                # в фазе не осталось других подходящих треков — вынужденно
                # возвращаем контекстно пропущенные, чтобы очередь не встала
                relaxed_exclude = exclude - strict_exclude - ctx_skip
                picks = _run_plan(bonus_cur, excl=relaxed_exclude)
                if picks:
                    ctx_relaxed = True
            seq = ([prev_row] if (prev_row is not None and seed) else []) + picks
            reps = []
            for a, b in zip(seq, seq[1:]):
                try:
                    reps.append(_tc.critique(a, b, row_a=a, row_b=b))
                except Exception:  # noqa: BLE001
                    reps.append({"level": "warn", "score": 0.5, "risk": 0.5,
                                 "pair": [_key(a), _key(b)],
                                 "reasons": ["критик недоступен"]})
            n_avoid = sum(1 for x in reps if x.get("level") == "avoid")
            dup_n, dup_bad = _diversity_issues(picks)
            tot_risk = sum(float(x.get("risk") or 0.5) for x in reps)
            cand = (n_avoid, dup_n, round(tot_risk, 4), picks, reps)
            if best is None or cand[:3] < best[:3]:
                best = cand
            if n_avoid == 0 and dup_n == 0:
                break
            bad_targets = [x["pair"][1] for x in reps
                           if x.get("level") == "avoid"]
            bad_targets += dup_bad[:2]
            for kk in bad_targets:
                bonus_cur[kk] = float(bonus_cur.get(kk, 0.0)) - 1.2
            # не даём бонусу уйти в бесконечность
            bonus_cur = {k: _clip(v, -2.5, 2.5)
                         for k, v in bonus_cur.items()}
        _na, _dup, _tr, picks, reports = best if best else (0, 0, 0.0, [], [])
        rep_by_target = {r["pair"][1]: r for r in reports}

        target_e = self.target_energy(now_ts)
        out: list[dict] = []
        for r in picks:
            rr = dict(r)
            k = planner._track_key(rr)
            rr["phase"] = ph.get("label")
            rr["phase_index"] = int(st.phase_idx)
            rr["phase_role"] = (ph.get("roles") or ["main"])[0]
            rr["bonus"] = round(float(bonus_cur.get(k, 0.0)), 3)
            why = self._explain(rr, prev_row, ph,
                                float(bonus_cur.get(k, 0.0)), target_e)
            rep = rep_by_target.get(k)
            if rep:
                rr["critic"] = rep.get("level")
                rr["critic_score"] = rep.get("score")
                tag = {"good": "стык ок", "warn": "стык внимание",
                       "avoid": "стык риск"}.get(str(rep.get("level")), "стык")
                why = f"{why} · {tag} ({float(rep.get('score') or 0):.2f})"
            rr["why"] = why
            out.append(rr)
            prev_row = rr
        lv = {"good": 0, "warn": 0, "avoid": 0}
        for x in reports:
            lv[str(x.get("level"))] = lv.get(str(x.get("level")), 0) + 1
        st.last_action = {
            "action": "plan", "horizon": h, "phase": st.phase_idx,
            "label": ph.get("label"), "picks": [
                {"key": _key(r), "name": r.get("name") or r.get("path"),
                 "why": r.get("why")} for r in out],
            "critic": {"levels": lv,
                       "mean_score": round(
                           float(sum(float(x.get("score") or 0)
                                     for x in reports))
                           / max(1, len(reports)), 3) if reports else None,
                       "repeats": int(_dup)},
            "theme_relaxed": bool(theme_relaxed),
        }
        st.updated_ts = now_ts
        st.needs_replan = False
        return out

    def _queued_in_phase(self, phase_idx: int) -> int:
        st = self.state
        qp = list(st.queued_phases or [])
        if len(qp) < len(st.queued):
            qp += [int(phase_idx)] * (len(st.queued) - len(qp))
        return sum(1 for k, pi in zip(st.queued, qp) if int(pi) == int(phase_idx))

    def _add_queued(self, picks: list[dict]) -> None:
        st = self.state
        have = {_key(k) for k in st.queued}
        qp = list(st.queued_phases or [])
        if len(qp) < len(st.queued):
            qp += [int(st.phase_idx)] * (len(st.queued) - len(qp))
        for r in picks:
            k = _key(r)
            if not k or k in have:
                continue
            st.queued.append(k)
            qp.append(int(r.get("phase_index", st.phase_idx)))
            have.add(k)
        st.queued_phases = qp

    def remove_queued(self, track) -> None:
        st = self.state
        k = _key(track)
        if not k:
            return
        qp = list(st.queued_phases or [])
        if len(qp) < len(st.queued):
            qp += [int(st.phase_idx)] * (len(st.queued) - len(qp))
        pairs = [(kk, pp) for kk, pp in zip(st.queued, qp) if _key(kk) != k]
        st.queued = [x[0] for x in pairs]
        st.queued_phases = [x[1] for x in pairs]

    @_locked_method
    def set_queued(self, tracks: list[dict] | list[str]) -> None:
        """Синхронизировать хвост очереди из UI (что ещё не играет)."""
        st = self.state
        keys: list[str] = []
        phases: list[int] = []
        for t in tracks or []:
            k = _key(t)
            if not k or k in keys:
                continue
            keys.append(k)
            pi = t.get("phase_index") if isinstance(t, dict) else None
            try:
                pi = int(pi) if pi is not None else int(st.phase_idx)
            except (TypeError, ValueError):
                pi = int(st.phase_idx)
            phases.append(pi)
        st.queued = keys
        st.queued_phases = phases

    @_locked_method
    def build_initial(self, horizon: int = 8, now: float | None = None
                      ) -> list[dict]:
        """Первая порция очереди: в пределах текущей фазы (не переполняя её)."""
        now_ts = float(self._now() if now is None else now)
        self.sync_time(now_ts)
        self._skip_empty_phases()
        st = self.state
        ph = self.active_phase()
        planned = max(1, int(ph.get("planned") or 1))
        consumed = int(ph.get("consumed") or 0)
        remaining = max(0, planned - consumed - self._queued_in_phase(st.phase_idx))
        is_last = st.phase_idx >= len(st.phases) - 1
        k = max(1, int(horizon))
        if remaining > 0:
            k = min(k, remaining)
        elif not is_last:
            return []
        picks = self.plan_next(k, now=now_ts)
        self._add_queued(picks)
        return picks

    @_locked_method
    def extend_queue(self, horizon: int = 4, now: float | None = None
                     ) -> list[dict]:
        """Добавить следующие треки с учётом фазы/времени/очереди."""
        now_ts = float(self._now() if now is None else now)
        st = self.state
        if st.paused:
            return []
        self.sync_time(now_ts)
        if not st.phases:
            return []
        ph = self.active_phase()
        planned = max(1, int(ph.get("planned") or 1))
        consumed = int(ph.get("consumed") or 0)
        queued_here = self._queued_in_phase(st.phase_idx)
        remaining = planned - consumed - queued_here
        is_last = st.phase_idx >= len(st.phases) - 1
        if remaining <= 0 and queued_here > 0:
            return []
        if remaining <= 0 and not is_last:
            if self._advance_by_count(now=now_ts):
                ph = self.active_phase()
                planned = max(1, int(ph.get("planned") or 1))
                consumed = int(ph.get("consumed") or 0)
                queued_here = self._queued_in_phase(st.phase_idx)
                remaining = planned - consumed - queued_here
                if remaining <= 0 and queued_here > 0:
                    return []
        k = max(1, int(horizon))
        if remaining > 0:
            k = min(k, remaining)
        elif not is_last:
            return []
        picks = self.plan_next(k, now=now_ts)
        self._add_queued(picks)
        return picks

    @_locked_method
    def on_track_started(self, track, now: float | None = None) -> None:
        """Рефлекс старта трека: прогресс фазы/времени, история, без повторов."""
        from . import planner

        if not isinstance(track, dict):
            k = _key(track)
            row = None
            try:
                for r in self._rows():
                    if planner._track_key(r) == k:
                        row = r
                        break
            except Exception:  # noqa: BLE001
                row = None
            track = row or {"path": k}
        now_ts = float(self._now() if now is None else now)
        st = self.state
        k = _key(track)
        if not k:
            return
        if st.current == k:
            st.current_started_ts = now_ts
            return
        # закрываем предыдущий трек в аудио-времени
        prev_dur = 0.0
        try:
            prev_dur = float(st.current_meta.get("duration") or 0.0)
        except (TypeError, ValueError):
            prev_dur = 0.0
        if st.current and prev_dur > 0:
            st.elapsed_audio_s = float(st.elapsed_audio_s or 0.0) + prev_dur
        if k not in st.played:
            st.played.append(k)
        pi = track.get("phase_index")
        try:
            pi = int(pi) if pi is not None else int(st.phase_idx)
        except (TypeError, ValueError):
            pi = int(st.phase_idx)
        pi = max(0, min(pi, len(st.phases) - 1)) if st.phases else 0
        if pi > st.phase_idx and st.phases:
            while st.phase_idx < pi:
                st.phases[st.phase_idx]["status"] = "done"
                st.phase_idx += 1
                st.phases[st.phase_idx]["status"] = "active"
            self._drop_queued_other_phase(keep_from=int(st.phase_idx))
        if st.phases:
            # засчитываем трек в ЕГО фазу: запоздавший трек прошлой фазы
            # (поздний старт/очередь до sync_time) не должен врать счётчику
            ph_i = pi if 0 <= pi < len(st.phases) else int(st.phase_idx)
            ph = st.phases[ph_i]
            ph["consumed"] = int(ph.get("consumed") or 0) + 1
            if ph_i == int(st.phase_idx):
                ph["status"] = "active"
        self.remove_queued(k)
        meta = {
            "id": track.get("id"), "path": track.get("path"),
            "name": track.get("name") or Path(str(track.get("path") or "")).stem,
            "bpm": track.get("bpm"), "camelot": track.get("camelot"),
            "energy_mean": track.get("energy_mean"),
            "duration": track.get("duration"),
            "phase": track.get("phase"),
            "phase_index": track.get("phase_index", pi),
            "phase_role": track.get("phase_role"),
            "why": track.get("why") or "",
        }
        st.current = k
        st.current_meta = meta
        st.current_started_ts = now_ts
        st.updated_ts = now_ts
        self.sync_time(now_ts)
        self._advance_by_count(now=now_ts)
        self._log_event("track_start", now=now_ts, key=k,
                        name=meta["name"], bpm=meta["bpm"],
                        phase=st.phase_idx,
                        label=self.active_phase().get("label"))

    # --- обратная связь и контролы ----------------------------------------

    def _mem_bias_add(self, key: str, delta: float) -> None:
        if not key:
            return
        mem = self.memory()
        tb = mem.setdefault("track_bias", {})
        try:
            v = float(tb.get(key, 0.0)) + float(delta)
        except (TypeError, ValueError):
            v = float(delta)
        tb[key] = round(_clip(v, -4.0, 4.0), 3)
        # не даём памяти расти бесконечно
        if len(tb) > 5000:
            items = sorted(tb.items(), key=lambda kv: abs(float(kv[1])),
                           reverse=True)[:3000]
            mem["track_bias"] = dict(items)
        self.save_memory()

    def _context_skip_keys(self, phase_idx: int | None = None) -> set[str]:
        """Ключи треков, которые не вписались в контекст указанной фазы."""
        try:
            st = self.state
            cs = getattr(st, "context_skips", None)
            if not isinstance(cs, dict):
                return set()
            pi = int(st.phase_idx if phase_idx is None else phase_idx)
            out: set[str] = set()
            for k, phases in cs.items():
                if phases is None:
                    continue
                if isinstance(phases, (int, str)):
                    phases = [phases]
                try:
                    if pi in [int(x) for x in phases]:
                        out.add(_key(k))
                except (TypeError, ValueError):
                    continue
            return out
        except Exception:  # noqa: BLE001
            return set()

    def _pair_mismatch_add(self, prev_key: str, key: str,
                           delta: float = -0.6) -> None:
        """Запомнить, что трек не сочетается с конкретным предыдущим треком.

        Это контекстная пара («после X не ставить Y»), а не глобальный
        «нелюбимый трек»: сам по себе трек остаётся доступным.
        """
        pk = _key(prev_key)
        kk = _key(key)
        if not pk or not kk or pk == kk:
            return
        mem = self.memory()
        pm = mem.get("pair_mismatch")
        if not isinstance(pm, dict):
            pm = {}
            mem["pair_mismatch"] = pm
        row = pm.get(pk)
        if not isinstance(row, dict):
            row = {}
            pm[pk] = row
        try:
            cur = float(row.get(kk, 0.0) or 0.0)
        except (TypeError, ValueError):
            cur = 0.0
        if delta > 0 and abs(cur) < 1e-9:
            return
        val = round(_clip(cur + float(delta), -2.4, 0.0), 3)
        if abs(val) < 1e-6:
            row.pop(kk, None)
            if not row:
                pm.pop(pk, None)
        else:
            row[kk] = val
        if len(pm) > 1200:
            items = sorted(pm.items(),
                           key=lambda kv: len(kv[1]) if isinstance(kv[1], dict) else 0,
                           reverse=True)[:800]
            mem["pair_mismatch"] = dict(items)
        self.save_memory()

    def _push_reaction(self, kind: str, track=None, note: str = "",
                       now: float | None = None, **extra) -> None:
        """Добавить запись в ленту отклика/реакций текущего вечера."""
        try:
            st = self.state
            now_ts = float(self._now() if now is None else now)
            key = _key(track) if track is not None else ""
            name = ""
            if key:
                name = Path(str(key)).stem[:60]
            try:
                label = str(self.active_phase().get("label") or "")
            except Exception:  # noqa: BLE001
                label = ""
            rec = {
                "ts": round(now_ts, 3),
                "kind": str(kind or "")[:32],
                "track": key or None,
                "name": name,
                "phase": int(st.phase_idx),
                "phase_label": label,
                "note": str(note or "")[:220],
            }
            for k, v in (extra or {}).items():
                if k in ("ts", "kind", "track", "name", "phase",
                         "phase_label", "note"):
                    continue
                if isinstance(v, (str, int, float, bool)) or v is None:
                    rec[str(k)] = (v[:160] if isinstance(v, str) else v)
            st.reactions = (list(st.reactions or []) + [rec])[-60:]
        except Exception:  # noqa: BLE001
            pass

    @_locked_method
    def observe_reaction(self, kind: str, track=None, note: str = "",
                         now: float | None = None, **extra) -> dict:
        """Внешний отклик: ручной пропуск, оценка перехода и т.п.

        Реакция попадает в ленту и (если включены «учиться» и «адаптация»)
        мягко влияет на контекст: несочетаемость пары, без глобального
        «нелюбимого трека».
        """
        now_ts = float(self._now() if now is None else now)
        st = self.state
        k = str(kind or "").strip().lower()
        key = _key(track) if track is not None else _key(extra.get("track_key") or "")
        if not key and extra.get("key"):
            key = _key(extra.get("key"))
        self._push_reaction(k, key, note=note, now=now_ts, **extra)
        adaptive = bool(getattr(st, "adaptive", True)) and bool(
            getattr(st, "learn_from_user", True))
        if k in ("skip", "skipped", "manual_skip"):
            if adaptive:
                try:
                    cur = _key(st.current or "")
                    if key and cur and key == cur:
                        played = [_key(x) for x in (st.played or [])]
                        if len(played) >= 2 and played[-1] == cur:
                            self._pair_mismatch_add(played[-2], cur, delta=-0.35)
                except Exception:  # noqa: BLE001
                    pass
        elif k in ("transition_dislike", "transition_bad", "bad_transition"):
            if adaptive:
                a = _key(extra.get("a") or "")
                b = _key(extra.get("b") or "") or key
                if a and b:
                    self._pair_mismatch_add(a, b, delta=-0.9)
        elif k in ("transition_like", "transition_good", "good_transition"):
            if adaptive:
                a = _key(extra.get("a") or "")
                b = _key(extra.get("b") or "") or key
                if a and b:
                    self._pair_mismatch_add(a, b, delta=0.5)
        st.updated_ts = now_ts
        try:
            event_extra = {kk: vv for kk, vv in (extra or {}).items()
                           if isinstance(vv, (str, int, float, bool)) or vv is None}
            self._log_event("reaction", now=now_ts, reaction=k,
                            track=key or None, note=str(note or "")[:240],
                            **event_extra)
        except Exception:  # noqa: BLE001
            pass
        return {"ok": True, "kind": k, "say": str(note or k)}

    def _track_archetype_id(self, track_key: str) -> int | None:
        try:
            from . import music_archetypes
            from . import planner

            ai = music_archetypes.get_archetype_index()
            if ai is None or not track_key:
                return None
            row = None
            conn, own = self._open_conn()
            try:
                for r in planner._rows(conn):
                    if planner._track_key(r) == _key(track_key):
                        row = r
                        break
            finally:
                self._close_conn(conn, own)
            if row is None:
                return None
            inf = ai.info(row)
            return int(inf["id"]) if inf and inf.get("id") is not None else None
        except Exception:  # noqa: BLE001
            return None

    def _context_bias_update(self, track_key: str, delta: float) -> None:
        """Обновить память «фаза × архетип» по оценке трека."""
        if not track_key:
            return
        arch = self._track_archetype_id(track_key)
        if arch is None:
            return
        mem = self.memory()
        phase_label = ""
        try:
            st = self.state
            cur_key = _key(st.current_meta.get("path") or st.current or "")
            if track_key == cur_key and st.current_meta.get("phase"):
                phase_label = str(st.current_meta.get("phase"))
        except Exception:  # noqa: BLE001
            phase_label = ""
        if not phase_label:
            phase_label = str(self.active_phase().get("label") or "—")
        ab = mem.setdefault("archetype_bias", {})
        if not isinstance(ab, dict):
            ab = {}
            mem["archetype_bias"] = ab
        ph = ab.setdefault(phase_label, {})
        if not isinstance(ph, dict):
            ph = {}
            ab[phase_label] = ph
        try:
            cur = float(ph.get(str(arch), 0.0) or 0.0)
        except (TypeError, ValueError):
            cur = 0.0
        ph[str(arch)] = round(_clip(cur + float(delta), -4.0, 4.0), 3)
        self.save_memory()

    def _past_experience(self, limit: int = 4) -> list[str]:
        """RAG-подсказки из реальных событий прошлых вечеров (👍/👎/не то)."""
        out: list[str] = []
        try:
            if not self.events_path.exists():
                return out
            lines = self.events_path.read_text(
                encoding="utf-8", errors="replace").splitlines()[-400:]
            for ln in reversed(lines):
                try:
                    rec = json.loads(ln)
                except Exception:  # noqa: BLE001
                    continue
                if not isinstance(rec, dict) or rec.get("kind") != "feedback":
                    continue
                ak = str(rec.get("action_kind") or "").lower()
                if ak not in ("like", "dislike", "not_this", "block", "skip",
                              "reject"):
                    continue
                tr = str(rec.get("track") or "")
                if not tr:
                    continue
                nm = Path(tr).stem[:60]
                label = str(rec.get("label") or "—")
                verb = {"like": "зашёл", "dislike": "не зашёл",
                        "not_this": "убрали", "block": "убрали",
                        "skip": "пропустили",
                        "reject": "не вписался в момент"}.get(ak, ak)
                item = f"{verb}: «{nm}» (фаза «{label}»)"
                if item not in out:
                    out.append(item)
                if len(out) >= int(limit):
                    break
        except Exception:  # noqa: BLE001
            return out
        return out

    def _add_rule(self, rule: str) -> None:
        r = str(rule or "").strip()
        if not r:
            return
        mem = self.memory()
        rules = mem.setdefault("rules", [])
        if r not in rules:
            rules.append(r[:240])
            if len(rules) > 80:
                mem["rules"] = rules[-80:]
            self.save_memory()

    def _force_next_phase(self, now: float | None = None) -> bool:
        st = self.state
        if not st.phases or st.phase_idx >= len(st.phases) - 1:
            return False
        st.phases[st.phase_idx]["status"] = "done"
        # считаем фазу отработанной
        ph = st.phases[st.phase_idx]
        ph["consumed"] = max(int(ph.get("consumed") or 0),
                             int(ph.get("planned") or 1))
        st.phase_idx += 1
        st.phases[st.phase_idx]["status"] = "active"
        self._drop_queued_other_phase(keep_from=st.phase_idx)
        st.needs_replan = True
        self._log_event("phase_forced", now=now, phase=st.phase_idx,
                        label=st.phases[st.phase_idx].get("label"))
        return True

    def _drop_queued_other_phase(self, keep_from: int) -> None:
        st = self.state
        qp = list(st.queued_phases or [])
        if len(qp) < len(st.queued):
            qp += [keep_from] * (len(st.queued) - len(qp))
        keep = [(k, p) for k, p in zip(st.queued, qp) if int(p) >= keep_from]
        st.queued = [x[0] for x in keep]
        st.queued_phases = [x[1] for x in keep]

    def _resolve_track(self, value) -> str:
        """Найти ключ трека по ключу/пути/имени/фрагменту."""
        from . import planner

        if isinstance(value, dict):
            return _key(value)
        s = str(value or "").strip().lower().replace("\\", "/")
        if not s:
            return ""
        import re as _re

        s_norm = _re.sub(r"[^a-zа-яё0-9]+", " ", s).strip()
        rows = []
        try:
            conn, own = self._open_conn()
            try:
                from . import planner

                rows = planner._rows(conn)
            finally:
                self._close_conn(conn, own)
        except Exception:  # noqa: BLE001
            rows = []
        # 1) точное совпадение ключа/пути — приоритет выше совпадения имени
        # (в библиотеке бывают одинаковые названия в разных папках/дублях)
        for r in rows:
            k = str(r.get("path") or "").replace("\\", "/").lower()
            if k == s:
                return k
        for r in rows:
            k = str(r.get("path") or "").replace("\\", "/").lower()
            if Path(k).name == Path(s).name:
                return k
            name = str(r.get("name") or Path(str(r.get("path") or "")).stem).lower()
            if s in k or s in name:
                return k
            if s_norm and len(s_norm) >= 4:
                stem_norm = _re.sub(r"[^a-zа-яё0-9]+", " ",
                                    Path(str(r.get("path") or "")).stem.lower()).strip()
                nm_norm = _re.sub(r"[^a-zа-яё0-9]+", " ", name).strip()
                path_norm = _re.sub(r"[^a-zа-яё0-9]+", " ", k).strip()
                if s_norm in stem_norm or s_norm in nm_norm or s_norm in path_norm:
                    return k
                if len(stem_norm) >= 5 and stem_norm in s_norm:
                    return k
        return ""

    @_locked_method
    def adjust_phase(self, phase_idx, delta: int = 0, now: float | None = None,
                     planned: int | None = None) -> dict:
        """Уменьшить/увеличить число треков фазы (с перераспределением)."""
        st = self.state
        if not st.phases:
            return {"ok": False, "say": "фаз ещё нет"}
        try:
            idx = int(phase_idx)
        except (TypeError, ValueError):
            idx = -1
        if idx < 0 or idx >= len(st.phases):
            return {"ok": False, "say": "такой фазы нет"}
        ph = st.phases[idx]
        old = max(1, int(ph.get("planned") or 1))
        try:
            d = int(delta or 0)
        except (TypeError, ValueError):
            d = 0
        if planned is not None:
            try:
                target = max(1, min(60, int(planned)))
            except (TypeError, ValueError):
                target = old
            d = target - old
        if d == 0:
            return {"ok": True, "say": f"фаза «{ph.get('label')}»: {old} трек(ов) — без изменений",
                    "changed": False}
        moved: list[tuple[int, int]] = []
        if len(st.phases) == 1:
            new = max(1, min(60, old + d))
            d_eff = new - old
            ph["planned"] = new
            moved.append((idx, d_eff))
        elif d < 0:
            take = min(-d, max(0, old - 1))
            if take <= 0:
                return {"ok": False,
                        "say": f"в фазе «{ph.get('label')}» нельзя оставить меньше 1 трека"}
            ph["planned"] = old - take
            moved.append((idx, -take))
            order = [idx + 1] if idx + 1 < len(st.phases) else [idx - 1]
            if idx + 1 < len(st.phases) and idx - 1 >= 0:
                order.append(idx - 1)
            for j in order:
                other = st.phases[j]
                other["planned"] = int(other.get("planned") or 1) + take
                moved.append((j, take))
                break
        else:
            add = min(d, 60 - old)
            if add <= 0:
                return {"ok": False, "say": "достигнут максимум треков в фазе"}
            taken = 0
            order = [idx + 1] if idx + 1 < len(st.phases) else [idx - 1]
            if idx + 1 < len(st.phases) and idx - 1 >= 0:
                order.append(idx - 1)
            for j in order:
                if j < 0 or j >= len(st.phases):
                    continue
                other = st.phases[j]
                op = int(other.get("planned") or 1)
                spare = max(0, op - 1)
                t = min(add - taken, spare)
                if t > 0:
                    other["planned"] = op - t
                    taken += t
                    moved.append((j, -t))
                if taken >= add:
                    break
            ph["planned"] = old + add
            moved.append((idx, add))
            if taken < add:
                # не у кого забрать — вечер становится длиннее на (add-taken)
                pass
        st.needs_replan = True
        st.updated_ts = float(self._now() if now is None else now)
        try:
            self._advance_by_count(now=st.updated_ts)
        except Exception:  # noqa: BLE001
            pass
        parts = []
        for j in sorted({j for j, _ in moved}):
            parts.append(f"«{st.phases[j].get('label')}» {int(st.phases[j].get('planned') or 0)}")
        active = self.active_phase()
        say = ("фаза изменена: " + ", ".join(parts)
               + f" · сейчас «{active.get('label')}»")
        self._log_event("phase_planned", now=st.updated_ts, phase=idx,
                        label=st.phases[idx].get("label"),
                        planned=int(st.phases[idx].get("planned") or 0))
        return {"ok": True, "kind": "phase_planned", "say": say,
                "changed": True, "phase_idx": idx}

    @_locked_method
    def move_queued_to_phase(self, track, phase_idx, now: float | None = None) -> dict:
        """Перенести ещё не сыгранный трек очереди в другую фазу."""
        st = self.state
        if not st.phases:
            return {"ok": False, "say": "фаз ещё нет"}
        key = _key(track) if isinstance(track, dict) else _key({"path": track})
        if not key:
            return {"ok": False, "say": "трек не найден"}
        try:
            idx = int(phase_idx)
        except (TypeError, ValueError):
            return {"ok": False, "say": "такой фазы нет"}
        if idx < 0 or idx >= len(st.phases):
            return {"ok": False, "say": "такой фазы нет"}
        if idx < int(st.phase_idx):
            return {"ok": False,
                    "say": f"фаза «{st.phases[idx].get('label')}» уже завершена"}
        qp = list(st.queued_phases or [])
        if len(qp) < len(st.queued):
            qp += [int(st.phase_idx)] * (len(st.queued) - len(qp))
        pos = -1
        for i, k in enumerate(st.queued):
            if _key(k) == key:
                pos = i
                break
        if pos < 0:
            # трек мог быть ещё не синхронизирован в state.queued
            return {"ok": False, "say": "трек не найден в очереди"}
        old_idx = int(qp[pos] if pos < len(qp) else st.phase_idx)
        if old_idx == idx:
            return {"ok": True, "changed": False,
                    "say": f"трек уже в фазе «{st.phases[idx].get('label')}»",
                    "phase_idx": idx}
        qp[pos] = idx
        src = st.phases[old_idx] if 0 <= old_idx < len(st.phases) else None
        dst = st.phases[idx]
        src_plan = int(src.get("planned") or 1) if src is not None else 1
        dst_plan = int(dst.get("planned") or 1)
        if src is not None:
            src_consumed = int(src.get("consumed") or 0)
            # не уменьшаем текущую фазу ниже уже сыгранного: иначе она
            # мгновенно завершится и перенесённый трек потеряется при replan
            floor = src_consumed + 1 if old_idx == int(st.phase_idx) else 1
            if src_plan > max(1, floor):
                src["planned"] = src_plan - 1
        dst["planned"] = dst_plan + 1
        pairs = sorted(zip(st.queued, qp), key=lambda p: p[1])
        st.queued = [p[0] for p in pairs]
        st.queued_phases = [p[1] for p in pairs]
        st.needs_replan = True
        st.updated_ts = float(self._now() if now is None else now)
        say = (f"трек перенесён: «{st.phases[old_idx].get('label') if 0 <= old_idx < len(st.phases) else old_idx}»"
               f" → «{dst.get('label')}»")
        self._log_event("move_phase", now=st.updated_ts, key=key,
                        from_phase=old_idx, to_phase=idx,
                        label=dst.get("label"))
        self._push_reaction("move_phase", key, note=say,
                            now=st.updated_ts, to_phase=idx,
                            to_label=str(dst.get("label") or ""))
        return {"ok": True, "kind": "move_phase", "say": say, "changed": True,
                "phase_idx": idx, "old_phase": old_idx}

    @_locked_method
    def feedback(self, kind: str, track=None, note: str = "",
                 now: float | None = None, **extra) -> dict:
        """Контролы/оценки диджея: энергичнее/спокойнее/не то/фаза/👍👎 и т.д."""
        now_ts = float(self._now() if now is None else now)
        st = self.state
        k = str(kind or "").strip().lower()
        val = extra.get("value")
        say = ""
        fb_ok = True
        if k in ("more_energy", "more", "energize", "энергичнее"):
            try:
                step = abs(float(val)) if val is not None else ENERGY_STEP
            except (TypeError, ValueError):
                step = ENERGY_STEP
            step = _clip(step, 0.02, 0.30)
            st.energy_shift = _clip(float(st.energy_shift) + step,
                                    -MAX_ENERGY_SHIFT, MAX_ENERGY_SHIFT)
            st.needs_replan = True
            say = f"энергия +{step:.2f} (сдвиг {st.energy_shift:+.2f})"
        elif k in ("calmer", "less", "calm", "спокойнее"):
            try:
                step = abs(float(val)) if val is not None else ENERGY_STEP
            except (TypeError, ValueError):
                step = ENERGY_STEP
            step = _clip(step, 0.02, 0.30)
            st.energy_shift = _clip(float(st.energy_shift) - step,
                                    -MAX_ENERGY_SHIFT, MAX_ENERGY_SHIFT)
            st.needs_replan = True
            say = f"энергия -{step:.2f} (сдвиг {st.energy_shift:+.2f})"
        elif k in ("diversify", "vary", "diverse", "разбавить", "разнообразить"):
            try:
                lvl = float(val) if val is not None else 0.7
            except (TypeError, ValueError):
                lvl = 0.7
            lvl = _clip(lvl, 0.0, 1.0)
            st.diversify = lvl
            st.needs_replan = True
            if lvl <= 0.01:
                say = "возвращаю строгую тему вечера"
            else:
                say = (f"разбавляю подборку: разнообразие +{lvl:.2f} "
                       "во всех фазах (тема мягче)")
        elif k in ("not_this", "skip", "block", "не то", "убрать"):
            key = _key(track) if track is not None else self._resolve_track(val)
            if key:
                if key not in st.blocked:
                    st.blocked.append(key)
                self.remove_queued(key)
                st.needs_replan = True
                if st.learn_from_user:
                    self._mem_bias_add(key, -1.5)
                    self._context_bias_update(key, -0.5)
                say = "трек убран и больше не ставится в этом вечере"
            else:
                say = "трек для исключения не найден"
        elif k in ("like", "👍", "accept", "принять"):
            if track is not None:
                key = _key(track)
            elif val:
                key = self._resolve_track(val) or _key(val)
            else:
                key = _key(st.current) if st.current else ""
            if key and key not in st.liked:
                st.liked.append(key)
                if st.learn_from_user:
                    self._mem_bias_add(key, 0.8)
                    self._context_bias_update(key, 0.35)
                say = "👍 принято — учтено в памяти вкуса"
            elif key:
                say = "👍 уже принято"
        elif k in ("dislike", "👎"):
            if track is not None:
                key = _key(track)
            elif val:
                key = self._resolve_track(val) or _key(val)
            else:
                key = _key(st.current) if st.current else ""
            if key and key not in st.disliked:
                st.disliked.append(key)
                if st.learn_from_user:
                    self._mem_bias_add(key, -0.8)
                    self._context_bias_update(key, -0.45)
                say = "👎 учтено в памяти вкуса"
            elif key:
                say = "👎 уже отмечено"
        elif k in ("reject", "reject_track", "заменить", "не_в_тему",
                   "не_сочетается", "не_нравится_трек"):
            key = _key(track) if track is not None else self._resolve_track(val)
            if not key and val:
                key = _key(val)
            if key:
                # Контекстный пропуск: трек не вписался в ЭТОТ момент/фазу.
                # НЕ добавляем в disliked и не портим глобальный вкус.
                cs = getattr(st, "context_skips", None)
                if not isinstance(cs, dict):
                    cs = {}
                    st.context_skips = cs
                pi = int(st.phase_idx)
                phases = cs.get(key)
                if not isinstance(phases, list):
                    phases = []
                    cs[key] = phases
                if pi not in [int(x) for x in phases if str(x).lstrip("-").isdigit()]:
                    phases.append(pi)
                if len(cs) > 500:
                    # чистим самые старые контекстные пометки
                    for old_k in list(cs.keys())[:100]:
                        if old_k != key:
                            cs.pop(old_k, None)
                # с каким предыдущим треком он не сошёлся (для будущих вечеров)
                prev_k = ""
                try:
                    qkeys = [_key(x) for x in st.queued]
                    if key in qkeys:
                        qi = qkeys.index(key)
                        if qi > 0:
                            prev_k = qkeys[qi - 1]
                    if not prev_k:
                        prev_k = _key(st.current or (
                            st.played[-1] if st.played else ""))
                except Exception:  # noqa: BLE001
                    prev_k = ""
                if st.learn_from_user and prev_k:
                    self._pair_mismatch_add(prev_k, key)
                self.remove_queued(key)
                st.needs_replan = True
                say = ("трек заменён: не вписался в текущий момент/фазу "
                       "(это не пометка «нелюбимый»)")
            else:
                say = "трек не найден"
        elif k in ("phase_planned", "phase_size", "фаза_размер"):
            info = val
            p_idx = track
            delta = 0
            planned = None
            if isinstance(info, dict):
                p_idx = info.get("phase", info.get("index", info.get("phase_idx")))
                delta = info.get("delta", 0) or 0
                planned = info.get("planned")
            elif info is not None:
                try:
                    delta = int(info)
                except (TypeError, ValueError):
                    delta = 0
            if isinstance(p_idx, str):
                low = p_idx.strip().lower()
                found = None
                for i, p in enumerate(st.phases):
                    if str(p.get("label") or "").lower() == low or str(i) == low:
                        found = i
                        break
                p_idx = found
            r = self.adjust_phase(p_idx, delta=delta, planned=planned,
                                  now=now_ts)
            if not r.get("ok"):
                fb_ok = False
                say = str(r.get("say") or "фаза не изменена")
                if say.startswith("такой фазы"):
                    say = "такой фазы нет"
            else:
                say = str(r.get("say") or "")
        elif k in ("next_phase", "фаза"):
            if self._force_next_phase(now_ts):
                say = f"фаза: {self.active_phase().get('label')}"
            else:
                say = "это уже последняя фаза"
        elif k in ("set_phase", "phase"):
            idx = val if val is not None else track
            if isinstance(idx, str):
                low = idx.strip().lower()
                found = None
                for i, p in enumerate(st.phases):
                    if str(p.get("label") or "").lower() == low or str(i) == low:
                        found = i
                        break
                if found is None:
                    try:
                        found = int(low)
                    except ValueError:
                        found = None
                idx = found
            try:
                idx_i = int(idx)
            except (TypeError, ValueError):
                idx_i = None
            if idx_i is not None and 0 <= idx_i < len(st.phases):
                while st.phase_idx < idx_i:
                    st.phases[st.phase_idx]["status"] = "done"
                    st.phase_idx += 1
                while st.phase_idx > idx_i:
                    st.phases[st.phase_idx]["status"] = "pending"
                    st.phase_idx -= 1
                st.phases[st.phase_idx]["status"] = "active"
                # ручной переход фазы: счётчик целевой фазы стартует заново,
                # чтобы назад из завершённой фазы можно было вернуться
                st.phases[st.phase_idx]["consumed"] = 0
                st.queued = []
                st.queued_phases = []
                st.needs_replan = True
                say = f"фаза: {self.active_phase().get('label')}"
            else:
                say = "такой фазы нет"
        elif k in ("extend_time", "продлить"):
            try:
                mins = float(val) if val is not None else 30.0
            except (TypeError, ValueError):
                mins = 30.0
            mins = _clip(mins, 5.0, 240.0)
            if st.ends_at_ts:
                st.ends_at_ts = float(st.ends_at_ts) + mins * 60.0
            else:
                base = max(now_ts, float(st.start_ts or now_ts))
                st.ends_at_ts = base + mins * 60.0
            add_tracks = max(1, int(round(mins / 4.3)))
            if st.phases:
                st.phases[-1]["planned"] = int(st.phases[-1].get("planned") or 1) + add_tracks
            st.needs_replan = True
            say = f"вечер продлён на {int(round(mins))} мин"
        elif k in ("delay_start", "сдвинуть старт", "опоздание"):
            try:
                mins = float(val) if val is not None else 30.0
            except (TypeError, ValueError):
                mins = 30.0
            mins = _clip(mins, 5.0, 180.0)
            st.start_ts = float(st.start_ts or now_ts) + mins * 60.0
            if st.ends_at_ts:
                st.start_ts = min(st.start_ts, float(st.ends_at_ts) - 600.0)
            st.needs_replan = True
            say = (f"старт/таймлайн сдвинут на +{int(round(mins))} мин "
                   f"(опоздание гостей)")
        elif k in ("pause", "держать"):
            st.paused = True
            say = "план удерживается"
        elif k in ("resume", "продолжить"):
            st.paused = False
            st.needs_replan = True
            say = "план продолжен"
        elif k in ("set_query", "query"):
            q = str(val if val is not None else track or "").strip()
            if q:
                st.extra_query = (st.extra_query + " " + q).strip()[:500]
                st.needs_replan = True
                say = "смысловой запрос усилен: " + q[:80]
                if st.learn_from_user:
                    self._add_rule("запрос: " + q[:120])
        elif k in ("avoid", "избегать"):
            q = str(val if val is not None else track or "").strip()
            if q:
                st.avoid_query = (st.avoid_query + " " + q).strip()[:500]
                st.needs_replan = True
                say = "избегаю: " + q[:80]
                if st.learn_from_user:
                    self._add_rule("избегать: " + q[:120])
        elif k in ("plan_now", "replan"):
            st.needs_replan = True
            say = "пересобираю ближайшие треки"
        else:
            say = "действие не распознано: " + k
        st.updated_ts = now_ts
        fb_track = _key(track) if track else ""
        if not fb_track and val is not None and k in (
                "like", "👍", "dislike", "👎", "not_this", "skip", "block",
                "reject", "reject_track", "заменить", "не_нравится_трек",
                "не то", "убрать", "accept", "принять"):
            fb_track = (self._resolve_track(val)
                        if isinstance(val, (str, dict)) else "") or ""
        if not fb_track and k in ("like", "👍", "accept", "принять",
                                  "dislike", "👎") and st.current:
            fb_track = _key(st.current)
        self._log_event("feedback", now=now_ts, action_kind=k,
                        track=fb_track or None,
                        value=val, note=str(note or ""), say=say,
                        phase=st.phase_idx,
                        label=self.active_phase().get("label"))
        try:
            if k not in ("none", "plan_now") and fb_ok:
                self._push_reaction(k, fb_track or None, note=say,
                                    now=now_ts)
        except Exception:  # noqa: BLE001
            pass
        return {"ok": bool(fb_ok), "kind": k, "say": say}

    VALID_ACTIONS = {
        "more_energy", "calmer", "diversify", "next_phase", "set_phase",
        "phase_planned", "extend_time", "delay_start", "pause", "resume",
        "set_query", "avoid", "block", "reject", "plan_now", "none",
    }

    @_locked_method
    def apply_actions(self, actions: list[dict], now: float | None = None
                      ) -> list[str]:
        """Строгий валидатор действий LLM: применяем только корректные.

        Неизвестные/пустые/несуществующие цели → в `last_apply_warnings`,
        чтобы чат честно сказал «не применено», а не делал вид.
        """
        now_ts = float(self._now() if now is None else now)
        applied: list[str] = []
        warnings: list[str] = []
        st = self.state
        fail_markers = ("не найден", "не распознано", "такой фазы нет",
                        "последняя фаза", "не найдено", "трек для исключения",
                        "нельзя")
        if not isinstance(actions, list):
            actions = []
        for a in actions:
            if not isinstance(a, dict):
                warnings.append("действие не распознано (не объект)")
                continue
            typ = str(a.get("type") or a.get("action") or "").strip().lower()
            if typ == "none":
                continue
            if typ not in self.VALID_ACTIONS:
                warnings.append(f"неизвестное действие «{typ[:24]}»")
                continue
            val = a.get("value")
            if typ in ("set_query", "avoid"):
                val = str(val or "").strip()
                if not val:
                    warnings.append(f"{typ}: пустое значение")
                    continue
            elif typ in ("extend_time", "delay_start"):
                if val is None:
                    val = 30.0
                try:
                    val = float(str(val).replace(",", "."))
                except (TypeError, ValueError):
                    warnings.append(f"{typ}: некорректное число минут")
                    continue
                if val <= 0:
                    warnings.append(f"{typ}: минуты должны быть > 0")
                    continue
            elif typ in ("more_energy", "calmer", "diversify"):
                if val is not None:
                    try:
                        val = float(str(val).replace(",", "."))
                    except (TypeError, ValueError):
                        val = None
                if typ == "diversify" and val is not None:
                    val = _clip(val, 0.0, 1.0)
                elif typ == "diversify" and val is None:
                    val = 0.7
            elif typ == "phase_planned":
                info = val if isinstance(val, dict) else {}
                target = info.get("phase", info.get("index", info.get("phase_idx",
                                                                        a.get("phase"))))
                p_i = None
                try:
                    p_i = int(target)
                except (TypeError, ValueError):
                    low = str(target or "").strip().lower()
                    for i, p in enumerate(st.phases):
                        if str(p.get("label") or "").lower() == low:
                            p_i = i
                            break
                if p_i is None or not (0 <= p_i < len(st.phases)):
                    warnings.append(f"phase_planned: фаза «{str(target)[:24]}» не найдена")
                    continue
                delta = info.get("delta", 0) or 0
                planned = info.get("planned")
                if planned is None and delta in (0, None):
                    warnings.append("phase_planned: не указано число треков")
                    continue
                val = {"phase": p_i, "delta": delta, "planned": planned}
            elif typ in ("block", "reject"):
                target = val or a.get("track") or a.get("name")
                key = self._resolve_track(target)
                if not key:
                    warnings.append(f"трек «{str(target or '')[:32]}» не найден")
                    continue
                val = key
            elif typ == "set_phase":
                ok = False
                try:
                    idx = int(val)
                    ok = 0 <= idx < len(st.phases)
                except (TypeError, ValueError):
                    low = str(val or "").strip().lower()
                    ok = any(str(p.get("label") or "").lower() == low
                             for p in st.phases)
                if not ok:
                    warnings.append(f"фаза «{str(val)[:24]}» не найдена")
                    continue
            if typ == "block":
                res = self.feedback("not_this", track=val, now=now_ts)
            elif typ == "reject":
                res = self.feedback("reject", track=val, now=now_ts)
            elif typ == "phase_planned":
                res = self.feedback("phase_planned", value=val, now=now_ts)
            else:
                res = self.feedback(typ, value=val, now=now_ts)
            say = str(res.get("say") or "")
            if any(m in say.lower() for m in fail_markers):
                warnings.append(say or f"{typ}: не применено")
                continue
            if res.get("ok") and say:
                applied.append(say)
        st.updated_ts = now_ts
        self.last_apply_warnings = warnings
        return applied

    # --- чат с Director ----------------------------------------------------

    def _lyrics_cards(self, ids: list[int]) -> dict[int, dict]:
        """Краткие смыслы песен (summary/themes) для контекста чата."""
        clean = [int(i) for i in ids if i is not None][:12]
        if not clean:
            return {}
        out: dict[int, dict] = {}
        conn, own = self._open_conn()
        try:
            q = ",".join("?" for _ in clean)
            for r in conn.execute(
                    f"SELECT track_id, summary_ru, themes_json, lang "
                    f"FROM track_lyrics WHERE track_id IN ({q})", clean):
                themes: list[str] = []
                try:
                    raw = json.loads(r[2] or "[]")
                    if isinstance(raw, list):
                        themes = [str(x).strip() for x in raw if str(x).strip()]
                except Exception:  # noqa: BLE001
                    themes = []
                out[int(r[0])] = {
                    "summary": str(r[1] or "").strip()[:180],
                    "themes": themes[:5],
                    "lang": str(r[3] or ""),
                }
        except Exception:  # noqa: BLE001
            return out
        finally:
            self._close_conn(conn, own)
        return out

    def _brief_card(self, item: dict, lyrics: dict[int, dict]) -> dict:
        tid = item.get("id")
        info = {}
        if tid is not None:
            try:
                info = lyrics.get(int(tid)) or {}
            except (TypeError, ValueError):
                info = {}
        card = {
            "name": item.get("name") or Path(str(item.get("path") or "")).stem,
            "bpm": item.get("bpm"), "camelot": item.get("camelot"),
            "energy_mean": item.get("energy_mean"),
            "phase": item.get("phase"),
            "phase_role": item.get("phase_role"),
            "why": str(item.get("why") or "")[:180],
        }
        if info.get("summary"):
            card["summary"] = info["summary"]
        if info.get("themes"):
            card["themes"] = info["themes"]
        # звуковой паспорт и MERT-архетип
        try:
            from . import music_archetypes, sound_cards

            sc = sound_cards.get_card({
                "path": item.get("path") or item.get("key") or ""})
            if sc:
                snd = {}
                for k in ("dance_proxy", "vocal_frac", "pulse_clarity",
                          "lufs", "low_share", "high_share", "energy_index"):
                    if sc.get(k) is not None:
                        snd[k] = sc.get(k)
                desc = sound_cards.descriptor(sc)
                if desc:
                    snd["descriptor"] = desc
                if snd:
                    card["sound"] = snd
            ai = music_archetypes.get_archetype_index()
            if ai is not None:
                an = ai.name({"path": item.get("path") or item.get("key") or ""})
                if an:
                    card["archetype"] = an
            from .vibe_facets import vibe_names

            vn = vibe_names({"path": item.get("path") or item.get("key") or ""},
                            top=2)
            if vn:
                card["vibes"] = vn
        except Exception:  # noqa: BLE001
            pass
        return card

    def context_dict(self, now: float | None = None,
                     upcoming: list[dict] | None = None) -> dict:
        now_ts = float(self._now() if now is None else now)
        st = self.state
        pr = self.progress(now_ts)
        w = pr["world"]
        mem = self.memory()
        up_src = [t for t in (upcoming or [])[:5] if isinstance(t, dict)]
        ids: list[int] = []
        for src in ([st.current_meta] if st.current_meta else []) + up_src:
            tid = src.get("id")
            if tid is not None:
                try:
                    ids.append(int(tid))
                except (TypeError, ValueError):
                    pass
        lyrics = self._lyrics_cards(ids)
        cur = self._brief_card(st.current_meta, lyrics) \
            if st.current_meta else {}
        up = [self._brief_card(t, lyrics) for t in up_src]
        return {
            "world": {
                "local": w["local"], "date": w["date_ru"],
                "weekday": w["weekday"], "part_of_day": w["part_of_day"],
                "holiday": w["holiday"], "is_weekend": w["is_weekend"],
                "season": w["season"],
            },
            "evening": {
                "description": st.description,
                "template": st.template_name, "key": st.template_key,
                "mode": st.mode, "learn_from_user": st.learn_from_user,
                "adaptive": bool(getattr(st, "adaptive", True)),
                "auto_horizon": int(getattr(st, "auto_horizon", 4) or 4),
                "target_bpm": st.target_bpm,
                "diversify": round(float(getattr(st, "diversify", 0.0) or 0.0), 2),
                "start": pr["time_start"], "ends": pr["time_end"],
                "remaining_min": pr["remaining_min"],
                "overtime": pr["overtime"],
                "time_progress": (round(pr["time_progress"], 3)
                                  if pr["time_progress"] is not None else None),
                **({"note": gap} if (gap := _library_gap_note(st.template_key))
                   else {}),
            },
            "phase": {
                "index": st.phase_idx, "label": pr["phase_label"],
                "roles": pr["phase_roles"],
                "consumed": pr["phase_consumed"], "planned": pr["phase_planned"],
                "energy_target": pr["energy_target"],
                "energy_shift": pr["energy_shift"],
                "bpm_min": pr["phase_bpm_min"],
                "bpm_max": pr["phase_bpm_max"],
                "arc": pr["phase_arc"],
                "context_skips": pr["context_skips_count"],
                "paused": st.paused,
            },
            "phases": [
                {"label": p["label"], "roles": p["roles"],
                 "consumed": p["consumed"], "planned": p["planned"],
                 "status": p["status"],
                 **({"start": p.get("start_local"),
                     "end": p.get("end_local")}
                    if p.get("start_local") else {})}
                for p in pr["phases"]],
            "played_count": pr["played_count"],
            "current": cur,
            "upcoming": up,
            "queries": {
                "text_query": st.text_query,
                "extra_query": st.extra_query,
                "avoid_query": st.avoid_query,
            },
            "blocked_count": len(st.blocked),
            "liked_count": len(st.liked),
            "disliked_count": len(st.disliked),
            "rules": list((mem.get("rules") or [])[-6:]),
            "past_experience": self._past_experience(4),
            "recent_reactions": [
                {"kind": r.get("kind"), "name": r.get("name"),
                 "note": str(r.get("note") or "")[:120],
                 "phase": r.get("phase_label")}
                for r in (st.reactions or [])[-5:] if isinstance(r, dict)],
            "recent_events": self.recent_events(4),
        }

    @_locked_method
    def diagnose(self, now: float | None = None,
                 upcoming: list[dict] | None = None) -> dict:
        """Подробный снимок «что Director видит и почему» для UI-проверки."""
        from . import planner
        from .roles import ROLE_LABELS, role_map_for_rows

        now_ts = float(self._now() if now is None else now)
        st = self.state
        pr = self.progress(now_ts)
        ph = self.active_phase()
        rows = self._rows()
        role_of = role_map_for_rows(rows, key_fn=planner._track_key)
        roles = [str(x) for x in (ph.get("roles") or ["main"])]
        role_set = set(roles)
        lo = float(ph.get("bpm_min") or 0.0)
        hi = float(ph.get("bpm_max") or 240.0)
        exclude = {_key(k) for k in st.played} | {_key(k) for k in st.queued} \
            | {_key(k) for k in st.blocked}
        ctx_skip = self._context_skip_keys(int(st.phase_idx))
        counts = {"total": len(rows), "available": 0, "role_ok": 0,
                  "bpm_ok": 0, "ready": 0, "context_skipped": 0}
        for r in rows:
            k = planner._track_key(r)
            if k in exclude:
                continue
            counts["available"] += 1
            role = role_of.get(k)
            role_ok = (not role) or (role in role_set)
            try:
                bpm = float(r.get("bpm") or 0.0)
            except (TypeError, ValueError):
                bpm = 0.0
            bpm_ok = bpm <= 0 or (lo - 2.0) <= bpm <= (hi + 2.0)
            if role_ok:
                counts["role_ok"] += 1
            if bpm_ok:
                counts["bpm_ok"] += 1
            if k in ctx_skip:
                counts["context_skipped"] += 1
            if role_ok and bpm_ok and k not in ctx_skip:
                counts["ready"] += 1
        counts["context_skipped_in_phase"] = len(ctx_skip)
        up = [dict(t) for t in (upcoming or []) if isinstance(t, dict)]
        levels = {"good": 0, "warn": 0, "avoid": 0, "unknown": 0}
        queue: list[dict] = []
        for i, t in enumerate(up[:16]):
            why = str(t.get("why") or "")
            crit = str(t.get("critic") or "").lower()
            if crit not in ("good", "warn", "avoid"):
                if "стык риск" in why:
                    crit = "avoid"
                elif "стык внимание" in why:
                    crit = "warn"
                elif "стык ок" in why:
                    crit = "good"
                else:
                    crit = ""
            if crit in levels:
                levels[crit] += 1
            else:
                levels["unknown"] += 1
            queue.append({
                "n": i + 1,
                "name": str(t.get("name") or Path(str(t.get("path") or "")).stem),
                "phase": t.get("phase"),
                "phase_index": t.get("phase_index"),
                "phase_role": t.get("phase_role"),
                "bpm": t.get("bpm"),
                "camelot": t.get("camelot"),
                "energy_mean": t.get("energy_mean"),
                "critic_level": crit or None,
                "critic_score": t.get("critic_score"),
                "why": why,
                "summary": t.get("summary") or "",
            })
        planned = max(1, int(ph.get("planned") or 1))
        consumed = int(ph.get("consumed") or 0)
        remaining = max(0, planned - consumed)
        arc = self.shifted_arc(ph)
        warnings: list[str] = []
        gap = _library_gap_note(st.template_key)
        if gap:
            warnings.append(gap)
        if st.paused:
            warnings.append("План на удержании (пауза): новые треки не добираются.")
        if counts["ready"] < remaining:
            warnings.append(
                f"В текущей фазе мало подходящих треков: готово "
                f"{counts['ready']}, а до конца фазы осталось {remaining}.")
        if levels["avoid"]:
            warnings.append(
                f"В очереди {levels['avoid']} рискованных стыка(ов) — "
                "Director пометит их как «стык риск».")
        if counts["context_skipped"]:
            warnings.append(
                f"В этой фазе контекстно пропущено треков: "
                f"{counts['context_skipped']} (заменены как «не в тему»).")
        for w in (getattr(self, "last_apply_warnings", None) or []):
            if str(w) and str(w) not in warnings:
                warnings.append("Последнее действие: " + str(w))
        mem = self.memory()
        pm = mem.get("pair_mismatch") if isinstance(mem, dict) else {}
        pair_count = 0
        pair_top: list[str] = []
        if isinstance(pm, dict):
            for pk, row_ in pm.items():
                if not isinstance(row_, dict):
                    continue
                for kk in row_:
                    pair_count += 1
                    if len(pair_top) < 6:
                        pair_top.append(
                            f"после «{Path(str(pk)).stem[:32]}» не ставить "
                            f"«{Path(str(kk)).stem[:32]}»")
        skipped_names = []
        cs = getattr(st, "context_skips", None)
        if isinstance(cs, dict):
            for k, phases in cs.items():
                try:
                    if int(st.phase_idx) in [int(x) for x in (phases or [])]:
                        skipped_names.append(Path(str(k)).stem[:50])
                except (TypeError, ValueError):
                    continue
        goal = (f"фаза «{ph.get('label')}»: роли "
                f"{', '.join(ROLE_LABELS.get(r, r) for r in roles)}; "
                f"BPM {int(lo)}–{int(hi)}; энергия "
                f"{arc.get('start', 0):.2f} → {arc.get('peak', 0):.2f} → "
                f"{arc.get('end', 0):.2f} (цель сейчас "
                f"{pr['energy_target']:.2f})")
        return {
            "generated_iso": datetime.fromtimestamp(now_ts).astimezone()
            .isoformat(timespec="seconds"),
            "template": {"key": st.template_key, "name": st.template_name,
                         "description": st.description,
                         "mode": st.mode},
            "goal": goal,
            "settings": {
                "adaptive": bool(getattr(st, "adaptive", True)),
                "learn_from_user": bool(st.learn_from_user),
                "auto_horizon": int(getattr(st, "auto_horizon", 4) or 4),
                "energy_shift": round(float(st.energy_shift or 0.0), 2),
                "diversify": round(float(getattr(st, "diversify", 0.0) or 0.0), 2),
                "target_bpm": st.target_bpm,
                "text_query": st.text_query,
                "extra_query": st.extra_query,
                "avoid_query": st.avoid_query,
                "paused": bool(st.paused),
                "context_skips_in_phase": len(ctx_skip),
            },
            "phase": {
                "label": ph.get("label"), "roles": roles,
                "planned": planned, "consumed": consumed,
                "remaining": remaining,
                "bpm_min": int(lo), "bpm_max": int(hi),
                "energy_target": pr["energy_target"], "arc": arc,
            },
            "pool": counts,
            "queue": queue,
            "queue_levels": levels,
            "warnings": warnings,
            "memory": {
                "liked": len(st.liked), "disliked": len(st.disliked),
                "blocked": len(st.blocked),
                "context_skips_phase": skipped_names,
                "pair_mismatch_count": pair_count,
                "pair_mismatch_top": pair_top,
                "rules": list((mem.get("rules") or [])[-8:])
                if isinstance(mem, dict) else [],
            },
            "reactions": [dict(x) for x in (st.reactions or [])[-16:]
                          if isinstance(x, dict)],
            "past_experience": self._past_experience(5),
            "recent_events": self.recent_events(8),
            "last_action": {
                k: v for k, v in (st.last_action or {}).items()
                if k in ("action", "horizon", "phase", "label",
                         "theme_relaxed", "critic")
            },
            "context": self.context_dict(now_ts, upcoming=up[:5]),
        }

    def _compress_history(self) -> None:
        """Long dialogue: сворачиваем старые реплики в chat_summary (rolling)."""
        st = self.state
        hist = list(st.chat_history or [])
        if len(hist) <= 12:
            return
        old, rest = hist[:-8], hist[-8:]
        parts = [st.chat_summary] if st.chat_summary else []
        for h in old:
            if not isinstance(h, dict):
                continue
            txt = str(h.get("text") or "").strip().replace("\n", " ")[:140]
            if not txt:
                continue
            who = "Диджей" if h.get("role") == "user" else "Director"
            parts.append(f"{who}: {txt}")
        st.chat_summary = " | ".join(p for p in parts if p)[-1200:]
        st.chat_history = rest

    def _llm_ask(self, text: str, now: float | None = None,
                 upcoming: list[dict] | None = None) -> dict | None:
        from .vibe import _extract_json

        ctx = self.context_dict(now, upcoming=upcoming)
        hist = list(self.state.chat_history or [])[-8:]
        hist_lines = []
        for h in hist:
            if not isinstance(h, dict):
                continue
            who = "Диджей" if str(h.get("role")) == "user" else "Director"
            hist_lines.append(f"{who}: {str(h.get('text') or '')[:280]}")
        hist_txt = "\n".join(hist_lines) or "(начало разговора)"
        if self.state.chat_summary:
            hist_txt = "Ранее: " + str(self.state.chat_summary)[:900] + "\n" + hist_txt
        user = ("КОНТЕКСТ (JSON):\n"
                + json.dumps(ctx, ensure_ascii=False, separators=(",", ":"))
                + "\n\nИСТОРИЯ ДИАЛОГА:\n" + hist_txt
                + "\n\nСООБЩЕНИЕ ДИДЖЕЯ:\n" + str(text))
        try:
            raw = self._llm(AGENT_SYSTEM, user, 500)
        except Exception:  # noqa: BLE001
            return None
        try:
            data = _extract_json(raw)
        except Exception:  # noqa: BLE001
            if raw and str(raw).strip():
                return {"say": str(raw).strip()[:1000], "actions": []}
            return None
        if not isinstance(data, dict):
            return None
        say = str(data.get("say") or data.get("answer") or "").strip()
        actions_in = data.get("actions")
        if actions_in is None and data.get("type"):
            actions_in = [data]
        actions: list[dict] = []
        if isinstance(actions_in, list):
            for a in actions_in:
                if isinstance(a, dict):
                    typ = str(a.get("type") or a.get("action") or "").strip().lower()
                    if typ:
                        item = {"type": typ, "value": a.get("value")}
                        for ek in ("name", "track"):
                            if a.get(ek) is not None:
                                item[ek] = a.get(ek)
                        actions.append(item)
        if not say and not actions:
            return None
        return {"say": say, "actions": actions[:5]}

    def _fallback_reply(self, text: str, now: float | None = None) -> dict:
        low = str(text or "").lower().strip()
        pr = self.progress(now)
        actions: list[dict] = []
        phrase = str(text or "").strip()
        if any(w in low for w in ("энергичнее", "побыстрее", "веселее", "танцпол",
                                  "зажг", "драйв")):
            actions.append({"type": "more_energy", "value": None})
        if any(w in low for w in ("спокойнее", "тише", "медляк", "романтич",
                                  "лиричн", "уютнее")):
            actions.append({"type": "calmer", "value": None})
        if any(w in low for w in ("следующая фаза", "следующую фазу", "переходи",
                                  "новая фаза", "дальше фазу")):
            actions.append({"type": "next_phase", "value": None})
        if re.search(r"продл\w*.*?(\d+)", low):
            m = re.search(r"продл\w*.*?(\d+)", low)
            actions.append({"type": "extend_time", "value": int(m.group(1))})
        if re.search(r"опазд\w*|задерж\w*(?:ся|сь)|начал\w*\s+(?:задерж|позже)", low):
            m = re.search(r"(?:на\s*)?(\d+)\s*(?:мин|минут)", low)
            actions.append({"type": "delay_start",
                            "value": int(m.group(1)) if m else 30})
        if any(w in low for w in ("сколько осталось", "осталось времени",
                                  "до конца")):
            rem = pr.get("remaining_min")
            if rem is None:
                say = (f"Вечер идёт {pr['played_count']} треков, фаза «{pr['phase_label']}», "
                       "финиш по времени не задан.")
            elif rem <= 0:
                say = (f"Плановое время вечера уже вышло (идём с опозданием "
                       f"{abs(rem):.0f} мин). Сейчас фаза «{pr['phase_label']}», "
                       f"энергия {pr['energy_target']:.2f}.")
            else:
                say = (f"До планового финиша ≈{rem:.0f} мин. Фаза «{pr['phase_label']}» "
                       f"({pr['phase_consumed']}/{pr['phase_planned']} треков), "
                       f"цель по энергии {pr['energy_target']:.2f}.")
            return {"say": say, "actions": []}
        if any(w in low for w in ("что дальше", "что играет", "план", "расскажи",
                                  "как идёт", "как идет")):
            cur = pr.get("current") or {}
            nxt = self.state.last_action.get("picks") or []
            nxt_names = ", ".join(str(x.get("name")) for x in nxt[:3]) or "—"
            say = (f"Сейчас фаза «{pr['phase_label']}» ({pr['phase_consumed']}/"
                   f"{pr['phase_planned']}), энергия {pr['energy_target']:.2f}"
                   f" (сдвиг {pr['energy_shift']:+.2f}). "
                   + (f"Играет: {cur.get('name')}. " if cur.get("name") else "")
                   + f"Дальше по плану: {nxt_names}.")
            return {"say": say, "actions": []}
        if any(w in low for w in ("почему", "зачем", "объясни")):
            cur = pr.get("current") or {}
            why = cur.get("why") or "выбор идёт по совместимости BPM/ключа/энергии, фазе и смыслу запроса"
            return {"say": f"Текущий выбор: {why}.", "actions": []}
        if any(w in low for w in ("добавь", "побольше", "хочу больше",
                                  "сделай упор", "больше ")):
            actions.append({"type": "set_query", "value": phrase})
        current_track_words = ("этот трек", "текущий трек", "эту песню",
                               "текущую песню", "сейчас играет")
        remove_words = ("убери", "уберите", "скип", "пропусти", "не ставь",
                        "удали", "выключи")
        if (any(w in low for w in current_track_words)
                and any(w in low for w in remove_words)):
            if self.state.current:
                actions.append({"type": "block", "value": self.state.current})
        elif any(w in low for w in ("убери", "не ставь", "избегай", "без ")):
            actions.append({"type": "avoid", "value": phrase})
        if "запомни" in low and self.state.learn_from_user:
            self._add_rule(phrase)
            return {"say": "Запомнил правило для будущих вечеров.", "actions": []}
        if not actions:
            say = (f"Я веду этот вечер: фаза «{pr['phase_label']}» "
                   f"({pr['phase_consumed']}/{pr['phase_planned']}), "
                   f"энергия {pr['energy_target']:.2f}, время: {pr['world_summary']}. "
                   "Скажи, что изменить: энергичнее, спокойнее, следующая фаза, "
                   "продлить, добавить/убрать настроение.")
            return {"say": say, "actions": []}
        return {"say": "", "actions": actions}

    def _describe_changes(self) -> str:
        st = self.state
        last_applied: list[str] = []
        for h in reversed(list(st.chat_history or [])):
            if isinstance(h, dict) and h.get("applied"):
                last_applied = [str(x) for x in h.get("applied") or []]
                break
        parts: list[str] = []
        if last_applied:
            parts.append("Последнее, что я применил: "
                         + "; ".join(last_applied) + ".")
        else:
            parts.append("С прошлого сообщения я ничего не менял.")
        bits: list[str] = []
        div = float(getattr(st, "diversify", 0.0) or 0.0)
        if div > 0.01:
            bits.append(
                f"разнообразие подбора {div:.2f} (тема смягчена во всех фазах)")
        if abs(float(st.energy_shift or 0.0)) > 0.01:
            bits.append(f"сдвиг энергии {float(st.energy_shift):+.2f}")
        if st.extra_query:
            bits.append(f"смысловой запрос «{st.extra_query[:80]}»")
        if st.avoid_query:
            bits.append(f"избегаю «{st.avoid_query[:80]}»")
        if bits:
            parts.append("Сейчас: " + ", ".join(bits) + ".")
        if st.phases:
            labels = " → ".join(str(p.get("label") or "") for p in st.phases)
            parts.append(f"Вечер разбит на {len(st.phases)} фаз(ы): {labels}.")
        return " ".join(parts)

    def ask(self, text: str, now: float | None = None,
            apply: bool | None = None,
            upcoming: list[dict] | None = None,
            use_llm: bool = True) -> dict:
        """Реплика диджея → ответ Director + (опционально) действия."""
        now_ts = float(self._now() if now is None else now)
        msg = str(text or "").strip()
        if not msg:
            return {"say": "", "actions": [], "applied": [], "source": "empty"}
        # предупреждения прошлого применения не должны приклеиваться к ответу
        self.last_apply_warnings = []
        if apply is None:
            apply = self.state.mode == "auto"
        if _WHAT_DID_RE.search(msg):
            res = {"say": self._describe_changes(), "actions": []}
            source = "state"
        else:
            res = self._llm_ask(msg, now_ts, upcoming=upcoming) if use_llm else None
            source = "llm"
            if not res:
                res = self._fallback_reply(msg, now_ts)
                source = "fallback"
        actions = list(res.get("actions") or [])
        intent = intent_actions_for_text(msg)
        if intent:
            div_intent = any(str(a.get("type")) == "diversify"
                             for a in intent if isinstance(a, dict))
            if div_intent:
                low = msg.lower()
                keep_types = {"block", "extend_time", "delay_start", "pause",
                              "resume", "next_phase", "set_phase", "plan_now"}
                if re.search(r"добав\w*|побольше|хочу\s+", low):
                    keep_types.add("set_query")
                if re.search(r"убери|без\s|не\s+ставь|избегай", low):
                    keep_types.add("avoid")
                kept = []
                for a in actions:
                    if not isinstance(a, dict):
                        continue
                    typ = str(a.get("type") or a.get("action") or "").lower()
                    if typ in keep_types and typ != "diversify":
                        kept.append(a)
                actions = list(intent) + kept
                say_low = str(res.get("say") or "").lower()
                if not any(w in say_low for w in (
                        "разбав", "разнообраз", "друг", "тема", "смягч")):
                    res["say"] = ("Разбавляю вечер: добавляю разнообразие во все "
                                  "фазы и смягчаю тему, чтобы не шли только "
                                  "однотипные песни.")
            else:
                actions = list(intent) + actions
        try:
            actions = repair_negation_actions(list(actions), msg)
            res["actions"] = actions
        except Exception:  # noqa: BLE001
            pass
        applied: list[str] = []
        if apply and actions:
            applied = self.apply_actions(actions, now=now_ts)
        say = str(res.get("say") or "").strip()
        warnings = list(self.last_apply_warnings or [])
        if warnings:
            note = "Не применено: " + "; ".join(warnings)
            say = (say + " " + note).strip() if say else note
        if not say and applied:
            say = "; ".join(applied)
        hist = list(self.state.chat_history or [])
        hist.append({"role": "user", "text": msg[:500],
                     "ts": round(now_ts, 1)})
        hist.append({"role": "director", "text": say[:900],
                     "actions": actions, "applied": applied,
                     "ts": round(now_ts, 1)})
        self.state.chat_history = hist[-16:]
        self._compress_history()
        self._log_event("chat", now=now_ts, text=msg[:300], say=say[:500],
                        actions=actions, applied=applied, source=source,
                        phase=self.state.phase_idx,
                        label=self.active_phase().get("label"))
        self.state.updated_ts = now_ts
        return {"say": say, "actions": actions, "applied": applied,
                "source": source, "warnings": warnings}


# ---------------------------------------------------------------------------
# Смысловой бонус (bge-m3) — вынесен, чтобы легко заменять/тестировать
# ---------------------------------------------------------------------------

_GAP_CACHE: dict[str, str] = {}


def _library_gap_note(template_key: str) -> str:
    """Честная пометка, если вайб шаблона нечем закрыть в библиотеке."""
    if str(template_key or "") != "kids":
        return ""
    cached = _GAP_CACHE.get("kids")
    if cached is not None:
        return str(cached)
    note = ""
    try:
        from .vibe_facets import load_vibes

        d = load_vibes()
        if d is not None:
            fi = d["fidx"].get("kids")
            ev = d.get("evidence")
            has_kids = bool(fi is not None and ev is not None
                            and float(ev[:, fi].max()) >= 0.5)
            if not has_kids:
                note = ("В библиотеке пока нет настоящих детских песен — "
                        "играю светлый семейный поп-блок без взрослых тем; "
                        "добавьте детские треки в библиотеку или авто-библиотеку.")
    except Exception:  # noqa: BLE001
        note = ""
    _GAP_CACHE["kids"] = note
    return note


def repair_negation_actions(actions: list[dict], user_text: str) -> list[dict]:
    """Защита от инверсии отрицаний в действиях LLM.

    9B иногда превращает «электроника без вокала» в `"электроника, вокал"`.
    Если в сообщении диджея есть «без X» / «не хочу X» / «убери X», а в
    value остался положительный X — возвращаем отрицание/штраф.
    """
    msg = str(user_text or "").lower()
    if not msg or not re.search(
            r"(?:без|не\s+(?:надо|нужно|хочу|хотим|ставь|включай|люблю)|"
            r"убери|исключи|кроме)\s+", msg):
        return actions
    stop = {"и", "или", "но", "а", "с", "со", "на", "в", "во", "для",
            "что", "чтобы", "пожалуйста", "это", "этот", "эту", "трек"}
    negs: list[str] = []
    for m in re.finditer(
            r"(?:^|[\s,;])(?:без|не\s+(?:надо|нужно|хочу|хотим|ставь|"
            r"включай|люблю|любим)|убери(?:те)?|исключи(?:те)?|кроме)\s+"
            r"([^,.!?;]+)", msg):
        clause = m.group(1)
        for part in re.split(r"\s+(?:и|или)\s+(?:без\s+)?", clause):
            # «убери электронику без вокала»: отрицается только хвост после «без»
            if re.search(r"(?:^|\s)без\s+", part):
                part = re.split(r"(?:^|\s)без\s+", part)[-1]
            words = re.findall(r"[а-яёa-z0-9\-]+", part)
            clean: list[str] = []
            for w in words:
                if w in stop:
                    break
                clean.append(w)
                if len(clean) >= 4:
                    break
            if not clean:
                continue
            phrase = " ".join(clean)
            if phrase not in negs:
                negs.append(phrase)
    if not negs:
        return actions

    def _stem(w: str) -> str:
        w = w.lower()
        return w[:3] if len(w) <= 5 else w[:4]

    roots: list[str] = []
    for neg in negs:
        for w in re.findall(r"[а-яёa-z0-9]+", neg):
            if len(w) >= 3:
                roots.append(_stem(w))
    out: list[dict] = []
    for a in actions:
        if not isinstance(a, dict):
            out.append(a)
            continue
        typ = str(a.get("type") or a.get("action") or "").strip().lower()
        if typ not in ("set_query", "avoid") or a.get("value") is None:
            out.append(a)
            continue
        val = str(a.get("value") or "").strip()
        low = val.lower()
        if not val:
            out.append(a)
            continue
        if not any(r in low for r in roots):
            out.append(a)
            continue
        if typ == "avoid":
            if low.startswith("без "):
                na = dict(a)
                na["value"] = ", ".join(negs)[:200]
                out.append(na)
                continue
            if " без " in low:
                base, valneg = re.split(r"\s+без\s+", val, 1)
                if any(r in valneg.lower() for r in roots):
                    na = dict(a)
                    na["value"] = ((base.strip() + " без " + " и ".join(negs))
                                   if base.strip() else ", ".join(negs))[:200]
                    out.append(na)
                    continue
            tokens = [t.strip() for t in re.split(r"[,;/]+|\s+и\s+", val)
                      if t.strip()]
            kept = [t for t in tokens
                    if not any(r in t.lower() for r in roots)]
            base = ", ".join(kept)
            new_val = ((base + " без " + " и ".join(negs)).strip()
                       if base else ", ".join(negs))
            na = dict(a)
            na["value"] = new_val[:200]
            out.append(na)
            continue
        if "без" in low:
            out.append(a)
            continue
        tokens = [t.strip() for t in re.split(r"[,;/]+|\s+и\s+", val)
                  if t.strip()]
        kept = [t for t in tokens
                if not any(r in t.lower() for r in roots)]
        base = ", ".join(kept)
        new_val = (base + " без " + " и ".join(negs)).strip() if base \
            else ("без " + " и ".join(negs))
        na = dict(a)
        na["value"] = new_val[:200]
        out.append(na)
    return out


_DIVERSIFY_RE = re.compile(
    r"(?:разбав\w*|разнообраз\w*|друг(?:ие|их|ими|ую|ая|ой)\s+"
    r"(?:песн|музык|трек|композиц|исполн)|"
    r"не\s+только\s+(?:он|она|это|нов|один|одна|одни)|"
    r"тут\s+только|а\s+то\s+тут\s+только|одно\s+и\s+то\s+же|"
    r"однообраз\w*|надоел\w*|побольше\s+разн\w*|"
    r"слишком\s+много\s+(?:одной\s+темы|одинаков|однотип|тематик))",
    flags=re.I | re.U)
_THEME_BACK_RE = re.compile(
    r"(?:верни\s+тем|вернуть\s+тем|снова\s+по\s+теме|"
    r"сфокусир\w*\s+на\s+тем|без\s+разбавлен|хочу\s+снова\s+"
    r"(?:новогод|тематическ|праздничн))", flags=re.I | re.U)
_WHAT_DID_RE = re.compile(
    r"(?:что\s+ты\s+(?:сделал|изменил|поменял|применил)|"
    r"какие\s+(?:действия|изменения)|что\s+изменилось|что\s+ты\s+сейчас\s+сделал)",
    flags=re.I | re.U)


def intent_actions_for_text(text: str) -> list[dict]:
    """Детерминированные намерения, которые LLM иногда путает с энергией."""
    low = str(text or "").lower().strip()
    if not low:
        return []
    out: list[dict] = []
    if _THEME_BACK_RE.search(low):
        out.append({"type": "diversify", "value": 0.0})
    elif _DIVERSIFY_RE.search(low):
        # «весь плейлист/весь вечер/все фазы» — сильнее разбавляем весь вечер
        val = 0.8 if re.search(r"весь\s+(?:плейлист|список|вечер)|все\s+фаз|"
                               r"весь\s+сет", low) else 0.7
        out.append({"type": "diversify", "value": val})
    return out


def _semantic_bonus_map(state: DirectorState, rows: list[dict],
                        scale: float = 0.30) -> dict[str, float]:
    """z-оценки смыслового сходства треков с запросом вечера (bge-m3)."""
    parts: list[str] = []
    for q in (state.text_query, state.extra_query, state.description):
        q = str(q or "").strip()
        if q and q not in parts:
            parts.append(q[:300])
    out: dict[str, float] = {}
    if not parts:
        return out
    from .vibe import _key as _vkey
    from .vibe import _text_bonus_slots

    combined = " ; ".join(parts)
    try:
        tz = _text_bonus_slots(combined, rows, 1)
        for r in rows:
            z = float(tz.get(_vkey(r), 0.0) or 0.0)
            if z:
                out[_vkey(r)] = _clip(float(scale) * z, -1.5, 1.5)
    except Exception:  # noqa: BLE001
        return {}
    av = str(state.avoid_query or "").strip()
    if av:
        try:
            tz = _text_bonus_slots(av, rows, 1)
            for r in rows:
                k = _vkey(r)
                z = float(tz.get(k, 0.0) or 0.0)
                if z > 0:
                    out[k] = out.get(k, 0.0) - _clip(0.25 * z, 0.0, 1.2)
        except Exception:  # noqa: BLE001
            pass
    return out
