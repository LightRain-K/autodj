"""Дирижёр сета: русское описание → шаблон/фазы + смысловой бонус bge-m3.

Основной локальный мозг — Qwen3.5-9B Q4_K_M через наш `llama-server`
(autodj.llama_runtime, без LM Studio): выбирает шаблон из
autodj.set_templates и возвращает JSON. Фолбэк — локальная Qwen3-4B+LoRA
(autodj.local_llm) в процессе приложения. LM Studio используется только при
явном `AUTODJ_CONDUCTOR_BACKEND=lmstudio`. Затем фазовый планировщик собирает
сет, а bge-m3 добавляет смысловой бонус по описанию.
"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BASE = "http://localhost:1234/v1"


def _base(base_url=None):
    return str(base_url or os.environ.get("AUTODJ_LMSTUDIO_URL")
               or DEFAULT_BASE).rstrip("/")


def pick_model(base: str, preferred: str | None = None) -> str:
    import requests

    r = requests.get(base + "/models", timeout=8)
    r.raise_for_status()
    ids = [str(m.get("id")) for m in (r.json().get("data") or []) if m.get("id")]
    if not ids:
        raise RuntimeError("LM Studio: нет доступных моделей")
    pref = str(preferred or os.environ.get("AUTODJ_CONDUCTOR_MODEL") or "")
    if pref:
        for x in ids:
            if pref.lower() in x.lower():
                return x
    # пока фоновый прогон описаний идёт через Gemma, не вытесняем её Qwen'ом
    # (10 ГБ VRAM не вмещают обе модели одновременно)
    try:
        busy = (ROOT / "data" / "lyrics_build.log").exists() and not (
            ROOT / "data" / "lyrics_build.done").exists()
    except Exception:  # noqa: BLE001
        busy = False
    order = (("qwen3-4b", "qwen3.5-4b", "qwen3-4", "gemma-3-12b") if not busy
             else ("gemma-3-12b", "qwen3-4b", "qwen3.5-4b", "qwen3-4"))
    for needle in order:
        for x in ids:
            if needle in x.lower():
                return x
    cands = [x for x in ids if "embed" not in x.lower()]
    return (cands or ids)[0]


def _templates_text() -> str:
    from .set_templates import template_list

    lines = []
    for key, name, desc in template_list():
        lines.append(f"- {key}: {name} — {desc}")
    return "\n".join(lines)


def _extract_json(text: str) -> dict:
    from .vibe import _extract_json

    return _extract_json(text)


_LORA: dict = {}
_LORA_LOCK = None


def _system_prompt() -> str:
    return (
        "Ты — дирижёр DJ-сета. Выбери наиболее подходящий шаблон из списка и "
        "верни СТРОГО JSON без markdown:\n"
        '{"template": "ключ_шаблона", "n_tracks": целое_или_null, '
        '"reason": "краткое объяснение выбора на русском", '
        '"text_query": "краткий русский запрос для смыслового поиска по '
        'текстам песен (темы, настроение)"}\n'
        "n_tracks указывай только если в описании явно задано число треков "
        "или длительность; иначе null. Не выдумывай BPM.\n"
        "Шаблоны:\n" + _templates_text())


def _summary_busy() -> bool:
    try:
        return ((ROOT / "data" / "lyrics_build.log").exists()
                and not (ROOT / "data" / "lyrics_build.done").exists())
    except Exception:  # noqa: BLE001
        return False


def _lora_paths():
    adapter = ROOT / "data" / "conductor_lora"
    base = Path(os.environ.get("AUTODJ_CONDUCTOR_BASE")
                or "D:/AutoDJModels/Qwen3-4B-Instruct-2507-HF")
    return base, adapter


def _lora_ready() -> bool:
    from . import local_llm

    return local_llm.available()


def _backend() -> str:
    return str(os.environ.get("AUTODJ_CONDUCTOR_BACKEND") or "auto").strip().lower()


def _interpret_llama(text: str, timeout: float = 120.0) -> dict:
    """Qwen3.5-9B Q4_K_M через локальный llama-server (без LM Studio)."""
    from . import llama_runtime

    gen = llama_runtime.generate(_system_prompt(), text, max_new_tokens=320,
                                 timeout=timeout)
    raw = _extract_json(gen)
    spec = _coerce_spec(raw, text, "qwen3.5-9b-q4_k_m")
    spec["backend"] = "local_llama_cpp"
    return spec


def _interpret_lora(text: str, timeout: float = 180.0) -> dict:
    """Локальный Qwen3-4B (4-bit) + LoRA дирижёра — без LM Studio."""
    from . import local_llm

    gen = local_llm.generate(_system_prompt(), text, max_new_tokens=160,
                             use_adapter=True)
    raw = _extract_json(gen)
    spec = _coerce_spec(raw, text, "qwen3-4b-instruct-2507+conductor_lora")
    spec["backend"] = "local_peft_lora"
    return spec


def _interpret_lmstudio(text: str, base_url: str | None = None,
                        model: str | None = None,
                        timeout: float = 180.0) -> dict:
    """Явный legacy-путь: LM Studio (только если backend=lmstudio)."""
    import requests

    base = _base(base_url)
    chosen = pick_model(base, model)
    payload = {
        "model": chosen,
        "messages": [{"role": "system", "content": _system_prompt()},
                     {"role": "user", "content": str(text)}],
        "temperature": 0.1,
        "max_tokens": 500,
    }
    r = requests.post(base + "/chat/completions", json=payload,
                      timeout=(6, float(timeout)))
    if r.status_code != 200:
        raise RuntimeError(f"LM Studio {r.status_code}: {r.text[:200]}")
    raw = _extract_json(r.json()["choices"][0]["message"]["content"])
    spec = _coerce_spec(raw, str(text), chosen)
    spec["backend"] = "lmstudio"
    return spec


def heuristic_spec(text: str) -> dict:
    """Оффлайн-выбор шаблона по ключевым словам, если LLM недоступна."""
    low = str(text or "").lower()
    key = "base_prime"
    rules = (
        (("новогод", "новый год", "нг ", "ёлк", "елк"), "new_year"),
        (("свадьб",), "wedding_full"),
        (("корпоратив",), "corporate_3"),
        (("клуб", "электрон", "техно", "рейв", "afterparty"), "club_night"),
        (("детск", "утренник", "малыш"), "kids"),
        (("караоке",), "karaoke_evening"),
        (("медляк", "лирич", "романтич", "закрытие", "финал"), "slow_close"),
        (("лаунж", "фон", "ужин", "разговор", "ненавяз"), "lounge_fon"),
        (("2000", "ретро", "90-х", "90х", "диско"), "russian_pop_disco"),
        (("полный вечер", "весь вечер"), "full_evening"),
        (("попс", "танцпол", "дискотек"), "base_prime"),
    )
    for needles, k in rules:
        if any(w in low for w in needles):
            key = k
            break
    return {
        "template": key, "n_tracks": None,
        "reason": "эвристический выбор шаблона (LLM недоступна)",
        "text_query": str(text or "").strip(),
        "model": "heuristic", "backend": "heuristic",
    }


def interpret(text: str, base_url: str | None = None,
              model: str | None = None, timeout: float = 180.0) -> dict:
    """Описание → {"template", "n_tracks", "reason", "text_query", "model"}."""
    backend = _backend()
    if backend in ("lmstudio", "lm"):
        return _interpret_lmstudio(text, base_url, model, timeout)
    if backend in ("peft", "lora", "local"):
        return _interpret_lora(text, timeout)
    if backend in ("llama", "9b", "llama9b", "director"):
        return _interpret_llama(text, timeout)
    # auto: сначала 9B через наш llama-server, потом 4B+LoRA в процессе,
    # затем оффлайн-эвристика (вечер не должен падать из-за недоступной LLM)
    errs: list[str] = []
    try:
        from . import llama_runtime

        if llama_runtime.available():
            return _interpret_llama(text, timeout)
    except Exception as e:  # noqa: BLE001
        errs.append(f"9B: {e}")
    try:
        from . import local_llm

        if local_llm.available():
            return _interpret_lora(text, timeout)
    except Exception as e:  # noqa: BLE001
        errs.append(f"4B+LoRA: {e}")
    spec = heuristic_spec(text)
    if errs:
        spec["reason"] = (spec["reason"] + " (" + "; ".join(errs[:2]) + ")")[:240]
    return spec


def _coerce_spec(raw: dict, text: str, model: str) -> dict:
    from .set_templates import DEFAULT_TEMPLATE, TEMPLATES

    key = str(raw.get("template") or "").strip()
    if key not in TEMPLATES:
        key = DEFAULT_TEMPLATE
    n = raw.get("n_tracks")
    try:
        n_i = int(n) if n is not None else None
    except (TypeError, ValueError):
        n_i = None
    if n_i is not None:
        n_i = max(2, min(40, n_i))
    reason = str(raw.get("reason") or "").strip()
    tq = str(raw.get("text_query") or text).strip()
    return {"template": key, "n_tracks": n_i, "reason": reason,
            "text_query": tq, "model": model}


def _semantic_bonus(description: str, rows: list[dict], scale: float = 0.30):
    try:
        from .vibe import TEXT_BONUS_SCALE, _text_bonus_slots, _key

        # _text_bonus_slots ожидает сырой текст описания; используем описание
        tz = _text_bonus_slots(description, rows, 1)
        if not tz:
            return {}
        out = {}
        for r in rows:
            z = float(tz.get(_key(r), 0.0))
            out[_key(r)] = max(-2.5, min(2.5, z * float(scale)))
        return out
    except Exception:  # noqa: BLE001
        return {}


def build_conductor_plan(conn, description: str, n_tracks: int = 0,
                         target_bpm: float | None = None,
                         base_url: str | None = None,
                         model: str | None = None, **kwargs):
    """Описание → LLM-шаблон + смысловой бонус → фазовый сет."""
    from . import planner
    from .set_templates import TEMPLATES, plan_template

    text = str(description or "").strip()
    if not text:
        raise ValueError("пустое описание")
    spec = interpret(text, base_url=base_url, model=model)
    n = int(n_tracks or 0) or int(spec.get("n_tracks") or 14)
    n = max(2, min(40, n))
    rows = planner._rows(conn)
    bonus = _semantic_bonus(text, rows)
    if not bonus and spec.get("text_query") and spec["text_query"] != text:
        bonus = _semantic_bonus(spec["text_query"], rows)
    # тематическая семантика выбранного шаблона (Новый год и т.п.)
    try:
        from .theme_semantics import theme_bonus_map

        tb = theme_bonus_map(spec["template"], rows,
                             user_query=str(spec.get("text_query") or ""))
        if tb:
            if not bonus:
                bonus = dict(tb)
            else:
                for k, v in tb.items():
                    bonus[k] = float(bonus.get(k, 0.0)) + 0.8 * float(v)
    except Exception:  # noqa: BLE001
        pass
    try:
        from .vibe_facets import facet_bonus_map

        fb = facet_bonus_map(spec["template"], text=text,
                             extra_query=str(spec.get("text_query") or ""),
                             rows=rows)
        if fb:
            if not bonus:
                bonus = dict(fb)
            else:
                for k, v in fb.items():
                    bonus[k] = float(bonus.get(k, 0.0)) + 0.8 * float(v)
    except Exception:  # noqa: BLE001
        pass
    target, slots, info = plan_template(
        conn, spec["template"], n_tracks=n, target_bpm=target_bpm,
        extra_bonus=bonus or None, **kwargs)
    info["conductor"] = spec
    info["summary_ru"] = spec.get("reason") or info.get("name", "")
    info["text_bonus"] = bool(bonus)
    return target, slots, info
