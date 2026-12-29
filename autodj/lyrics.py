"""Текст песни (ASR по вокальному стему) + краткое описание смысла (LLM).

- Распознавание: faster-whisper (`large-v3-turbo`) по `vocals.flac` из стемов
  Demucs; группировка слов в строки, чистка повторов/галлюцинаций.
- Смысл: локальная LLM (LM Studio) получает текст и возвращает
  `summary_ru` (1–2 предложения) + `themes` + `explicit`.
- Хранение: таблица `track_lyrics` в library.db + sidecar
  `data/lyrics/<track_id>.json` (текст, строки с таймингами, описание).
"""
from __future__ import annotations

import json
import re
import time
from pathlib import Path

from . import db as dbmod

ROOT = Path(__file__).resolve().parents[1]
LYRICS_DIR = ROOT / "data" / "lyrics"

SUMMARY_SYSTEM = (
    "Ты — музыкальный редактор. По тексту песни кратко объясни, о чём она. "
    "Верни СТРОГО один JSON-объект без markdown и пояснений:\n"
    '{"summary_ru": "1–2 предложения о чём песня: смысл, настроение, без '
    'пересказа всех строк", "themes": ["3–6 коротких тем на русском"], '
    '"explicit": false}\n'
    "Правила: summary_ru и themes всегда на русском, даже если текст песни "
    "на другом языке; summary_ru — по сути, а не списком слов; explicit=true "
    "только если в тексте явный мат или 18+."
)


class LyricsError(RuntimeError):
    pass


def setup_cuda_dll_dirs() -> list[str]:
    """Добавляет DLL-папки CUDA (cublas/cudnn) из pip/torch в поиск Windows.

    ctranslate2 (faster-whisper) требует cublas64_12.dll / cudnn; они лежат
    в пакетах nvidia-*-cu12 или в torch/lib (robot/.venv).
    """
    import os
    import sys

    added: list[str] = []
    roots = []
    try:
        roots.append(Path(sys.prefix) / "Lib" / "site-packages")
    except Exception:  # noqa: BLE001
        pass
    runtime_dirs = [ROOT / "runtime" / "cuda",
                    Path("D:/AutoDJModels/cuda"),
                    Path(os.environ.get("AUTODJ_CUDA_DIR") or "")]
    for d in runtime_dirs:
        if not str(d) or not d.is_dir():
            continue
        ds = str(d)
        try:
            if hasattr(os, "add_dll_directory"):
                os.add_dll_directory(ds)
        except OSError:
            pass
        cur = os.environ.get("PATH", "")
        if ds not in cur.split(os.pathsep):
            os.environ["PATH"] = ds + os.pathsep + cur
        added.append(ds)
    lm_vendor = (Path.home() / ".lmstudio" / "extensions" / "backends" /
                 "vendor" / "win-llama-cuda12-vendor-v2")
    if lm_vendor.is_dir() and not (ROOT / "runtime" / "cuda").is_dir():
        roots.append(lm_vendor)  # fallback, если runtime/cuda ещё не собран
    roots += [ROOT / ".venv" / "Lib" / "site-packages",
              Path.home() / "robot" / ".venv" / "Lib" / "site-packages"]
    for root in roots:
        for rel in ("", "nvidia/cublas/bin", "nvidia/cudnn/bin",
                    "nvidia/cuda_runtime/bin", "nvidia/cuda_nvrtc/bin",
                    "torch/lib"):
            d = root / rel if rel else root
            if not d.is_dir():
                continue
            ds = str(d)
            if ds in added:
                continue
            try:
                if hasattr(os, "add_dll_directory"):
                    os.add_dll_directory(ds)
            except OSError:
                pass
            cur = os.environ.get("PATH", "")
            if ds not in cur.split(os.pathsep):
                os.environ["PATH"] = ds + os.pathsep + cur
            added.append(ds)
    return added


# --- группировка слов в строки ---------------------------------------------

def _join_words(words: list[str]) -> str:
    text = " ".join(w.strip() for w in words if w and w.strip())
    text = re.sub(r"\s+([,.!?;:…])", r"\1", text)
    text = re.sub(r"\s{2,}", " ", text)
    return text.strip()


def group_words_to_lines(words: list[dict], max_words: int = 8,
                         max_dur: float = 7.0,
                         gap_break: float = 1.25) -> list[dict]:
    """Склеивает пословные тайминги Whisper в короткие строки для чтения."""
    lines: list[dict] = []
    cur: list[dict] = []
    start = prev_end = None

    def flush():
        nonlocal cur
        if not cur:
            return
        text = _join_words([w["w"] for w in cur])
        if text and re.search(r"[0-9A-Za-zА-Яа-яЁё]", text):
            ps = [w.get("p") for w in cur if w.get("p") is not None]
            lines.append({
                "start": round(float(cur[0]["s"]), 3),
                "end": round(float(max(cur[-1]["e"], cur[0]["s"] + 0.2)), 3),
                "text": text,
                "conf": round(float(sum(ps) / len(ps)), 3) if ps else None,
            })
        cur = []

    for w in words:
        txt = str(w.get("w") or "").strip()
        if not txt:
            continue
        try:
            s = float(w["s"])
            e = float(max(w.get("e", s), s))
            p = w.get("p")
        except (KeyError, TypeError, ValueError):
            continue
        if cur:
            gap = s - float(prev_end if prev_end is not None else s)
            dur = e - float(start if start is not None else s)
            prev_txt = cur[-1]["w"].strip()
            brk = (len(cur) >= max_words or dur > max_dur or gap > gap_break
                   or prev_txt.endswith((".", "!", "?", "…"))
                   or (prev_txt.endswith(",") and len(cur) >= 4))
            if brk:
                flush()
        if not cur:
            start = s
        cur.append({"w": txt, "s": s, "e": e, "p": p})
        prev_end = e
    flush()

    # чистка: убираем подряд идущие одинаковые строки-зацикливания Whisper
    cleaned: list[dict] = []
    last = None
    repeat = 0
    for ln in lines:
        key = re.sub(r"\W+", " ", ln["text"].lower()).strip()
        if not key:
            continue
        if key == last:
            repeat += 1
            continue
        else:
            repeat = 0
            last = key
        cleaned.append(ln)
    return cleaned


def _clean_lines(lines: list[dict]) -> list[dict]:
    out = []
    for ln in lines:
        t = str(ln.get("text") or "").strip()
        if not t:
            continue
        if not re.search(r"[0-9A-Za-zА-Яа-яЁё]", t):
            continue
        d = dict(ln)
        d["text"] = t
        try:
            d["start"] = round(float(d.get("start") or 0.0), 3)
            d["end"] = round(float(max(d.get("end") or 0.0, d["start"])), 3)
        except (TypeError, ValueError):
            continue
        out.append(d)
    return out


def plain_from_lines(lines: list[dict]) -> str:
    return "\n".join(str(x.get("text") or "") for x in lines).strip()


# --- ASR --------------------------------------------------------------------

def load_vocal_audio(vocal_path: str | Path, sr: int = 16000):
    """Читает вокал/трек в моно float32 16 кГц (soundfile → ffmpeg fallback)."""
    import librosa
    import numpy as np
    import soundfile as sf

    try:
        y, sr0 = sf.read(str(vocal_path), dtype="float32", always_2d=True)
        y = y.mean(axis=1)
        if sr0 != sr:
            y = librosa.resample(y, orig_sr=sr0, target_sr=sr)
        return np.ascontiguousarray(y, dtype=np.float32)
    except Exception:  # noqa: BLE001
        from .audio import load_mono

        y = load_mono(vocal_path, sr)
        return np.ascontiguousarray(
            np.nan_to_num(np.asarray(y, np.float32), copy=False),
            dtype=np.float32)


def transcribe_vocal(vocal_path: str | Path, model,
                     language: str | None = None,
                     beam_size: int = 5, audio=None) -> dict:
    """Распознаёт вокальный стем. model — faster_whisper.WhisperModel.

    audio (необязательно) — уже загруженный моно float32 16 кГц массив;
    иначе стем читается через soundfile/librosa (обходит баг PyAV в
    faster-whisper при декодировании flac/mp3 по пути).
    """
    if audio is None:
        audio = load_vocal_audio(vocal_path)
    segments, info = model.transcribe(
        audio, language=language or None, vad_filter=True,
        word_timestamps=True, beam_size=beam_size,
        condition_on_previous_text=False,
    )
    words: list[dict] = []
    raw_lines: list[dict] = []
    seg_logprobs: list[float] = []
    for seg in segments:
        seg_logprobs.append(float(getattr(seg, "avg_logprob", 0.0) or 0.0))
        seg_words: list[dict] = []
        ws = getattr(seg, "words", None)
        if ws:
            for w in ws:
                wt = str(getattr(w, "word", "") or "").strip()
                if not wt:
                    continue
                try:
                    wd = {
                        "w": wt, "s": float(w.start),
                        "e": float(w.end),
                        "p": float(getattr(w, "probability", 0.7) or 0.0),
                    }
                except (TypeError, ValueError):
                    continue
                seg_words.append(wd)
                words.append(wd)
        if seg_words:
            # границы сегментов Whisper обычно совпадают с музыкальными
            # фразами — не склеиваем строки через границу сегмента
            raw_lines.extend(group_words_to_lines(seg_words))
        else:
            txt = str(getattr(seg, "text", "") or "").strip()
            if txt:
                raw_lines.append({"start": float(seg.start),
                                  "end": float(seg.end), "text": txt})
    lines = _clean_lines(raw_lines)
    confs = [float(x.get("conf")) for x in lines
             if x.get("conf") is not None]
    if confs:
        confidence = float(sum(confs) / len(confs))
    elif seg_logprobs:
        import math
        confidence = float(math.exp(sum(seg_logprobs) / len(seg_logprobs)))
    else:
        confidence = 0.0
    plain = plain_from_lines(lines)
    word_count = len(re.findall(r"[0-9A-Za-zА-Яа-яЁё]+", plain))
    instrumental = word_count < 2
    lang = str(getattr(info, "language", "") or "")
    try:
        prob = float(getattr(info, "language_probability", 0.0) or 0.0)
    except (TypeError, ValueError):
        prob = 0.0
    return {
        "lang": lang,
        "language_probability": round(prob, 3),
        "confidence": round(confidence, 3),
        "lines": lines,
        "plain": plain,
        "instrumental": instrumental,
    }


# --- краткое описание через LM Studio --------------------------------------

def summarize_text(plain: str, lang: str = "", base_url: str | None = None,
                   model: str | None = None,
                   timeout: float = 120.0, use_local: bool = True) -> dict:
    from .vibe import _extract_json, _lm_base, _pick_lm_model

    text = str(plain or "").strip()
    if not text:
        return {"summary_ru": "", "themes": [], "explicit": False}
    user_prompt = (f"Язык: {lang or 'неизвестен'}\n"
                   f"Текст песни:\n{text[:7000]}")
    content = None
    chosen = "local:qwen3-4b"
    if use_local:
        try:
            from . import local_llm

            if local_llm.available():
                content = local_llm.generate(
                    SUMMARY_SYSTEM, user_prompt, max_new_tokens=260,
                    use_adapter=False)
        except Exception as e:  # noqa: BLE001
            raise LyricsError(f"локальная LLM для описания: {e}") from e
    if content is None:
        import requests

        base = _lm_base(base_url)
        chosen = _pick_lm_model(base, model)
        payload = {
            "model": chosen,
            "messages": [
                {"role": "system", "content": SUMMARY_SYSTEM},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": 0.2,
            "max_tokens": 260,
        }
        try:
            r = requests.post(base + "/chat/completions", json=payload,
                              timeout=(6, float(timeout)))
        except Exception as e:  # noqa: BLE001
            raise LyricsError(f"LM Studio недоступна для описания: {e}") from e
        if r.status_code != 200:
            raise LyricsError(f"LM Studio {r.status_code}: {r.text[:200]}")
        try:
            content = r.json()["choices"][0]["message"]["content"]
        except Exception as e:  # noqa: BLE001
            raise LyricsError(f"неожиданный ответ LM Studio: {e}") from e
    raw = _extract_json(content)
    summary = str(raw.get("summary_ru") or raw.get("summary") or "").strip()
    themes = raw.get("themes") or []
    if isinstance(themes, str):
        themes = [t.strip() for t in re.split(r"[,;]", themes) if t.strip()]
    themes = [str(t).strip() for t in themes if str(t).strip()][:6]
    explicit = bool(raw.get("explicit", False))
    if not summary:
        raise LyricsError("LLM вернула пустое описание текста")
    return {"summary_ru": summary, "themes": themes,
            "explicit": explicit, "model": chosen}


REFINE_SYSTEM = (
    "Ты — редактор текстов песен. Тебе дают нумерованный текст, полученный "
    "автоматическим распознаванием речи (ASR) по вокалу. В нём возможны "
    "ослышки, искажённые слова, ошибки окончаний и пунктуации, но порядок "
    "и число строк исходные.\n"
    "1) Исправь ошибки распознавания по смыслу и контексту: бессмысленные "
    "или искажённые слова и формы заменяй естественными для этой песни "
    "(например, «личный лынь» → «личный маньяк», «район напустел» → «район "
    "опустел», «тащим север по судьбе» → «тащимся вверх по судьбе»). "
    "Сохрани ровно то же количество строк и тот же порядок: НЕ добавляй, "
    "не удаляй и не переставляй строки; не пересказывай и не сокращай "
    "строки; неясные места оставляй близко к оригиналу.\n"
    "2) Кратко объясни, о чём песня (1–2 предложения на русском, по сути, "
    "а не пересказ строк).\n"
    "3) Дай 3–6 коротких тем на русском.\n"
    "4) explicit=true только при явном мате/18+.\n"
    'Верни СТРОГО один JSON без markdown: {"lines": ["строка 1", ...], '
    '"summary_ru": "...", "themes": ["..."], "explicit": false}'
)


def _norm_themes(themes) -> list[str]:
    if isinstance(themes, str):
        themes = re.split(r"[,;\n]", themes)
    if not isinstance(themes, (list, tuple)):
        return []
    out = []
    for t in themes:
        s = str(t).strip(" -•\t\"'")
        if s and s not in out:
            out.append(s)
    return out[:6]


def _chat_json(payload: dict, base: str, timeout: float,
               err_prefix: str) -> dict:
    import requests

    from .vibe import _extract_json

    try:
        r = requests.post(base + "/chat/completions", json=payload,
                          timeout=(6, float(timeout)))
    except Exception as e:  # noqa: BLE001
        raise LyricsError(f"{err_prefix}: {e}") from e
    if r.status_code != 200:
        raise LyricsError(f"{err_prefix}: HTTP {r.status_code} {r.text[:160]}")
    try:
        content = r.json()["choices"][0]["message"]["content"]
    except Exception as e:  # noqa: BLE001
        raise LyricsError(f"{err_prefix}: неожиданный ответ {e}") from e
    return _extract_json(content)


def refine_and_summarize(lines: list[dict], lang: str = "",
                         base_url: str | None = None,
                         model: str | None = None,
                         timeout: float = 240.0,
                         use_local: bool = True) -> dict:
    """LLM правит явные ослышки ASR (тем же числом строк) + делает описание."""
    from .vibe import _extract_json, _lm_base, _pick_lm_model

    n = len(lines or [])
    if n == 0:
        return {"lines": None, "summary_ru": "", "themes": [],
                "explicit": False, "model": ""}
    block = "\n".join(f"{i + 1}. {str(x.get('text') or '').strip()}"
                      for i, x in enumerate(lines))
    prompt = (f"Язык: {lang or 'неизвестен'}\nКоличество строк: {n}\n"
              f"ASR-текст:\n{block[:11000]}\n\n"
              f"Верни JSON; в lines должно быть ровно {n} строк в том же порядке.")
    raw = None
    chosen = "local:qwen3-4b"
    if use_local:
        try:
            from . import local_llm

            if local_llm.available():
                content = local_llm.generate(
                    REFINE_SYSTEM, prompt, max_new_tokens=1800,
                    use_adapter=False)
                raw = _extract_json(content)
        except Exception as e:  # noqa: BLE001
            raise LyricsError(f"локальная LLM (правка текста): {e}") from e
    if raw is None:
        base = _lm_base(base_url)
        chosen = _pick_lm_model(base, model)
        raw = _chat_json({
            "model": chosen,
            "messages": [{"role": "system", "content": REFINE_SYSTEM},
                         {"role": "user", "content": prompt}],
            "temperature": 0.15,
            "max_tokens": 1800,
        }, base, timeout, "LM Studio (правка текста)")
    summary = str(raw.get("summary_ru") or raw.get("summary") or "").strip()
    if not summary:
        raise LyricsError("LLM вернула пустое описание текста")
    raw_lines = raw.get("lines")
    fixed = None
    if isinstance(raw_lines, list) and len(raw_lines) == n:
        cleaned = [str(x).strip() for x in raw_lines]
        if all(cleaned) and any(cleaned):
            fixed = cleaned
    return {"lines": fixed, "summary_ru": summary,
            "themes": _norm_themes(raw.get("themes")),
            "explicit": bool(raw.get("explicit", False)), "model": chosen}


# --- хранение ---------------------------------------------------------------

def _sidecar_dir(out_dir: str | Path | None = None) -> Path:
    d = Path(out_dir) if out_dir else LYRICS_DIR
    d.mkdir(parents=True, exist_ok=True)
    return d


def save_lyrics(conn, track_id: int, data: dict,
                out_dir: str | Path | None = None) -> None:
    tid = int(track_id)
    lines = _clean_lines(data.get("lines") or [])
    plain = str(data.get("plain") or plain_from_lines(lines))
    row = {
        "track_id": tid,
        "lang": str(data.get("lang") or ""),
        "source": str(data.get("source") or "whisper"),
        "model": str(data.get("model") or ""),
        "confidence": float(data.get("confidence") or 0.0),
        "lines_json": json.dumps(lines, ensure_ascii=False),
        "plain": plain,
        "summary_ru": str(data.get("summary_ru") or ""),
        "themes_json": json.dumps(data.get("themes") or [], ensure_ascii=False),
        "explicit": int(bool(data.get("explicit", False))),
        "updated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    conn.execute(
        "INSERT OR REPLACE INTO track_lyrics (track_id, lang, source, model, "
        "confidence, lines_json, plain, summary_ru, themes_json, explicit, "
        "updated_at) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
        (row["track_id"], row["lang"], row["source"], row["model"],
         row["confidence"], row["lines_json"], row["plain"],
         row["summary_ru"], row["themes_json"], row["explicit"],
         row["updated_at"]))
    conn.commit()
    side = {
        "track_id": tid, "lang": row["lang"], "source": row["source"],
        "model": row["model"], "confidence": row["confidence"],
        "lines": lines, "plain": plain, "summary_ru": row["summary_ru"],
        "themes": json.loads(row["themes_json"]), "explicit": row["explicit"],
        "updated_at": row["updated_at"],
    }
    try:
        from .atomic_io import atomic_write_text

        atomic_write_text(_sidecar_dir(out_dir) / f"{tid}.json",
                          json.dumps(side, ensure_ascii=False, indent=1))
    except Exception:  # noqa: BLE001
        pass


def load_lyrics(conn, track_id: int) -> dict | None:
    r = conn.execute("SELECT * FROM track_lyrics WHERE track_id = ?",
                     (int(track_id),)).fetchone()
    if r is None:
        return None
    d = dict(r)
    try:
        d["lines"] = json.loads(d.get("lines_json") or "[]")
    except Exception:
        d["lines"] = []
    try:
        d["themes"] = json.loads(d.get("themes_json") or "[]")
    except Exception:
        d["themes"] = []
    d["explicit"] = bool(d.get("explicit"))
    return d


def count_lyrics(conn) -> dict:
    total = conn.execute("SELECT COUNT(*) FROM track_lyrics").fetchone()[0]
    with_text = conn.execute(
        "SELECT COUNT(*) FROM track_lyrics WHERE length(trim(plain)) > 0"
    ).fetchone()[0]
    with_summary = conn.execute(
        "SELECT COUNT(*) FROM track_lyrics WHERE length(trim(summary_ru)) > 0"
    ).fetchone()[0]
    return {"total": int(total), "with_text": int(with_text),
            "with_summary": int(with_summary)}
