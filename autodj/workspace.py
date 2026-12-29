"""Пользовательские операции с библиотекой: папка, скан, обогащение, статистика.

Всё, что вызывается из нового UI (`HomePage`, `MusicPage`) и работает в фоне:
- `library_stats()` — сводка для дашборда;
- `scan_library()` — скан выбранной папки с любым путём (включая внешние диски),
  анализ BPM/сетки/ключа, затем (по желанию) обогащение звуком/смыслом/вайбами;
- `enrich_library()` — догрузить отсутствующие sound cards/CLAP/bge и пересобрать
  вайбы/группы дублей для уже лежащих в library.db треков.
"""
from __future__ import annotations

import json
import os
import sqlite3
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
_STATS_CACHE: dict = {}
_STATS_LOCK = threading.Lock()


class TaskCancelled(RuntimeError):
    pass


def _emit(progress, detail: str, pct: float = -1.0) -> None:
    if progress:
        try:
            progress(str(detail), float(pct))
        except Exception:  # noqa: BLE001
            pass


def _cancelled(cancel) -> bool:
    return bool(cancel is not None and cancel.is_set())


def _portable_rel(path: Path) -> str:
    from .paths import to_rel

    # для файлов внутри папки приложения — относительный путь, для внешней
    # выбранной папки — абсолютный (как хранит library.db)
    return str(to_rel(path))


def resolve_music_dir(cfg: dict | None = None) -> Path:
    """Выбранная пользователем папка с музыкой (или app/music по умолчанию)."""
    from .paths import app_dir

    cfg = cfg or {}
    chosen = str(cfg.get("music_dir") or "").strip()
    if chosen:
        p = Path(chosen).expanduser()
        if not p.is_absolute():
            p = app_dir() / p
        return p
    return app_dir() / "music"


def _rows_snapshot(db_path: str | Path) -> list[dict]:
    try:
        conn = sqlite3.connect(f"file:{Path(db_path).as_posix()}?mode=ro",
                               uri=True)
        conn.row_factory = sqlite3.Row
        rows = [dict(r) for r in conn.execute(
            "SELECT id, path, duration, bpm, energy_mean, grid_ok, error, "
            "kind FROM tracks WHERE kind='track'")]
        conn.close()
        return rows
    except Exception:  # noqa: BLE001
        return []


def _stats_key(db_path: Path, cfg: dict | None) -> tuple:
    parts: list = [str(db_path), str(resolve_music_dir(cfg))]
    for p in (db_path, Path(str(db_path) + "-wal"), Path(str(db_path) + "-shm"),
              DATA / "track_vibes.npz", DATA / "sound_cards.json"):
        try:
            st = p.stat()
            parts.append((str(p), int(st.st_mtime_ns), int(st.st_size)))
        except OSError:
            parts.append((str(p), 0, 0))
    return tuple(parts)


def invalidate_stats_cache() -> None:
    with _STATS_LOCK:
        _STATS_CACHE.clear()


def reset_runtime_caches() -> None:
    """Сбросить кэши индексов после скана/обогащения/пересборки."""
    try:
        from . import vibe

        vibe._INDEX = None
        vibe._INDEX_TRIED = False
        vibe._TEXT_INDEX = None
        vibe._TEXT_TRIED = False
    except Exception:  # noqa: BLE001
        pass
    try:
        from . import roles

        roles._CLF_CACHE.clear()
        roles._EMB_CACHE.clear()
    except Exception:  # noqa: BLE001
        pass
    try:
        from . import planner

        planner._RANKER = None
        try:
            planner._VOCAL_WIN_CACHE.clear()
            planner._VOCAL_PAIR_CACHE.clear()
        except Exception:  # noqa: BLE001
            pass
    except Exception:  # noqa: BLE001
        pass
    try:
        from . import vibe_facets

        vibe_facets._CACHE["mtime"] = None
        vibe_facets._CACHE["data"] = None
    except Exception:  # noqa: BLE001
        pass
    invalidate_stats_cache()


def library_stats(db_path: str | Path | None = None,
                  cfg: dict | None = None) -> dict:
    """Быстрая сводка по библиотеке для дашборда/страницы музыки (с кэшем)."""
    db_path = Path(db_path or (ROOT / "library.db"))
    key = _stats_key(db_path, cfg)
    with _STATS_LOCK:
        cached = _STATS_CACHE.get("data")
        if cached is not None and _STATS_CACHE.get("key") == key:
            return cached
    out = {
        "total": 0, "eligible": 0, "errors": 0, "with_summary": 0,
        "with_vibes": 0, "with_sound": 0, "folders": 0, "hours": 0.0,
        "vibes": [], "roles": [], "music_dir": str(resolve_music_dir(cfg)),
        "music_dir_exists": resolve_music_dir(cfg).exists(),
    }
    if not db_path.exists():
        return out
    try:
        conn = sqlite3.connect(f"file:{db_path.as_posix()}?mode=ro", uri=True)
        q = conn.execute(
            "SELECT COUNT(*), SUM(CASE WHEN error IS NULL AND grid_ok=1 "
            "AND duration > 45 THEN 1 ELSE 0 END), "
            "SUM(CASE WHEN error IS NOT NULL THEN 1 ELSE 0 END), "
            "COALESCE(SUM(duration), 0) FROM tracks WHERE kind='track'"
        ).fetchone()
        out["total"] = int(q[0] or 0)
        out["eligible"] = int(q[1] or 0)
        out["errors"] = int(q[2] or 0)
        out["hours"] = round(float(q[3] or 0.0) / 3600.0, 1)
        try:
            out["with_summary"] = int(conn.execute(
                "SELECT COUNT(*) FROM tracks t JOIN track_lyrics l "
                "ON l.track_id=t.id WHERE t.kind='track' AND t.error IS NULL "
                "AND (COALESCE(l.summary_ru,'') != '' OR "
                "COALESCE(l.plain,'') != '')").fetchone()[0] or 0)
        except Exception:  # noqa: BLE001
            pass
        folders = set()
        for (p,) in conn.execute(
                "SELECT path FROM tracks WHERE kind='track' AND error IS NULL "
                "AND grid_ok=1 AND duration > 45"):
            pp = Path(str(p).replace("\\", "/"))
            folders.add(str(pp.parent).lower())
        out["folders"] = len(folders)
        conn.close()
    except Exception:  # noqa: BLE001
        return out
    rows = _rows_snapshot(db_path)
    try:
        from . import sound_cards

        cards = sound_cards.load_cards()
        out["with_sound"] = sum(1 for r in rows
                                if str(r.get("path") or "").replace("\\", "/").lower()
                                in cards)
    except Exception:  # noqa: BLE001
        pass
    try:
        from . import vibe_facets as vf

        d = vf.load_vibes()
        if d:
            pos = d["pos"]
            out["with_vibes"] = sum(
                1 for r in rows if vf.norm_key(r) in pos)
            counts: dict[str, int] = {}
            sc = d["scores"]
            for k, i in pos.items():
                fi = int(sc[i].argmax())
                if float(sc[i, fi]) >= 0.8:
                    fid = d["facets"][fi]
                    name = (vf.FACETS.get(fid) or (fid,))[0]
                    counts[name] = counts.get(name, 0) + 1
            out["vibes"] = sorted(counts.items(), key=lambda kv: -kv[1])[:8]
    except Exception:  # noqa: BLE001
        pass
    try:
        from . import roles

        cnt: dict[str, int] = {}
        for r in rows:
            try:
                role = roles.folder_role(r.get("path")) or "general"
            except Exception:  # noqa: BLE001
                role = "general"
            lab = roles.ROLE_LABELS.get(role, "Общие")
            cnt[lab] = cnt.get(lab, 0) + 1
        out["roles"] = sorted(cnt.items(), key=lambda kv: -kv[1])
    except Exception:  # noqa: BLE001
        pass
    with _STATS_LOCK:
        _STATS_CACHE["key"] = key
        _STATS_CACHE["data"] = out
    return out


def _whisper_model_dir() -> Path | None:
    try:
        from .models_manager import _whisper_candidates

        for p in _whisper_candidates():
            if (p / "model.bin").exists():
                return p
    except Exception:  # noqa: BLE001
        pass
    return None


def _gpu_free_mb() -> float:
    try:
        import shutil as _sh

        if not _sh.which("nvidia-smi"):
            return 0.0
        flags = (getattr(subprocess, "CREATE_NO_WINDOW", 0)
                 if os.name == "nt" else 0)
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.free",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=3, creationflags=flags)
        line = (out.stdout or "").strip().splitlines()[0]
        return float(line.strip())
    except Exception:  # noqa: BLE001
        return 0.0


def _parse_llm_summary(raw: str, label: str) -> dict:
    from .vibe import _extract_json

    try:
        data = _extract_json(raw)
    except Exception:  # noqa: BLE001
        return {}
    if not isinstance(data, dict):
        return {}
    summary = str(data.get("summary_ru") or data.get("summary") or "").strip()
    if not summary:
        return {}
    themes = data.get("themes") or []
    if isinstance(themes, str):
        import re

        themes = [t.strip() for t in re.split(r"[,;]", themes) if t.strip()]
    return {
        "summary_ru": summary[:600],
        "themes": [str(t).strip() for t in themes if str(t).strip()][:6],
        "explicit": bool(data.get("explicit", False)),
        "model": label,
    }


def _llm_summary(plain: str, lang: str = "") -> dict:
    """Краткое описание/темы через локальный 9B (llama-server), если доступен."""
    text = str(plain or "").strip()
    if not text:
        return {}
    prompt = f"Язык: {lang or 'русский'}\nТекст песни:\n{text[:5000]}"
    try:
        from . import llama_runtime as lr
        from . import lyrics

        if lr.available():
            raw = lr.generate(lyrics.SUMMARY_SYSTEM, prompt,
                              max_new_tokens=260, temperature=0.2,
                              timeout=180.0)
            out = _parse_llm_summary(raw, "llama-server:director-lora")
            if out:
                return out
    except Exception:  # noqa: BLE001
        pass
    try:
        from . import local_llm, lyrics

        if local_llm.available():
            raw = local_llm.generate(lyrics.SUMMARY_SYSTEM, prompt,
                                     max_new_tokens=240, use_adapter=False)
            return _parse_llm_summary(raw, "local:qwen3-4b")
    except Exception:  # noqa: BLE001
        pass
    return {}


def _release_whisper(model) -> None:
    try:
        del model
    except Exception:  # noqa: BLE001
        pass
    try:
        import gc

        gc.collect()
        from . import torch_env

        torch = torch_env.ensure_torch()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:  # noqa: BLE001
        pass


def _transcribe_pending_lyrics(db_path: Path, rows: list[dict],
                               progress=None, cancel=None) -> dict:
    """Whisper ASR + краткое описание для новых треков без текста/саммари.

    Две фазы: сначала ASR (faster-whisper, GPU только при достаточной VRAM),
    затем модель Whisper выгружается и считается краткое описание/темы через
    локальный LLM (llama-server/4B). Текст сохраняется в track_lyrics даже
    если LLM недоступен — вайбы/поиск всё равно получат текст песни.
    """
    from . import db as dbmod
    from . import lyrics
    from .paths import to_abs

    res = {"processed": 0, "instrumental": 0, "summarized": 0,
           "failed": 0, "updated_paths": [], "skipped": "",
           "asr": 0, "summaries": 0}
    want_asr: list[tuple[dict, str]] = []
    summary_queue: list[tuple[dict, str, dict]] = []
    try:
        conn = sqlite3.connect(f"file:{db_path.as_posix()}?mode=ro", uri=True)
        conn.row_factory = sqlite3.Row
        for r in rows:
            tid = r.get("id")
            if tid is None:
                continue
            cur = lyrics.load_lyrics(conn, int(tid)) or {}
            plain = str(cur.get("plain") or "").strip()
            summ = str(cur.get("summary_ru") or "").strip()
            rel = str(r.get("path") or "").replace("\\", "/")
            if not plain and not summ:
                want_asr.append((r, rel))
            elif plain and not summ:
                summary_queue.append((r, rel, cur))
        conn.close()
    except Exception as e:  # noqa: BLE001
        res["skipped"] = f"БД: {e}"
        return res

    conn = dbmod.connect(str(db_path))
    try:
        # --- фаза 1: ASR -----------------------------------------------------
        if want_asr:
            model_dir = _whisper_model_dir()
            if model_dir is None:
                res["skipped"] = "модель Whisper не установлена"
            else:
                try:
                    from faster_whisper import WhisperModel
                except Exception as e:  # noqa: BLE001
                    res["skipped"] = f"faster-whisper недоступен: {e}"
                    WhisperModel = None
                if WhisperModel is not None:
                    _emit(progress, f"Whisper: загружаю модель для "
                                    f"{len(want_asr)} трек(ов)…", -1.0)
                    model = None
                    try:
                        if _gpu_free_mb() >= 3200:
                            try:
                                lyrics.setup_cuda_dll_dirs()
                                model = WhisperModel(
                                    str(model_dir), device="cuda",
                                    compute_type="float16")
                            except Exception:  # noqa: BLE001
                                model = None
                        if model is None:
                            model = WhisperModel(
                                str(model_dir), device="cpu",
                                compute_type="int8")
                    except Exception as e:  # noqa: BLE001
                        res["skipped"] = f"Whisper: {e}"
                        model = None
                    if model is not None:
                        n = len(want_asr)
                        try:
                            for i, (r, rel) in enumerate(want_asr, 1):
                                if _cancelled(cancel):
                                    break
                                tid = int(r["id"])
                                try:
                                    abs_p = Path(to_abs(rel))
                                    if not abs_p.exists():
                                        res["failed"] += 1
                                        continue
                                    _emit(progress,
                                          f"Whisper {i}/{n}: {abs_p.name[:36]}",
                                          i * 100.0 / n)
                                    audio = lyrics.load_vocal_audio(
                                        abs_p, sr=16000)
                                    tr = lyrics.transcribe_vocal(
                                        None, model, audio=audio, beam_size=3)
                                    data = {
                                        "lang": tr.get("lang") or "",
                                        "confidence": float(
                                            tr.get("confidence") or 0.0),
                                        "lines": tr.get("lines") or [],
                                        "plain": str(tr.get("plain") or ""),
                                        "source": "whisper",
                                        "model": f"faster-whisper:{model_dir.name}",
                                        "explicit": False,
                                        "themes": [],
                                        "summary_ru": "",
                                    }
                                    if tr.get("instrumental"):
                                        data["summary_ru"] = (
                                            "Инструментальная композиция "
                                            "без вокала.")
                                        data["themes"] = ["инструментал"]
                                        res["instrumental"] += 1
                                    elif not str(data["plain"]).strip():
                                        data["summary_ru"] = (
                                            "Инструментальная композиция "
                                            "без вокала.")
                                        data["themes"] = ["инструментал"]
                                        res["instrumental"] += 1
                                    lyrics.save_lyrics(conn, tid, data)
                                    res["processed"] += 1
                                    res["asr"] += 1
                                    res["updated_paths"].append(rel)
                                    if data["plain"].strip():
                                        summary_queue.append((r, rel, data))
                                except Exception as e:  # noqa: BLE001
                                    res["failed"] += 1
                                    res["last_error"] = f"{type(e).__name__}: {e}"
                                    print("Whisper нового трека не готов:",
                                          res["last_error"], flush=True)
                        finally:
                            _release_whisper(model)

        if _cancelled(cancel):
            return res
        # --- фаза 2: краткое описание/темы ---------------------------------
        n = len(summary_queue)
        for i, (_r, rel, cur) in enumerate(summary_queue, 1):
            if _cancelled(cancel):
                break
            plain = str(cur.get("plain") or "").strip()
            if not plain:
                continue
            _emit(progress, f"Описание {i}/{n}: {Path(rel).name[:36]}",
                  i * 100.0 / n if n else 100.0)
            sm = _llm_summary(plain, str(cur.get("lang") or ""))
            if not sm:
                continue
            data = dict(cur)
            data["summary_ru"] = sm.get("summary_ru", "")
            data["themes"] = sm.get("themes") or []
            data["explicit"] = bool(sm.get("explicit", False))
            data["source"] = "whisper+llm" if cur.get("source") == "whisper" \
                else str(cur.get("source") or "whisper+llm")
            data["model"] = sm.get("model") or data.get("model") or ""
            try:
                lyrics.save_lyrics(conn, int(_r["id"]), data)
                res["summarized"] += 1
                res["summaries"] += 1
                if rel not in res["updated_paths"]:
                    res["updated_paths"].append(rel)
            except Exception:  # noqa: BLE001
                res["failed"] += 1
    finally:
        try:
            conn.close()
        except Exception:  # noqa: BLE001
            pass
    return res


def _iter_audio(root: Path):
    from .audio import is_audio

    if root.is_file():
        return [root] if is_audio(root) else []
    try:
        return sorted(p for p in root.rglob("*")
                      if p.is_file() and is_audio(p))
    except OSError:
        return []


def _tool_log(name: str):
    DATA.mkdir(parents=True, exist_ok=True)
    return DATA / name


def _run_tool(script: str, args: list[str] | None = None, progress=None,
              cancel=None, log_name: str | None = None,
              timeout: float = 1800.0, label: str = "",
              db_path: str | Path | None = None) -> int:
    """Запустить tools/<script> в отдельном процессе (с отменой)."""
    path = ROOT / "tools" / script
    if not path.exists():
        raise RuntimeError(f"{script}: скрипт не найден в tools/")
    env = dict(os.environ)
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    if db_path is not None:
        env["AUTODJ_DB_PATH"] = str(Path(db_path).resolve())
        env["AUTODJ_DATA_DIR"] = str(DATA.resolve())
    flags = (getattr(subprocess, "CREATE_NO_WINDOW", 0)
             if os.name == "nt" else 0)
    logp = _tool_log(log_name or f"{path.stem}.log")
    t0 = time.time()
    with open(logp, "ab") as lf:
        lf.write(f"\n=== {time.strftime('%Y-%m-%d %H:%M:%S')} {script} "
                 f"{' '.join(args or [])} ===\n".encode("utf-8"))
        lf.flush()
        proc = subprocess.Popen(
            [sys.executable, "-X", "utf8", str(path)] + list(args or []),
            cwd=str(ROOT), env=env, stdout=lf, stderr=subprocess.STDOUT,
            creationflags=flags, stdin=subprocess.DEVNULL)
        try:
            while proc.poll() is None:
                if _cancelled(cancel):
                    try:
                        proc.terminate()
                        proc.wait(timeout=5)
                    except Exception:  # noqa: BLE001
                        try:
                            proc.kill()
                        except Exception:  # noqa: BLE001
                            pass
                    raise TaskCancelled("Отменено")
                if time.time() - t0 > timeout:
                    try:
                        proc.kill()
                    except Exception:  # noqa: BLE001
                        pass
                    raise RuntimeError(f"{script}: превышено время ожидания")
                if progress and label:
                    _emit(progress, label + "…", -1.0)
                time.sleep(0.4)
        finally:
            if proc.poll() is None:
                try:
                    proc.kill()
                except Exception:  # noqa: BLE001
                    pass
    return int(proc.returncode or 0)


def scan_library(db_path: str | Path, root: str | Path, progress=None,
                 cancel=None, enrich: bool = True) -> dict:
    """Просканировать папку с музыкой и добавить/обновить треки в library.db."""
    from . import db as dbmod
    from .analyze import analyze_file

    db_path = Path(db_path)
    # лексический abspath, без resolve(): не раскрываем junction music → D:\
    rootp = Path(os.path.abspath(os.path.expanduser(str(root))))
    res: dict = {"root": str(rootp), "added": 0, "failed": 0, "skipped": 0,
                 "total": 0, "cancelled": False, "enriched": None,
                 "enrich_error": None}
    if not rootp.exists():
        raise RuntimeError(f"Папка не найдена: {rootp}")
    _emit(progress, f"Считаю аудиофайлы в {rootp}…", -1.0)
    files = _iter_audio(rootp)
    res["total"] = len(files)
    if not files:
        _emit(progress, "Аудиофайлы не найдены", 100.0)
        return res
    conn = dbmod.connect(str(db_path))
    new_rels: list[str] = []
    n = len(files)
    try:
        for i, p in enumerate(files, 1):
            if _cancelled(cancel):
                res["cancelled"] = True
                break
            try:
                st = p.stat()
                rel = _portable_rel(p)
                if dbmod.is_fresh(conn, rel, st.st_mtime):
                    res["skipped"] += 1
                else:
                    row = analyze_file(p)
                    row["path"] = rel
                    dbmod.upsert(conn, row)
                    res["added"] += 1
                    new_rels.append(rel)
            except Exception as e:  # noqa: BLE001
                res["failed"] += 1
                try:
                    st = p.stat()
                    rel = _portable_rel(p)
                    dbmod.upsert(conn, {
                        "path": rel, "size": int(st.st_size),
                        "mtime": float(st.st_mtime),
                        "error": f"{type(e).__name__}: {e}",
                        "analyzer_version": __import__(
                            "autodj", fromlist=["ANALYZER_VERSION"]
                        ).ANALYZER_VERSION})
                except Exception:  # noqa: BLE001
                    pass
            if i % 2 == 0 or i == n:
                _emit(progress,
                      f"Анализ {i}/{n}: {p.name[:40]}",
                      i * 100.0 / n if n else 100.0)
            if i % 20 == 0:
                try:
                    conn.commit()
                except Exception:  # noqa: BLE001
                    pass
        try:
            conn.commit()
        except Exception:  # noqa: BLE001
            pass
    finally:
        try:
            conn.close()
        except Exception:  # noqa: BLE001
            pass
    if res["cancelled"]:
        return res
    if enrich and new_rels and not _cancelled(cancel):
        try:
            res["enriched"] = enrich_library(
                db_path, progress=progress, cancel=cancel,
                only_paths=new_rels, rebuild=True, with_lyrics=True)
            if isinstance(res["enriched"], dict) and res["enriched"].get("cancelled"):
                res["cancelled"] = True
        except TaskCancelled:
            res["cancelled"] = True
        except Exception as e:  # noqa: BLE001
            res["enrich_error"] = f"{type(e).__name__}: {e}"
    _emit(progress, "Готово", 100.0)
    return res


def _enrich_library_impl(db_path: str | Path, progress=None, cancel=None,
                         only_paths: list[str] | None = None,
                         rebuild: bool = True, with_lyrics: bool | None = None,
                         force_heavy: bool = False) -> dict:
    """Докачать/посчитать CLAP, bge, sound cards и пересобрать вайбы/дубли.

    with_lyrics=True (по умолчанию для только что просканированных треков):
    Whisper ASR + краткое описание/темы через локальный 9B, затем текстовый
    индекс/вайбы пересчитываются с учётом текста песен.
    """
    db_path = Path(db_path)
    out = {"cards": 0, "clap": 0, "text": 0, "mert": 0,
           "vibes": "ок", "dups": "ок", "archetypes": "ок", "roles": "ок",
           "updated_paths": 0, "cancelled": False, "lyrics": None}
    if with_lyrics is None:
        with_lyrics = True
    rows = _rows_snapshot(db_path)
    rows = [r for r in rows if r.get("error") is None]
    if only_paths is not None:
        wanted = {str(p).replace("\\", "/").lower() for p in only_paths}
        rows = [r for r in rows
                if str(r.get("path") or "").replace("\\", "/").lower() in wanted]
    lyrics_rels: set[str] = set()
    if with_lyrics and rows:
        try:
            lr = _transcribe_pending_lyrics(db_path, rows, progress, cancel)
            out["lyrics"] = lr
            lyrics_rels = {str(p).replace("\\", "/").lower()
                           for p in (lr.get("updated_paths") or [])}
        except Exception as e:  # noqa: BLE001
            out["lyrics"] = {"error": f"{type(e).__name__}: {e}"}
        if _cancelled(cancel):
            out["cancelled"] = True
            return out
    rels: list[str] = []
    # какие треки не имеют карточек/эмбеддингов
    cards_keys: set[str] = set()
    text_keys: set[str] = set()
    vibe_keys: set[str] = set()
    mert_keys: set[str] = set()
    try:
        cards = json.loads((DATA / "sound_cards.json").read_text(
            encoding="utf-8"))
        cards_keys = {str(k).replace("\\", "/").lower() for k in cards}
    except Exception:  # noqa: BLE001
        pass
    try:
        z = __import__("numpy").load(str(DATA / "text_index.npz"),
                                     allow_pickle=False)
        text_keys = {str(k).replace("\\", "/").lower() for k in z["keys"]}
    except Exception:  # noqa: BLE001
        pass
    try:
        z = __import__("numpy").load(str(DATA / "vibe_audio.npz"),
                                     allow_pickle=False)
        vibe_keys = {str(k).replace("\\", "/").lower() for k in z["keys"]}
    except Exception:  # noqa: BLE001
        pass
    try:
        z = __import__("numpy").load(str(DATA / "library_mert.npz"),
                                     allow_pickle=False)
        mert_keys = {str(k).replace("\\", "/").lower() for k in z["ids"]}
    except Exception:  # noqa: BLE001
        pass
    for r in rows:
        rel = str(r.get("path") or "").replace("\\", "/")
        low = rel.lower()
        if (low not in cards_keys or low not in text_keys
                or low not in vibe_keys or low not in mert_keys
                or low in lyrics_rels):
            rels.append(rel)
    out["updated_paths"] = len(rels)
    if rels:
        _emit(progress, f"Обогащаю звук/смысл: {len(rels)} трек(ов)…", -1.0)
        from . import embed_update

        prev = os.environ.get("AUTODJ_NO_VIBE_REBUILD")
        os.environ["AUTODJ_NO_VIBE_REBUILD"] = "1"
        try:
            em = embed_update.update_from_db(str(db_path), rels)
        finally:
            if prev is None:
                os.environ.pop("AUTODJ_NO_VIBE_REBUILD", None)
            else:
                os.environ["AUTODJ_NO_VIBE_REBUILD"] = prev
        out.update({"clap": int(em.get("clap") or 0),
                    "text": int(em.get("text") or 0),
                    "cards": int(em.get("cards") or 0),
                    "mert": int(em.get("mert") or 0)})
    if _cancelled(cancel):
        out["cancelled"] = True
        return out
    if rebuild or rels or only_paths is not None:
        _emit(progress, "Пересобираю вайбы…", -1.0)
        try:
            rc = _run_tool("build_track_vibes.py", progress=progress,
                           cancel=cancel, log_name="track_vibes_build.log",
                           label="Пересобираю вайбы", db_path=db_path)
            if rc != 0:
                out["vibes"] = f"код {rc}"
        except TaskCancelled:
            out["cancelled"] = True
            return out
        if not _cancelled(cancel):
            _emit(progress, "Пересобираю группы дублей…", -1.0)
            try:
                rc = _run_tool("build_duplicate_groups.py", cancel=cancel,
                               log_name="duplicate_groups_build.log",
                               label="Пересобираю дубли", timeout=600, db_path=db_path)
                if rc != 0:
                    out["dups"] = f"код {rc}"
            except TaskCancelled:
                out["cancelled"] = True
                return out
        if not _cancelled(cancel):
            _emit(progress, "Пересобираю индекс библиотеки…", -1.0)
            try:
                rc = _run_tool("build_library_index.py", cancel=cancel,
                               log_name="library_index_build.log",
                               label="Пересобираю индекс", timeout=600, db_path=db_path)
                if rc != 0:
                    out["library_index"] = f"код {rc}"
            except TaskCancelled:
                out["cancelled"] = True
                return out
        heavy_ok = bool(
            force_heavy
            or (len(rels) + len(lyrics_rels)) >= 8
            or not (DATA / "role_classifier.joblib").exists()
            or not (DATA / "track_archetypes.npz").exists())
        if not heavy_ok:
            out["archetypes"] = "отложено (мало новых треков)"
            out["roles"] = "отложено (мало новых треков)"
        if (not _cancelled(cancel)) and (rels or lyrics_rels) and heavy_ok:
            _emit(progress, "Пересчитываю архетипы…", -1.0)
            try:
                rc = _run_tool("build_music_archetypes.py", cancel=cancel,
                               log_name="music_archetypes_build.log",
                               label="Пересчитываю архетипы", timeout=600, db_path=db_path)
                if rc != 0:
                    out["archetypes"] = f"код {rc}"
            except TaskCancelled:
                out["cancelled"] = True
                return out
        if (not _cancelled(cancel)) and (rels or lyrics_rels) and heavy_ok:
            _emit(progress, "Обновляю классификатор ролей…", -1.0)
            try:
                rc = _run_tool("train_role_classifier.py", cancel=cancel,
                               log_name="role_classifier_train.log",
                               label="Обновляю роли", timeout=600, db_path=db_path)
                if rc != 0:
                    out["roles"] = f"код {rc}"
            except TaskCancelled:
                out["cancelled"] = True
                return out
        try:
            reset_runtime_caches()
        except Exception:  # noqa: BLE001
            pass
    _emit(progress, "Обогащение завершено", 100.0)
    return out


def enrich_library(db_path: str | Path, progress=None, cancel=None,
                   only_paths: list[str] | None = None,
                   rebuild: bool = True, with_lyrics: bool | None = None,
                   force_heavy: bool = False):
    """Публичная обёртка: пересборка индексов под межпроцессным lock."""
    try:
        from .atomic_io import index_lock
    except Exception:  # noqa: BLE001
        index_lock = None
    if index_lock is None:
        return _enrich_library_impl(
            db_path, progress=progress, cancel=cancel,
            only_paths=only_paths, rebuild=rebuild, with_lyrics=with_lyrics,
            force_heavy=force_heavy)
    with index_lock(DATA, timeout=180.0):
        return _enrich_library_impl(
            db_path, progress=progress, cancel=cancel,
            only_paths=only_paths, rebuild=rebuild, with_lyrics=with_lyrics,
            force_heavy=force_heavy)
