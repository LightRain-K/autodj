"""Распознавание текста песен по вокальным стемам + краткое описание (LLM).

Примеры:
  .venv\\Scripts\\python.exe -X utf8 tools\\build_lyrics.py --ids 170,214,275
  .venv\\Scripts\\python.exe -X utf8 tools\\build_lyrics.py --all --stage asr
  .venv\\Scripts\\python.exe -X utf8 tools\\build_lyrics.py --all --stage summary
  .venv\\Scripts\\python.exe -X utf8 tools\\build_lyrics.py --all --stage all

Модель ASR: faster-whisper large-v3-turbo (файлы в D:/AutoDJModels/...);
описание — локальная LLM LM Studio (localhost:1234). Повторный запуск
продолжает с необработанных треков (если не указан --force).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from autodj import db as dbmod  # noqa: E402
from autodj import lyrics, stems_lib  # noqa: E402

DEFAULT_MODEL_DIR = Path("D:/AutoDJModels/faster-whisper-large-v3-turbo")
INSTRUMENTAL_SUMMARY = "Инструментальная композиция без вокала."


def _eligible(conn) -> list[dict]:
    rows = [dict(r) for r in conn.execute(
        "SELECT id, path, duration, bpm FROM tracks WHERE error IS NULL "
        "AND kind='track' AND duration > 45 ORDER BY id")]
    out = []
    for r in rows:
        d = stems_lib.folder(r)
        if d is None:
            continue
        try:
            vp, _ = stems_lib._paths(d)
        except Exception:
            continue
        if vp.exists():
            r["_vocal"] = str(vp)
            out.append(r)
    return out


def _pending(conn, rows: list[dict], stage: str, force: bool) -> list[dict]:
    out = []
    for r in rows:
        tid = int(r["id"])
        cur = lyrics.load_lyrics(conn, tid)
        if force or cur is None:
            out.append(r)
            continue
        plain = str(cur.get("plain") or "").strip()
        summary = str(cur.get("summary_ru") or "").strip()
        if stage == "summary":
            if plain and not summary:
                out.append(r)
            continue
        if stage == "asr":
            # нужен только текст; если уже есть (даже пустой у инструментала) — пропускаем
            if str(cur.get("source") or "").startswith("whisper"):
                continue
            out.append(r)
            continue
        # stage == all
        if plain and summary:
            continue
        if not plain and summary == INSTRUMENTAL_SUMMARY:
            continue
        out.append(r)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default=str(ROOT / "library.db"))
    ap.add_argument("--ids", default="", help="id треков через запятую")
    ap.add_argument("--all", action="store_true", help="вся библиотека со стемами")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--force", action="store_true", help="переделать уже готовые")
    ap.add_argument("--stage", choices=("all", "asr", "summary"),
                    default="all", help="all: текст+описание; asr: только текст; "
                                        "summary: только описания к готовым текстам")
    ap.add_argument("--model-dir", default=str(DEFAULT_MODEL_DIR))
    ap.add_argument("--model-name", default="large-v3-turbo")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--compute-type", default="float16")
    ap.add_argument("--language", default="", help="ru/en/...; пусто — авто")
    ap.add_argument("--beam-size", type=int, default=5)
    ap.add_argument("--lm-base", default="")
    ap.add_argument("--lm-model", default="")
    ap.add_argument("--no-lm", action="store_true",
                    help="не звать LLM (текст без описания)")
    args = ap.parse_args()

    conn = dbmod.connect(args.db)
    all_rows = _eligible(conn)
    by_id = {int(r["id"]): r for r in all_rows}
    if args.ids:
        ids = [int(x) for x in args.ids.replace(" ", ",").split(",") if x.strip()]
        rows = [by_id[i] for i in ids if i in by_id]
        missing = [i for i in ids if i not in by_id]
        if missing:
            print("нет подходящих треков со стемами:", missing, flush=True)
    elif args.all:
        rows = all_rows
    else:
        print("укажи --ids ... или --all", file=sys.stderr)
        return 2
    todo = _pending(conn, rows, args.stage, args.force)
    if args.limit:
        todo = todo[: args.limit]
    print(f"всего со стемами: {len(all_rows)}; к обработке: {len(todo)} "
          f"(стадия {args.stage})", flush=True)

    need_asr = args.stage in ("all", "asr") and bool(todo)
    model = None
    model_label = args.model_name
    if need_asr:
        lyrics.setup_cuda_dll_dirs()
        from faster_whisper import WhisperModel

        md = Path(args.model_dir)
        if md.exists() and (md / "model.bin").exists():
            model_arg = str(md)
            model_label = f"faster-whisper:{md.name}"
        else:
            model_arg = args.model_name
            model_label = f"faster-whisper:{args.model_name}"
        t0 = time.time()
        print(f"загружаю ASR {model_arg} на {args.device} "
              f"({args.compute_type})…", flush=True)
        model = WhisperModel(model_arg, device=args.device,
                             compute_type=args.compute_type)
        print(f"ASR готов за {time.time() - t0:.1f}s", flush=True)

    t_start = time.time()
    done = failed = 0
    for idx, r in enumerate(todo, 1):
        tid = int(r["id"])
        cur = lyrics.load_lyrics(conn, tid) or {}
        stage = args.stage
        # если текста ещё нет — сначала ASR (даже в стадии summary, если
        # пользователь явно попросил этот id)
        need_text = stage in ("all", "asr") or (
            cur is None or (not str(cur.get("plain") or "").strip()
                            and str(cur.get("summary_ru") or "") !=
                            INSTRUMENTAL_SUMMARY))
        data = dict(cur or {})
        if need_text and model is not None:
            t0 = time.time()
            try:
                tr = lyrics.transcribe_vocal(
                    r["_vocal"], model,
                    language=(args.language.strip() or None),
                    beam_size=args.beam_size)
            except Exception as e:  # noqa: BLE001
                failed += 1
                print(f"[{idx}/{len(todo)}] id={tid} ОШИБКА ASR: {e}",
                      flush=True)
                continue
            t_asr = time.time() - t0
            data.update({
                "lang": tr["lang"], "confidence": tr["confidence"],
                "lines": tr["lines"], "plain": tr["plain"],
                "source": "whisper", "model": model_label,
                "instrumental": tr["instrumental"],
            })
            if tr["instrumental"]:
                data["summary_ru"] = INSTRUMENTAL_SUMMARY
                data["themes"] = ["инструментал"]
                data["explicit"] = False
            else:
                # новый текст — старое описание больше не актуально
                if str(cur.get("plain") or "") != tr["plain"]:
                    data["summary_ru"] = ""
                    data["themes"] = []
            print(f"[{idx}/{len(todo)}] id={tid} ASR {t_asr:.1f}s "
                  f"lang={tr['lang']}({tr['language_probability']:.2f}) "
                  f"conf={tr['confidence']:.2f} lines={len(tr['lines'])} "
                  f"words={len(tr['plain'].split())}", flush=True)
        data.setdefault("source", "whisper")
        data.setdefault("model", model_label)
        data.setdefault("lines", [])
        data.setdefault("plain", "")
        data.setdefault("summary_ru", "")
        data.setdefault("themes", [])
        data.setdefault("explicit", False)

        plain = str(data.get("plain") or "").strip()
        need_summary = (not args.no_lm and plain
                        and stage in ("all", "summary")
                        and (args.force or stage == "summary"
                             or not str(data.get("summary_ru") or "").strip()))
        if need_summary and plain:
            try:
                import os as _os
                t0 = time.time()
                sm = None
                fixed = None
                if _os.environ.get("AUTODJ_LYRICS_FAST", "1") != "0":
                    # быстрый путь: только описание (короткий JSON), ASR-строки
                    # не переписываем — локальная 4B не упирается в лимит токенов
                    sm = lyrics.summarize_text(
                        plain, lang=str(data.get("lang") or ""),
                        use_local=True)
                    sm.setdefault("themes", sm.get("themes") or [])
                else:
                    sm = lyrics.refine_and_summarize(
                        data.get("lines") or [],
                        lang=str(data.get("lang") or ""),
                        use_local=True)
                    fixed = sm.get("lines")
                if fixed and len(fixed) == len(data.get("lines") or []):
                    for ln, new_text in zip(data["lines"], fixed):
                        ln["text"] = str(new_text).strip()
                    data["plain"] = lyrics.plain_from_lines(data["lines"])
                    if "llm" not in str(data.get("source") or ""):
                        data["source"] = str(data.get("source") or "whisper") + "+llm"
                data["summary_ru"] = sm["summary_ru"]
                data["themes"] = sm["themes"]
                data["explicit"] = sm["explicit"]
                data["summary_model"] = sm.get("model", "")
                print(f"           правка/описание {time.time() - t0:.1f}s "
                      f"(строк исправлено: {'да' if fixed else 'нет'}): "
                      f"{sm['summary_ru'][:110]} | {', '.join(sm['themes'])}",
                      flush=True)
            except Exception as e:  # noqa: BLE001
                print(f"           описание не готово: {e}", flush=True)
        try:
            lyrics.save_lyrics(conn, tid, data)
            done += 1
        except Exception as e:  # noqa: BLE001
            failed += 1
            print(f"[{idx}/{len(todo)}] id={tid} ОШИБКА СОХРАНЕНИЯ: {e}",
                  flush=True)
            continue
        el = time.time() - t_start
        print(f"           сохранено ({done}/{len(todo)}), прошло {el:.0f}s",
              flush=True)

    stats = lyrics.count_lyrics(conn)
    print(f"\nготово: обработано {done}, ошибок {failed}; в базе: "
          f"всего {stats['total']}, с текстом {stats['with_text']}, "
          f"с описанием {stats['with_summary']}", flush=True)
    conn.close()
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
