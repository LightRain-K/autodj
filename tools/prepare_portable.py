"""Сборка портативной папки autodj (для переноса на другой ПК / флешку).

Что копируется всегда:
- исходники `autodj/`, нужные runtime-скрипты `tools/`;
- данные рантайма `data/` (вайбы, звуковые карты, архетипы, индексы, роль-классификатор);
- корневые модели-файлы (ranker/pointmodel/...);
- `models/director_lora_9b.gguf` (обученная LoRA для llama-server);
- `start_portable.bat`, `PORTABLE_README.txt`.

Опции:
  --with-runtime   скопировать runtime/llama + CUDA DLL (быстрый 9B-сервер)
  --with-models    скопировать/связать готовые модели 9B GGUF, bge-m3, Whisper
  --with-python    скопировать Python 3.12 + пакеты (.venv + torch/transformers)
                   → полностью автономная папка (большая, ~10 ГБ)
  --link-large     для больших файлов делать жёсткие ссылки (только тот же диск,
                   для быстрой проверки на этой машине)
  --with-library   скопировать library.db (по умолчанию чистая библиотека)
  --with-music     скопировать/связать папку music (если она есть)

Запуск:
  .venv\\Scripts\\python.exe -X utf8 tools\\prepare_portable.py --out D:/AutoDJPortable
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

RUNTIME_TOOLS = [
    "build_track_vibes.py",
    "build_duplicate_groups.py",
    "build_sound_cards.py",
    "build_library_index.py",
    "build_music_archetypes.py",
    "train_role_classifier.py",
    "fetch_hf_model.py",
]
ROOT_RUNTIME_FILES = [
    "ranker.onnx", "ranker_meta.json", "pointmodel.json",
    "raveform_prior.json", "windows.npz", "embeddings.npz",
    "vocals.npz", "bands.npz", "library.online.json",
]
DATA_RUNTIME_FILES = [
    "sound_cards.json", "sound_cards_meta.json",
    "music_archetypes.json", "track_archetypes.npz",
    "library_mert.npz", "library_mert_audio.npz",
    "vibe_audio.npz", "vibe_audio_meta.json",
    "text_index.npz", "text_index_meta.json",
    "track_vibes.npz", "vibe_facets_meta.json",
    "duplicate_groups.json", "duplicate_groups_meta.json",
    "role_classifier.joblib", "library_index.json",
    "track_index.json",
]


def _copy_file(src: Path, dst: Path, link_large: bool = False,
               threshold_mb: float = 100.0) -> None:
    if not src.exists():
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    ss = src.stat()
    if dst.exists() and dst.is_file():
        ds = dst.stat()
        if (ds.st_size == ss.st_size
                and abs(ds.st_mtime - ss.st_mtime) < 1.5):
            return
    if link_large and ss.st_size > threshold_mb * 1e6:
        try:
            if dst.exists():
                dst.unlink()
            os.link(src, dst)
            return
        except Exception:  # noqa: BLE001
            pass
    tmp = dst.with_name(dst.name + f".tmp{os.getpid()}")
    try:
        shutil.copy2(src, tmp)
        os.replace(tmp, dst)
    finally:
        try:
            if tmp.exists():
                tmp.unlink()
        except OSError:
            pass


def _copy_tree(src: Path, dst: Path, link_large: bool = False,
               ignore_names=("__pycache__", ".pytest_cache")) -> tuple[int, int]:
    n = 0
    size = 0
    if not src.exists():
        return n, size
    for root, dirs, files in os.walk(src):
        dirs[:] = [d for d in dirs if d not in ignore_names]
        rel = Path(root).relative_to(src)
        for f in files:
            sp = Path(root) / f
            if f.endswith((".pyc", ".pyo", ".part")):
                continue
            dp = dst / rel / f
            try:
                _copy_file(sp, dp, link_large=link_large)
                n += 1
                try:
                    size += sp.stat().st_size
                except OSError:
                    pass
            except Exception as e:  # noqa: BLE001
                print("  skip", sp, e, flush=True)
    return n, size


def _model_root_src() -> Path:
    if Path("D:/AutoDJModels").exists():
        return Path("D:/AutoDJModels")
    return ROOT / "models"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--with-runtime", action="store_true")
    ap.add_argument("--with-models", action="store_true")
    ap.add_argument("--with-python", action="store_true")
    ap.add_argument("--link-large", action="store_true")
    ap.add_argument("--with-library", action="store_true")
    ap.add_argument("--with-music", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    out = Path(args.out).expanduser().resolve()
    t0 = time.time()
    print(f"portable -> {out}", flush=True)
    if out == ROOT:
        print("нельзя собирать портативную копию в исходную папку проекта")
        return 2
    if not args.dry_run:
        out.mkdir(parents=True, exist_ok=True)
        (out / "models").mkdir(exist_ok=True)
        (out / "data").mkdir(exist_ok=True)

    # 1) исходники приложения
    if not args.dry_run:
        n, mb = _copy_tree(ROOT / "autodj", out / "autodj")
        print(f"autodj: {n} файлов, {mb / 1e6:.1f} МБ", flush=True)
        # runtime-скрипты
        tools_dst = out / "tools"
        tools_dst.mkdir(exist_ok=True)
        for fn in RUNTIME_TOOLS:
            _copy_file(ROOT / "tools" / fn, tools_dst / fn)
        print("tools: runtime-скрипты скопированы", flush=True)
        # корневые runtime-файлы
        for fn in ROOT_RUNTIME_FILES:
            if (ROOT / fn).exists():
                _copy_file(ROOT / fn, out / fn)
        # данные рантайма
        copied = 0
        for fn in DATA_RUNTIME_FILES:
            s = ROOT / "data" / fn
            if s.exists():
                _copy_file(s, out / "data" / fn, link_large=args.link_large)
                copied += 1
        print(f"data: {copied} runtime-файлов", flush=True)
        # LoRA GGUF
        lora = ROOT / "data" / "director_lora_9b.gguf"
        if lora.exists():
            _copy_file(lora, out / "models" / "director_lora_9b.gguf")
        # 4B fallback LoRA adapter (без чекпоинтов)
        cl = ROOT / "data" / "conductor_lora"
        if cl.exists():
            for p in cl.iterdir():
                if p.is_file() and p.name in (
                        "adapter_config.json", "adapter_model.safetensors",
                        "tokenizer.json", "tokenizer_config.json",
                        "chat_template.jinja"):
                    _copy_file(p, out / "data" / "conductor_lora" / p.name)
        # опционально библиотека/музыка
        if args.with_library and (ROOT / "library.db").exists():
            _copy_file(ROOT / "library.db", out / "library.db",
                       link_large=args.link_large)
            print("library.db скопирована", flush=True)
        if args.with_music and (ROOT / "music").exists():
            n, mb = _copy_tree(ROOT / "music", out / "music",
                               link_large=args.link_large)
            print(f"music: {n} файлов, {mb / 1e6:.1f} МБ", flush=True)

    # 2) runtime llama-server
    if args.with_runtime:
        rt_src = Path("D:/AutoDJModels/runtime/llama")
        if not rt_src.exists():
            rt_src = ROOT / "runtime" / "llama"
        if rt_src.exists():
            if not args.dry_run:
                n, mb = _copy_tree(rt_src, out / "runtime" / "llama",
                                   link_large=args.link_large)
                print(f"runtime/llama: {n} файлов, {mb / 1e6:.1f} МБ", flush=True)
            else:
                print("dry-run: runtime/llama ->", out / "runtime" / "llama")
        cuda = Path("D:/AutoDJModels/cuda")
        if cuda.exists():
            if not args.dry_run:
                # только DLL-файлы CUDA (без лишнего)
                dst = out / "runtime" / "cuda"
                dst.mkdir(parents=True, exist_ok=True)
                n = 0
                for p in cuda.iterdir():
                    if p.is_file() and p.suffix.lower() in (
                            ".dll", ".exe", ".txt", ".json", ".so"):
                        _copy_file(p, dst / p.name, link_large=args.link_large)
                        n += 1
                print(f"runtime/cuda: {n} файлов", flush=True)

    # 3) модели (9B GGUF, bge-m3, whisper, 4B)
    if args.with_models:
        src_root = _model_root_src()
        mapping = [
            (src_root / "qwen3.5-9b" / "Qwen3.5-9B-Q4_K_M.gguf",
             out / "models" / "Qwen3.5-9B-Q4_K_M.gguf"),
            (src_root / "Qwen3.5-9B-Q4_K_M.gguf",
             out / "models" / "Qwen3.5-9B-Q4_K_M.gguf"),
        ]
        for s, d in mapping:
            if s.exists():
                if args.dry_run:
                    print("dry-run: model", s, "->", d)
                else:
                    _copy_file(s, d, link_large=args.link_large)
                    print("model:", d.name, f"{s.stat().st_size / 1e9:.1f} ГБ",
                          flush=True)
                break
        for sub, dstname in (("bge-m3", "bge-m3"),
                             ("faster-whisper-large-v3-turbo",
                              "faster-whisper-large-v3-turbo"),
                             ("clap-htsat-unfused", "clap-htsat-unfused"),
                             ("MERT-v1-95M", "MERT-v1-95M"),
                             ("Qwen3-4B-Instruct-2507-HF",
                              "Qwen3-4B-Instruct-2507-HF")):
            s = src_root / sub
            if s.exists():
                if args.dry_run:
                    print("dry-run: model dir", s, "->", out / "models" / dstname)
                else:
                    n, mb = _copy_tree(s, out / "models" / dstname,
                                       link_large=args.link_large)
                    print(f"model {dstname}: {n} файлов, {mb / 1e6:.1f} МБ",
                          flush=True)

    # 4) Python-окружение для полной автономности
    if args.with_python:
        py_src = Path.home() / "AppData/Local/Programs/Python/Python312"
        if not py_src.exists():
            py_src = Path(sys.base_prefix)
        if not args.dry_run and py_src.exists():
            n, mb = _copy_tree(py_src, out / "python")
            print(f"python: {n} файлов, {mb / 1e6:.1f} МБ", flush=True)
        # пакеты из .venv
        venv_sp = ROOT / ".venv" / "Lib" / "site-packages"
        if venv_sp.exists():
            if not args.dry_run:
                n, mb = _copy_tree(venv_sp, out / "site-packages",
                                   link_large=args.link_large)
                print(f"site-packages: {n} файлов, {mb / 1e6:.1f} МБ",
                      flush=True)
        # torch/transformers из robot/.venv
        robot_sp = Path.home() / "robot" / ".venv" / "Lib" / "site-packages"
        if robot_sp.exists():
            if not args.dry_run:
                n, mb = _copy_tree(robot_sp, out / "runtime" / "site-packages",
                                   link_large=args.link_large)
                print(f"runtime/site-packages: {n} файлов, {mb / 1e6:.1f} МБ",
                      flush=True)

    if not args.dry_run:
        # start_portable.bat
        bat = (
            "@echo off\r\n"
            "chcp 65001 >nul\r\n"
            "cd /d \"%~dp0\"\r\n"
            "set \"PY=%~dp0python\\python.exe\"\r\n"
            "set \"PYTHONPATH=%~dp0site-packages;%~dp0runtime\\site-packages\"\r\n"
            "if not exist \"%PY%\" set \"PY=python\"\r\n"
            "if not exist \"%~dp0library.db\" echo Библиотека пуста — выберите папку с музыкой в приложении.\r\n"
            "\"%PY%\" -X utf8 -m autodj app --db \"%~dp0library.db\"\r\n"
            "if errorlevel 1 pause\r\n"
        )
        (out / "start_portable.bat").write_text(bat, encoding="utf-8")
        readme = (
            "autodj — портативная сборка\n"
            "===========================\n\n"
            "1. Запустите start_portable.bat\n"
            "2. В окне «Обзор» нажмите «Выбрать папку с музыкой» — приложение\n"
            "   просканирует папку и посчитает звук/смысл/вайбы.\n"
            "3. Если моделей нет: «Обзор» → «Модели» → «Скачать недостающие»\n"
            "   (9B GGUF ~5.4 ГБ, bge-m3 ~2.3 ГБ; для новых треков — Whisper\n"
            "   ~1.6 ГБ, CLAP ~0.6 ГБ, MERT ~0.4 ГБ).\n"
            "   Модели кладутся в папку models/ рядом с приложением.\n"
            "4. Директор: кнопка 🎛 Director в шапке; LoRA уже лежит в\n"
            "   models/director_lora_9b.gguf и подхватится автоматически.\n\n"
            "Если папка собрана с --with-runtime, llama-server уже внутри.\n"
            "Если без --with-python, нужен установленный Python 3.12 с пакетами\n"
            "(PySide6, numpy, scipy, soundfile, librosa, soxr, requests, torch,\n"
            "transformers, peft, bitsandbytes, faster-whisper).\n"
            "Данные (library.db, app.json, session.json, collections/) создаются\n"
            "рядом с start_portable.bat при работе.\n"
        )
        (out / "PORTABLE_README.txt").write_text(readme, encoding="utf-8")
        meta = {
            "generated": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "root": str(ROOT),
            "options": vars(args),
            "elapsed_s": round(time.time() - t0, 1),
        }
        (out / "PORTABLE_MANIFEST.json").write_text(
            json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"готово: {out / 'start_portable.bat'} ({time.time() - t0:.1f} с)",
              flush=True)
    else:
        print("dry-run: файлы не копировались", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
