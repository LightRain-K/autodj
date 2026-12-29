"""Быстрая загрузка файлов модели faster-whisper параллельными range-запросами.

  .venv\\Scripts\\python.exe -X utf8 tools\\fetch_whisper_model.py
Качает large-v3-turbo в D:\\AutoDJModels\\faster-whisper-large-v3-turbo
(обходит медленный одиночный поток HF CDN; докачивает при обрыве).
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import os
import sys
import time
from pathlib import Path

import requests

REPO = "mobiuslabsgmbh/faster-whisper-large-v3-turbo"
SMALL = ("config.json", "tokenizer.json", "vocabulary.json",
         "preprocessor_config.json", "README.md")
BASE = f"https://huggingface.co/{REPO}/resolve/main/"


def _session():
    s = requests.Session()
    s.headers.update({"User-Agent": "AutoDJ/1.0"})
    return s


def fetch_small(dest: Path) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    s = _session()
    for f in SMALL:
        p = dest / f
        if p.exists() and p.stat().st_size > 0:
            continue
        r = s.get(BASE + f, timeout=60)
        r.raise_for_status()
        p.write_bytes(r.content)
        print("  ", f, len(r.content), flush=True)


def fetch_big(dest: Path, name: str = "model.bin", chunk: int = 1024 * 1024,
              workers: int = 40) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    out = dest / name
    part = dest / (name + ".part")
    s = _session()
    h = s.head(BASE + name, allow_redirects=True, timeout=30)
    h.raise_for_status()
    total = int(h.headers.get("content-length") or 0)
    if out.exists() and total and out.stat().st_size == total:
        print(name, "уже скачан", total, flush=True)
        return
    if not total:
        raise RuntimeError("не удалось узнать размер " + name)
    # уже скачанные куски сохраняем: качаем в .part и ведём bitmap
    done_ranges: list[tuple[int, int]] = []
    if part.exists():
        have = part.stat().st_size
        # докачиваем только хвост после последнего полного куска
        done_chunks = have // chunk
        if have % chunk:
            done_chunks = max(0, done_chunks)
        else:
            done_chunks = have // chunk
        done_ranges = [(0, min(have, total))]
    else:
        with open(part, "wb") as f:
            f.truncate(total)
    have_start = done_ranges[0][1] if done_ranges else 0

    ranges = []
    pos = have_start
    while pos < total:
        end = min(total, pos + chunk) - 1
        ranges.append((pos, end))
        pos = end + 1
    print(f"{name}: {total / 1e6:.1f} МБ, уже есть {have_start / 1e6:.1f} МБ, "
          f"кусков {len(ranges)}, потоков {workers}", flush=True)

    def fetch_range(r):
        a, b = r
        for attempt in range(6):
            try:
                rr = requests.get(BASE + name, headers={
                    "Range": f"bytes={a}-{b}"}, timeout=120,
                    stream=False)
                if rr.status_code in (200, 206) and len(rr.content) == b - a + 1:
                    return a, rr.content
            except Exception as e:  # noqa: BLE001
                last_err = e
            time.sleep(1.5 * (attempt + 1))
        raise RuntimeError(f"не скачался диапазон {a}-{b}: {locals().get('last_err')}")

    t0 = time.time()
    done = have_start
    chunks_ok = 0
    with open(part, "r+b") as f:
        f.seek(have_start)
        with cf.ThreadPoolExecutor(max_workers=workers) as ex:
            futs = [ex.submit(fetch_range, r) for r in ranges]
            for fut in cf.as_completed(futs):
                a, data = fut.result()
                f.seek(a)
                f.write(data)
                done += len(data)
                chunks_ok += 1
                if chunks_ok % 25 == 0 or done >= total:
                    el = max(0.1, time.time() - t0)
                    print(f"  {done / 1e6:.1f}/{total / 1e6:.1f} МБ "
                          f"({len(data) * chunks_ok / el / 1e6:.1f} МБ/с)", flush=True)
                f.flush()
    os.replace(part, out)
    print(f"готово: {out} ({out.stat().st_size / 1e6:.1f} МБ) за "
          f"{time.time() - t0:.0f}с", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="D:/AutoDJModels/faster-whisper-large-v3-turbo")
    ap.add_argument("--workers", type=int, default=40)
    args = ap.parse_args()
    d = Path(args.dir)
    fetch_small(d)
    fetch_big(d, "model.bin", workers=args.workers)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
