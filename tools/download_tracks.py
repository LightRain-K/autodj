"""Автоматическая загрузка исходных треков для аудио-датасета.

Читает манифест (`data/audio_manifest.jsonl` или старый
`data/pair_transitions.jsonl`), уникальные track_a/track_b, качает YouTube
аудио в `data/tracks/<id>.mp3`. Уже скачанное пропускает, ошибки пишет в
`data/tracks/_failed.jsonl` и продолжает. Можно запускать параллельно.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
YTDLP = ROOT / "yt-dlp.exe"
OUT = ROOT / "data" / "tracks"
FAIL = OUT / "_failed.jsonl"


def _ids(path: Path) -> list[str]:
    ids: list[str] = []
    seen: set[str] = set()
    for line in path.open(encoding="utf-8"):
        line = line.strip()
        if not line:
            continue
        r = json.loads(line)
        for key in ("track_a", "track_b"):
            tid = str(r.get(key) or "")
            if tid and tid not in seen:
                seen.add(tid)
                ids.append(tid)
    return ids


def _ok(path: Path, min_size: int) -> bool:
    return path.exists() and path.stat().st_size > min_size


def _one(tid: str, min_size: int, timeout: int, js_runtimes: str,
         cookies: str, cookies_from: str, impersonate: str,
         log_lock: threading.Lock) -> tuple[str, bool, str]:
    out = OUT / f"{tid}.mp3"
    if _ok(out, min_size):
        return tid, True, "cached"
    url = f"https://www.youtube.com/watch?v={tid}"
    cmd = [
        str(YTDLP), "--no-playlist", "--retries", "5",
        "--fragment-retries", "5", "--socket-timeout", "40",
        "--concurrent-fragments", "4", "--no-part",
        "--sleep-requests", "0.5",
        "-f", "bestaudio", "-x", "--audio-format", "mp3",
        "--audio-quality", "4", "--no-warnings",
        "-o", str(OUT / "%(id)s.%(ext)s"), url,
    ]
    if impersonate:
        cmd += ["--impersonate", impersonate]
    if js_runtimes:
        cmd += ["--js-runtimes", js_runtimes]
    if cookies:
        cmd += ["--cookies", cookies]
    if cookies_from:
        cmd += ["--cookies-from-browser", cookies_from]
    try:
        res = subprocess.run(cmd, capture_output=True, text=True,
                             encoding="utf-8", errors="replace",
                             timeout=timeout)
        ok = res.returncode == 0 and _ok(out, min_size)
        err = "" if ok else (res.stderr or "")[-600:]
    except Exception as e:  # noqa: BLE001
        ok, err = False, f"{type(e).__name__}: {e}"
    if not ok:
        with log_lock:
            with FAIL.open("a", encoding="utf-8") as f:
                f.write(json.dumps({"id": tid, "error": err},
                                   ensure_ascii=False) + "\n")
    return tid, ok, err


def main(argv: list[str] | None = None) -> int:
    global OUT, FAIL
    p = argparse.ArgumentParser("download_tracks")
    p.add_argument("--manifest", default="data/audio_manifest.jsonl")
    p.add_argument("--out", default=str(OUT))
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--min-size", type=int, default=80_000)
    p.add_argument("--timeout", type=int, default=120)
    p.add_argument("--js-runtimes", default="node",
                   help="yt-dlp JS runtime (node/deno/bun); пусто — без него")
    p.add_argument("--retry-failed", action="store_true",
                   help="заново пробовать ID из _failed.jsonl")
    p.add_argument("--include-failed", action="store_true",
                   help="не пропускать ID из _failed.jsonl")
    p.add_argument("--cookies", default="", help="путь к cookies.txt")
    p.add_argument("--cookies-from-browser", default="",
                   help="edge/chrome/firefox; браузер должен быть закрыт")
    p.add_argument("--impersonate", default="chrome",
                   help="yt-dlp impersonate target (chrome/пусто)")
    args = p.parse_args(argv)

    OUT = Path(args.out)
    OUT.mkdir(parents=True, exist_ok=True)
    FAIL = OUT / "_failed.jsonl"
    manifest = ROOT / args.manifest
    if not manifest.exists():
        raise SystemExit(f"нет {manifest}")
    ids = _ids(manifest)
    if args.retry_failed and FAIL.exists():
        failed_ids = set()
        for line in FAIL.open(encoding="utf-8", errors="replace"):
            try:
                failed_ids.add(str(json.loads(line).get("id") or ""))
            except Exception:
                continue
        ids = [tid for tid in ids if tid in failed_ids]
        print(f"retry failed IDs: {len(ids)}", flush=True)
    if args.limit:
        ids = ids[:args.limit]
    if not args.retry_failed and not args.include_failed and FAIL.exists():
        dead = set()
        for line in FAIL.open(encoding="utf-8", errors="replace"):
            try:
                dead.add(str(json.loads(line).get("id") or ""))
            except Exception:
                continue
        before = len(ids)
        ids = [tid for tid in ids if tid not in dead]
        print(f"skip {before - len(ids)} failed IDs", flush=True)
    print(f"manifest={manifest} tracks={len(ids)} workers={args.workers}",
          flush=True)
    done = failed = 0
    lock = threading.Lock()
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as ex:
        futs = {ex.submit(_one, tid, args.min_size, args.timeout,
                          args.js_runtimes, args.cookies,
                          args.cookies_from_browser, args.impersonate,
                          lock): tid
                for tid in ids}
        for i, fut in enumerate(as_completed(futs), 1):
            tid, ok, err = fut.result()
            if ok:
                done += 1
            else:
                failed += 1
            if i % 10 == 0 or i == len(ids):
                speed = i / max(1e-6, time.time() - t0)
                print(f"{i}/{len(ids)} ok={done} fail={failed} "
                      f"{speed:.2f}/s", flush=True)
    print(f"done ok={done} fail={failed} in {time.time()-t0:.0f}s",
          flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
