"""Докачивает аудио миксов для пар, у которых уже есть A/B.

Устойчиво к DNS/таймаутам: несколько попыток с backoff, resume, чистка
partial-файлов. Терминальные 404/403 уходят в `_dead.jsonl` и больше не
трогаются. Приоритет — миксы с максимальным числом A/B пар.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MIXES_JSONL = ROOT / "data" / "raveform_extract" / "raveform" / "mixes.jsonl"
CURL = Path(r"C:\Windows\System32\curl.exe")
YTDLP = ROOT / "yt-dlp.exe"
MIN_BYTES = 1_000_000
TERMINAL = ("404", "not found", "403", "forbidden", "410", "track not found")


def _pair_mix_ids(pairs: Path) -> list[str]:
    import numpy as np

    z = np.load(pairs, allow_pickle=False)
    metas = [json.loads(x) for x in z["meta"]]
    cnt = Counter(str(m.get("mix_id") or "") for m in metas)
    return [mid for mid, _ in cnt.most_common() if mid]


def _clean(out: Path, mid: str) -> None:
    for p in out.glob(f"{mid}.*"):
        try:
            if p.is_file() and (p.suffix != ".mp3"
                                or p.stat().st_size <= MIN_BYTES):
                p.unlink()
        except OSError:
            pass


def _once(src: str, url: str, dest: Path, out: Path, mid: str,
          args) -> tuple[bool, str]:
    if src == "html_audio":
        r = subprocess.run(
            [str(CURL), "-L", "--fail", "--retry", "3", "--retry-delay", "5",
             "--connect-timeout", "30", "--max-time", "1800",
             "--speed-time", "60", "--speed-limit", "15000",
             "-o", str(dest), url], capture_output=True)
        ok = (r.returncode == 0 and dest.exists()
              and dest.stat().st_size > MIN_BYTES)
        return ok, r.stderr[-400:].decode("utf-8", "replace")
    cmd = [str(YTDLP), "--no-playlist", "--js-runtimes", "node",
           "--retries", "5", "--fragment-retries", "5",
           "--socket-timeout", "60", "--no-warnings", "--no-part",
           "--sleep-requests", "0.5",
           "-f", "bestaudio", "-x", "--audio-format", "mp3",
           "--audio-quality", "5",
           "-o", str(out / f"{mid}.%(ext)s"), url]
    if args.impersonate and src in ("soundcloud", "mixcloud"):
        cmd += ["--impersonate", args.impersonate]
    if args.cookies and src == "youtube":
        cmd += ["--cookies", args.cookies]
    r = subprocess.run(cmd, capture_output=True, timeout=7200)
    ok = (r.returncode == 0 and dest.exists()
          and dest.stat().st_size > MIN_BYTES)
    err = r.stderr[-500:].decode("utf-8", "replace")
    if ok:
        for p in out.glob(f"{mid}.*"):
            if p.suffix != ".mp3":
                try:
                    p.unlink()
                except OSError:
                    pass
    return ok, err


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser("download_pair_mixes")
    p.add_argument("--pairs", default="data/pair_windows.npz")
    p.add_argument("--out", default="data/mixes")
    p.add_argument("--limit", type=int, default=20)
    p.add_argument("--sources", default="soundcloud,youtube,html_audio")
    p.add_argument("--impersonate", default="chrome")
    p.add_argument("--cookies", default="")
    p.add_argument("--attempts", type=int, default=3)
    p.add_argument("--backoff", type=float, default=15.0)
    args = p.parse_args(argv)

    mix_ids = _pair_mix_ids(Path(args.pairs))
    sources = {s.strip() for s in args.sources.split(",") if s.strip()}
    meta = {}
    for line in MIXES_JSONL.open(encoding="utf-8"):
        line = line.strip()
        if not line:
            continue
        m = json.loads(line)
        meta[str(m.get("id"))] = m
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    failed = out / "_failed.jsonl"
    dead_log = out / "_dead.jsonl"
    dead = set()
    if dead_log.exists():
        for line in dead_log.open(encoding="utf-8"):
            try:
                dead.add(str(json.loads(line).get("id")))
            except json.JSONDecodeError:
                pass
    made = 0
    skip = 0
    for mid in mix_ids:
        if made >= args.limit:
            break
        dest = out / f"{mid}.mp3"
        if dest.exists() and dest.stat().st_size > MIN_BYTES:
            continue
        if mid in dead:
            skip += 1
            continue
        m = meta.get(mid) or {}
        src = str(m.get("audio_source") or "")
        url = str(m.get("audio_url") or "")
        if not url or (sources and src not in sources):
            skip += 1
            continue
        print(f"{mid} {src} {url[:90]}", flush=True)
        err = ""
        ok = False
        terminal = False
        for attempt in range(1, max(1, args.attempts) + 1):
            _clean(out, mid)
            try:
                ok, err = _once(src, url, dest, out, mid, args)
            except Exception as e:  # noqa: BLE001
                ok, err = False, f"{type(e).__name__}: {e}"
            if ok:
                break
            low = err.lower()
            if any(t in low for t in TERMINAL):
                terminal = True
                break
            if attempt < args.attempts:
                wait = args.backoff * attempt
                print(f"  retry {attempt}/{args.attempts} in {wait:.0f}s",
                      flush=True)
                time.sleep(wait)
        if ok:
            made += 1
            print(f"  ok {dest.stat().st_size / 1e6:.1f} MB", flush=True)
            continue
        if dest.exists() and dest.stat().st_size <= MIN_BYTES:
            try:
                dest.unlink()
            except OSError:
                pass
        with failed.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"id": mid, "src": src, "error": err[:800]},
                               ensure_ascii=False) + "\n")
        if terminal:
            with dead_log.open("a", encoding="utf-8") as f:
                f.write(json.dumps({"id": mid, "src": src,
                                    "error": err[:200]},
                                   ensure_ascii=False) + "\n")
        print(f"  fail: {err[:160]}", flush=True)
    print(f"downloaded {made}, skipped {skip}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
