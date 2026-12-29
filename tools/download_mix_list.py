"""Скачать список миксов из `data/mix_pack_top20.json`.

Для «пакетов»: сначала качаем недостающие треки
(`data/track_queue_packs.jsonl`), потом сами миксы.

    python tools/download_mix_list.py --list data/mix_pack_top20.json
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
YTDLP = ROOT / "yt-dlp.exe"
CURL = "curl.exe"
OUT = ROOT / "data" / "mixes"
RF = ROOT / "data" / "raveform_extract" / "raveform" / "mixes.jsonl"
MIN_BYTES = 1_000_000


def _one(mid: str, meta: dict, cookies: str) -> tuple[bool, str]:
    dest = OUT / f"{mid}.mp3"
    if dest.exists() and dest.stat().st_size > MIN_BYTES:
        return True, "cached"
    src = str(meta.get("audio_source") or "")
    url = str(meta.get("audio_url") or "")
    if not url:
        return False, "no url"
    if src == "html_audio":
        r = subprocess.run(
            [CURL, "-L", "--fail", "--retry", "2", "--retry-delay", "5",
             "--connect-timeout", "30", "--max-time", "1800",
             "--speed-time", "60", "--speed-limit", "15000",
             "-o", str(dest), url], capture_output=True)
        ok = (r.returncode == 0 and dest.exists()
              and dest.stat().st_size > MIN_BYTES)
        return ok, r.stderr[-200:].decode("utf-8", "replace")
    cmd = [str(YTDLP), "--no-playlist", "--js-runtimes", "node",
           "--retries", "3", "--fragment-retries", "3",
           "--socket-timeout", "60", "--no-warnings", "--no-part",
           "--sleep-requests", "0.5", "-f", "bestaudio", "-x",
           "--audio-format", "mp3", "--audio-quality", "5",
           "-o", str(OUT / f"{mid}.%(ext)s"), url]
    if src in ("soundcloud", "mixcloud"):
        cmd += ["--impersonate", "chrome"]
    if cookies and src == "youtube":
        cmd += ["--cookies", cookies]
    r = subprocess.run(cmd, capture_output=True, timeout=7200)
    ok = (r.returncode == 0 and dest.exists()
          and dest.stat().st_size > MIN_BYTES)
    return ok, r.stderr[-300:].decode("utf-8", "replace")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser("download_mix_list")
    p.add_argument("--list", default="data/mix_pack_top20.json")
    p.add_argument("--cookies", default="cookies.txt")
    args = p.parse_args(argv)
    items = json.loads(Path(args.list).read_text(encoding="utf-8"))
    meta = {}
    for line in RF.open(encoding="utf-8"):
        if line.strip():
            m = json.loads(line)
            meta[m["id"]] = m
    ok = fail = 0
    t0 = time.time()
    for i, r in enumerate(items, 1):
        mid = r["mix_id"]
        good, note = _one(mid, meta.get(mid) or {}, args.cookies)
        ok += int(good)
        fail += int(not good)
        size = (OUT / f"{mid}.mp3").stat().st_size / 1e6 \
            if (OUT / f"{mid}.mp3").exists() else 0
        print(f"{i}/{len(items)} {'ok' if good else 'fail'} {mid} "
              f"{size:.1f}MB {note[:70]}", flush=True)
    print(f"done ok={ok} fail={fail} in {time.time()-t0:.0f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
