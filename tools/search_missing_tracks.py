"""Поиск недостающих треков по title/artist с проверкой длительности.

YouTube search → SoundCloud fallback. Скачивает под исходным ID, чтобы
сохранить привязку к Raveform/clip-метаданным. Ведёт `_substituted.jsonl`.
"""

from __future__ import annotations

import argparse
import glob
import json
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
YTDLP = ROOT / "yt-dlp.exe"
TRACKS = ROOT / "data" / "tracks"
SUB = TRACKS / "_substituted.jsonl"
FAIL = TRACKS / "_search_failed.jsonl"


def clean_title(s: str) -> str:
    s = re.sub(r"^\s*\[[^\]]*\]\s*", "", s)
    s = re.sub(r"\s*\[[^\]]*\]\s*$", "", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def tokens(s: str) -> set[str]:
    s = re.sub(r"[^\w\s]", " ", s.lower())
    return {w for w in s.split() if len(w) > 2}


def sim(a: str, b: str) -> float:
    ta, tb = tokens(a), tokens(b)
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / len(ta | tb)


def search(query: str, source: str = "soundcloud", n: int = 8,
           cookies: str = "") -> list[dict]:
    prefix = "ytsearch" if source == "youtube" else "scsearch"
    cmd = [str(YTDLP), f"{prefix}{n}:{query}", "--skip-download",
           "--flat-playlist", "--no-warnings",
           "--print", "%(id)s\t%(duration)s\t%(title)s\t%(webpage_url)s"]
    if cookies and source == "youtube":
        cmd += ["--cookies", cookies]
    if source == "soundcloud":
        cmd += ["--impersonate", "chrome"]
    try:
        r = subprocess.run(cmd, capture_output=True, text=True,
                           encoding="utf-8", errors="replace", timeout=180)
    except Exception:
        return []
    out = []
    for line in (r.stdout or "").splitlines():
        parts = line.split("\t")
        if len(parts) < 4:
            continue
        try:
            dur = float(parts[1])
        except (TypeError, ValueError):
            continue
        out.append({"id": parts[0], "duration": dur, "title": parts[2],
                    "url": parts[3]})
    return out


def download(url: str, target: Path, source: str, cookies: str) -> bool:
    cmd = [str(YTDLP), "--no-playlist", "--retries", "4",
           "--fragment-retries", "4", "--socket-timeout", "60",
           "--no-warnings", "--no-part", "-f", "bestaudio",
           "-x", "--audio-format", "mp3", "--audio-quality", "4",
           "-o", str(target.with_suffix(".%(ext)s")), url]
    if cookies and source == "youtube":
        cmd += ["--cookies", cookies]
    if source == "soundcloud":
        cmd += ["--impersonate", "chrome"]
    try:
        r = subprocess.run(cmd, capture_output=True, timeout=900)
    except Exception:
        return False
    return (r.returncode == 0 and target.exists()
            and target.stat().st_size > 80_000)


def main() -> int:
    p = argparse.ArgumentParser("search_missing_tracks")
    p.add_argument("--limit", type=int, default=50)
    p.add_argument("--cookies", default="")
    p.add_argument("--sources", default="soundcloud,youtube")
    p.add_argument("--min-score", type=float, default=0.35)
    args = p.parse_args()
    titles = {}
    freq = {}
    for fn in glob.glob(str(ROOT / "data" / "real_mixes_rf" / "*.jsonl")):
        for line in open(fn, encoding="utf-8"):
            if not line.strip():
                continue
            r = json.loads(line)
            for side in ("prev", "next"):
                d = r.get(side) or {}
                tid = str(d.get("track_id") or "")
                title = clean_title(str(d.get("title") or ""))
                if tid and title:
                    titles.setdefault(tid, title)
                    freq[tid] = freq.get(tid, 0) + 1
    dur = {}
    for path in (ROOT / "data" / "raveform_transitions.jsonl",
                 ROOT / "data" / "audio_manifest.jsonl"):
        if not path.exists():
            continue
        for line in open(path, encoding="utf-8"):
            if not line.strip():
                continue
            r = json.loads(line)
            for s in ("a", "b"):
                tid = str(r.get(f"track_{s}") or "")
                d = float(r.get(f"duration_{s}") or 0)
                if tid and d > 0:
                    dur.setdefault(tid, d)
    have = {q.stem for q in TRACKS.glob("*.mp3")}
    todo = [t for t in titles if t not in have and t in dur]
    todo.sort(key=lambda t: (-freq.get(t, 0), -dur[t]))
    if args.limit:
        todo = todo[:args.limit]
    print(f"todo {len(todo)}")
    done = 0
    for i, tid in enumerate(todo, 1):
        target = TRACKS / f"{tid}.mp3"
        if target.exists() and target.stat().st_size > 80_000:
            continue
        query = titles[tid]
        exp = dur[tid]
        downloaded = False
        for source in [s.strip() for s in args.sources.split(",")]:
            cands = search(query, source, cookies=args.cookies)
            best = None
            best_key = None
            for c in cands:
                d = abs(c["duration"] - exp)
                tol = max(3.0, 0.015 * exp)
                if d > tol:
                    continue
                sc = sim(query, c["title"])
                if sc < args.min_score:
                    continue
                key = (0 if c["id"] == tid else 1, d, -sc)
                if best_key is None or key < best_key:
                    best, best_key = c, key
            if not best:
                continue
            print(f"{i}/{len(todo)} {tid} ← {source}: {best['duration']:.0f}s"
                  f" / {exp:.0f}s {best['title'][:50]}", flush=True)
            if download(best["url"], target, source, args.cookies):
                downloaded = True
                done += 1
                with SUB.open("a", encoding="utf-8") as f:
                    f.write(json.dumps({"id": tid, "query": query,
                                        "source": source,
                                        "source_id": best["id"],
                                        "source_title": best["title"],
                                        "url": best["url"],
                                        "duration": best["duration"],
                                        "expected": exp},
                                       ensure_ascii=False) + "\n")
                break
        if not downloaded:
            with FAIL.open("a", encoding="utf-8") as f:
                f.write(json.dumps({"id": tid, "query": query,
                                    "expected": exp}, ensure_ascii=False)
                        + "\n")
            print(f"{i}/{len(todo)} {tid} no match/download", flush=True)
        time.sleep(1.0)
    print(f"done {done} → {TRACKS}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
