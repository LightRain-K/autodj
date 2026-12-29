"""Докачка треков, которые открывают переходы в уже скачанных миксах.

Читает `data/track_queue_unlock.jsonl` (id, title, duration, gain) и качает
трек под исходным ID. YouTube сейчас отдаёт 403, поэтому основной источник —
SoundCloud (поиск по названию + проверка длительности).

    python tools/download_unlock_tracks.py --limit 50 --workers 2
"""

from __future__ import annotations

import argparse
import json
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from search_missing_tracks import clean_title, download, search, sim  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
TRACKS = ROOT / "data" / "tracks"
QUEUE = ROOT / "data" / "track_queue_unlock.jsonl"
SUB = TRACKS / "_substituted.jsonl"
MISS = TRACKS / "_unlock_missing.jsonl"
MIN_SIZE = 80_000


def _one(row: dict, sources: list[str], min_score: float,
         lock: threading.Lock) -> tuple[str, bool, str]:
    tid = str(row["track_a"])
    target = TRACKS / f"{tid}.mp3"
    if target.exists() and target.stat().st_size > MIN_SIZE:
        return tid, True, "cached"
    query = clean_title(str(row.get("title") or ""))
    exp = float(row.get("duration") or 0.0)
    if not query or exp <= 0:
        return tid, False, "no title/duration"
    for source in sources:
        cands = search(query, source, cookies="")
        best = None
        best_key = None
        for c in cands:
            d = abs(c["duration"] - exp)
            tol = max(4.0, 0.02 * exp)
            if d > tol:
                continue
            sc = sim(query, c["title"])
            if sc < min_score:
                continue
            key = (0 if c["id"] == tid else 1, d, -sc)
            if best_key is None or key < best_key:
                best, best_key = c, key
        if best is None:
            continue
        if download(best["url"], target, source, ""):
            with lock:
                with SUB.open("a", encoding="utf-8") as f:
                    f.write(json.dumps({
                        "id": tid, "source": source, "url": best["url"],
                        "title": best["title"], "query": query,
                        "duration": best["duration"], "expected": exp,
                        "gain": row.get("gain"),
                    }, ensure_ascii=False) + "\n")
            return tid, True, f"{source} {best['title'][:40]}"
    with lock:
        with MISS.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"id": tid, "query": query,
                                "expected": exp}, ensure_ascii=False) + "\n")
    return tid, False, "not found"


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser("download_unlock_tracks")
    p.add_argument("--queue", default=str(QUEUE))
    p.add_argument("--limit", type=int, default=50)
    p.add_argument("--start", type=int, default=0,
                   help="сдвиг по очереди (для следующих батчей)")
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--sources", default="soundcloud,youtube")
    p.add_argument("--min-score", type=float, default=0.30)
    p.add_argument("--retry-missing", action="store_true",
                   help="повторять ID, которые уже не нашлись")
    args = p.parse_args(argv)

    TRACKS.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(x) for x in Path(args.queue).read_text(
        encoding="utf-8").splitlines() if x.strip()]
    if MISS.exists() and not args.retry_missing:
        dead = set()
        for line in MISS.open(encoding="utf-8", errors="replace"):
            try:
                dead.add(str(json.loads(line).get("id") or ""))
            except Exception:
                continue
        before = len(rows)
        rows = [r for r in rows if str(r.get("track_a")) not in dead]
        print(f"skip {before - len(rows)} not-found IDs", flush=True)
    before = len(rows)
    rows = [r for r in rows
            if not ((TRACKS / f"{r.get('track_a')}.mp3").exists()
                    and (TRACKS / f"{r.get('track_a')}.mp3").stat().st_size
                    > MIN_SIZE)]
    print(f"skip {before - len(rows)} already downloaded", flush=True)
    if args.start:
        rows = rows[args.start:]
    if args.limit:
        rows = rows[:args.limit]
    sources = [s.strip() for s in args.sources.split(",") if s.strip()]
    lock = threading.Lock()
    ok = fail = 0
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as ex:
        futs = {ex.submit(_one, r, sources, args.min_score, lock):
                r["track_a"] for r in rows}
        for i, fut in enumerate(as_completed(futs), 1):
            tid, good, note = fut.result()
            ok += int(good)
            fail += int(not good)
            print(f"{i}/{len(rows)} {'ok' if good else 'fail'} {tid} "
                  f"{note[:60]}", flush=True)
    unlocked = sum(int(r.get("gain") or 0) for r in rows)
    print(f"done ok={ok} fail={fail} potential_unlock={unlocked} "
          f"in {time.time()-t0:.0f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
