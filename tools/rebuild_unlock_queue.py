"""Пересчёт очереди докачки под текущий набор треков.

Для каждого отсутствующего трека в tracklist'ах уже скачанных миксов
считаем, сколько переходов он откроет (сосед уже на диске). Уже скачанные
и не найденные ранее ID исключаются.

    python tools/rebuild_unlock_queue.py
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TRACKS = ROOT / "data" / "tracks"
MIXES = ROOT / "data" / "mixes"
RF = ROOT / "data" / "raveform_extract" / "raveform"
OUT = ROOT / "data" / "track_queue_unlock2.jsonl"
MISS = TRACKS / "_unlock_missing.jsonl"


def main() -> int:
    tracks = {p.stem for p in TRACKS.glob("*.mp3")}
    mixes = {p.stem for p in MIXES.glob("*.mp3")}
    meta = {}
    for line in (RF / "tracks.jsonl").open(encoding="utf-8"):
        if line.strip():
            r = json.loads(line)
            meta[r["id"]] = r
    gain: Counter = Counter()
    occ: Counter = Counter()
    where: dict[str, list[str]] = {}
    for line in (RF / "mixes.jsonl").open(encoding="utf-8"):
        if not line.strip():
            continue
        m = json.loads(line)
        if m["id"] not in mixes:
            continue
        tl = [t.get("id") for t in m.get("tracklist", []) if t.get("id")]
        for i, tid in enumerate(tl):
            if tid in tracks:
                continue
            occ[tid] += 1
            g = 0
            if i > 0 and tl[i - 1] in tracks:
                g += 1
            if i + 1 < len(tl) and tl[i + 1] in tracks:
                g += 1
            if g:
                gain[tid] += g
                where.setdefault(tid, []).append(m["id"])
    dead = set()
    if MISS.exists():
        for line in MISS.open(encoding="utf-8", errors="replace"):
            try:
                dead.add(str(json.loads(line).get("id") or ""))
            except Exception:
                continue
    rows = []
    for tid, g in gain.items():
        if tid in dead:
            continue
        r = meta.get(tid, {})
        rows.append({"track_a": tid, "gain": g, "occ": occ[tid],
                     "play_count": r.get("play_count", 0),
                     "title": r.get("title", ""),
                     "duration": r.get("duration"),
                     "mixes": where.get(tid, [])})
    rows.sort(key=lambda r: (-r["gain"], -r["play_count"], -r["occ"]))
    with OUT.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"queue={len(rows)} unlock={sum(r['gain'] for r in rows)}")
    for k in (25, 50, 100):
        print(f"  top {k}: +{sum(r['gain'] for r in rows[:k])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
