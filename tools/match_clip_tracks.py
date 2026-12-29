"""Сопоставление треков из нарезки с локальными файлами.

Пишет `data/clip_matched.jsonl`: те же строки + path и match для prev/next.
"""

from __future__ import annotations

import glob
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

TRACKS = Path("data/tracks")
CLIPS = Path("data/real_clips_rf")


def main() -> int:
    rows = []
    both = 0
    for p in glob.glob("data/real_mixes_rf/*.jsonl"):
        for line in open(p, encoding="utf-8"):
            if not line.strip():
                continue
            r = json.loads(line)
            for side in ("prev", "next"):
                d = r.get(side) or {}
                tid = str(d.get("track_id") or "")
                fp = TRACKS / f"{tid}.mp3"
                ok = bool(tid) and fp.exists() and fp.stat().st_size > 80_000
                d["path"] = str(fp) if ok else ""
                d["match"] = ok
                r[side] = d
            m = r.get("match") or {}
            m["prev"] = bool((r.get("prev") or {}).get("match"))
            m["next"] = bool((r.get("next") or {}).get("match"))
            r["match"] = m
            clip = r.get("clip")
            if clip:
                cp = CLIPS / str(r.get("mix_id")) / str(clip)
                r["clip_path"] = str(cp) if cp.exists() else ""
            if m["prev"] and m["next"]:
                both += 1
            rows.append(r)
    with open("data/clip_matched.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"rows {len(rows)}, fully matched {both} → data/clip_matched.jsonl")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
