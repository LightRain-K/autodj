"""Манифест переходов, которые открылись после докачки треков.

Берём Raveform-переходы, оставляем только те, для которых уже есть микс и
оба трека на диске, и которых ещё нет в `data/audio_manifest.jsonl`.

    python tools/rebuild_unlock_manifest.py
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MIXES = ROOT / "data" / "mixes"
TRACKS = ROOT / "data" / "tracks"
BASE = ROOT / "data" / "audio_manifest.jsonl"
SRC = ROOT / "data" / "raveform_transitions.jsonl"
OUT = ROOT / "data" / "audio_manifest_unlock.jsonl"


def key(r: dict) -> tuple[str, str, str]:
    return (str(r.get("mix_id")), str(r.get("track_a")),
            str(r.get("track_b")))


def valid(r: dict) -> bool:
    pa = float(r.get("a_pos_at_b") or 0.0)
    pb = float(r.get("b_in_pos") or 0.0)
    da = float(r.get("duration_a") or 0.0)
    db = float(r.get("duration_b") or 0.0)
    ov = float(r.get("overlap") or 0.0)
    if da <= 0 or db <= 0 or ov < 3.0:
        return False
    # мягкие границы: у длинных блендов точка выхода часто ближе к концу
    return 2.0 < pa < da - 1.0 and 1.0 < pb < db - 2.0


def main() -> int:
    have = set()
    for line in BASE.open(encoding="utf-8"):
        line = line.strip()
        if line:
            have.add(key(json.loads(line)))
    mixes = {p.stem for p in MIXES.glob("*.mp3")}
    tracks = {p.stem for p in TRACKS.glob("*.mp3")}
    rows, seen = [], set()
    total = 0
    for line in SRC.open(encoding="utf-8"):
        line = line.strip()
        if not line:
            continue
        r = json.loads(line)
        total += 1
        k = key(r)
        if k in have or k in seen:
            continue
        if r.get("mix_id") not in mixes:
            continue
        if (r.get("track_a") not in tracks or r.get("track_b") not in tracks):
            continue
        if not valid(r):
            continue
        seen.add(k)
        rows.append(r)
    with OUT.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"raveform={total} base={len(have)} new={len(rows)} -> {OUT}")
    if rows:
        print("examples:")
        for r in rows[:5]:
            print(" ", r["mix_id"], r["title_a"][:35], "->",
                  r["title_b"][:35])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
