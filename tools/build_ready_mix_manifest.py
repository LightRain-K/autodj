"""Манифест переходов для ещё не скачанных миксов с покрытым tracklist.

Берём топ миксов из `data/mix_queue_ready2.json` (оба соседа уже на диске),
затем оставляем валидные переходы из Raveform.

    python tools/build_ready_mix_manifest.py --limit 60
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
QUEUE = ROOT / "data" / "mix_queue_ready2.json"
SRC = ROOT / "data" / "raveform_transitions.jsonl"
TRACKS = ROOT / "data" / "tracks"
MIXES = ROOT / "data" / "mixes"
OUT = ROOT / "data" / "audio_manifest_readymix.jsonl"


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser("build_ready_mix_manifest")
    p.add_argument("--limit", type=int, default=60)
    args = p.parse_args(argv)
    if not QUEUE.exists():
        raise SystemExit(f"нет {QUEUE}: сначала tools/rebuild_ready_mixes.py")
    cand = json.loads(QUEUE.read_text(encoding="utf-8"))
    have_mix = {p.stem for p in MIXES.glob("*.mp3")}
    tracks = {p.stem for p in TRACKS.glob("*.mp3")}
    want = []
    for r in cand:
        if r["mix_id"] in have_mix:
            continue
        if int(r.get("trans") or 0) < 1:
            continue
        want.append(r["mix_id"])
        if len(want) >= args.limit:
            break
    wanted = set(want)
    print(f"mixes={len(wanted)}")
    rows, seen = [], set()
    for line in SRC.open(encoding="utf-8"):
        if not line.strip():
            continue
        r = json.loads(line)
        if r.get("mix_id") not in wanted:
            continue
        if (r.get("track_a") not in tracks or r.get("track_b") not in tracks):
            continue
        pa = float(r.get("a_pos_at_b") or 0.0)
        pb = float(r.get("b_in_pos") or 0.0)
        da = float(r.get("duration_a") or 0.0)
        db = float(r.get("duration_b") or 0.0)
        if float(r.get("overlap") or 0.0) < 3.0:
            continue
        if not (2.0 < pa < da - 1.0 and 1.0 < pb < db - 2.0):
            continue
        k = (r["mix_id"], r["track_a"], r["track_b"])
        if k in seen:
            continue
        seen.add(k)
        rows.append(r)
    with OUT.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"transitions={len(rows)} -> {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
