"""Манифест переходов для выбранных миксов (пакеты).

    python tools/build_pack_manifest.py --list data/mix_pack_top20.json \
        --out data/audio_manifest_packs.jsonl

Оставляет валидные переходы, где оба трека уже на диске. Границы мягкие:
у длинных блендов точка выхода часто ближе к концу трека.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "data" / "raveform_transitions.jsonl"
TRACKS = ROOT / "data" / "tracks"


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser("build_pack_manifest")
    p.add_argument("--list", default="data/mix_pack_top20.json")
    p.add_argument("--out", default="data/audio_manifest_packs.jsonl")
    p.add_argument("--base", default="data/audio_manifest.jsonl")
    args = p.parse_args(argv)
    items = json.loads(Path(args.list).read_text(encoding="utf-8"))
    wanted = {str(r["mix_id"]) for r in items}
    tracks = {q.stem for q in TRACKS.glob("*.mp3")}
    have = set()
    base = Path(args.base)
    if base.exists():
        for line in base.open(encoding="utf-8"):
            if line.strip():
                r = json.loads(line)
                have.add((str(r.get("mix_id")), str(r.get("track_a")),
                          str(r.get("track_b"))))
    rows, seen = [], set()
    for line in SRC.open(encoding="utf-8"):
        if not line.strip():
            continue
        r = json.loads(line)
        if r.get("mix_id") not in wanted:
            continue
        if r.get("track_a") not in tracks or r.get("track_b") not in tracks:
            continue
        pa = float(r.get("a_pos_at_b") or 0.0)
        pb = float(r.get("b_in_pos") or 0.0)
        da = float(r.get("duration_a") or 0.0)
        db = float(r.get("duration_b") or 0.0)
        if float(r.get("overlap") or 0.0) < 3.0:
            continue
        if not (2.0 < pa < da - 1.0 and 1.0 < pb < db - 2.0):
            continue
        k = (str(r["mix_id"]), str(r["track_a"]), str(r["track_b"]))
        if k in seen or k in have:
            continue
        seen.add(k)
        rows.append(r)
    with Path(args.out).open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"mixes={len(wanted)} tracks={len(tracks)} new_transitions={len(rows)}"
          f" -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
