"""Отбор сбалансированного аудио-манифеста из Raveform.

Выбирает N реальных переходов с разными жанрами/BPM, ограничивает число
переходов с одного микса, проверяет длительности и overlap. Результат —
`data/audio_manifest.jsonl` для автоматической загрузки треков.

    python tools/select_transitions.py --n 1000
"""

from __future__ import annotations

import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main(argv: list[str] | None = None) -> int:
    import argparse

    p = argparse.ArgumentParser("select_transitions")
    p.add_argument("--transitions", default="data/raveform_transitions.jsonl")
    p.add_argument("--out", default="data/audio_manifest.jsonl")
    p.add_argument("--n", type=int, default=1000)
    p.add_argument("--per-mix", type=int, default=6)
    p.add_argument("--min-overlap", type=float, default=3.0)
    p.add_argument("--max-overlap", type=float, default=80.0)
    p.add_argument("--bpm-lo", type=float, default=80.0)
    p.add_argument("--bpm-hi", type=float, default=170.0)
    p.add_argument("--min-duration", type=float, default=120.0)
    p.add_argument("--max-duration", type=float, default=600.0)
    p.add_argument("--seed", type=int, default=7)
    args = p.parse_args(argv)

    rows = [json.loads(l) for l in Path(args.transitions).open(
        encoding="utf-8") if l.strip()]
    rng = random.Random(args.seed)

    good = []
    for r in rows:
        if not r.get("track_a") or not r.get("track_b"):
            continue
        ov = float(r.get("overlap") or 0.0)
        if not (args.min_overlap <= ov <= args.max_overlap):
            continue
        bpm = float(r.get("bpm_a") or 0.0)
        if not (args.bpm_lo <= bpm <= args.bpm_hi):
            continue
        da = float(r.get("duration_a") or 0.0)
        db = float(r.get("duration_b") or 0.0)
        if not (args.min_duration <= da <= args.max_duration
                and args.min_duration <= db <= args.max_duration):
            continue
        if float(r.get("a_frac_at_b") or 0.0) < 0.35:
            continue
        good.append(r)

    # группируем по жанру и BPM-полосе, чтобы не взять только DnB
    groups: dict[str, list[dict]] = defaultdict(list)
    for r in good:
        genre = str(r.get("genre") or "?")
        bpm = float(r.get("bpm_a") or 0.0)
        band = "slow" if bpm < 105 else "mid" if bpm < 130 else "fast"
        groups[f"{genre}|{band}"].append(r)
    for items in groups.values():
        rng.shuffle(items)
    keys = sorted(groups, key=lambda k: -len(groups[k]))
    picked: list[dict] = []
    mix_count: Counter[str] = Counter()
    seen_tracks: set[str] = set()
    idx = {k: 0 for k in keys}
    while len(picked) < args.n:
        progressed = False
        for key in keys:
            if len(picked) >= args.n:
                break
            items = groups[key]
            j = idx[key]
            while j < len(items):
                r = items[j]
                j += 1
                mid = str(r.get("mix_id") or "")
                if mix_count[mid] >= args.per_mix:
                    continue
                # поощряем новые треки, но не запрещаем повтор
                if (r["track_a"] in seen_tracks
                        and r["track_b"] in seen_tracks
                        and rng.random() < 0.8):
                    continue
                picked.append(r)
                mix_count[mid] += 1
                seen_tracks.add(r["track_a"])
                seen_tracks.add(r["track_b"])
                progressed = True
                break
            idx[key] = j
        if not progressed:
            break

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for r in picked:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    tracks = {r["track_a"] for r in picked} | {r["track_b"] for r in picked}
    print(f"picked={len(picked)} mixes={len(mix_count)} unique_tracks={len(tracks)}")
    print("genres:", Counter(str(r.get("genre") or "?") for r in picked).most_common(12))
    print("out:", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
