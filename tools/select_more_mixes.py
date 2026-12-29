"""Выбор миксов из Raveform для скачивания и генерация манифеста.

Стратегия:
1. Берём Raveform (4758 миксов, 31751 переходов)
2. Фильтруем по источнику (YouTube — самый надёжный)
3. Считаем сколько переходов в каждом миксе
4. Выбираем топ-N миксов с максимальным числом переходов
5. Проверяем что ещё не скачаны
6. Генерируем манифест для download_tracks

Запуск:
    python tools/select_more_mixes.py --n 200 --source youtube
    python tools/select_more_mixes.py --n 100 --genre Trance --source youtube

Результат:
    data/mixes_manifest.jsonl — для загрузки миксов
    data/extended_audio_manifest.jsonl — расширенный манифест пар A/B
"""

import json
import sys
import os
from pathlib import Path
from collections import Counter, defaultdict

ROOT = Path(__file__).resolve().parents[1]


def load_raveform(raveform_zip: Path):
    """Загрузить информацию о миксах из raveform_transitions.jsonl"""
    trans_path = ROOT / "data" / "raveform_transitions.jsonl"
    if not trans_path.exists():
        print(f"Нет {trans_path}")
        sys.exit(1)

    mixes = {}  # mix_id -> {info, transitions}
    for line in open(trans_path, encoding="utf-8"):
        d = json.loads(line)
        mid = d["mix_id"]
        if mid not in mixes:
            mixes[mid] = {
                "mix_id": mid,
                "mix_title": d.get("mix_title", ""),
                "source": d.get("source", ""),
                "audio_url": d.get("audio_url", ""),
                "genre": d.get("genre", ""),
                "transitions": [],
            }
        mixes[mid]["transitions"].append(d)
    return mixes


def main():
    import argparse

    p = argparse.ArgumentParser("select_more_mixes")
    p.add_argument("--n", type=int, default=200, help="сколько миксов выбрать")
    p.add_argument("--source", default="", help="фильтр по источнику: youtube/soundcloud/mixcloud")
    p.add_argument("--genre", default="", help="фильтр по жанру (substring)")
    p.add_argument("--min-transitions", type=int, default=5,
                   help="минимум переходов в миксе")
    p.add_argument("--out-mixes", default="data/mixes_manifest.jsonl",
                   help="манифест миксов для загрузки")
    p.add_argument("--out-pairs", default="data/extended_audio_manifest.jsonl",
                   help="расширенный манифест пар A/B")
    args = p.parse_args()

    mixes = load_raveform(ROOT / "raveform.zip")
    print(f"Total mixes in Raveform: {len(mixes)}")

    # Already downloaded
    mixes_dir = ROOT / "data" / "mixes"
    downloaded = set()
    if mixes_dir.exists():
        for f in mixes_dir.iterdir():
            if f.suffix == ".mp3":
                downloaded.add(f.stem)
    print(f"Already downloaded: {len(downloaded)}")

    # Filter
    candidates = []
    for mid, info in mixes.items():
        if mid in downloaded:
            continue
        if args.source and info["source"] != args.source:
            continue
        if args.genre and args.genre.lower() not in info["genre"].lower():
            continue
        if len(info["transitions"]) < args.min_transitions:
            continue
        candidates.append(info)

    # Sort by transition count (desc)
    candidates.sort(key=lambda m: len(m["transitions"]), reverse=True)
    selected = candidates[:args.n]

    print(f"Filtered candidates: {len(candidates)}")
    print(f"Selected: {len(selected)}")
    total_transitions = sum(len(m["transitions"]) for m in selected)
    print(f"Total transitions in selected: {total_transitions}")
    print()

    # Genres distribution
    genres = Counter(m["genre"] for m in selected)
    print("Genre distribution:")
    for g, c in genres.most_common(10):
        print(f"  {g}: {c}")
    print()

    # Sources distribution
    sources = Counter(m["source"] for m in selected)
    print("Source distribution:")
    for s, c in sources.most_common():
        print(f"  {s}: {c}")
    print()

    # Write mixes manifest
    mixes_out = ROOT / args.out_mixes
    mixes_out.parent.mkdir(parents=True, exist_ok=True)
    with open(mixes_out, "w", encoding="utf-8") as f:
        for m in selected:
            rec = {
                "mix_id": m["mix_id"],
                "title": m["mix_title"],
                "source": m["source"],
                "url": m["audio_url"],
                "genre": m["genre"],
                "transitions": len(m["transitions"]),
            }
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(f"Mixes manifest: {mixes_out}")

    # Write extended pairs manifest (all A/B from selected mixes)
    pairs_out = ROOT / args.out_pairs
    track_ids = set()
    with open(pairs_out, "w", encoding="utf-8") as f:
        for m in selected:
            for t in m["transitions"]:
                rec = {
                    "mix_id": m["mix_id"],
                    "mix_title": m["mix_title"],
                    "source": m["source"],
                    "audio_url": m["audio_url"],
                    "genre": m["genre"],
                    "track_a": t.get("track_a", ""),
                    "track_b": t.get("track_b", ""),
                    "title_a": t.get("title_a", ""),
                    "title_b": t.get("title_b", ""),
                    "duration_a": t.get("duration_a", 0),
                    "duration_b": t.get("duration_b", 0),
                    "bpm_a": t.get("bpm_a", 0),
                    "bpm_b": t.get("bpm_b", 0),
                    "bpm_mix": t.get("bpm_mix", 0),
                    "mix_time": t.get("mix_time", 0),
                    "a_out_mix": t.get("a_out_mix", 0),
                    "overlap": t.get("overlap", 0),
                    "bars": t.get("bars", 0),
                    "a_pos_at_b": t.get("a_pos_at_b", 0),
                    "a_out_pos": t.get("a_out_pos", 0),
                    "b_in_pos": t.get("b_in_pos", 0),
                    "a_frac_at_b": t.get("a_frac_at_b", 0),
                    "b_frac_in": t.get("b_frac_in", 0),
                }
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                track_ids.add(t.get("track_a", ""))
                track_ids.add(t.get("track_b", ""))

    # Remove empty track IDs
    track_ids.discard("")
    print(f"Extended pairs manifest: {pairs_out}")
    print(f"Unique track IDs to download: {len(track_ids)}")

    # Check which tracks already exist
    tracks_dir = ROOT / "data" / "tracks"
    existing = set()
    if tracks_dir.exists():
        for f in tracks_dir.iterdir():
            if f.suffix == ".mp3":
                existing.add(f.stem)

    new_tracks = track_ids - existing
    print(f"Already downloaded: {len(track_ids & existing)}")
    print(f"Need to download: {len(new_tracks)}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
