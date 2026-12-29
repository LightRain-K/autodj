"""Сборка кэша pretraining-данных из локального Raveform-датасета.

Читает `data/raveform_transitions.jsonl` (31k+ реальных переходов из DJ-миксов)
и `D:/AI/Datasets/autodj` (треки/стемы/MERT), пишет в `data/pretrain/`:
- `raveform_tracks.jsonl` — метаданные 39k+ треков (id/title/genre/bpm/...);
- `raveform_mix_splits.json` / `raveform_mix_split_map.json` — сплиты по mix_id;
- `audio_track_index.jsonl` — сопоставление с загруженными треками и признаками;
- `pretrain_raveform_stats.json` — сводка.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from autodj.autodj1.pretrain_data import build_pretrain_cache  # noqa: E402


def _pick_dir(*cands: Path) -> Path | None:
    for p in cands:
        if p.exists():
            return p
    return None


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser("build_pretrain_raveform")
    p.add_argument("--transitions", default="")
    p.add_argument("--out-dir", default=str(ROOT / "data" / "pretrain"))
    p.add_argument("--tracks-dir", default="")
    p.add_argument("--mert", default=str(ROOT / "data" / "track_mert_audio.npz"))
    p.add_argument("--stems-dir", default="")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--json", action="store_true")
    args = p.parse_args(argv)

    tracks_dir = Path(args.tracks_dir) if args.tracks_dir else _pick_dir(
        Path("D:/AI/Datasets/autodj/tracks"),
        ROOT / "data" / "tracks")
    stems_dir = Path(args.stems_dir) if args.stems_dir else _pick_dir(
        Path("D:/AI/Datasets/autodj/stems"),
        ROOT / "data" / "stems")
    stats = build_pretrain_cache(
        transitions_path=(Path(args.transitions) if args.transitions else None),
        out_dir=Path(args.out_dir),
        tracks_dir=tracks_dir,
        mert_npz=Path(args.mert) if args.mert else None,
        stems_dir=stems_dir,
        seed=int(args.seed))
    if args.json:
        print(json.dumps(stats, ensure_ascii=False, indent=1))
    else:
        print("=== Pretraining-кэш Raveform ===")
        print(f"источник: {stats.get('source')}")
        print(f"переходов: {stats.get('transitions')} · миксов: "
              f"{stats.get('mixes')} · уникальных треков: "
              f"{stats.get('unique_tracks')}")
        print(f"с BPM: {stats.get('tracks_with_bpm')} · с названием: "
              f"{stats.get('tracks_with_title')}")
        print("сплиты (миксы):", stats.get("mix_split_counts"),
              "· переходы:", stats.get("mix_split_transitions"))
        seq = stats.get("sequences") or {}
        print(f"длина последовательности: avg {seq.get('avg_len')} "
              f"(min {seq.get('min_len')}, max {seq.get('max_len')})")
        print("топ-жанры:", ", ".join(
            f"{g}:{n}" for g, n in (stats.get("genres_top") or [])[:8]))
        print(f"переходов с обоими загруженными треками: "
              f"{stats.get('transitions_both_downloaded')} · хотя бы один: "
              f"{stats.get('transitions_any_downloaded')} · оба с MERT: "
              f"{stats.get('transitions_both_mert')}")
        ai = stats.get("audio_index") or {}
        print(f"загружено треков: {ai.get('downloaded_tracks')} · с мета: "
              f"{ai.get('with_meta')} · с MERT: {ai.get('with_mert')} · "
              f"со стемами: {ai.get('with_stems')}")
        print(f"записано в: {args.out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
