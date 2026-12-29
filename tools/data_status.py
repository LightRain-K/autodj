"""Быстрый статус ML-датасета и диска."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def count(glob: str) -> int:
    return len(list(ROOT.glob(glob)))


def jsonl(path: str) -> int:
    p = ROOT / path
    if not p.exists():
        return 0
    with p.open(encoding="utf-8") as f:
        return sum(1 for line in f if line.strip())


def main() -> int:
    tracks = count("data/tracks/*.mp3")
    failed = jsonl("data/tracks/_failed.jsonl")
    stems = len([p for p in (ROOT / "data" / "stems").glob("*/vocals.flac")])
    if not stems:
        stems = len([p for p in (ROOT / "data" / "stems").glob(
            "htdemucs/*/vocals.flac")])
    pairs = 0
    pw = ROOT / "data" / "pair_windows.npz"
    if pw.exists():
        import numpy as np

        pairs = len(np.load(pw, allow_pickle=False)["meta"])
    traj = jsonl("data/action_trajectories.jsonl")
    refined = jsonl("data/refined_actions.jsonl")
    manifest = jsonl("data/audio_manifest.jsonl")
    symbolic = jsonl("data/raveform_transitions.jsonl")
    disk = shutil.disk_usage(ROOT)
    print(json.dumps({
        "symbolic_transitions": symbolic,
        "audio_manifest": manifest,
        "tracks_mp3": tracks,
        "tracks_failed": failed,
        "stems_flac_tracks": stems,
        "pairs_ab": pairs,
        "action_trajectories": traj,
        "refined_trajectories": refined,
        "disk_free_gb": round(disk.free / 1e9, 1),
        "disk_used_gb": round(disk.used / 1e9, 1),
    }, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
