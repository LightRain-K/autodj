"""Detector на клипах нарезки: реальный переход vs случайное окно микса."""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from tools.build_critic_data import logmel
from tools.build_transition_cache import _read

SR = 44100
WIN = 20.0


def main() -> int:
    rows = [json.loads(l) for l in Path("data/clip_matched.jsonl").open(
        encoding="utf-8") if l.strip()]
    by_mix: dict[str, list[float]] = defaultdict(list)
    for r in rows:
        by_mix[str(r.get("mix_id"))].append(float(r.get("mix_time") or 0))
    rng = np.random.RandomState(7)
    mels, labels, groups = [], [], []
    used = 0
    for r in rows:
        cp_str = str(r.get("clip_path") or "")
        if not cp_str:
            continue
        cp = Path(cp_str)
        if not cp.exists():
            continue
        mix = Path("data/mixes") / f"{r.get('mix_id')}.mp3"
        if not mix.exists():
            continue
        import soundfile as sf

        with sf.SoundFile(str(mix)) as f:
            dur = len(f) / f.samplerate
        if dur < WIN + 5:
            continue
        y = _read(cp, 0.0, WIN)
        if y.size < int(WIN * SR * 0.9):
            continue
        mels.append(logmel(y))
        labels.append(0)
        groups.append(str(r.get("mix_id")))
        t0 = float(r.get("mix_time") or 0)
        for _ in range(20):
            start = rng.uniform(0, max(1.0, dur - WIN))
            if all(abs(start - q) > 30.0 for q in by_mix[str(r.get("mix_id"))]):
                break
        y = _read(mix, float(start), WIN)
        if y.size < int(WIN * SR * 0.9):
            continue
        mels.append(logmel(y))
        labels.append(1)
        groups.append(str(r.get("mix_id")))
        used += 1
        if used % 100 == 0:
            print(f"{used} positives", flush=True)
    T = max(x.shape[1] for x in mels)
    arr = np.zeros((len(mels), 64, T), np.float16)
    for k, x in enumerate(mels):
        arr[k, :, :x.shape[1]] = x
    np.savez_compressed("data/detector_clips.npz", mel=arr,
                        label=np.array(labels, np.int8),
                        kind=np.array(["real" if l == 0 else "random"
                                       for l in labels]),
                        group=np.array(groups))
    print(f"saved {len(mels)} examples, T={T}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
