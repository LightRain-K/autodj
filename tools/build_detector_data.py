"""Transition detector: реальный переход vs случайное окно того же микса.

Домен одинаковый (тот же микс), поэтому модель учит структуру перехода,
а не мастеринг.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from tools.build_transition_cache import _read
from tools.build_critic_data import logmel

SR = 44100
WIN = 8.0


def main() -> int:
    rows = [json.loads(l) for l in Path(
        "data/action_trajectories.jsonl").open(encoding="utf-8")
        if l.strip()]
    rng = np.random.RandomState(7)
    mels, labels, groups = [], [], []
    for i, r in enumerate(rows):
        p = Path("data/mixes") / f"{r['mix_id']}.mp3"
        if not p.exists():
            continue
        import soundfile as sf

        with sf.SoundFile(str(p)) as f:
            dur = len(f) / f.samplerate
        t0 = float(r.get("mix_time") or 0.0)
        ov = float(r.get("overlap") or 0.0)
        pos = t0 + max(0.0, (ov - WIN) / 2)
        cand = [pos]
        tries = 0
        while len(cand) < 4 and tries < 50:
            tries += 1
            s = rng.uniform(0, max(1.0, dur - WIN))
            if abs(s - pos) > 60.0 and (s + WIN < t0 - 30 or s > t0 + ov + 30):
                cand.append(s)
        if len(cand) < 2:
            continue
        for k, start in enumerate(cand):
            y = _read(p, float(start), WIN)
            if y.size < int(3 * SR):
                continue
            mels.append(logmel(y))
            labels.append(0 if k == 0 else 1)
            groups.append(str(r["mix_id"]))
        if (i + 1) % 10 == 0:
            print(f"{i + 1}/{len(rows)}", flush=True)
    T = max(x.shape[1] for x in mels)
    arr = np.zeros((len(mels), 64, T), np.float16)
    for k, x in enumerate(mels):
        arr[k, :, :x.shape[1]] = x
    np.savez_compressed("data/detector_data.npz", mel=arr,
                        label=np.array(labels, np.int8),
                        kind=np.array(["real" if l == 0 else "random"
                                       for l in labels]),
                        group=np.array(groups))
    print(json.dumps({"examples": len(mels), "T": int(T),
                      "pos": int((np.array(labels) == 0).sum()),
                      "neg": int((np.array(labels) == 1).sum())}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
