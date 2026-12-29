"""Негативы для transition detector: случайные 6-окна из тех же миксов.

Никакой ручной разметки: positives — реальные стыки Raveform, negatives —
случайные моменты того же микса, далёкие от известных переходов.
"""

from __future__ import annotations

import json
import random
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from autodj.audio import load_mono
from autodj.embed import EMBED_SR, embed_arrays
from autodj.realdata import _chunks


def main(argv: list[str] | None = None) -> int:
    import argparse

    p = argparse.ArgumentParser("negative_windows")
    p.add_argument("--real-dir", default="data/real_mixes_rf")
    p.add_argument("--out", default="data/negative_windows.npz")
    p.add_argument("--per-mix", type=int, default=100)
    p.add_argument("--exclude", type=float, default=30.0)
    p.add_argument("--device", default="cuda")
    args = p.parse_args(argv)

    by_mix: dict[str, list[float]] = defaultdict(list)
    for path in sorted(Path(args.real_dir).glob("*.jsonl")):
        for line in path.open(encoding="utf-8"):
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            if r.get("mix") and r.get("label") == 1:
                by_mix[str(r["mix"])].append(float(r.get("mix_time") or 0.0))

    rng = random.Random(7)
    wins, sides, masks, mix_ids, times = [], [], [], [], []
    for mix_path, positive in by_mix.items():
        try:
            y = load_mono(mix_path, EMBED_SR)
        except Exception as e:  # noqa: BLE001
            print(f"skip {mix_path}: {e}", flush=True)
            continue
        dur = y.size / EMBED_SR
        if dur < 60:
            continue
        picked: list[float] = []
        tries = 0
        while len(picked) < args.per_mix and tries < args.per_mix * 50:
            tries += 1
            t = rng.uniform(20.0, max(20.0, dur - 20.0))
            if any(abs(t - q) < args.exclude for q in positive):
                continue
            if any(abs(t - q) < args.exclude for q in picked):
                continue
            picked.append(t)
        if not picked:
            continue
        centers = []
        for t in picked:
            centers += [t - 15.0, t - 10.0, t - 5.0, t, t + 5.0, t + 10.0]
        chunks, ok = _chunks(y, centers)
        try:
            vecs = embed_arrays(chunks, device=args.device, batch_size=6)
        except Exception as e:  # noqa: BLE001
            print(f"embed skip {mix_path}: {e}", flush=True)
            continue
        for j, t in enumerate(picked):
            wins.append(vecs[j * 6:(j + 1) * 6])
            sides.append(np.array([0, 0, 0, 1, 1, 1], np.int64))
            masks.append(np.array(ok[j * 6:(j + 1) * 6], bool))
            mix_ids.append(Path(mix_path).stem)
            times.append(t)
        print(f"{Path(mix_path).name}: {len(picked)} negatives "
              f"(positives {len(positive)})", flush=True)

    if not wins:
        raise SystemExit("no negatives")
    np.savez_compressed(
        args.out, win=np.stack(wins).astype(np.float32),
        side=np.stack(sides), mask=np.stack(masks),
        mix_id=np.array(mix_ids), time=np.array(times, np.float32),
        label=np.zeros(len(wins), np.int64),
    )
    print(f"saved {len(wins)} negatives → {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
