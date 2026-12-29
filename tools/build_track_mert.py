"""Пересчёт track-level MERT без утечки: A-окна отдельно, B-окна отдельно."""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np


def main() -> int:
    metas, wins = [], []
    for pp in ("data/pair_windows.npz", "data/pair_windows_real.npz"):
        z = np.load(pp, allow_pickle=False)
        metas += [json.loads(x) for x in z["meta"]]
        wins.append(np.asarray(z["win"], np.float32))
    win = np.concatenate(wins, axis=0)
    sums: dict[str, np.ndarray] = {}
    cnt: Counter = Counter()
    for m, w in zip(metas, win):
        for side in ("a", "b"):
            tid = str(m.get(f"track_{side}") or "")
            if not tid:
                continue
            v = (w[:3].mean(axis=0) if side == "a"
                 else w[3:].mean(axis=0))
            sums[tid] = sums[tid] + v if tid in sums else v.copy()
            cnt[tid] += 1
    ids = sorted(sums)
    vec = np.stack([sums[t] / max(1, cnt[t]) for t in ids]).astype(np.float32)
    np.savez_compressed("data/track_mert.npz", ids=np.array(ids), vec=vec)
    print(f"saved {len(ids)} track MERT vectors (side-specific)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
