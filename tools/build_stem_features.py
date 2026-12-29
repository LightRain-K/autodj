"""Признаки стемов для пар A/B: вокал/барабаны/бас/other в точке и входе.

Читает 10-секундные окна из 24k FLAC-стемов. Не грузит треки целиком.
Результат: `data/pair_stem_features.npz` в порядке `pair_windows` meta.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import soundfile as sf

SR = 24000
WIN = 10.0
NAMES = ("vocals", "drums", "bass", "other")
ROOT = Path("data/stems/htdemucs")


def _stem(tid: str, name: str, center: float) -> np.ndarray | None:
    p = ROOT / tid / f"{name}.flac"
    if not p.exists():
        return None
    try:
        with sf.SoundFile(str(p)) as f:
            n = int(WIN * f.samplerate)
            start = max(0, int((center - WIN / 2) * f.samplerate))
            f.seek(min(start, max(0, len(f) - 1)))
            y = f.read(n, dtype="float32", always_2d=False)
        if y.ndim > 1:
            y = y.mean(axis=1)
    except Exception:
        return None
    if y.size < n:
        y = np.pad(y, (0, n - y.size))
    return y[:n]


def features(tid: str, center: float) -> np.ndarray:
    rms = []
    for name in NAMES:
        y = _stem(tid, name, center)
        rms.append(float(np.sqrt(np.mean(y ** 2))) if y is not None else 0.0)
    total = sum(rms) + 1e-9
    ratio = [r / total for r in rms]
    logr = [np.log1p(100.0 * r) for r in rms]
    pres = [1.0 if r > 0.01 else 0.0 for r in rms]
    return np.array(logr + ratio + [np.log1p(100.0 * total)] + pres,
                    np.float32)


def main(argv: list[str] | None = None) -> int:
    import argparse

    p = argparse.ArgumentParser("build_stem_features")
    p.add_argument("--pairs", default="data/pair_windows.npz")
    p.add_argument("--out", default="data/pair_stem_features.npz")
    args = p.parse_args(argv)
    z = np.load(args.pairs, allow_pickle=False)
    meta = [json.loads(x) for x in z["meta"]]
    fa, fb, keys = [], [], []
    for i, m in enumerate(meta, 1):
        ta = float(m.get("a_pos_at_b") or 0.0)
        tb = float(m.get("b_in_pos") or 0.0)
        fa.append(features(str(m.get("track_a") or ""), ta))
        fb.append(features(str(m.get("track_b") or ""), tb))
        keys.append(f"{m.get('track_a')}|{m.get('track_b')}|{m.get('mix_id')}")
        if i % 50 == 0:
            print(f"{i}/{len(meta)}", flush=True)
    np.savez_compressed(args.out, feat_a=np.stack(fa), feat_b=np.stack(fb),
                        keys=np.array(keys))
    print(f"saved {len(meta)} pairs → {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
