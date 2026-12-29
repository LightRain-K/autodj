"""Покадровые признаки стемов библиотеки (вокал / инструментал) для anchor-cost.

Читает `data/stems/lib/<id>/{vocals,no_vocals}.flac`, считает RMS по окнам
0.25 с, нормирует на общий RMS трека и пишет `data/stems/lib/_feat.npz`:
  paths (N,), hop (float), voc (N, T) float16, inst (N, T) float16, counts (N,)

    python tools/build_stem_feat.py
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from autodj import db  # noqa: E402

LIB = ROOT / "data" / "stems" / "lib"
OUT = LIB / "_feat.npz"
HOP = 0.25


def _rms_frames(y: np.ndarray, sr: int, hop: float) -> np.ndarray:
    if y.ndim > 1:
        y = y.mean(axis=1)
    w = max(1, int(round(sr * hop)))
    k = y.size // w
    if k <= 0:
        return np.zeros(0, np.float32)
    x = y[:k * w].reshape(k, w)
    return np.sqrt(np.mean(x * x, axis=1)).astype(np.float32)


def main() -> int:
    conn = db.connect("library.db")
    rows = {str(r["path"]): str(r["id"]) for r in conn.execute(
        "SELECT id, path FROM tracks")}
    paths, vocs, insts, counts = [], [], [], []
    t0 = time.time()
    max_len = 0
    items = []
    for folder in sorted(LIB.iterdir()):
        if not folder.is_dir():
            continue
        v = folder / "vocals.flac"
        i = folder / "no_vocals.flac"
        if not (v.exists() and i.exists()):
            continue
        # находим путь трека по id из library.db
        tid = folder.name
        rec = next((p for p, x in rows.items() if x == tid), None)
        if rec is None:
            continue
        try:
            yv, sr = sf.read(str(v), dtype="float32", always_2d=True)
            yi, _ = sf.read(str(i), dtype="float32", always_2d=True)
        except Exception as e:  # noqa: BLE001
            print("skip", tid, str(e)[:60], flush=True)
            continue
        fv = _rms_frames(yv, sr, HOP)
        fi = _rms_frames(yi, sr, HOP)
        n = min(fv.size, fi.size)
        if n < 4:
            continue
        ref = float(np.sqrt(np.mean(fv[:n] ** 2 + fi[:n] ** 2))) + 1e-6
        items.append((rec, (fv[:n] / ref).astype(np.float16),
                      (fi[:n] / ref).astype(np.float16)))
        if len(items) % 40 == 0:
            print(f"{len(items)} done {time.time()-t0:.0f}s", flush=True)
    max_len = max((it[1].size for it in items), default=0)
    paths = np.array([it[0] for it in items])
    voc = np.zeros((len(items), max_len), np.float16)
    inst = np.zeros((len(items), max_len), np.float16)
    counts = np.zeros(len(items), np.int32)
    for k, (_, fv, fi) in enumerate(items):
        n = fv.size
        voc[k, :n] = fv
        inst[k, :n] = fi
        counts[k] = n
    np.savez_compressed(OUT, paths=paths, hop=np.array([HOP]),
                        voc=voc, inst=inst, counts=counts)
    print(f"saved {len(items)} tracks, max_len={max_len} "
          f"({time.time()-t0:.0f}s) -> {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
