"""Track-level MERT для библиотеки приложения (503 трека из library.db)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

from autodj import db
from autodj.embed import EMBED_SR, embed_arrays

WIN = 10.0
N_WIN = 3
BATCH = 12


def read_windows(path: Path) -> list[np.ndarray] | None:
    try:
        info = sf.info(str(path))
    except Exception:
        return None
    dur = info.frames / max(1, info.samplerate)
    start = max(0.0, min(dur - WIN * N_WIN, dur * 0.25))
    with sf.SoundFile(str(path)) as f:
        f.seek(min(int(start * info.samplerate), max(0, len(f) - 1)))
        y = f.read(int(WIN * N_WIN * info.samplerate), dtype="float32",
                   always_2d=True)
    y = y.mean(axis=1)
    if info.samplerate != EMBED_SR:
        y = resample_poly(y, EMBED_SR, info.samplerate).astype(np.float32)
    n = int(WIN * EMBED_SR)
    out = []
    for i in range(N_WIN):
        seg = y[i * n:(i + 1) * n]
        if seg.size < n:
            seg = np.pad(seg, (0, n - seg.size))
        out.append(np.ascontiguousarray(seg[:n], np.float32))
    return out


def main() -> int:
    conn = db.connect("library.db")
    rows = [dict(r) for r in conn.execute(
        "SELECT path FROM tracks WHERE error IS NULL AND kind='track' "
        "AND grid_ok=1 AND duration > 20")]
    ids = [str(r["path"]).replace("\\", "/") for r in rows]
    vecs = {}
    wins = {}
    batch_ids, batch_chunks = [], []
    done = 0

    def flush():
        nonlocal done
        if not batch_ids:
            return
        arrs = [c for ch in batch_chunks for c in ch]
        v = embed_arrays(arrs, device="cuda", batch_size=8)
        k = 0
        for tid, ch in zip(batch_ids, batch_chunks):
            w = v[k:k + len(ch)]
            k += len(ch)
            wins[tid] = w
            vecs[tid] = w.mean(axis=0)
        done += len(batch_ids)
        print(f"{done}/{len(ids)}", flush=True)
        batch_ids.clear()
        batch_chunks.clear()

    for tid, r in zip(ids, rows):
        ch = read_windows(Path(r["path"]))
        if not ch:
            continue
        batch_ids.append(tid)
        batch_chunks.append(ch)
        if len(batch_ids) >= BATCH:
            flush()
    flush()
    out = [t for t in ids if t in vecs]
    np.savez_compressed(
        "data/library_mert_audio.npz",
        ids=np.array(out),
        vec=np.stack([vecs[t] for t in out]).astype(np.float32),
        win=np.stack([wins[t] for t in out]).astype(np.float32))
    print(f"saved {len(out)} → data/library_mert_audio.npz")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
