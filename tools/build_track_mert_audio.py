"""Track-level MERT из аудио: 3 окна по 10 с, без контекста перехода.

Убирает утечку pair/set-признаков. Сохраняет `data/track_mert_audio.npz`.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

from autodj.embed import EMBED_SR, embed_arrays

WIN = 10.0
N_WIN = 3
BATCH_TRACKS = 12


def read_windows(path: Path) -> list[np.ndarray] | None:
    try:
        info = sf.info(str(path))
    except Exception:
        return None
    dur = info.frames / max(1, info.samplerate)
    start = max(0.0, min(dur - WIN * N_WIN, dur * 0.25))
    need = int((start + WIN * N_WIN) * info.samplerate)
    with sf.SoundFile(str(path)) as f:
        f.seek(min(int(start * info.samplerate), max(0, len(f) - 1)))
        y = f.read(need, dtype="float32", always_2d=True)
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
    index = json.loads(Path("data/track_index.json").read_text(
        encoding="utf-8"))
    ids = sorted(index)
    tracks = Path("data/tracks")
    vecs: dict[str, np.ndarray] = {}
    wins: dict[str, np.ndarray] = {}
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

    for tid in ids:
        p = tracks / f"{tid}.mp3"
        if not p.exists():
            continue
        ch = read_windows(p)
        if not ch:
            continue
        batch_ids.append(tid)
        batch_chunks.append(ch)
        if len(batch_ids) >= BATCH_TRACKS:
            flush()
    flush()
    ids_out = [t for t in ids if t in vecs]
    np.savez_compressed(
        "data/track_mert_audio.npz",
        ids=np.array(ids_out),
        vec=np.stack([vecs[t] for t in ids_out]).astype(np.float32),
        win=np.stack([wins[t] for t in ids_out]).astype(np.float32))
    print(f"saved {len(ids_out)} tracks → data/track_mert_audio.npz")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
