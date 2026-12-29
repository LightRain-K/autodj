"""Огибающие библиотечных треков для entry/exit prior'а -> data/library_env.npz.

Ключи — id трека из library.db (str), плюс пути для фолбэка. Мел из
`data/mels/<key>.npy` (kind='lib', 508/513 треков), вокал — из
`data/stems/lib/<id>/vocals.flac` (если есть).
"""
from __future__ import annotations

import json
import sqlite3
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from tools.build_imitation_env import (  # noqa: E402
    HOP_SEC, NAMES, _mel_bands, track_features)


def main() -> int:
    t0 = time.time()
    norm = lambda p: str(p or "").replace("\\", "/").lower()
    mel_key = {}
    for line in (ROOT / "data" / "mels_manifest.jsonl").read_text(
            encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            if r.get("kind") == "lib":
                mel_key[str(r.get("id"))] = str(r.get("key"))
    conn = sqlite3.connect(str(ROOT / "library.db"), timeout=10.0)
    conn.row_factory = sqlite3.Row
    rows = [dict(r) for r in conn.execute(
        "SELECT id, path, bpm, duration FROM tracks WHERE error IS NULL "
        "AND kind='track' AND grid_ok=1 AND bpm IS NOT NULL "
        "ORDER BY id")]
    bands = _mel_bands()
    ids, paths, chords, offsets = [], [], [], [0]
    ok = miss = 0
    for i, r in enumerate(rows, 1):
        tid = str(r["id"])
        key = mel_key.get(tid)
        if key is None or not (ROOT / "data" / "mels" / f"{key}.npy").exists():
            miss += 1
            continue
        vp = ROOT / "data" / "stems" / "lib" / tid / "vocals.flac"
        try:
            f = track_features(tid, key, bands,
                               vocal_path=vp if vp.exists() else None)
        except Exception as e:  # noqa: BLE001
            print(f"skip {tid}: {type(e).__name__}: {e}", flush=True)
            miss += 1
            continue
        ids.append(tid)
        paths.append(norm(r["path"]))
        chords.append(f)
        offsets.append(offsets[-1] + f.shape[0])
        ok += 1
        if i % 50 == 0:
            print(f"{i}/{len(rows)} tracks, frames {offsets[-1]}, "
                  f"{time.time() - t0:.0f}s", flush=True)
    feats = np.concatenate(chords, 0).astype(np.float32)
    np.savez_compressed(
        str(ROOT / "data" / "library_env.npz"),
        ids=np.array(ids), paths=np.array(paths),
        offsets=np.array(offsets, np.int32), feats=feats,
        hop=np.array([HOP_SEC], np.float32), names=np.array(NAMES))
    print(f"saved library env: {ok} tracks ({miss} missing), "
          f"feats {feats.shape}, {time.time() - t0:.0f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
