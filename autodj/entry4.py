"""Короткие 4-с окна точно в точках входа B и объединение с обычными.

10-секундное окно усредняет целую фразу, поэтому mix_in/+4/+8 почти
неразличимы. Здесь для каждой точки входа считается отдельное 4-с окно;
при выборе входа ranker получает именно его.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from . import db as dbmod
from .audio import load_mono
from .embed import EMBED_SR, embed_arrays
from .windows import _save, _windows

WINDOW = 4.0


def entry_centers(b: dict) -> list[float]:
    dur = float(b.get("duration") or 0.0)
    if dur <= WINDOW:
        return []
    bar = 4 * 60.0 / max(1.0, float(b.get("bpm") or 120.0))
    mix = float(b.get("mix_in") or 0.0)
    drop = float(b.get("drop_at") or b.get("drop") or 0.0)
    raw = [mix]
    if mix > 0:
        raw += [mix + 4.0 * bar, mix + 8.0 * bar]
    if drop > mix + 2.0 * bar:
        raw.append(drop)
    out = []
    for p in raw:
        p = min(dur - WINDOW / 2, max(WINDOW / 2, p))
        if all(abs(p - q) > 0.3 for q in out):
            out.append(p)
    return out


def build(db: str | Path = "library.db", out: str | Path = "entry4.npz",
          device: str = "cuda", limit: int = 0,
          progress=None) -> dict:
    conn = dbmod.connect(db)
    rows = [dict(r) for r in conn.execute(
        "SELECT * FROM tracks WHERE error IS NULL AND kind='track' "
        "AND grid_ok=1 AND duration > 20"
    )]
    if limit:
        rows = rows[:limit]
    paths, centers, vectors = [], [], []
    for i, r in enumerate(rows, 1):
        pos = entry_centers(r)
        if not pos:
            continue
        try:
            y = load_mono(r["path"], EMBED_SR)
            chunks = _windows(y, pos, WINDOW)
            vec = embed_arrays(chunks, device=device, batch_size=4)
        except Exception as e:  # noqa: BLE001
            if progress:
                progress(f"пропуск {Path(r['path']).name}: {e}")
            continue
        paths.append(r["path"])
        centers.append(pos[:len(vec)])
        vectors.append(vec)
        if progress:
            progress(f"[{i}/{len(rows)}] {Path(r['path']).name} — входов {len(vec)}")
        if i % 20 == 0:
            _save(Path(out), paths, centers, vectors,
                  [len(c) for c in centers])
    _save(Path(out), paths, centers, vectors, [len(c) for c in centers])
    return {"tracks": len(paths), "windows": int(sum(len(c) for c in centers)),
            "path": str(out)}


def merge(base: str | Path, extra: str | Path,
          out: str | Path = "windows_fine.npz") -> dict:
    b = np.load(str(base), allow_pickle=False)
    e = np.load(str(extra), allow_pickle=False)
    groups: dict[str, tuple[list[float], list[np.ndarray]]] = {}
    for d in (b, e):
        for i, p in enumerate(d["paths"]):
            n = int(d["counts"][i])
            c, v = groups.setdefault(str(p), ([], []))
            c.extend(float(x) for x in d["centers"][i, :n])
            v.append(d["vectors"][i, :n])
    paths, centers, vectors = [], [], []
    for p, (c, vs) in groups.items():
        paths.append(p)
        centers.append(c)
        vectors.append(np.vstack(vs) if vs else np.zeros((0, 768), np.float32))
    _save(Path(out), paths, centers, vectors, [len(c) for c in centers])
    return {"tracks": len(paths), "windows": int(sum(len(c) for c in centers)),
            "path": str(out)}
