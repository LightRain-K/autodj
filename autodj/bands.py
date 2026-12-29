"""Низ / середина / верх и onset-плотность по треку.

Нужно, чтобы переход оценивался не только по вокалу и среднему тембру:
- бас A + бас B одновременно = гул/перегруз;
- плотный верх у обоих = резкость;
- onset-плотность показывает, где живёт грув.

Формат `bands.npz`:
  paths, hop, low, mid, high, flux, counts (padded, -1 = пусто)
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .audio import load_mono

SR = 22050
HOP = 0.5


def curves(path, sr: int = SR, hop: float = HOP) -> tuple[np.ndarray, ...]:
    y = load_mono(path, sr)
    step = max(64, int(hop * sr))
    n = y.size // step
    if n <= 0:
        return tuple(np.zeros(0, np.float32) for _ in range(4))
    win = np.hanning(step).astype(np.float32)
    frames = y[: n * step].reshape(n, step) * win[None, :]
    spec = np.abs(np.fft.rfft(frames, axis=1))          # (n, bins)
    freqs = np.fft.rfftfreq(step, 1.0 / sr)
    lo = freqs < 160.0
    mid = (freqs >= 160.0) & (freqs < 2000.0)
    hi = (freqs >= 4000.0) & (freqs < 12000.0)
    total = np.sum(spec ** 2, axis=1) + 1e-9
    low = np.sum(spec[:, lo] ** 2, axis=1) / total
    midv = np.sum(spec[:, mid] ** 2, axis=1) / total
    high = np.sum(spec[:, hi] ** 2, axis=1) / total
    flux = np.zeros(n, np.float32)
    if n > 1:
        flux[1:] = (np.sum(np.maximum(spec[1:] - spec[:-1], 0.0), axis=1)
                    / total[1:])
    return (low.astype(np.float32), midv.astype(np.float32),
            high.astype(np.float32), flux.astype(np.float32))


def _save(path: Path, paths: list[str], data: tuple[list[np.ndarray], ...],
          hop: float) -> None:
    k = max((len(c) for c in data[0]), default=0)
    arrs = []
    for series in data:
        a = np.full((len(paths), k), -1.0, np.float32)
        for i, c in enumerate(series):
            a[i, :len(c)] = c
        arrs.append(a)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(str(path), paths=np.array(paths),
                        hop=np.array([hop], np.float32),
                        low=arrs[0], mid=arrs[1], high=arrs[2],
                        flux=arrs[3],
                        counts=np.array([len(c) for c in data[0]],
                                        np.int32))


def build_index(db: str | Path = "library.db",
                out: str | Path = "bands.npz", limit: int = 0,
                force: bool = False, hop: float = HOP,
                progress=None) -> dict:
    from . import db as dbmod

    conn = dbmod.connect(db)
    rows = [dict(r) for r in conn.execute(
        "SELECT path FROM tracks WHERE error IS NULL AND kind='track' "
        "AND grid_ok=1 AND duration > 20"
    )]
    if limit:
        rows = rows[:limit]
    out = Path(out)
    paths: list[str] = []
    series: tuple[list, list, list, list] = ([], [], [], [])
    done: set[str] = set()
    if out.exists() and not force:
        try:
            idx = BandIndex(out)
            paths = list(idx.paths)
            for i in range(len(paths)):
                n = int(idx.counts[i])
                series[0].append(idx.low[i, :n])
                series[1].append(idx.mid[i, :n])
                series[2].append(idx.high[i, :n])
                series[3].append(idx.flux[i, :n])
            done = set(paths)
        except Exception:
            paths, series = [], ([], [], [], [])
    todo = [r for r in rows if r["path"] not in done]
    if progress:
        progress(f"полосы: готово {len(done)}, осталось {len(todo)}")
    for i, r in enumerate(todo, 1):
        try:
            c = curves(r["path"], hop=hop)
        except Exception as e:  # noqa: BLE001
            if progress:
                progress(f"пропуск {Path(r['path']).name}: {e}")
            continue
        paths.append(r["path"])
        for arr, val in zip(series, c):
            arr.append(val)
        if progress:
            progress(f"[{i}/{len(todo)}] {Path(r['path']).name}")
        if i % 20 == 0:
            _save(out, paths, series, hop)
    _save(out, paths, series, hop)
    return {"tracks": len(paths), "path": str(out),
            "seconds": float(sum(len(c) for c in series[0]) * hop)}


class BandIndex:
    def __init__(self, path: str | Path):
        d = np.load(str(path), allow_pickle=False)
        self.paths = [str(p) for p in d["paths"]]
        self._index = {p: i for i, p in enumerate(self.paths)}
        self._by_name = {Path(p).name: i for i, p in enumerate(self.paths)}
        self.hop = float(np.asarray(d["hop"]).reshape(-1)[0])
        self.low = np.asarray(d["low"], np.float32)
        self.mid = np.asarray(d["mid"], np.float32)
        self.high = np.asarray(d["high"], np.float32)
        self.flux = np.asarray(d["flux"], np.float32)
        self.counts = np.asarray(d["counts"], np.int32)

    def _get(self, path: str, arr: np.ndarray) -> np.ndarray | None:
        i = self._index.get(str(path))
        if i is None:
            i = self._by_name.get(Path(str(path)).name)
        if i is None:
            return None
        n = int(self.counts[i])
        return arr[i, :n] if n else None

    def mean(self, path: str, arr: np.ndarray, t0: float, t1: float) -> float:
        c = self._get(path, arr)
        if c is None or t1 <= t0:
            return 0.0
        a = max(0, int(float(t0) / self.hop))
        b = min(len(c), int(float(t1) / self.hop) + 1)
        return float(np.mean(c[a:b])) if b > a else 0.0


def features(index: BandIndex, a_path: str, b_path: str,
             point: float, start_b: float,
             a_before: float = 8.0, b_after: float = 8.0) -> dict:
    a0, a1 = max(0.0, float(point) - a_before), float(point)
    b0, b1 = float(start_b), float(start_b) + b_after
    out = {}
    for name, arr in (("bass", index.low), ("high", index.high),
                      ("flux", index.flux)):
        va = index.mean(a_path, arr, a0, a1)
        vb = index.mean(b_path, arr, b0, b1)
        out[f"{name}_a"] = va
        out[f"{name}_b"] = vb
        out[f"{name}_overlap"] = min(va, vb)
        out[f"{name}_gap"] = abs(va - vb)
    return out
