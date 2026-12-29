"""Вокальная активность трека: demucs один раз, сохраняем только кривую.

Стемы на диск не пишем — это гигабайты. Нужен один признак: сколько вокала
звучит в конкретную секунду. По нему считаем `vocal_overlap` для перехода:
вокал A поверх вокала B — главная причина «плохо».

Формат `vocals.npz`:
  paths   (N,)
  hop     скаляр, шаг кривой в секундах
  ratios  (N, K)  вокал / микс по энергии, 0..~1, -1 = пусто
  counts  (N,)
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .stems import DEMUCS_SR, load_stereo, separate_array

HOP = 0.5


def vocal_curve(path, device: str = "cuda",
                hop: float = HOP) -> np.ndarray:
    """Кривая «доля вокала» по времени; шаг `hop` секунд."""
    y = load_stereo(path, DEMUCS_SR)
    parts = separate_array(y, device=device)
    voc = parts.get("vocals")
    if voc is None:
        raise ValueError("demucs не вернул вокал")
    step = max(1, int(hop * DEMUCS_SR))
    n = min(voc.shape[0], y.shape[0]) // step
    if n <= 0:
        return np.zeros(0, dtype=np.float32)
    mv = voc[: n * step].mean(axis=1).reshape(n, step)
    mm = y[: n * step].mean(axis=1).reshape(n, step)
    rv = np.sqrt(np.mean(mv ** 2, axis=1))
    rm = np.sqrt(np.mean(mm ** 2, axis=1))
    ratio = rv / (rm + 1e-6)
    return np.clip(ratio, 0.0, 2.0).astype(np.float32)


def _save(path: Path, paths: list[str], ratios: list[np.ndarray],
          hop: float) -> None:
    k = max((len(r) for r in ratios), default=0)
    arr = np.full((len(paths), k), -1.0, np.float32)
    for i, r in enumerate(ratios):
        arr[i, : len(r)] = r
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(str(path), paths=np.array(paths),
                        hop=np.array([hop], np.float32),
                        ratios=arr,
                        counts=np.array([len(r) for r in ratios], np.int32))


def build_index(db_path: str | Path, out: str | Path,
                device: str = "cuda", limit: int = 0,
                force: bool = False, hop: float = HOP,
                progress=None) -> dict:
    from . import db as dbmod

    conn = dbmod.connect(db_path)
    rows = [dict(r) for r in conn.execute(
        "SELECT path FROM tracks WHERE error IS NULL AND kind='track' "
        "AND grid_ok=1 AND duration > 20"
    )]
    if limit:
        rows = rows[:limit]

    out = Path(out)
    paths: list[str] = []
    ratios: list[np.ndarray] = []
    done: set[str] = set()
    if out.exists() and not force:
        try:
            idx = VocalIndex(out)
            paths = list(idx.paths)
            ratios = [idx.ratios[i, : idx.counts[i]] for i in range(len(paths))]
            done = set(paths)
        except Exception:
            paths, ratios = [], []

    todo = [r for r in rows if r["path"] not in done]
    if progress:
        progress(f"вокал: готово {len(done)}, осталось {len(todo)}")
    for i, r in enumerate(todo, 1):
        try:
            curve = vocal_curve(r["path"], device=device, hop=hop)
        except Exception as e:  # noqa: BLE001
            if progress:
                progress(f"пропуск {Path(r['path']).name}: "
                         f"{type(e).__name__}: {e}")
            continue
        paths.append(r["path"])
        ratios.append(curve)
        if progress:
            progress(f"[{i}/{len(todo)}] {Path(r['path']).name} — "
                     f"{(len(curve) * hop):.0f} с кривой")
        if i % 10 == 0:
            _save(out, paths, ratios, hop)

    _save(out, paths, ratios, hop)
    return {"tracks": len(paths), "hop": hop,
            "seconds": float(sum(len(r) for r in ratios) * hop),
            "path": str(out)}


class VocalIndex:
    def __init__(self, path: str | Path):
        d = np.load(str(path), allow_pickle=False)
        self.paths = [str(p) for p in d["paths"]]
        self._index = {p: i for i, p in enumerate(self.paths)}
        self._by_name = {Path(p).name: i for i, p in enumerate(self.paths)}
        self.hop = float(np.asarray(d["hop"]).reshape(-1)[0])
        self.ratios = np.asarray(d["ratios"], dtype=np.float32)
        self.counts = np.asarray(d["counts"], dtype=np.int32)

    def get(self, path: str) -> np.ndarray | None:
        i = self._index.get(str(path))
        if i is None:
            i = self._by_name.get(Path(str(path)).name)
        if i is None:
            return None
        n = int(self.counts[i])
        return self.ratios[i, :n] if n else None

    def level(self, path: str, t: float) -> float:
        curve = self.get(path)
        if curve is None:
            return 0.0
        i = int(round(float(t) / self.hop))
        if i < 0 or i >= len(curve):
            return 0.0
        return float(curve[i])

    def mean(self, path: str, t0: float, t1: float) -> float:
        curve = self.get(path)
        if curve is None or t1 <= t0:
            return 0.0
        a = max(0, int(float(t0) / self.hop))
        b = min(len(curve), int(float(t1) / self.hop) + 1)
        if b <= a:
            return 0.0
        return float(np.mean(curve[a:b]))

    def peak(self, path: str, t0: float, t1: float,
             q: float = 90.0) -> float:
        curve = self.get(path)
        if curve is None or t1 <= t0:
            return 0.0
        a = max(0, int(float(t0) / self.hop))
        b = min(len(curve), int(float(t1) / self.hop) + 1)
        if b <= a:
            return 0.0
        return float(np.percentile(curve[a:b], q))


def features(index: VocalIndex, a_path: str, b_path: str,
             point: float, start_b: float,
             a_before: float = 8.0, b_after: float = 10.0) -> dict:
    """Признаки вокала вокруг точки ухода A и входа B."""
    a0, a1 = max(0.0, float(point) - a_before), float(point)
    b0, b1 = float(start_b), float(start_b) + b_after
    a_mean = index.mean(a_path, a0, a1)
    b_mean = index.mean(b_path, b0, b1)
    a_peak = index.peak(a_path, a0, a1)
    b_peak = index.peak(b_path, b0, b1)
    return {
        "vocal_a": a_mean,
        "vocal_b": b_mean,
        "vocal_overlap": min(a_mean, b_mean),
        "vocal_gap": abs(a_mean - b_mean),
        "vocal_a_peak": a_peak,
        "vocal_b_peak": b_peak,
    }
