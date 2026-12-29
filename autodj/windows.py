"""Оконные MERT-эмбеддинги: не «средний трек», а музыка вокруг перехода.

Средний вектор трека теряет главное: что звучит в конкретные 10 секунд.
Здесь для каждого трека считается набор окон по 10 с в музыкальных якорях
(mix_in, дроп, mix_out, середина) плюс равномерная сетка. Ranker потом берёт
окна рядом с точкой ухода A и точкой входа B — и слышит вокал, брейк, дроп.

Формат `windows.npz`:
  paths    (N,)       абсолютные пути
  centers  (N, K)     центры окон в секундах, -1 = пусто
  vectors  (N, K, D)  нормированные MERT-векторы
  counts   (N,)       сколько окон реально посчитано
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np

from .audio import load_mono
from .embed import EMBED_SR, embed_arrays

WINDOW_SECONDS = 10.0


def positions_for(meta: dict, window: float = WINDOW_SECONDS,
                  uniform: int = 16) -> list[float]:
    """Центры окон: якоря трека + равномерная сетка, без дублей."""
    dur = float(meta.get("duration") or 0.0)
    if dur <= 1.0:
        return []
    half = window / 2.0
    if dur <= window:
        return [dur / 2.0]
    lo, hi = half, dur - half

    raw: list[float] = []
    for key in ("mix_in", "drop_at", "mix_out"):
        try:
            v = float(meta.get(key) or 0.0)
        except (TypeError, ValueError):
            v = 0.0
        if v > 0.0:
            raw.append(min(hi, max(lo, v)))

    # отдельные окна под варианты входа B: mix_in, +4, +8 такта
    try:
        bpm = float(meta.get("bpm") or 120.0)
        bar = 4 * 60.0 / max(1.0, bpm)
        mix = float(meta.get("mix_in") or 0.0)
        if mix > 0.0:
            for bars in (4, 8):
                p = mix + bars * bar
                if p < dur - 1.0:
                    raw.append(min(hi, max(lo, p)))
    except (TypeError, ValueError):
        pass

    anchors: list[float] = []
    for p in sorted(raw):
        c = round(p, 2)
        if not anchors or c - anchors[-1] >= window * 0.55:
            anchors.append(c)

    out = list(anchors)
    for i in range(max(1, uniform)):
        c = round(min(hi, max(lo, (i + 0.5) / max(1, uniform) * dur)), 2)
        if all(abs(c - a) >= window * 0.55 for a in out):
            out.append(c)
    mid = round(min(hi, max(lo, dur / 2.0)), 2)
    if all(abs(mid - a) >= window * 0.55 for a in out):
        out.append(mid)
    return sorted(out)


def _windows(y: np.ndarray, centers: list[float],
             window: float) -> list[np.ndarray]:
    half = window / 2.0
    n = int(window * EMBED_SR)
    out = []
    for c in centers:
        a = max(0, int((c - half) * EMBED_SR))
        b = min(y.size, int((c + half) * EMBED_SR))
        seg = y[a:b] if b > a else np.zeros(0, dtype=np.float32)
        if seg.size < n:
            seg = np.pad(seg, (0, n - seg.size))
        elif seg.size > n:
            seg = seg[:n]
        out.append(seg)
    return out


class WindowIndex:
    """Быстрый доступ к оконным векторам по пути трека."""

    def __init__(self, path: str | Path):
        d = np.load(str(path), allow_pickle=False)
        self.paths = [str(p) for p in d["paths"]]
        self._index = {p: i for i, p in enumerate(self.paths)}
        self._by_name = {Path(p).name: i for i, p in enumerate(self.paths)}
        self.centers = np.asarray(d["centers"], dtype=np.float32)
        self.vectors = np.asarray(d["vectors"], dtype=np.float32)
        self.counts = np.asarray(d["counts"], dtype=np.int32)

    def get(self, path: str) -> tuple[np.ndarray, np.ndarray] | None:
        key = str(path)
        i = self._index.get(key)
        if i is None:
            i = self._index.get(key.replace("\\", "/"))
        if i is None:
            i = self._by_name.get(Path(key).name)
        if i is None:
            return None
        n = int(self.counts[i])
        if n <= 0:
            return None
        return self.centers[i, :n], self.vectors[i, :n]

    def select(self, path: str, center: float, k: int = 3,
               prefer: str = "") -> tuple[np.ndarray, np.ndarray]:
        """k ближайших к `center` окон и маска (False = окна нет)."""
        got = self.get(path)
        if got is None:
            return np.zeros((k, 1), np.float32), np.zeros(k, bool)
        centers, vectors = got
        delta = centers - float(center)
        dist = np.abs(delta)
        if prefer == "before":
            dist = dist + np.where(delta > 0, 5.0, 0.0)
        elif prefer == "after":
            dist = dist + np.where(delta < 0, 5.0, 0.0)
        order = np.argsort(dist)[:k]
        vecs = vectors[order]
        mask = np.ones(len(order), dtype=bool)
        if len(order) < k:
            pad = np.repeat(vecs[-1:], k - len(order), axis=0)
            vecs = np.vstack([vecs, pad])
            mask = np.concatenate([mask, np.zeros(k - len(order), bool)])
        return vecs.astype(np.float32), mask

    def tokens(self, a_path: str, b_path: str, point: float,
               start_b: float, k: int = 3) -> tuple[np.ndarray, np.ndarray,
                                                     np.ndarray]:
        """Токены пары: k окон A вокруг точки, k окон B вокруг входа."""
        ga, gb = self.get(a_path), self.get(b_path)
        if ga is None or gb is None:
            dim = 0
            if ga is not None:
                dim = ga[1].shape[1]
            elif gb is not None:
                dim = gb[1].shape[1]
            sides = np.concatenate([np.zeros(k, np.int64), np.ones(k, np.int64)])
            return (np.zeros((2 * k, dim), np.float32), sides,
                    np.zeros(2 * k, bool))
        va, ma = self.select(a_path, point, k, prefer="before")
        vb, mb = self.select(b_path, start_b, k, prefer="after")
        dim = min(va.shape[1], vb.shape[1])
        va, vb = va[:, :dim], vb[:, :dim]
        vecs = np.vstack([va, vb])
        sides = np.concatenate([np.zeros(len(va), np.int64),
                                np.ones(len(vb), np.int64)])
        mask = np.concatenate([ma, mb])
        return vecs, sides, mask


def _save(path: Path, paths: list[str], centers: list[list[float]],
          vectors: list[np.ndarray], counts: list[int]) -> None:
    k = max((len(c) for c in centers), default=0)
    dim = next((v.shape[1] for v in vectors if v.ndim == 2 and v.size), 0)
    c_arr = np.full((len(paths), k), -1.0, np.float32)
    v_arr = np.zeros((len(paths), k, dim), np.float32)
    cnt = np.zeros(len(paths), np.int32)
    for i, (c, v) in enumerate(zip(centers, vectors)):
        n = min(len(c), len(v))
        c_arr[i, :n] = c[:n]
        v_arr[i, :n] = v[:n]
        cnt[i] = n
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(str(path), paths=np.array(paths), centers=c_arr,
                        vectors=v_arr, counts=cnt)


def build_index(db_path: str | Path, out: str | Path,
                window: float = WINDOW_SECONDS, uniform: int = 16,
                device: str = "cuda", limit: int = 0,
                force: bool = False, batch_size: int = 8,
                progress=None) -> dict:
    """Считает окна для всех треков базы. Умеет продолжать с места обрыва."""
    from . import db as dbmod

    conn = dbmod.connect(db_path)
    rows = [dict(r) for r in conn.execute(
        "SELECT path, duration, mix_in, drop_at, mix_out FROM tracks "
        "WHERE error IS NULL AND kind='track' AND grid_ok=1 "
        "AND duration > 20"
    )]
    if limit:
        rows = rows[:limit]

    out = Path(out)
    paths: list[str] = []
    centers: list[list[float]] = []
    vectors: list[np.ndarray] = []
    counts: list[int] = []
    done: set[str] = set()
    if out.exists() and not force:
        try:
            idx = WindowIndex(out)
            paths = list(idx.paths)
            for i, p in enumerate(paths):
                n = int(idx.counts[i])
                centers.append([float(x) for x in idx.centers[i, :n]])
                vectors.append(idx.vectors[i, :n])
                counts.append(n)
            done = set(paths)
        except Exception:
            paths, centers, vectors, counts = [], [], [], []

    todo = [r for r in rows if r["path"] not in done]
    skip = [s for s in os.environ.get("AUTODJ_SKIP", "").split(";") if s]
    if skip:
        todo = [r for r in todo if not any(s in r["path"] for s in skip)]
    if progress:
        progress(f"оконных эмбеддингов: готово {len(done)}, осталось {len(todo)}")
    for i, r in enumerate(todo, 1):
        path = r["path"]
        pos = positions_for(r, window=window, uniform=uniform)
        if not pos:
            continue
        try:
            y = load_mono(path, EMBED_SR)
            chunks = _windows(y, pos, window)
            if not chunks:
                continue
            vec = embed_arrays(chunks, device=device, batch_size=batch_size)
        except Exception as e:  # noqa: BLE001
            if progress:
                progress(f"пропуск {Path(path).name}: {type(e).__name__}: {e}")
            continue
        paths.append(path)
        centers.append([float(p) for p in pos[:len(vec)]])
        vectors.append(vec)
        counts.append(len(vec))
        if progress:
            progress(f"[{i}/{len(todo)}] {Path(path).name} — окон {len(vec)}")
        if i % 20 == 0:
            _save(out, paths, centers, vectors, counts)

    _save(out, paths, centers, vectors, counts)
    return {"tracks": len(paths), "windows": int(sum(counts)),
            "dim": int(vectors[0].shape[1]) if vectors else 0, "path": str(out)}
