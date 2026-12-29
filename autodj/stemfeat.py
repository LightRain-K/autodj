"""Индекс покадровых признаков стемов библиотеки (вокал / инструментал).

Строится `tools/build_stem_feat.py` → `data/stems/lib/_feat.npz`.
Маленький и быстрый: 0.25 с окна, float16, нормировка на RMS трека.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CANDIDATES = (ROOT / "data" / "stems" / "lib" / "_feat.npz",
              Path("data/stems/lib/_feat.npz"))


class StemFeatIndex:
    def __init__(self, path: str | Path):
        d = np.load(str(path), allow_pickle=False)
        self.paths = [str(p) for p in d["paths"]]
        self.index = {p: i for i, p in enumerate(self.paths)}
        self.by_name = {Path(p).name: i for i, p in enumerate(self.paths)}
        self.hop = float(np.asarray(d["hop"]).reshape(-1)[0])
        self.voc = d["voc"]
        self.inst = d["inst"]
        self.counts = np.asarray(d["counts"])

    def get(self, path: str):
        i = self.index.get(str(path))
        if i is None:
            i = self.by_name.get(Path(str(path)).name)
        if i is None:
            return None
        n = int(self.counts[i])
        if n < 4:
            return None
        # MERT-дописанные строки — регрессия, может быть чуть ниже нуля;
        # энергетические огибающие по определению >= 0 (иначе вокальный
        # мин/макстат в anchor-cost даёт отрицательные значения)
        voc = np.maximum(self.voc[i, :n].astype(np.float32), 0.0)
        inst = np.maximum(self.inst[i, :n].astype(np.float32), 0.0)
        return (voc, inst)

    def window(self, path: str, t0: float, t1: float, n: int):
        """Возвращает (vocal, inst) на сетке из n точек или None."""
        g = self.get(path)
        if g is None:
            return None
        voc, inst = g
        a = max(0, int(round(t0 / self.hop)))
        b = min(voc.size, int(round(t1 / self.hop)))
        if b - a < 2:
            return None
        x = np.linspace(a, b - 1, n)
        xv = np.arange(voc.size)
        return (np.interp(x, xv, voc).astype(np.float32),
                np.interp(x, xv, inst).astype(np.float32))


_CACHE: dict[str, StemFeatIndex | None] = {}


def get_index() -> StemFeatIndex | None:
    for p in CANDIDATES:
        key = str(p)
        if key in _CACHE:
            idx = _CACHE[key]
            if idx is not None:
                return idx
            continue
        if p.exists():
            try:
                idx = StemFeatIndex(p)
                _CACHE[key] = idx
                return idx
            except Exception:  # noqa: BLE001
                _CACHE[key] = None
    return None
