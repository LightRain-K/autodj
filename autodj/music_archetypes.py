"""MERT-архетипы звучания библиотеки (`data/music_archetypes.json`).

Fused-вектор = MERT (жанр/тембр/ритм) + CLAP (звучание) + числовые признаки
звука. Кластеры подписаны по профилю (BPM/энергия/вокал/танцевальность/роль/
темы); используются для описания вайба трека, поиска похожих по звучанию и
разнообразия в планировщике.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
META_PATH = ROOT / "data" / "music_archetypes.json"
NPZ_PATH = ROOT / "data" / "track_archetypes.npz"


def norm_key(x) -> str:
    p = x.get("path") if isinstance(x, dict) else x
    return str(p or "").replace("\\", "/").lower()


class ArchetypeIndex:
    def __init__(self, meta_path: Path | str = META_PATH,
                 npz_path: Path | str = NPZ_PATH):
        self.meta: dict = {}
        self.clusters: dict[int, dict] = {}
        self.keys: list[str] = []
        self.pos: dict[str, int] = {}
        self.cluster = np.zeros(0, np.int32)
        self.vec = np.zeros((0, 0), np.float32)
        try:
            self.meta = json.loads(Path(meta_path).read_text(encoding="utf-8"))
            for c in self.meta.get("clusters") or []:
                self.clusters[int(c["id"])] = c
        except Exception:  # noqa: BLE001
            self.meta = {}
        try:
            z = np.load(str(npz_path), allow_pickle=False)
            self.keys = [norm_key(k) for k in z["keys"]]
            self.pos = {k: i for i, k in enumerate(self.keys)}
            self.cluster = np.asarray(z["cluster"], np.int32)
            self.vec = np.asarray(z["vec"], np.float32)
        except Exception:  # noqa: BLE001
            self.keys = []

    def available(self) -> bool:
        return bool(self.keys and self.clusters)

    def index_of(self, row) -> int | None:
        return self.pos.get(norm_key(row))

    def info(self, row) -> dict | None:
        i = self.index_of(row)
        if i is None:
            return None
        cid = int(self.cluster[i])
        c = self.clusters.get(cid)
        if not c:
            return None
        return {"id": cid, "name": c.get("name") or f"архетип {cid}",
                "profile": c.get("profile") or {},
                "size": c.get("size")}

    def name(self, row) -> str:
        info = self.info(row)
        return str(info["name"]) if info else ""

    def similar(self, row, n: int = 8, exclude: set[str] | None = None
                ) -> list[tuple[str, float]]:
        i = self.index_of(row)
        if i is None or self.vec.shape[0] == 0:
            return []
        ex = {norm_key(x) for x in (exclude or set())}
        q = self.vec[i]
        sims = self.vec @ q
        order = np.argsort(-sims)
        out = []
        for j in order:
            if int(j) == i:
                continue
            k = self.keys[int(j)]
            if k in ex:
                continue
            out.append((k, round(float(sims[int(j)]), 4)))
            if len(out) >= int(n):
                break
        return out

    def similarity(self, row_a, row_b) -> float | None:
        ia, ib = self.index_of(row_a), self.index_of(row_b)
        if ia is None or ib is None:
            return None
        return float(self.vec[ia] @ self.vec[ib])


_CACHE: dict = {"mtime": None, "index": None}


def get_archetype_index(force: bool = False) -> ArchetypeIndex | None:
    try:
        mt = (META_PATH.stat().st_mtime if META_PATH.exists() else 0.0,
              NPZ_PATH.stat().st_mtime if NPZ_PATH.exists() else 0.0)
    except OSError:
        mt = (0.0, 0.0)
    if not force and _CACHE.get("index") is not None and _CACHE.get("mtime") == mt:
        return _CACHE["index"]
    idx = ArchetypeIndex()
    _CACHE["index"] = idx if idx.available() else None
    _CACHE["mtime"] = mt
    return _CACHE["index"]
