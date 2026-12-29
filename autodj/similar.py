"""Похожие треки и секционная совместимость на эмбеддингах enc_v3.

Данные: `data/enc/library_emb.npz` (`vec3` — трек, `sec3` — секции 38.15 с,
`ids` — id из library.db). Ничего не считает по аудио: косинусы по готовым
векторам, поэтому работает мгновенно и в GUI-потоке.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CANDIDATES = (ROOT / "data" / "enc" / "library_emb.npz",
              Path("data/enc/library_emb.npz"))


def _norm(x: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(x, axis=-1, keepdims=True)
    return x / np.maximum(n, 1e-9)


class SimilarIndex:
    def __init__(self, path: str | Path):
        z = np.load(str(path), allow_pickle=False)
        self.ids = [str(x) for x in z["ids"]]
        self.paths = [str(x) for x in z["paths"]]
        self.vec = _norm(np.asarray(z["vec3"], np.float32))
        self.by_id = {tid: i for i, tid in enumerate(self.ids)}
        self.by_name = {}
        for i, p in enumerate(self.paths):
            self.by_name[Path(p).name.lower()] = i
        self.sec = _norm(np.asarray(z["sec3"], np.float32))
        self.sec_key = np.asarray(z["sec_key"], np.int64)
        self.sec_t = np.asarray(z["sec_t"], np.float64)
        self._sections: dict[int, np.ndarray] = {}
        for i in range(len(self.ids)):
            self._sections[i] = np.flatnonzero(self.sec_key == i)

    def track_row(self, track: dict | str | int | None) -> int | None:
        if track is None:
            return None
        if isinstance(track, dict):
            tid = track.get("id")
            if tid is not None and str(tid) in self.by_id:
                return self.by_id[str(tid)]
            name = Path(str(track.get("path") or "")).name.lower()
            return self.by_name.get(name)
        s = str(track)
        if s in self.by_id:
            return self.by_id[s]
        return self.by_name.get(Path(s).name.lower())

    def _section_pair(self, ia: int, ib: int) -> float:
        """аутро A ↔ интро B: максимальный косинус последних/первых секций."""
        sa = self._sections.get(ia)
        sb = self._sections.get(ib)
        if sa is None or sb is None or len(sa) == 0 or len(sb) == 0:
            return 0.0
        outro = sa[-2:]
        intro = sb[:2]
        sim = self.sec[outro] @ self.sec[intro].T
        return float(sim.max()) if sim.size else 0.0

    def similar(self, track: dict | str | int, k: int = 40,
                section: bool = False) -> list[dict]:
        i = self.track_row(track)
        if i is None:
            return []
        sim = self.vec @ self.vec[i]
        order = np.argsort(-sim)
        out = []
        for j in order:
            if int(j) == i or len(out) >= k * 3:
                continue
            rec = {"id": self.ids[int(j)], "sim": float(sim[int(j)]),
                   "path": self.paths[int(j)]}
            out.append(rec)
        if section:
            for r in out:
                j = self.by_id[r["id"]]
                r["sec"] = self._section_pair(i, j)
                # 70% тембр трека + 30% совместимость аутро/интро
                r["score"] = 0.7 * r["sim"] + 0.3 * r["sec"]
            out.sort(key=lambda r: -r["score"])
        else:
            for r in out:
                r["score"] = r["sim"]
        return out[:k]


_CACHE: dict[str, SimilarIndex | None] = {}


def get_index() -> SimilarIndex | None:
    for p in CANDIDATES:
        key = str(p)
        if key in _CACHE:
            idx = _CACHE[key]
            if idx is not None:
                return idx
            continue
        if p.exists():
            try:
                idx = SimilarIndex(p)
                _CACHE[key] = idx
                return idx
            except Exception:  # noqa: BLE001
                _CACHE[key] = None
    return None
