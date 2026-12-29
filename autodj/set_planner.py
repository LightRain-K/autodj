"""Set planner v1: ранжирование следующего трека.

Сигналы: BPM (half/double), Camelot, энергия/дуга, MERT-совместимость,
diversity по истории. Без обучения — веса фиксированы.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

DEFAULT_WEIGHTS = {"bpm": 0.25, "key": 0.2, "energy": 0.2,
                   "mert": 0.25, "diversity": 0.1}


def _camelot_dist(a: str, b: str) -> int:
    try:
        na, la = int(a[:-1]), a[-1]
        nb, lb = int(b[:-1]), b[-1]
    except Exception:
        return 7
    if la == lb:
        d = abs(na - nb)
        return min(d, 12 - d)
    if na == nb:
        return 1
    d = abs(na - nb)
    return min(d, 12 - d) + 1


def _bpm_score(a: float, b: float) -> float:
    if a <= 0 or b <= 0:
        return 0.0
    best = 9.0
    for f in (1.0, 2.0, 0.5):
        d = abs(np.log2((b * f) / a))
        best = min(best, d)
    return float(np.exp(-(best / 0.08) ** 2))


def _cos(a: np.ndarray, b: np.ndarray) -> float:
    a = a / (np.linalg.norm(a) + 1e-9)
    b = b / (np.linalg.norm(b) + 1e-9)
    return float(np.clip(a @ b, 0.0, 1.0))


class SetPlanner:
    def __init__(self, index_path="data/track_index.json",
                 mert_path=None,
                 weights: dict | None = None):
        self.index = json.loads(Path(index_path).read_text(encoding="utf-8"))
        self.weights = dict(DEFAULT_WEIGHTS)
        if weights:
            self.weights.update(weights)
        self.mert = {}
        if mert_path is None:
            audio = Path("data/track_mert_audio.npz")
            mert_path = audio if audio.exists() else Path(
                "data/track_mert.npz")
        p = Path(mert_path)
        if p.exists():
            z = np.load(p, allow_pickle=False)
            for tid, v in zip(z["ids"], z["vec"]):
                self.mert[str(tid)] = np.asarray(v, np.float32)

    def score(self, a_id: str, b_id: str, history: list[str] | None = None,
              arc_target: float | None = None) -> dict:
        a = self.index.get(a_id)
        b = self.index.get(b_id)
        if not a or not b:
            return {"total": -9.0}
        hist = history or []
        bpm = _bpm_score(float(a.get("bpm") or 0),
                         float(b.get("bpm") or 0))
        key = float(np.exp(-_camelot_dist(str(a.get("camelot") or ""),
                                          str(b.get("camelot") or "")) / 2))
        target = arc_target
        if target is None:
            target = 0.6
        energy = 1.0 - abs(float(b.get("energy") or 0) - float(target))
        mert = (_cos(self.mert[a_id], self.mert[b_id])
                if a_id in self.mert and b_id in self.mert else 0.0)
        div = 1.0
        if b_id in hist[-8:]:
            div -= 0.6
        if hist:
            last = self.index.get(hist[-1]) or {}
            if last.get("camelot") and last.get("camelot") == b.get("camelot"):
                div -= 0.15
            same_genre = sum(1 for t in hist[-4:]
                             if (self.index.get(t) or {}).get("genre")
                             == b.get("genre"))
            if same_genre >= 2:
                div -= 0.15
        div = float(np.clip(div, 0.0, 1.0))
        total = (self.weights["bpm"] * bpm + self.weights["key"] * key
                 + self.weights["energy"] * energy
                 + self.weights["mert"] * mert
                 + self.weights["diversity"] * div)
        return {"total": round(float(total), 4), "bpm": round(bpm, 3),
                "key": round(key, 3), "energy": round(energy, 3),
                "mert": round(mert, 3), "diversity": round(div, 3)}

    def rank(self, a_id: str, candidates: list[str],
             history: list[str] | None = None,
             arc_target: float | None = None) -> list[dict]:
        scored = [{"id": c, **self.score(a_id, c, history, arc_target)}
                  for c in candidates if c != a_id]
        keys = ("bpm", "key", "energy", "mert", "diversity")
        vals = {k: np.array([s.get(k, 0.0) for s in scored], np.float32)
                for k in keys}
        total = np.zeros(len(scored), np.float32)
        for k in keys:
            w = self.weights.get(k, 0.0)
            if w <= 0 or len(vals[k]) == 0:
                continue
            order = np.argsort(-vals[k])
            ranks = np.empty_like(order)
            ranks[order] = np.arange(len(order))
            total += w / (60.0 + ranks)
        for i, s in enumerate(scored):
            s["total"] = round(float(total[i]), 6)
        scored.sort(key=lambda x: -x["total"])
        return scored
