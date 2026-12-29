"""Обученный ranker следующего трека.

Logistic на признаках кандидата: BPM, Camelot, MERT (track-level audio),
energy, vocal, stems. Обучение — в `tools/train_set_ranker.py`.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from autodj.set_planner import _bpm_score, _camelot_dist, _cos


def candidate_features(a_id: str, b_id: str, index: dict,
                       mert: dict) -> np.ndarray:
    ea = index.get(a_id) or {}
    eb = index.get(b_id) or {}
    bpm_s = _bpm_score(float(ea.get("bpm") or 0),
                       float(eb.get("bpm") or 0))
    key_d = _camelot_dist(str(ea.get("camelot") or ""),
                          str(eb.get("camelot") or ""))
    m = (_cos(mert[a_id], mert[b_id])
         if a_id in mert and b_id in mert else 0.0)
    return np.array([
        bpm_s, np.exp(-key_d / 2), m,
        float(eb.get("energy") or 0),
        abs(float(eb.get("energy") or 0) - 0.6),
        float(eb.get("bpm") or 0) / 200.0,
        float(eb.get("vocal") or 0) * 10.0,
        float(eb.get("has_stems") or 0),
        float(ea.get("energy") or 0),
        float(ea.get("bpm") or 0) / 200.0,
    ], np.float32)


class SetRanker:
    def __init__(self, index: dict, mert: dict,
                 model_path="data/set_ranker.joblib"):
        self.index = index
        self.mert = mert
        self.models: list = []
        self.weights: list[float] = []
        items = (model_path if isinstance(model_path, (list, tuple))
                 else [(model_path, 1.0)])
        for item in items:
            path, weight = (item if isinstance(item, (list, tuple))
                            else (item, 1.0))
            p = Path(path)
            if not p.exists():
                continue
            try:
                from joblib import load

                self.models.append(load(p))
                self.weights.append(float(weight))
            except Exception:
                continue
        self.model = self.models[0] if self.models else None

    def scores(self, pairs) -> np.ndarray:
        """Вероятности для списка пар (a_id, b_id) за один прогон моделей."""
        pairs = list(pairs)
        if not pairs or self.model is None:
            return np.zeros(len(pairs), np.float64)
        X = np.stack([candidate_features(a, b, self.index, self.mert)
                      for a, b in pairs])
        p = np.zeros(len(pairs), np.float64)
        wsum = max(1e-9, sum(self.weights))
        for model, weight in zip(self.models, self.weights):
            p += (weight / wsum) * model.predict_proba(X)[:, 1]
        return p

    def rank(self, a_id: str, candidates: list[str],
             topk: int = 0) -> list[dict]:
        cands = [c for c in candidates if c != a_id]
        if not cands:
            return []
        if self.model is None:
            return []
        p = self.scores([(a_id, c) for c in cands])
        order = np.argsort(-p)
        out = [{"id": cands[i], "score": round(float(p[i]), 4)}
               for i in order]
        return out[:topk] if topk else out
