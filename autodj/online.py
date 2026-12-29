"""Онлайн-скор: учится на каждой оценке и сразу влияет на следующий набор.

Это не глубокая сеть, а линейная модель поверх признаков перехода с
эвристикой в качестве стартового веса. Такой вариант честно обновляется
за один голос и не требует переобучения всего датасета.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

NAMES = [
    "heuristic", "bpm_rel", "key_score", "energy_delta", "fade",
    "point_rel", "next_in_rel", "duration", "a_bpm",
    "is_echo", "is_filter", "is_lowcut", "is_roll", "is_chop", "is_cut",
    "sec_breakdown", "sec_outro", "sec_high",
    "st_echo", "st_filter", "st_swap", "st_blend", "st_slam",
    "st_roll", "st_chop", "effect_count", "emb_sim",
    "filter_a_lo", "filter_a_hi", "filter_b_lo", "filter_b_hi",
    "echo_mix", "echo_feedback", "echo_lead", "fade_bars", "start_drop",
    "entry_plus4", "entry_plus8", "entry_plus16", "entry_drop", "entry_high",
    "entry_breakdown",
    "vocal_a", "vocal_b", "vocal_overlap", "vocal_gap",
    "vocal_a_peak", "vocal_b_peak",
    "reason_vocal", "reason_key", "reason_tempo", "reason_point",
    "reason_harsh", "reason_boring",
]

# масштабы, чтобы крупные секунды не задавили флаги
_SCALE = {
    "fade": 30.0, "duration": 300.0, "a_bpm": 200.0,
    "energy_delta": 0.3, "bpm_rel": 0.1, "emb_sim": 1.0,
    "fade_bars": 16.0, "echo_lead": 4.0,
    "vocal_a": 0.5, "vocal_b": 0.5, "vocal_overlap": 0.5,
    "vocal_gap": 0.5, "vocal_a_peak": 0.5, "vocal_b_peak": 0.5,
}


def vector(feats: dict) -> np.ndarray:
    x = np.zeros(len(NAMES), dtype=np.float32)
    for i, name in enumerate(NAMES):
        try:
            v = float(feats.get(name, 0.0))
        except (TypeError, ValueError):
            v = 0.0
        scale = _SCALE.get(name)
        if scale:
            v /= scale
        x[i] = v
    return x


def _logit(p: float) -> float:
    p = max(0.02, min(0.98, float(p)))
    return float(math.log(p / (1.0 - p)))


def _sigmoid(z: float) -> float:
    z = max(-20.0, min(20.0, float(z)))
    return float(1.0 / (1.0 + math.exp(-z)))


_VOCAL_INDEX = None


def _entry_prior(a: dict | None, b: dict | None, point: float | None,
                 recipe: dict | None) -> float:
    """Музыкальный приор входа B: вокал A, длина интро B, high/drop."""
    global _VOCAL_INDEX
    if not a or not b or point is None or not recipe:
        return 0.0
    entry = str(recipe.get("entry") or "mix_in")
    if entry not in ("mix_in", "mix_in+4", "mix_in+8", "mix_in+16",
                     "drop"):
        return 0.0
    try:
        bar = 4 * 60.0 / max(1.0, float(b.get("bpm") or 120.0))
    except (TypeError, ValueError):
        bar = 2.0
    mix_in = float(b.get("mix_in") or 0.0)
    drop = float(b.get("drop_at") or 0.0)
    try:
        sections = json.loads(b.get("sections_json") or "[]")
    except Exception:
        sections = []
    high = next((float(s.get("start") or 0.0) for s in sections
                 if str(s.get("label") or "") == "high"), 0.0)
    gap = (high if high > 0.0 else drop) - mix_in

    a_vocal = 0.0
    if _VOCAL_INDEX is None:
        try:
            from .vocals import VocalIndex

            _VOCAL_INDEX = VocalIndex("vocals.npz")
        except Exception:
            _VOCAL_INDEX = False
    if _VOCAL_INDEX:
        try:
            a_vocal = _VOCAL_INDEX.mean(
                str(a.get("path") or ""), float(point) - 8.0, float(point))
        except Exception:
            a_vocal = 0.0

    if gap > 8.0 * bar or a_vocal > 0.50:
        preferred = "mix_in+4"
    else:
        preferred = "mix_in+8"
    if entry == preferred:
        return 0.10
    if entry == "mix_in":
        return -0.04
    return -0.02


class OnlineScorer:
    def __init__(self, path: str | Path = "online_model.json",
                 lr: float = 0.05):
        self.path = Path(path)
        self.lr = float(lr)
        self.w = np.zeros(len(NAMES), dtype=np.float32)
        self.b = 0.0
        self.updates = 0
        self.ranker = None
        self._ranker_failed = False
        self._ranker_errors = 0
        self.w[0] = 1.0          # стартуем с эвристики
        try:
            self.w[NAMES.index("emb_sim")] = 0.40
        except ValueError:
            pass
        self.load()

    def attach_ranker(self, ranker) -> None:
        """Большая модель: окна A/B + рецепт. Линейка остаётся поправкой."""
        self.ranker = ranker
        self._ranker_failed = False
        self._ranker_errors = 0

    def _ranker_score(self, a, b, point, recipe, feats) -> float | None:
        if self.ranker is None or self._ranker_failed:
            return None
        if a is None or b is None or point is None:
            return None
        try:
            return self.ranker.score(a, b, float(point), recipe or {}, feats)
        except Exception:  # noqa: BLE001
            self._ranker_errors += 1
            if self._ranker_errors >= 5:
                self._ranker_failed = True
            return None

    def load(self) -> None:
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            names = data.get("features") or []
            weights = data.get("weights") or []
            if names and weights:
                w = np.zeros(len(NAMES), dtype=np.float32)
                for name, value in zip(names, weights):
                    if name in NAMES:
                        w[NAMES.index(name)] = float(value)
                self.w = w
            else:
                w = np.array(weights, dtype=np.float32)
                if w.size == len(NAMES):
                    self.w = w
            self.b = float(data.get("bias", 0.0))
            self.updates = int(data.get("updates", 0))
        except Exception:
            pass

    def save(self) -> None:
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(json.dumps({
                "features": NAMES,
                "weights": [float(v) for v in self.w],
                "bias": float(self.b),
                "updates": int(self.updates),
            }, ensure_ascii=False, indent=2), encoding="utf-8")
        except Exception:
            pass

    def raw(self, feats: dict) -> float:
        return float(np.dot(self.w, vector(feats)) + self.b)

    def score(self, feats: dict) -> float:
        z = self.raw(feats)
        z = max(-20.0, min(20.0, z))
        return float(1.0 / (1.0 + np.exp(-z)))

    def display(self, feats: dict) -> float:
        """Человеческая шкала: модель и ранжирование те же, но проценты
        не прилипают к 45–50 на каждом спорном примере."""
        z = self.raw(feats) + 1.05
        z = max(-20.0, min(20.0, z))
        return float(1.0 / (1.0 + np.exp(-z)))

    def scores(self, feats: dict, a: dict | None = None,
               b: dict | None = None, point: float | None = None,
               recipe: dict | None = None) -> dict:
        """Все скора сразу: линейка, ranker, итог и показ — без двойного счёта."""
        base = self.score(feats)
        r = self._ranker_score(a, b, point, recipe, feats)
        prior = _entry_prior(a, b, point, recipe)
        if r is None:
            return {"linear": base, "ranker": None,
                    "score": _sigmoid(_logit(base) + prior),
                    "display": _sigmoid(_logit(self.display(feats)) + prior)}
        score = _sigmoid(0.45 * _logit(base) + 0.55 * _logit(r) + prior)
        display = _sigmoid(0.45 * _logit(self.display(feats))
                           + 0.55 * _logit(r) + 0.55 + prior)
        return {"linear": base, "ranker": r, "score": score,
                "display": display}

    def score_pair(self, feats: dict, a: dict | None = None,
                   b: dict | None = None, point: float | None = None,
                   recipe: dict | None = None) -> float:
        """Итоговый скор пары: ranker (звук) + линейка (быстрая поправка)."""
        return self.scores(feats, a, b, point, recipe)["score"]

    def display_pair(self, feats: dict, a: dict | None = None,
                     b: dict | None = None, point: float | None = None,
                     recipe: dict | None = None) -> float:
        return self.scores(feats, a, b, point, recipe)["display"]

    def update(self, feats: dict, y: int) -> None:
        x = vector(feats)
        pred = self.score(feats)
        err = float(y) - pred
        self.w += self.lr * err * x
        self.b += self.lr * err
        self.w = np.clip(self.w, -2.0, 2.0)
        self.b = float(max(-1.0, min(1.0, self.b)))
        self.updates += 1
        self.save()
