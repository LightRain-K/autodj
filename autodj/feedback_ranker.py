"""Preference-ранкер переходов по 👍/👎 пользователя (`feedback`).

Учится на чистых `compare`-группах (один 👍 и ≥1 👎 в одной паре треков):
берём разницу признаков winner−loser и учим логистическую модель
(`fit_intercept=False`, симметричные пары d / −d). В отличие от pointwise
классификации, модель оптимизирует именно *ранжирование вариантов* для
одной пары (рецепт и/или точка), а не среднюю вероятность лайка по датасету.

Модуль общий для обучения (`tools/train_feedback_ranker.py`) и приложения
(`candidates.py`): `enrich()` + `FeedbackRanker.score()` дают одинаковый
вектор признаков в обоих местах.

Артефакт: `data/feedback_ranker.json` (веса, mean/scale, порядок фич).
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CANDIDATES = (ROOT / "data" / "feedback_ranker.json",
              Path("data/feedback_ranker.json"))

# 52 признака `autodj.dataset.features` (рецепт + пара + вокал по vocals.npz)
BASE_FEATURES = [
    "a_bpm", "bpm_rel", "duration", "echo_feedback", "echo_lead", "echo_mix",
    "effect_count", "energy_delta", "entry_breakdown", "entry_drop",
    "entry_high", "entry_plus16", "entry_plus4", "entry_plus8", "fade",
    "fade_bars", "filter_a_hi", "filter_a_lo", "filter_b_hi", "filter_b_lo",
    "is_chop", "is_cut", "is_echo", "is_filter", "is_lowcut", "is_roll",
    "key_score", "next_in_rel", "point_rel", "reason_boring",
    "reason_harsh", "reason_key", "reason_point", "reason_tempo",
    "reason_vocal", "sec_breakdown", "sec_high", "sec_outro", "st_blend",
    "st_chop", "st_echo", "st_filter", "st_roll", "st_slam", "st_swap",
    "start_drop", "vocal_a", "vocal_a_peak", "vocal_b", "vocal_b_peak",
    "vocal_gap", "vocal_overlap",
]

# покадровые стем-фичи (vocals / instrumental, 0.25 с) вокруг стыка
STEM_FEATURES = [
    "stem_voc_a", "stem_inst_a", "stem_voc_a_max",
    "stem_voc_b", "stem_inst_b", "stem_voc_b_max",
    "stem_voc_overlap", "stem_voc_gap", "has_stem",
]

# контекст трека B: длина интро до дропа и наличие дропа
EXTRA_FEATURES = ["b_gap_bars", "has_drop"]

FEATURES = BASE_FEATURES + STEM_FEATURES + EXTRA_FEATURES


def _clip(feats: dict, name: str) -> float:
    try:
        v = float(feats.get(name, 0.0) or 0.0)
    except (TypeError, ValueError):
        v = 0.0
    if not math.isfinite(v):
        v = 0.0
    return v


def vector(feats: dict) -> np.ndarray:
    """Признаки в фиксированном порядке `FEATURES` (float32)."""
    return np.array([_clip(feats, n) for n in FEATURES], np.float32)


def _stem_at(sf, path: str, t0: float, t1: float):
    if sf is None:
        return None
    try:
        i = sf.index.get(str(path))
        if i is None:
            i = sf.by_name.get(Path(str(path)).name)
        if i is None:
            i = sf.by_name.get(str(path).split("\\")[-1].split("/")[-1])
        if i is None:
            return None
        n = int(sf.counts[i])
        if n < 4:
            return None
        voc = np.maximum(sf.voc[i, :n].astype(np.float32), 0.0)
        inst = np.maximum(sf.inst[i, :n].astype(np.float32), 0.0)
        a = max(0, int(round(float(t0) / sf.hop)))
        b = min(voc.size, int(round(float(t1) / sf.hop)))
        if b <= a:
            b = min(voc.size, a + 2)
        return (float(voc[a:b].mean()), float(inst[a:b].mean()),
                float(voc[a:b].max()))
    except Exception:  # noqa: BLE001
        return None


def gap_features(b_bpm: float, b_mix_in: float, b_drop: float) -> dict:
    try:
        bar_b = 4.0 * 60.0 / max(1.0, float(b_bpm or 120.0))
        b_mix_in = float(b_mix_in or 0.0)
        b_drop = float(b_drop or 0.0)
        has_drop = 1.0 if b_drop > 0.0 else 0.0
        gap = max(0.0, (b_drop - b_mix_in) / bar_b) if has_drop else 0.0
        return {"b_gap_bars": float(gap), "has_drop": has_drop}
    except (TypeError, ValueError):
        return {"b_gap_bars": 0.0, "has_drop": 0.0}


def enrich(feats: dict, a_path: str, b_path: str, point: float,
           start_b: float, b_bpm: float = 120.0, b_mix_in: float = 0.0,
           b_drop: float = 0.0, stem_index=None) -> dict:
    """Дополняет `dataset.features` стем-фичами и интро-гепом B."""
    out = {k: _clip(feats, k) for k in BASE_FEATURES}
    out.update(gap_features(b_bpm, b_mix_in, b_drop))
    sf = stem_index
    if sf is None:
        try:
            from .stemfeat import get_index

            sf = get_index()
        except Exception:  # noqa: BLE001
            sf = None
    pt = float(point or 0.0)
    sb = float(start_b or 0.0)
    sa = _stem_at(sf, a_path, pt - 8.0, pt)
    sb_ = _stem_at(sf, b_path, sb, sb + 10.0)
    if sa and sb_:
        out["stem_voc_a"], out["stem_inst_a"], out["stem_voc_a_max"] = sa
        out["stem_voc_b"], out["stem_inst_b"], out["stem_voc_b_max"] = sb_
        out["stem_voc_overlap"] = min(sa[0], sb_[0])
        out["stem_voc_gap"] = abs(sa[0] - sb_[0])
        out["has_stem"] = 1.0
    else:
        for k in STEM_FEATURES:
            out[k] = 0.0
    # оставляем только признаки модели (порядок задаёт FEATURES)
    return {k: out.get(k, 0.0) for k in FEATURES}


class FeedbackRanker:
    """Линейный pairwise-ранкер: z = ((x − mean) / scale) · coef."""

    def __init__(self, mean, scale, coef, features=None, meta=None):
        self.mean = np.asarray(mean, np.float32)
        self.scale = np.asarray(scale, np.float32)
        self.coef = np.asarray(coef, np.float32)
        self.features = list(features or FEATURES)
        self.meta = dict(meta or {})

    @classmethod
    def load(cls, path: str | Path) -> "FeedbackRanker":
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(d["mean"], d["scale"], d["coef"],
                   features=d.get("features"), meta=d.get("meta"))

    def raw(self, feats: dict) -> float:
        if self.features == FEATURES:
            x = vector(feats)
        else:
            x = np.array([_clip(feats, n) for n in self.features], np.float32)
        z = (x - self.mean) / (self.scale + 1e-9)
        return float(np.dot(z, self.coef))

    def score(self, feats: dict) -> float:
        z = max(-20.0, min(20.0, self.raw(feats)))
        return float(1.0 / (1.0 + math.exp(-z)))

    def score_many(self, rows_feats: list[dict]) -> np.ndarray:
        return np.array([self.score(f) for f in rows_feats], np.float32)


_CACHE: dict[str, FeedbackRanker | None] = {}


def get_ranker() -> FeedbackRanker | None:
    for p in CANDIDATES:
        key = str(p)
        if key in _CACHE:
            r = _CACHE[key]
            if r is not None:
                return r
            continue
        if p.exists():
            try:
                _CACHE[key] = FeedbackRanker.load(p)
                return _CACHE[key]
            except Exception:  # noqa: BLE001
                _CACHE[key] = None
    return None


def reset_cache() -> None:
    _CACHE.clear()
