"""Preference-ранкер по 👍/👎: признаки, скоринг, артефакт."""

import json

import numpy as np

from autodj.feedback_ranker import (
    FEATURES, FeedbackRanker, enrich, gap_features, get_ranker, reset_cache,
    vector,
)


def test_vector_fixed_order_and_zero_default():
    x = vector({})
    assert x.shape == (len(FEATURES),)
    assert float(np.abs(x).sum()) == 0.0
    v = vector({"effect_count": 2.0, "is_echo": 1.0, "bogus": 9.0})
    assert float(v[FEATURES.index("effect_count")]) == 2.0
    assert float(v[FEATURES.index("is_echo")]) == 1.0


def test_gap_features():
    g = gap_features(120.0, 10.0, 30.0)  # 1 такт = 2 с -> 10 тактов
    assert abs(g["b_gap_bars"] - 10.0) < 1e-6 and g["has_drop"] == 1.0
    g2 = gap_features(120.0, 0.0, 0.0)
    assert g2["has_drop"] == 0.0 and g2["b_gap_bars"] == 0.0


def test_enrich_without_stems_is_safe():
    ef = enrich({"effect_count": 1.0, "key_score": 0.5}, "x.mp3", "y.mp3",
                10.0, 2.0, b_bpm=120.0, b_mix_in=4.0, b_drop=28.0,
                stem_index=None)
    assert set(ef.keys()) == set(FEATURES)
    assert ef["effect_count"] == 1.0 and ef["has_stem"] == 0.0
    assert abs(ef["b_gap_bars"] - 12.0) < 1e-6


def test_ranker_monotone_and_roundtrip(tmp_path):
    coef = np.zeros(len(FEATURES), np.float32)
    coef[FEATURES.index("effect_count")] = 1.0
    r = FeedbackRanker(np.zeros(len(FEATURES)), np.ones(len(FEATURES)), coef)
    s0 = r.score({"effect_count": 0.0})
    s1 = r.score({"effect_count": 1.0})
    s2 = r.score({"effect_count": 2.0})
    assert s0 < s1 < s2 and 0.0 < s0 < 1.0
    p = tmp_path / "fr.json"
    p.write_text(json.dumps({
        "features": FEATURES, "mean": [0.0] * len(FEATURES),
        "scale": [1.0] * len(FEATURES),
        "coef": [float(v) for v in coef],
    }), encoding="utf-8")
    r2 = FeedbackRanker.load(p)
    assert abs(r2.score({"effect_count": 2.0}) - s2) < 1e-6


def test_get_ranker_loads_artifact():
    reset_cache()
    r = get_ranker()
    assert r is not None, "нет data/feedback_ranker.json"
    s = r.score({"effect_count": 2.0, "start_drop": 1.0})
    assert 0.0 < s < 1.0
