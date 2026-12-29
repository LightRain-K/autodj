import numpy as np

from autodj.action_interpreter import to_recipe, validate
from autodj.context import SetContext, energy_arc
from autodj.seamlessness import metrics as seam_metrics
from autodj.set_planner import SetPlanner, _camelot_dist
from autodj.transition_plan import plan


def test_transition_plan_actions_valid():
    p = plan(128.0, 16.0)
    assert p["bars"] >= 1
    assert p["actions"]
    assert validate(p["actions"]) == []
    r = to_recipe(p["actions"], 128.0, 16.0)
    assert 0 <= r["estimate"]["gain_a_start"] <= 1.5
    assert r["bars"] >= 1


def test_validate_rejects_bad_action():
    assert validate([{"tool": "nope", "at_bar": 0}])
    assert validate([{"tool": "eq.low", "target": "A", "at_bar": 0,
                      "params": {"db": 99}}])


def test_camelot_distance():
    assert _camelot_dist("8A", "8A") == 0
    assert _camelot_dist("8A", "9A") == 1
    assert _camelot_dist("8A", "8B") == 1


def test_set_planner_rank_sorted():
    pl = SetPlanner()
    ids = sorted(pl.index)
    if len(ids) < 3:
        return
    ranked = pl.rank(ids[0], ids[1:4])
    totals = [r["total"] for r in ranked]
    assert totals == sorted(totals, reverse=True)
    assert all(0.0 <= t <= 1.0 for t in totals)


def test_context_compose():
    ctx = SetContext()
    ids = sorted(ctx.index)
    if len(ids) < 3:
        return
    c = ctx.compose(ids[:3])
    assert c["counts"]["recent"] == 2
    assert c["counts"]["past"] == 1
    assert 0.0 <= energy_arc(0.5) <= 1.0


def test_seamlessness_finite():
    sr = 44100
    t = np.arange(sr * 2) / sr
    a = np.sin(2 * np.pi * 220 * t).astype(np.float32)
    b = np.sin(2 * np.pi * 330 * t).astype(np.float32)
    m = seam_metrics(a, a, b)
    assert np.isfinite(m["score"])
    assert 0.0 <= m["dip"] <= 1.0
