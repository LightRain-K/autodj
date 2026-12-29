"""Единый критерий совместимости (autodj.compat)."""

from autodj import compat


def _row(bpm=None, camelot=None, energy=None):
    return {"bpm": bpm, "camelot": camelot, "energy_mean": energy}


def test_bpm_thresholds_match_engine():
    a = _row(120.0, "8A", 0.3)
    g = compat.transition_compat(a, _row(123.0, "8A", 0.3))
    assert g["bpm"]["level"] == "green" and g["level"] == "green"
    y = compat.transition_compat(a, _row(125.5, "8A", 0.3))
    assert y["bpm"]["level"] == "yellow" and y["level"] == "yellow"
    r = compat.transition_compat(a, _row(130.0, "8A", 0.3))
    assert r["bpm"]["level"] == "red" and r["level"] == "red"


def test_key_rules():
    a = _row(120.0, "8A", 0.3)
    for key in ("8A", "8B", "9A", "7A"):
        c = compat.transition_compat(a, _row(121.0, key, 0.3))
        assert c["key"]["level"] == "green", (key, c)
        assert c["level"] == "green", (key, c)
    assert compat.key_compat("8A", "9B")["level"] == "yellow"
    assert compat.key_compat("8A", "10A")["level"] == "yellow"
    far = compat.transition_compat(a, _row(121.0, "2A", 0.3))
    assert far["key"]["level"] == "red" and far["level"] == "red"


def test_unknown_key_or_energy_is_not_red():
    c = compat.transition_compat(_row(120.0, None, None),
                                 _row(121.0, "8A", 0.3))
    assert c["key"]["known"] is False
    assert c["energy"]["known"] is False
    assert c["level"] == "yellow"  # BPM зелёный, ключ неизвестен


def test_energy_downgrades_green_and_alias_energy_key():
    good = compat.transition_compat(_row(120.0, "8A", 0.25),
                                    _row(121.0, "8A", 0.28))
    assert good["level"] == "green"
    big = compat.transition_compat(_row(120.0, "8A", 0.05),
                                   _row(121.0, "8A", 0.55))
    assert big["energy"]["level"] == "red"
    assert big["level"] == "yellow"
    alias = compat.transition_compat({"bpm": 120.0, "camelot": "8A",
                                      "energy": 0.3},
                                     {"bpm": 121.0, "camelot": "8A",
                                      "energy": 0.32})
    assert alias["energy"]["known"] is True and alias["level"] == "green"


def test_compat_score_and_colors():
    c = compat.transition_compat(_row(120.0, "8A", 0.3),
                                 _row(121.0, "8A", 0.3))
    assert 0.75 <= c["score"] <= 1.0
    assert compat.compat_color("green") == "#22C55E"
    assert compat.compat_color("red") == "#EF4444"
    assert compat.compat_badge("red") == "✕"
