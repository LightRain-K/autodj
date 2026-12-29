"""«Уши»: sound cards, MERT-архетипы, Transition Critic (синтетика + реальные данные)."""

from __future__ import annotations

import numpy as np
import pytest

from autodj import music_archetypes, sound_cards, transition_critic as tc


def _curve(n=240, e=1.0, voc=0.0, low=0.3, mid=0.4, high=0.3, hop=0.25):
    f = np.zeros((n, 8), np.float32)
    f[:, 0] = e
    f[:, 1] = e * low
    f[:, 2] = e * mid
    f[:, 3] = e * high
    f[:, 4] = 0.03
    f[:, 5] = voc
    f[:, 6] = 1.0 - voc
    f[:, 7] = 1.0 if voc > 0 else 0.0
    return f


def _card(path, bpm=120.0, key="8A", stems=1, energy=0.5, vocal=0.3):
    return {
        "path": path, "id": 1 if path.endswith("a.mp3") else 2,
        "bpm": bpm, "camelot": key, "duration": 60.0,
        "grid_offset": 0.0, "mix_in": 5.0, "mix_out": 50.0,
        "energy_index": energy, "has_stems": stems,
        "vocal_frac": vocal, "dance_proxy": 0.75,
        "low": 0.3, "mid": 0.4, "high": 0.3,
        "sections_json": '[{"label":"body","start":0,"end":60}]',
        "quality": {"flags": []},
    }


class _FakeEnv:
    hop = 0.25

    def __init__(self, curves):
        self.curves = curves

    def curve(self, item):
        p = str((item or {}).get("path") if isinstance(item, dict) else item)
        return self.curves.get(p)


@pytest.fixture
def fake(monkeypatch):
    cards = {
        "music/a.mp3": _card("music/a.mp3", stems=0, energy=0.5),
        "music/b.mp3": _card("music/b.mp3", stems=0, energy=0.5),
        "music/c.mp3": _card("music/c.mp3", bpm=132.0, stems=0,
                             key="11A", energy=0.5),
    }
    curves = {
        "music/a.mp3": _curve(e=1.0, voc=0.0),
        "music/b.mp3": _curve(e=1.0, voc=0.0),
        "music/c.mp3": _curve(e=1.0, voc=0.0),
    }
    monkeypatch.setattr(tc, "get_card", lambda x: cards.get(tc._norm(x)))
    monkeypatch.setattr(tc, "_env_index", lambda: _FakeEnv(curves))
    return cards, curves


def test_critic_good_pair(fake):
    r = tc.critique("music/a.mp3", "music/b.mp3", point_a=20.0,
                    entry_b=10.0, fade_bars=4)
    assert r["level"] == "good"
    assert r["score"] >= 0.70
    assert r["components"]["tempo_key"]["risk"] == 0.0


def test_critic_vocal_overlap_and_swap(fake):
    cards, curves = fake
    curves["music/a.mp3"] = _curve(e=1.0, voc=1.2)
    curves["music/b.mp3"] = _curve(e=1.0, voc=1.2)
    r_no = tc.critique("music/a.mp3", "music/b.mp3", point_a=20.0,
                       entry_b=10.0, fade_bars=4, vocal_swap=False)
    assert r_no["components"]["vocal"]["risk"] > 0.5
    assert r_no["level"] in ("warn", "avoid")
    # со стемами и swap эффективное пересечение ниже
    cards["music/a.mp3"]["has_stems"] = 1
    cards["music/b.mp3"]["has_stems"] = 1
    r_sw = tc.critique("music/a.mp3", "music/b.mp3", point_a=20.0,
                       entry_b=10.0, fade_bars=4)
    assert r_sw["components"]["vocal"]["vocal_swap"] is True
    assert r_sw["components"]["vocal"]["eff_overlap"] < \
        r_sw["components"]["vocal"]["raw_overlap"]
    assert r_sw["components"]["vocal"]["risk"] < \
        r_no["components"]["vocal"]["risk"]


def test_critic_red_bpm_and_energy_dip(fake):
    cards, curves = fake
    r = tc.critique("music/a.mp3", "music/c.mp3", point_a=20.0,
                    entry_b=10.0, fade_bars=4)
    assert r["components"]["tempo_key"]["risk"] >= 0.6
    assert r["level"] != "good"
    # провал энергии в окне перехода: тело 1.0, в окне fade ~0.25
    fa = _curve(e=1.0, voc=0.0)
    fb = _curve(e=1.0, voc=0.0)
    fa[80:113, 0] = 0.25   # 20..28 c
    fb[40:73, 0] = 0.25    # 10..18 c
    curves["music/a.mp3"] = fa
    curves["music/b.mp3"] = fb
    r2 = tc.critique("music/a.mp3", "music/b.mp3", point_a=20.0,
                     entry_b=10.0, fade_bars=4)
    assert r2["components"]["energy"]["dip_risk"] > 0.2
    assert r2["components"]["energy"]["min_mix"] < 0.75


def test_critic_recipe_guard_and_artist_parse():
    from autodj.desktop.ui import MainWindow

    good = {"level": "good", "components": {}}
    rep = {"level": "avoid", "components": {
        "vocal": {"risk": 0.8}, "spectral": {"risk": 0.7},
        "energy": {"risk": 0.2}}}
    j = {"archetype": "smooth_bass_swap"}
    assert MainWindow._apply_critic_guard(j, good, True) == j
    j2 = MainWindow._apply_critic_guard(j, rep, True)
    assert j2.get("vocal_swap") is True
    j3 = MainWindow._apply_critic_guard(j, rep, False)
    assert j3.get("archetype") == "filter_blend"
    from autodj.director import _artist_of

    assert _artist_of({"path": "music/PATY/Artur Pirozhkov - Zacepila.mp3"}) \
        == "artur pirozhkov"


def test_vibe_facets_real():
    import numpy as np
    from autodj import vibe_facets as vf

    d = vf.load_vibes()
    assert d is not None and len(d["keys"]) >= 500
    for fid in ("summer_sea", "romance", "sadness", "club_techno"):
        assert fid in d["fidx"]
        fi = d["fidx"][fid]
        i = int(np.argmax(d["scores"][:, fi]))
        row = {"path": d["keys"][i]}
        ids = [x["id"] for x in vf.track_vibes(row, top=3)]
        assert fid in ids
    m = vf.match_query_facets("хочу романтики и лета")
    mids = [x[0] for x in m]
    assert "romance" in mids and "summer_sea" in mids
    row = {"path": d["keys"][0]}
    fb = vf.facet_bonus_map("slow_close", rows=[row])
    assert isinstance(fb, dict)


def test_vibe_gates_and_anchor_pools_real():
    import numpy as np
    from autodj import db, director, planner, vibe_facets as vf

    d = vf.load_vibes()
    sc = d["scores"]
    pos, fi = d["pos"], d["fidx"]

    def key_of(part: str) -> str:
        return next(k for k in pos if part in k)

    # ловушки: bge больше не тащит «Get up»/«День рождения» в Новый год,
    # E-Type Russian Lullaby — в русскую попсу
    for part in ("technotronic - get up", "басков - день рождения"):
        k = key_of(part)
        assert float(sc[pos[k], fi["winter_newyear"]]) < -1.0
    assert float(sc[pos[key_of("russian lullaby")], fi["russian_pop"]]) < -1.0
    # реальных детских песен в библиотеке нет — фасет честно никого не пускает
    assert float(np.max(d["evidence"][:, fi["kids"]])) < 0.5
    note = director._library_gap_note("kids")
    assert "детских" in note and "нет" in note

    rows = planner._rows(db.connect("library.db"))
    pool_l = vf.template_pool("lounge_fon", rows, n_tracks=10)
    assert pool_l and len(pool_l) >= 10
    cards = __import__("json").load(open("data/sound_cards.json", encoding="utf-8"))
    by_path = {vf.norm_key(k): v for k, v in cards.items()}
    for k in pool_l:
        c = by_path.get(k) or {}
        assert float(c.get("vocal_index") or 0) < 0.20
        assert float(c.get("energy_index") or 0) < 0.40
        assert float(c.get("bpm") or 0) <= 130.5
    pool_c = vf.template_pool("club_peak", rows, n_tracks=10)
    assert pool_c and len(pool_c) >= 10
    for k in pool_c:
        c = by_path.get(k) or {}
        assert float(c.get("vocal_index") or 0) < 0.24
        assert float(c.get("energy_index") or 0) >= 0.50
        assert 117.5 <= float(c.get("bpm") or 0) <= 148.5
    pool_h = vf.template_pool("hits2000", rows, n_tracks=10)
    assert pool_h and len(pool_h) >= 10
    assert not any("anna_asti" in k or "dj_smash" in k for k in pool_h)
    pool_k = vf.template_pool("kids", rows, n_tracks=10)
    assert pool_k and len(pool_k) >= 10
    ev = d["evidence"]
    for k in pool_k:
        i = pos[k]
        assert float(ev[i, fi["winter_newyear"]]) < 0.5
        assert float(ev[i, fi["birthday"]]) < 0.5
        assert float(ev[i, fi["adult_party"]]) < 0.5
    pool_r = vf.template_pool("russian_pop_disco", rows, n_tracks=10)
    assert pool_r and len(pool_r) >= 10
    for k in pool_r:
        assert float(sc[pos[k], fi["russian_pop"]]) > -1.0


def test_sound_cards_and_archetypes_real():
    cards = sound_cards.load_cards()
    assert len(cards) >= 500
    k, card = next(iter(cards.items()))
    assert card.get("bpm") and card.get("lufs") is not None
    assert card.get("dance_proxy") is not None
    assert sound_cards.descriptor(card)
    feats = sound_cards.features_for_model(k)
    assert len(feats) == len(sound_cards.FEATURE_NAMES)
    ai = music_archetypes.get_archetype_index()
    assert ai is not None and ai.available()
    info = ai.info(k)
    assert info and info.get("name")
    sim = ai.similar(k, n=3)
    assert sim and all(x[0] != k for x in sim)
    # аудит реальной последовательности из двух треков
    ks = list(cards.keys())[:2]
    r = tc.critique(ks[0], ks[1])
    assert r["level"] in ("good", "warn", "avoid")
    assert 0.0 <= r["score"] <= 1.0
