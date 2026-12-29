"""Планировщик сета: BPM не отсекает треки (регрессия на «только ~120»)."""

import json

import autodj.planner as planner


def _track(i, bpm, energy=0.5, camelot="8A"):
    return {
        "id": i, "path": f"music/test/t{i}.mp3", "bpm": bpm,
        "duration": 240.0, "camelot": camelot, "energy_mean": energy,
        "grid_ok": 1, "kind": "track", "error": None,
        "mix_in": 10.0, "drop_at": 40.0, "mix_out": 200.0,
        "grid_offset": 0.0,
        "sections_json": json.dumps([
            {"label": "intro", "start": 0.0, "end": 30.0, "bars": 16},
            {"label": "high", "start": 30.0, "end": 210.0, "bars": 90},
        ]),
    }


def test_pick_does_not_filter_far_bpm(monkeypatch):
    rows = [_track(1, 120.0), _track(2, 190.0)]
    monkeypatch.setattr(planner, "_rows", lambda conn: rows)
    monkeypatch.setattr(planner, "_set_ranker", lambda: None)
    monkeypatch.setattr(planner, "_vocal_pen", lambda a, b: 0.0)
    cur = rows[0]
    used = {planner._track_key(cur), planner._track_name(cur)}
    nxt = planner._pick(None, used, cur, 120.0, 0.5, 0.05,
                        shuffle=False, explore=0.0)
    assert nxt is not None and nxt["bpm"] == 190.0


def test_plan_set_covers_all_library_tracks(monkeypatch):
    rows = [_track(i, bpm, camelot="8A")
            for i, bpm in enumerate([72, 88, 100, 118, 121, 140, 165, 190])]
    monkeypatch.setattr(planner, "_rows", lambda conn: rows)
    monkeypatch.setattr(planner, "_set_ranker", lambda: None)
    monkeypatch.setattr(planner, "_vocal_pen", lambda a, b: 0.0)
    target, slots = planner.plan_set(
        None, n_tracks=8, target_bpm=121.0, shuffle=False,
        bpm_step=0.25, explore=0.0)
    assert len(slots) == 8
    bpms = {float(r["bpm"]) for r in slots}
    assert {72.0, 190.0} <= bpms, bpms
    # крайний трек может быть выбран и при явном сиде/цели 120
    target2, slots2 = planner.plan_set(
        None, n_tracks=2, target_bpm=120.0, seed=rows[0]["id"],
        shuffle=False, bpm_step=0.3, explore=1.0)
    assert len(slots2) == 2


def test_plan_set_returns_seed_bpm(monkeypatch):
    rows = [_track(1, 72.0), _track(2, 190.0)]
    monkeypatch.setattr(planner, "_rows", lambda conn: rows)
    monkeypatch.setattr(planner, "_set_ranker", lambda: None)
    monkeypatch.setattr(planner, "_vocal_pen", lambda a, b: 0.0)
    target, slots = planner.plan_set(None, n_tracks=2, target_bpm=120.0,
                                     seed=rows[0]["id"], shuffle=False)
    assert slots and abs(target - 72.0) < 1e-6


def _ladder():
    rows = []
    # последовательность по колесу Camelot без разрывов (24 ключа, по кругу)
    keys = []
    for n in list(range(8, 13)) + list(range(1, 8)):
        # 8A, 8B, 9B, 9A, 10A, 10B, ... — соседние либо параллельные
        if n == 8:
            keys += [f"{n}A", f"{n}B"]
        elif n == 1:
            keys += [f"{n}B", f"{n}A"]
        elif n % 2 == 0:
            keys += [f"{n}A", f"{n}B"]
        else:
            keys += [f"{n}B", f"{n}A"]
    # получилось 24 ключа; проверим, что стыки зелёные
    from autodj import compat
    assert all(compat.key_compat(keys[i], keys[(i + 1) % 24])["level"] == "green"
               for i in range(24)), keys
    for j in range(36):
        bpm = round(100.0 * (1.018 ** j), 2)
        energy = 0.15 + 0.35 * (j / 35.0)
        rows.append(_track(1000 + j, bpm, energy=energy,
                           camelot=keys[j % 24]))
    return rows


def test_plan_set_prefers_compatible_edges(monkeypatch):
    rows = _ladder()
    monkeypatch.setattr(planner, "_rows", lambda conn: rows)
    monkeypatch.setattr(planner, "_set_ranker", lambda: None)
    monkeypatch.setattr(planner, "_vocal_pair", lambda a, b: 0.0)
    from autodj import compat

    _target, slots = planner.plan_set(None, n_tracks=8, target_bpm=121.0,
                                      shuffle=False)
    assert len(slots) == 8 and len({r["id"] for r in slots}) == 8
    levels = [compat.transition_compat(a, b)["level"]
              for a, b in zip(slots, slots[1:])]
    assert "red" not in levels, levels
    for a, b in zip(slots, slots[1:]):
        step = abs(float(b["bpm"]) / float(a["bpm"]) - 1.0)
        assert step <= compat.BPM_GREEN + 1e-6
        pa, pb = compat.camelot_parts(a["camelot"]), compat.camelot_parts(b["camelot"])
        assert compat.wheel_dist(pa[0], pb[0]) <= 1


def test_every_bpm_track_can_start_a_set(monkeypatch):
    """Старт выбирается из всех BPM-зон, а не только около 120."""
    import random

    rows = [_track(2000 + i, float(bpm), energy=0.3,
                   camelot="8A")
            for i, bpm in enumerate([73, 79, 85, 95, 105, 115,
                                     125, 135, 145, 158, 170, 188])]
    monkeypatch.setattr(planner, "_rows", lambda conn: rows)
    monkeypatch.setattr(planner, "_set_ranker", lambda: None)
    monkeypatch.setattr(planner, "_vocal_pair", lambda a, b: 0.0)
    random.seed(12345)
    firsts = set()
    for _ in range(160):
        _t, slots = planner.plan_set(None, n_tracks=2, target_bpm=121.0,
                                     shuffle=True)
        firsts.add(float(slots[0]["bpm"]))
    assert firsts == {float(r["bpm"]) for r in rows}, sorted(firsts)


def test_explicit_far_seed_stays_first(monkeypatch):
    rows = _ladder() + [_track(9999, 190.0, camelot="8A")]
    monkeypatch.setattr(planner, "_rows", lambda conn: rows)
    monkeypatch.setattr(planner, "_set_ranker", lambda: None)
    monkeypatch.setattr(planner, "_vocal_pair", lambda a, b: 0.0)
    target, slots = planner.plan_set(None, n_tracks=4, seed=9999,
                                     shuffle=True)
    assert slots[0]["id"] == 9999 and abs(target - 190.0) < 1e-6
    assert len(slots) == 4


def test_plan_set_track_bonus_and_custom_arc(monkeypatch):
    rows = [_track(3000 + i, 120.0 + i * 0.5, energy=0.1 + 0.1 * i,
                   camelot="8A") for i in range(6)]
    monkeypatch.setattr(planner, "_rows", lambda conn: rows)
    monkeypatch.setattr(planner, "_set_ranker", lambda: None)
    monkeypatch.setattr(planner, "_vocal_pair", lambda a, b: 0.0)
    low_arc = {"start": 0.0, "peak": 0.0, "peak_pos": 0.5, "end": 0.0}
    # без бонуса при низкой стартовой дуге выбирается самый тихий трек
    _t, slots = planner.plan_set(
        None, n_tracks=3, target_bpm=120.0, shuffle=False, arc=low_arc)
    assert slots[0]["id"] == rows[0]["id"]
    # бонус списком по слотам: на старте перебивает энергию для выбранного
    slots_bonus = [{planner._track_key(rows[5]): 6.0},
                   {planner._track_key(rows[1]): 3.0}]
    _t2, slots2 = planner.plan_set(
        None, n_tracks=3, target_bpm=120.0, shuffle=False, arc=low_arc,
        track_bonus=slots_bonus, arc_weight=5.0)
    assert slots2[0]["id"] == rows[5]["id"]


def test_plan_chain_starts_from_seed_in_exclude(monkeypatch):
    """Старый баг: если путь сида есть в exclude, plan_chain стартовал не с него."""
    rows = [
        _track(1, 120.0, camelot="8A"),
        _track(2, 122.0, camelot="8A"),
        _track(3, 124.0, camelot="8B"),
        _track(4, 126.0, camelot="9A"),
        _track(5, 128.0, camelot="9B"),
    ]
    monkeypatch.setattr(planner, "_rows", lambda conn: rows)
    monkeypatch.setattr(planner, "_set_ranker", lambda: None)
    monkeypatch.setattr(planner, "_vocal_pair", lambda a, b: 0.0)
    exclude = [rows[0]["path"]]  # сид исключён (как при продлении очереди)
    out = planner.plan_chain(None, dict(rows[0]), n_tracks=2,
                             exclude=exclude)
    assert [r["id"] for r in out] == [2, 3]
