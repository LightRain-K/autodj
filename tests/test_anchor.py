import numpy as np

from autodj.anchor_align import align, best_near
from autodj.live import schedule_anchor_transition


def _meta(bpm=128.0, dur=300.0, drop=60.0, label="drop"):
    sections = [
        {"label": "intro", "start": 0.0, "end": 30.0},
        {"label": label, "start": 30.0, "end": 90.0},
        {"label": "breakdown", "start": 90.0, "end": 130.0},
        {"label": "outro", "start": 220.0, "end": dur},
    ]
    return {"bpm": bpm, "duration": dur, "drop_at": drop, "mix_in": 5.0,
            "grid_offset": 0.0, "camelot": "8A",
            "sections_json": __import__("json").dumps(sections),
            "energy_mean": 0.6}


def test_align_returns_joints():
    a = _meta()
    b = _meta(drop=50.0)
    out = align(a, b, bars_options=(4, 8), top=6)
    assert out
    for r in out:
        assert r["bars"] in (4, 8)
        assert r["start_b"] >= 0
        assert "vocal" in r and "bass" in r


def test_best_near_window():
    a = _meta()
    b = _meta(drop=50.0)
    j = best_near(a, b, around=100.0, tol=40.0)
    assert j is not None
    assert abs(j["point"] - 100.0) <= 40.0
    assert j.get("archetype")


class _Deck:
    rate = 1.0


class _Mixer:
    sr = 44100
    samples = 0

    def __init__(self):
        self.A = _Deck()
        self.B = _Deck()
        self.calls = []

    def schedule_start(self, *a):
        self.calls.append(("start",) + a)

    def schedule_fade(self, *a):
        self.calls.append(("fade",) + a)

    def schedule_channel(self, *a):
        self.calls.append(("ch",) + a)

    def schedule_eq(self, *a):
        self.calls.append(("eq",) + a)

    def schedule_filter(self, *a):
        self.calls.append(("flt",) + a)


def test_anchor_schedules_curves():
    m = _Mixer()
    joint = {"point": 100.0, "start_b": 40.0, "target_b": 60.0,
             "bars": 8, "archetype": "smooth_bass_swap", "vocal": 0.1}
    r = schedule_anchor_transition(m, {"bpm": 128}, {"bpm": 128}, joint)
    assert r["anchor"] is True
    kinds = [c[0] for c in m.calls]
    assert kinds.count("fade") >= 1
    assert kinds.count("eq") >= 12


def test_anchor_at_seconds_is_absolute():
    """at_seconds — время движка, point/start_b — позиции ВНУТРИ треков.

    Время движка не должно попадать в start_b: иначе после нескольких минут
    работы вход B уезжает за конец трека (переход = тишина последних секунд).
    """
    m = _Mixer()
    m.samples = 60 * m.sr  # движок уже играет минуту
    point = 101.25  # ровно 54 такта при 128 BPM -> без прижатия к сетке
    joint = {"point": point, "start_b": 40.0, "target_b": 60.0,
             "bars": 4, "archetype": "smooth_bass_swap", "vocal": 0.1}
    schedule_anchor_transition(m, {"bpm": 128}, {"bpm": 128}, joint,
                               at_seconds=120.0)
    start = [c for c in m.calls if c[0] == "start"][0]
    assert abs(start[2] - 120.01) < 1e-6, "переход поставлен не на at_seconds"
    beat = 60.0 / 128.0
    # старт B — позиция внутри трека B: остаётся у joint.start_b (±фаза)
    assert abs(start[3] - 40.0) <= beat / 2 + 1e-6, start[3]
    fade = [c for c in m.calls if c[0] == "fade"][0]
    assert abs(fade[1] - 120.01) < 1e-6


def test_engine_clock_does_not_shift_b_entry():
    """Регрессия: после 10 минут работы движка B не должен стартовать в конце."""
    m = _Mixer()
    m.samples = 600 * m.sr
    joint = {"point": 100.0, "start_b": 42.0, "target_b": 120.0,
             "bars": 4, "archetype": "smooth_bass_swap"}
    schedule_anchor_transition(m, {"bpm": 128},
                               {"bpm": 128, "duration": 300.0}, joint,
                               at_seconds=604.0)
    start = [c for c in m.calls if c[0] == "start"][0]
    beat = 60.0 / 128.0
    assert abs(start[3] - 42.0) <= beat / 2 + 1e-6, \
        f"вход B уехал: {start[3]} (баг: часы движка в позиции трека)"


def test_anchor_phase_aligns_b_to_a():
    """B входит в той же доле такта, что и A в точке перехода."""
    m = _Mixer()
    beat = 60.0 / 128.0
    point = 128 * beat * 2  # целое число битов
    a = {"bpm": 128.0, "grid_offset": 0.0}
    b = {"bpm": 128.0, "grid_offset": 0.17, "duration": 300.0}
    joint = {"point": point, "start_b": 40.0, "bars": 4,
             "archetype": "smooth_bass_swap"}
    schedule_anchor_transition(m, a, b, joint, at_seconds=point)
    pos = [c for c in m.calls if c[0] == "start"][0][3]
    pa = ((point - 0.0) % beat) / beat
    pb = ((pos - 0.17) % beat) / beat
    diff = abs(((pa - pb + 0.5) % 1.0) - 0.5)
    assert diff < 0.02, (pa, pb)


def test_anchor_snaps_point_to_bar():
    """Точка ухода прижимается к ближайшему такту, если он рядом."""
    m = _Mixer()
    joint = {"point": 100.0, "start_b": 40.0, "bars": 4,
             "archetype": "smooth_bass_swap"}
    schedule_anchor_transition(m, {"bpm": 128}, {"bpm": 128}, joint,
                               at_seconds=100.0)
    at = [c for c in m.calls if c[0] == "start"][0][2]
    # 100 -> ближайший такт 99.375 (53 такта по 1.875 с)
    assert abs(at - 99.385) < 1e-3, at


def test_anchor_uses_opt_eq_points():
    m = _Mixer()
    joint = {"point": 100.0, "start_b": 40.0, "bars": 4,
             "archetype": "smooth_bass_swap",
             "opt_eq": {"a": np.full((3, 10), -6.0),
                        "b": np.full((3, 10), -3.0)}}
    schedule_anchor_transition(m, {"bpm": 128}, {"bpm": 128}, joint)
    eqs = [c for c in m.calls if c[0] == "eq"]
    assert len(eqs) >= (10 - 1) * 6, len(eqs)


def test_anchor_clamps_b_entry_to_track_duration():
    """Out-of-range вход B прижимается к duration-2, штатный — не трогается."""
    m = _Mixer()
    joint = {"point": 100.0, "start_b": 60.0, "bars": 4,
             "archetype": "smooth_bass_swap", "vocal": 0.1}
    schedule_anchor_transition(m, {"bpm": 128}, {"bpm": 128, "duration": 50.0},
                               joint, at_seconds=500.0)
    start = [c for c in m.calls if c[0] == "start"][0]
    assert abs(start[3] - 48.0) < 1e-6, start
    # штатный вход (10 из 50) остаётся на месте, несмотря на поздний at_seconds
    m2 = _Mixer()
    joint2 = {"point": 100.0, "start_b": 10.0, "bars": 4,
              "archetype": "smooth_bass_swap", "vocal": 0.1}
    schedule_anchor_transition(m2, {"bpm": 128},
                               {"bpm": 128, "duration": 50.0},
                               joint2, at_seconds=500.0)
    start2 = [c for c in m2.calls if c[0] == "start"][0]
    beat = 60.0 / 128.0
    assert abs(start2[3] - 10.0) <= beat / 2 + 1e-6, start2
