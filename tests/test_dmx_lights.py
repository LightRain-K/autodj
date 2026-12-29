"""Проверки светового/DMX тракта: движок, пакеты Art-Net, OpenDMX, show.json."""

from __future__ import annotations

import json
import sqlite3
import struct
import sys
import time
import types

import numpy as np
import pytest

from autodj import db as dbmod
from autodj import dmx as dmxmod
from autodj import fixture_lib
from autodj import show as showmod
from autodj.lights import (
    Fixture, LightEngine, SCENES, SeqStep, Sequence, beat_index,
)
from autodj.show import ArtNetSender, ShowController, ShowEvent


# ------------------------------------------------------------------ движок
def _eng(profile: str = "par_rgb_strobe", **kw) -> tuple[LightEngine, Fixture]:
    f = Fixture("f", profile, 1, x=0.5, z=0.5, h=0.2, **kw)
    return LightEngine([f], bpm=120.0), f


def test_white_is_white_on_rgb_only_fixture():
    """RGB-прибор без W не должен гаснуть в чёрный на белом (sat=0)."""
    eng, f = _eng("par_3ch")
    st = eng.states["f"]
    st.hue, st.sat, st.val, st.strobe = 0.0, 0.0, 1.0, 0.0
    eng.pulse = 1.0
    arr = eng.render(dt=0.0)
    assert list(map(int, arr[:3])) == [255, 255, 255]


def test_white_on_rgb_strobe_uses_dimmer_master_not_double_scale():
    eng, f = _eng("par_rgb_strobe")
    st = eng.states["f"]
    st.hue, st.sat, st.val, st.strobe = 0.0, 0.0, 0.5, 0.0
    eng.pulse = 0.0
    arr = eng.render(dt=0.0)
    # dimmer — мастер яркости (0.5*0.35 -> 45), RGB — цвет на полную (255)
    assert int(arr[0]) == 45
    assert list(map(int, arr[1:4])) == [255, 255, 255]


def test_rgbw_extracts_white_only_when_w_channel_exists():
    eng, f = _eng("par_rgbw")
    st = eng.states["f"]
    st.hue, st.sat, st.val, st.strobe = 0.0, 0.0, 1.0, 0.0
    eng.pulse = 1.0
    arr = eng.render(dt=0.0)
    # dimmer, r, g, b, w
    assert int(arr[0]) == 255
    assert list(map(int, arr[1:5])) == [0, 0, 0, 255]


def test_colored_light_on_rgb_fixture():
    eng, f = _eng("par_3ch")
    st = eng.states["f"]
    st.hue, st.sat, st.val, st.strobe = 0.0, 1.0, 1.0, 0.0  # красный
    eng.pulse = 1.0
    arr = eng.render(dt=0.0)
    assert list(map(int, arr[:3])) == [255, 0, 0]


def test_test_full_bypasses_blackout_sequence_and_master():
    eng, f = _eng("par_rgb_strobe")
    eng.sequences["s"] = Sequence(
        "s", steps=[SeqStep(hue=0.3, sat=1.0, val=0.1)], mode="beat")
    eng.play_sequence("s")
    eng.blackout = True
    eng.master = 0.2
    eng.test_full = True
    arr = eng.render(dt=0.0)
    assert list(map(int, arr[:4])) == [255, 255, 255, 255]
    # тест не меняет состояние шоу
    assert eng.blackout is True
    assert eng.seq is not None
    eng.test_full = False
    arr = eng.render(dt=0.0)
    assert not arr.any()


def test_test_full_does_not_touch_blackout_state_after_off():
    eng, f = _eng()
    eng.blackout = True
    eng.test_full = True
    eng.render(dt=0.0)
    eng.test_full = False
    eng.blackout = False
    eng.pulse = 1.0
    eng.states["f"].val = 1.0
    arr = eng.render(dt=0.0)
    assert arr.any()


def test_beat_index_uses_grid_offset():
    # 120 BPM: доля = 0.5 с; первая сильная доля в 0.487 с
    off = 0.487
    assert beat_index(off, 120.0, off) == 0
    assert beat_index(off + 0.49, 120.0, off) == 0
    assert beat_index(off + 0.50, 120.0, off) == 1
    assert beat_index(0.4, 120.0, off) == -1
    assert beat_index(2.0, 120.0, off) == 3
    # по старой (ошибочной) формуле idx на 1.037 был бы 2, а с offset — 1
    assert beat_index(1.037, 120.0, off) == 1


def test_beat_sequence_runs_without_audio_beats():
    """▶ на секвенции без играющего трека не должен «замирать» на шаге 1."""
    eng, _f = _eng()
    eng.bpm = 120.0
    eng.sequences["s"] = Sequence(
        "s", steps=[SeqStep(hue=0.0), SeqStep(hue=0.5)],
        mode="beat", step_beats=1.0)
    eng.play_sequence("s")
    assert eng.seq_index == 0
    for _ in range(3):
        eng.render(dt=0.2)      # 0.6 с при шаге 0.5 с
    assert eng.seq_index == 1
    # пришли живые удары — дальше шагает по ним, а не двойным темпом
    eng.on_event(ShowEvent("beat", data={"bar": 0, "beat": 0}))
    idx = eng.seq_index
    eng.render(dt=0.05)
    assert eng.seq_index == idx


def test_sequence_switch_resets_index_and_manual():
    eng, f = _eng()
    eng.sequences["a"] = Sequence("a", steps=[SeqStep()] * 4)
    eng.sequences["b"] = Sequence("b", steps=[SeqStep()] * 2)
    eng.play_sequence("a")
    eng.seq_index = 3
    eng.manual = True
    assert eng.play_sequence("b") is True
    assert eng.seq_index == 0 and eng.seq_progress == 0.0
    assert eng.manual is False


def test_apply_look_fade_keeps_target_pan_tilt():
    eng, f = _eng("moving_head")
    eng.apply_look({"f": {"hue": 0.2, "sat": 0.8, "val": 0.7, "strobe": 0.0,
                          "pan": 0.2, "tilt": 0.8}}, fade=0.0)
    eng.apply_look({"f": {"hue": 0.4, "sat": 0.8, "val": 0.7, "strobe": 0.0,
                          "pan": 0.9, "tilt": 0.1}}, fade=2.0)
    eng.render(dt=0.0)
    st = eng.states["f"]
    assert st.pan == pytest.approx(0.9)
    assert st.tilt == pytest.approx(0.1)
    # в середине фейда pan ещё между prev и целью, по окончании — цель
    mid = eng.render(dt=0.0)
    ch = f.channels
    goal = int(round(0.9 * 65535)) >> 8
    assert int(mid[ch.index("pan")]) != goal
    eng._cue_fade["t0"] -= 5.0
    arr = eng.render(dt=0.0)
    assert int(arr[ch.index("pan")]) == goal


def test_duplicate_roles_write_all_channels():
    f = Fixture("dim", "dimmer_24ch", 1, x=0.5, z=0.5, h=0.2)
    eng = LightEngine([f], bpm=120.0)
    eng.pulse = 1.0
    eng.states["dim"].val = 1.0
    arr = eng.render(dt=0.0)
    assert list(map(int, arr[:24])) == [255] * 24


# ------------------------------------------------------------------ OpenDMX
class _FakeSerial:
    EIGHTBITS = 8
    PARITY_NONE = "N"
    STOPBITS_TWO = 2

    def __init__(self, **kw):
        self.kw = kw
        self.writes: list[bytes] = []
        self.breaks: list[bool] = []
        self.closed = False
        self.resets = 0
        self.partial = False

    @property
    def break_condition(self):
        return self._break

    @break_condition.setter
    def break_condition(self, v):
        self._break = bool(v)
        self.breaks.append(bool(v))

    def write(self, data):
        self.writes.append(bytes(data))
        if self.partial:
            return 100
        return len(data)

    def reset_output_buffer(self):
        self.resets += 1

    def close(self):
        self.closed = True


def _fake_serial_module(sentinel=None):
    mod = types.SimpleNamespace(
        Serial=_FakeSerial, EIGHTBITS=8, PARITY_NONE="N", STOPBITS_TWO=2,
        PARITY_EVEN=2, PARITY_ODD=1, FIVEBITS=5, SIXBITS=6, SEVENBITS=7)
    return mod


def test_dmx_bytes_sanitizes_nan_inf_and_bounds():
    out = dmxmod._dmx_bytes([float("nan"), float("inf"), -5, 300, 12.9, "x"])
    assert len(out) == 512
    # NaN/inf -> 0, отрицательное -> 0, >255 -> 255
    assert list(out[:6]) == [0, 0, 0, 255, 12, 0]
    assert not any(out[6:])


def test_open_dmx_frame_is_always_513_bytes(monkeypatch):
    monkeypatch.setitem(sys.modules, "serial", _fake_serial_module())
    s = dmxmod.OpenDmxSender("COM9")
    try:
        assert s.send([1, 2, 3]) is True
        frame = s.ser.writes[-1]
        assert len(frame) == 513
        assert frame[0] == 0 and frame[1:4] == b"\x01\x02\x03"
        assert frame[4:] == b"\x00" * 509
        # break -> mark -> кадр
        assert s.ser.breaks[:2] == [True, False]
        s.ser.partial = True
        assert s.send([10] * 512) is False
        assert s.errors == 1 and "100" in s.last_error
        assert s.ser.resets >= 1
    finally:
        s.close()
    assert s.ser.closed
    assert s.send([0] * 512) is False


def test_create_sender_reports_errors(monkeypatch):
    sender, err = dmxmod.create_sender({"dmx": {"backend": "none"}})
    assert sender is None and err == ""
    sender, err = dmxmod.create_sender(
        {"dmx": {"backend": "opendmx", "port": ""}})
    assert sender is None and "COM" in err
    sender, err = dmxmod.create_sender({"dmx": {"backend": "bad"}})
    assert sender is None and "bad" in err

    class Boom:
        def __init__(self, *a, **k):
            raise RuntimeError("port busy")

    monkeypatch.setattr(dmxmod, "OpenDmxSender", Boom)
    sender, err = dmxmod.create_sender(
        {"dmx": {"backend": "opendmx", "port": "COM9"}})
    assert sender is None and "port busy" in err and "COM9" in err


# ------------------------------------------------------------------ Art-Net
class _FakeSock:
    def __init__(self):
        self.sent: list[tuple[bytes, tuple]] = []
        self.closed = False
        self.fail = False

    def sendto(self, data, addr):
        if self.fail:
            raise OSError("network down")
        self.sent.append((bytes(data), addr))
        return len(data)

    def close(self):
        self.closed = True


def test_artnet_packet_layout_and_sequence(monkeypatch):
    sock = _FakeSock()
    monkeypatch.setattr(showmod.socket, "socket", lambda *a, **k: sock)
    s = ArtNetSender("127.0.0.1", universe=2)
    try:
        ch = [255.0] * 3 + [float("nan")] * 2 + [300.0] * 2 + [1.0] * 505
        assert s.send(ch) is True
        packet, addr = sock.sent[-1]
        assert addr == ("127.0.0.1", 6454)
        assert packet[:8] == b"Art-Net\x00"
        assert struct.unpack("<H", packet[8:10])[0] == 0x5000
        assert packet[10:12] == bytes([0, 14])
        assert packet[12] == 1  # sequence
        assert struct.unpack("<H", packet[14:16])[0] == 2  # Port-Address
        assert struct.unpack(">H", packet[16:18])[0] == 512
        payload = packet[18:]
        assert len(payload) == 512
        assert list(payload[:7]) == [255, 255, 255, 0, 0, 255, 255]
        assert all(v == 1 for v in payload[7:])
        # seq 1..255 без нуля
        seqs = [1]
        for _ in range(300):
            s.send([0] * 512)
            seqs.append(s.packet_seq if hasattr(s, "packet_seq")
                        else sock.sent[-1][0][12])
        assert 0 not in seqs
        assert seqs[:4] == [1, 2, 3, 4]
        assert seqs[254:257] == [255, 1, 2]

        sock.fail = True
        assert s.send([0] * 512) is False
        assert s.errors == 1 and "network down" in s.last_error
        # NaN/мусор не роняют отправку
        sock.fail = False
        assert s.send(np.array([np.inf, -1, 128], dtype=np.float32)) is True
        payload = sock.sent[-1][0][18:]
        assert len(payload) == 512 and payload[0] in (0, 255)
    finally:
        s.close()
    assert sock.closed
    assert s.send([0] * 512) is False


def test_artnet_empty_host_reports_error(monkeypatch):
    sock = _FakeSock()
    monkeypatch.setattr(showmod.socket, "socket", lambda *a, **k: sock)
    s = ArtNetSender("", universe=0)
    try:
        assert s.open_error
        assert s.send([0] * 512) is False
        assert s.errors == 1
        assert not sock.sent
    finally:
        s.close()


# ------------------------------------------------------------------ show.json
def _write_json(path, data):
    path.write_text(json.dumps(data), encoding="utf-8")


def test_show_recovers_from_bak_and_warns(tmp_path):
    path = tmp_path / "show.json"
    path.write_text("{broken json", encoding="utf-8")
    _write_json(tmp_path / "show.json.bak", {
        "artnet": {"enabled": False},
        "dmx": {"backend": "none", "port": "", "fps": 30},
    })
    c = ShowController(path)
    assert c.recovered is True
    assert any("резерв" in w for w in c.warnings)


def test_show_sanitizes_bad_sections(tmp_path):
    path = tmp_path / "show.json"
    _write_json(path, {
        "artnet": "bad", "dmx": [], "video": 5, "fixtures": "bad",
        "groups": [], "palettes": "x", "pads": 7, "profiles": [],
        "midi": "no", "room": [1, 2],
    })
    c = ShowController(path)
    assert isinstance(c.cfg["artnet"], dict)
    assert isinstance(c.cfg["dmx"], dict)
    assert isinstance(c.cfg["video"], dict)
    assert isinstance(c.cfg["fixtures"], list)
    assert len(c.engine.fixtures) >= 1
    assert c.backend == "none"
    assert c.output_error == ""


def test_show_reports_opendmx_open_error(tmp_path, monkeypatch):
    path = tmp_path / "show.json"
    _write_json(path, {"dmx": {"backend": "opendmx", "port": "COM254"}})

    class Boom:
        def __init__(self, *a, **k):
            raise RuntimeError("no such port")

    monkeypatch.setattr(dmxmod, "OpenDmxSender", Boom)
    c = ShowController(path)
    assert c.backend == "opendmx"
    assert "no such port" in c.output_error
    d = c.describe()
    assert "no such port" in d["output_error"]
    assert d["dmx"]["backend"] == "opendmx"


def test_show_reports_artnet_missing_host(tmp_path):
    path = tmp_path / "show.json"
    _write_json(path, {"artnet": {"enabled": True, "host": "",
                                  "universe": 1}})
    c = ShowController(path)
    assert c.backend == "artnet"
    assert "host" in c.output_error.lower()


def test_show_custom_profile_channels_resolved(tmp_path):
    path = tmp_path / "show.json"
    _write_json(path, {
        "dmx": {"backend": "none"},
        "artnet": {"enabled": False},
        "profiles": {"mypar": {"channels": ["dimmer", "r", "g", "b"]}},
        "fixtures": [{"name": "p1", "profile": "mypar", "address": 1}],
    })
    c = ShowController(path)
    f = c.engine.fixture_by_name("p1")
    assert f is not None
    assert f.channels == ["dimmer", "r", "g", "b"]


def test_show_save_and_reload_roundtrip(tmp_path):
    path = tmp_path / "show.json"
    c = ShowController(path)
    eng = c.engine
    eng.fixtures.append(Fixture("x", "par_3ch", address=100, x=0.2, z=0.7))
    from autodj.lights import FixtureState
    eng.states["x"] = FixtureState()
    c.save_positions()
    data = json.loads(path.read_text(encoding="utf-8"))
    assert any(f["name"] == "x" for f in data["fixtures"])
    c2 = ShowController(path)
    f2 = c2.engine.fixture_by_name("x")
    assert f2 is not None and f2.address == 100
    assert f2.channels == ["r", "g", "b"]


def test_show_output_thread_and_simulate(tmp_path, monkeypatch):
    sent = []
    instances = []

    class FakeSender:
        def __init__(self, host, universe=0):
            self.host = host
            self.universe = universe
            self.errors = 0
            self.last_error = ""
            self.open_error = ""
            self.closed = False
            instances.append(self)

        def send(self, arr):
            if self.closed:
                return False
            sent.append((self.universe, np.asarray(arr).copy()))
            return True

        def close(self):
            self.closed = True

    monkeypatch.setattr(showmod, "ArtNetSender", FakeSender)
    path = tmp_path / "show.json"
    _write_json(path, {"artnet": {"enabled": True, "host": "10.0.0.2",
                                  "universe": 0},
                       "dmx": {"backend": "none", "fps": 44}})
    c = ShowController(path)
    assert c.backend == "artnet"
    assert len(instances) == 4
    # прибор на второй линии: должны уйти юниверсы 0 и 1 (база+0/+1)
    from autodj.lights import FixtureState
    c.engine.fixtures.append(Fixture("f2", "par_3ch", address=1, universe=2))
    c.engine.states["f2"] = FixtureState()
    c.start()
    try:
        deadline = time.time() + 2.0
        while len({u for u, _ in sent}) < 2 and time.time() < deadline:
            time.sleep(0.02)
        assert sent, "поток DMX не отправил ни одного кадра"
        assert {u for u, _ in sent} == {0, 1}
        assert c.output_alive(2.0)
        c.simulate = True
        time.sleep(0.1)
        n = len(sent)
        time.sleep(0.2)
        assert len(sent) == n, "симуляция не должна писать в линию"
        c.simulate = False
        deadline = time.time() + 2.0
        while len(sent) == n and time.time() < deadline:
            time.sleep(0.02)
        assert len(sent) > n
    finally:
        c.stop()
    assert all(s.closed for s in instances)
    # при остановке ушёл нулевой кадр
    assert sent[-1][1].max() == 0


def test_reload_output_closes_old_and_keeps_engine(tmp_path, monkeypatch):
    made = []

    class FakeSender:
        def __init__(self, host, universe=0):
            self.host = host
            self.universe = universe
            self.errors = 0
            self.last_error = ""
            self.open_error = ""
            self.closed = False
            made.append(self)

        def send(self, arr):
            return True

        def close(self):
            self.closed = True

    monkeypatch.setattr(showmod, "ArtNetSender", FakeSender)
    path = tmp_path / "show.json"
    _write_json(path, {"artnet": {"enabled": True, "host": "10.0.0.2",
                                  "universe": 0}})
    c = ShowController(path)
    old = list(made)
    engine_id = id(c.engine)
    c.cfg["artnet"]["enabled"] = False
    c.cfg["dmx"] = {"backend": "none", "port": "", "fps": 30}
    err = c.reload_output()
    assert err == ""
    assert all(s.closed for s in old)
    assert c.backend == "none"
    assert id(c.engine) == engine_id  # тот же движок/состояние шоу


# ------------------------------------------------------------------ прочее
def test_add_cue_upsert_preserves_id():
    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    conn.execute(
        "CREATE TABLE light_cues ("
        " id INTEGER PRIMARY KEY, track_id INTEGER NOT NULL,"
        " t REAL NOT NULL, preset TEXT NOT NULL, label TEXT,"
        " UNIQUE(track_id, t))")
    dbmod.add_cue(conn, 7, 12.3456, "warm", "a")
    first = conn.execute("SELECT id FROM light_cues").fetchone()[0]
    dbmod.add_cue(conn, 7, 12.3456, "cool", "b")
    row = conn.execute(
        "SELECT id, preset, label FROM light_cues").fetchone()
    assert row[0] == first
    assert row[1] == "cool" and row[2] == "b"
    cues = dbmod.cues_for(conn, 7)
    assert len(cues) == 1 and cues[0]["preset"] == "cool"
    conn.close()


def test_fixture_lib_role_aliases_are_unambiguous():
    assert fixture_lib.role_of("Speed") == "speed"
    assert fixture_lib.role_of("Pan/Tilt Speed") == "speed"
    assert fixture_lib.role_of("Strobe rate") == "rate"
    assert fixture_lib.role_of("Program") == "program"
    assert fixture_lib.role_of("Auto") == "auto"
    assert fixture_lib.role_of("Macro") == "macro"
    assert fixture_lib.role_of("Pan fine") == "pan_fine"
    assert fixture_lib.role_of("Dimmer") == "dimmer"


def test_show_track_load_clears_fade_and_sequence():
    eng, f = _eng()
    eng.sequences["s"] = Sequence("s", steps=[SeqStep()])
    eng.play_sequence("s")
    eng.apply_look({"f": {"hue": 0.1, "val": 1.0}}, fade=5.0)
    eng.sequences["s"] = Sequence("s", steps=[SeqStep()])
    eng.play_sequence("s")
    eng._cue_fade = {"t0": time.monotonic(), "dur": 5.0,
                     "prev": {"f": (0.0, 0.0, 0.0, 0.0, 0.5, 0.5)}}
    eng.on_event(ShowEvent("track.load", data={"camelot": "8A"}))
    assert eng._cue_fade is None
    assert eng.seq is None
    assert eng.cued is False


# ------------------------------------------------------------------ ключи-кадры
def _cue(cid, t, look=None, preset="look", **label):
    data = dict(label)
    if look is not None:
        data["look"] = look
    return {"id": cid, "t": t, "preset": preset,
            "label": json.dumps(data, ensure_ascii=False)}


def test_cue_timeline_interpolates_all_fixture_fields():
    f = Fixture("f", "moving_head", 1, x=0.5, z=0.5, h=0.9)
    g = Fixture("g", "par_rgb_strobe", 20, x=0.3, z=0.5, h=0.2)
    eng = LightEngine([f, g], bpm=120.0)
    la = {
        "f": {"hue": 0.2, "sat": 1.0, "val": 0.8, "strobe": 0.0,
              "pan": 0.1, "tilt": 0.2},
        "g": {"hue": 0.45, "sat": 0.9, "val": 0.5, "strobe": 0.0,
              "pan": 0.0, "tilt": 1.0},
    }
    lb = {
        "f": {"hue": 0.6, "sat": 0.4, "val": 0.4, "strobe": 0.8,
              "pan": 0.7, "tilt": 0.6},
        "g": {"hue": 0.05, "sat": 0.5, "val": 1.0, "strobe": 0.6,
              "pan": 0.0, "tilt": 1.0},
    }
    cues = [_cue(1, 2.0, la), _cue(2, 6.0, lb)]
    look = eng.timeline_look(cues, 4.0)
    assert look is not None
    assert look["f"]["hue"] == pytest.approx(0.4)
    assert look["f"]["sat"] == pytest.approx(0.7)
    assert look["f"]["val"] == pytest.approx(0.6)
    assert look["f"]["strobe"] == pytest.approx(0.4)
    assert look["f"]["pan"] == pytest.approx(0.4)
    assert look["f"]["tilt"] == pytest.approx(0.4)
    # hue идёт по кратчайшему пути: 0.45 -> 0.05 через 0.25
    assert look["g"]["hue"] == pytest.approx(0.25)
    assert look["g"]["val"] == pytest.approx(0.75)
    # до первого ключа держится первый, после последнего — последний
    assert eng.timeline_look(cues, 0.0)["f"]["hue"] == pytest.approx(0.2)
    assert eng.timeline_look(cues, 20.0)["f"]["hue"] == pytest.approx(0.6)
    # применение в движок и запрет при ручном режиме
    applied = eng.apply_timeline(cues, 4.0)
    assert applied is not None
    assert eng.states["f"].hue == pytest.approx(0.4)
    assert eng.states["g"].hue == pytest.approx(0.25)
    assert eng.states["f"].pan == pytest.approx(0.4)
    assert eng.cued is True and eng.manual is False
    eng.manual = True
    assert eng.apply_timeline(cues, 6.0) is None
    assert eng.states["f"].hue == pytest.approx(0.4)
    # тот же ключ, но с cut у следующего — держится до его момента
    cut_cues = [_cue(1, 2.0, la), _cue(2, 6.0, lb, cut=True)]
    assert eng.timeline_look(cut_cues, 5.99)["f"]["hue"] == pytest.approx(0.2)
    assert eng.timeline_look(cut_cues, 6.0)["f"]["hue"] == pytest.approx(0.6)


def test_cue_timeline_hold_follow_and_legacy_scene():
    eng, f = _eng("par_rgb_strobe")
    g = Fixture("g", "par_3ch", 20, x=0.3, z=0.5, h=0.2)
    eng.fixtures.append(g)
    eng.states["g"] = type(eng.states["f"])()
    la = {"f": {"hue": 0.0, "sat": 1.0, "val": 1.0},
          "g": {"hue": 0.0, "sat": 1.0, "val": 1.0}}
    lb = {"f": {"hue": 0.4, "sat": 1.0, "val": 1.0},
          "g": {"hue": 0.4, "sat": 1.0, "val": 1.0}}
    # второй ключ должен сработать через 4 с после первого (hold+follow),
    # а не в свои 10 с: на 2 с — середина перехода
    cues = [_cue(1, 1.0, la, hold=4.0, follow=True), _cue(2, 10.0, lb)]
    look = eng.timeline_look(cues, 3.0)
    assert look["f"]["hue"] == pytest.approx(0.2)
    # старый ключ-сцена без снимка работает как снимок этой сцены
    legacy = [{"id": 9, "t": 0.0, "preset": "red", "label": ""}]
    look = eng.timeline_look(legacy, 1.0)
    assert look is not None and set(look) == {"f", "g"}
    for name in ("f", "g"):
        sc = SCENES["red"]
        assert look[name]["hue"] == pytest.approx(sc.hue % 1.0)
        assert look[name]["sat"] == pytest.approx(sc.sat)
        assert look[name]["val"] == pytest.approx(sc.val)
        assert look[name]["strobe"] == pytest.approx(sc.strobe)
    # снимок важнее названия сцены в preset
    snap = [{"id": 10, "t": 0.0, "preset": "red",
             "label": json.dumps({"look": {
                 "f": {"hue": 0.6, "sat": 0.5, "val": 0.7}}})}]
    eng.manual = False
    eng.apply_timeline(snap, 0.0)
    assert eng.states["f"].hue == pytest.approx(0.6)
    assert eng.states["f"].sat == pytest.approx(0.5)
    assert eng.states["g"].hue == pytest.approx(0.58, abs=0.05)
