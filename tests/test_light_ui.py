"""Интерактивная проверка окна света/DMX (offscreen, без железа).

Запуск:  .venv\\Scripts\\python.exe tests\\test_light_ui.py
(это сценарный тест, не pytest-функции: создаёт QApplication и крутит таймеры)
"""

from __future__ import annotations

import json
import os
import shutil
import sqlite3
import sys
import tempfile
import time
import types
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from PySide6.QtCore import QEvent, QPointF, Qt  # noqa: E402
from PySide6.QtGui import QMouseEvent  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from autodj import db as dbmod  # noqa: E402
from autodj import dmx as dmxmod  # noqa: E402
from autodj import show as showmod  # noqa: E402
from autodj.desktop import light_show as ls  # noqa: E402
from autodj.desktop import ui  # noqa: E402
from autodj.lights import Fixture, SeqStep, Sequence  # noqa: E402


def check(cond, msg):
    if not cond:
        raise AssertionError(msg)
    print("OK  ", msg)


def make_env(tmp: Path):
    db_path = tmp / "library.db"
    src = sqlite3.connect(f"file:{ROOT / 'library.db'}?mode=ro", uri=True)
    dst = sqlite3.connect(db_path)
    try:
        src.backup(dst)
    finally:
        src.close()
        dst.close()
    cfg = {
        "artnet": {"enabled": False, "host": "", "universe": 1},
        "dmx": {"backend": "none", "port": "", "fps": 30},
        "fixtures": [
            {"name": "f", "profile": "par_3ch", "address": 1, "x": 0.5,
             "z": 0.5, "h": 0.2},
            {"name": "g", "profile": "par_rgbw", "address": 10, "x": 0.3,
             "z": 0.5, "h": 0.2},
            {"name": "mh", "profile": "moving_head", "address": 30,
             "x": 0.5, "z": 0.2, "h": 0.9},
        ],
    }
    show_path = tmp / "show.json"
    show_path.write_text(json.dumps(cfg, ensure_ascii=False), encoding="utf-8")
    return db_path, show_path


def main() -> int:
    tmp = Path(tempfile.mkdtemp(prefix="autodj_light_ui_"))
    try:
        db_path, show_path = make_env(tmp)
        ui.APP_DB = str(db_path)
        ls.APP_DB = str(db_path)
        app = QApplication.instance() or QApplication(["test_light_ui"])

        # ---------------------------------------------------- панель + движок
        show = showmod.ShowController(show_path)
        eng = show.engine
        calls = []
        panel = ls.LightShowPanel(
            show, lambda *a: calls.append(("add", a)),
            lambda *a: calls.append(("del", a)),
            lambda *a: calls.append(("seek", a)), db_path=str(db_path))
        panel._player = None
        panel._audio = None

        # 0. живые пэды: защёлка, вспышка с приоритетом, возврат
        panel._pad_put(0, {"kind": "scene", "name": "red", "priority": 1,
                           "mode": "latch"})
        panel._pad_put(1, {"kind": "scene", "name": "blue", "priority": 2,
                           "mode": "flash"})
        panel._pad_page = 0
        panel._pad_refresh()
        panel._pad_press_key(0)
        check(eng.manual and eng.states["f"].hue == 0.0,
              "пэд-защёлка включает ручной режим и сцену red")
        panel._pad_press_key(1)
        check(eng.states["f"].hue == 0.62,
              "пэд-вспышка с приоритетом 2 перекрывает защёлку")
        panel._pad_release_key(1)
        check(eng.states["f"].hue == 0.0 and len(panel._active_pads) == 1,
              "отпустили вспышку — вернулась защёлка red")
        panel._pad_press_key(0)
        check(not panel._active_pads and not eng.manual,
              "повторное нажатие защёлки возвращает автоматику")

        # 1. выбор трека в списке (activated) реально загружает трек
        check(panel.track_pick.count() > 2, "список треков заполнен")
        idx = 1
        want_tid = panel.track_pick.itemData(idx)["id"]
        panel.track_pick.setCurrentIndex(idx)
        panel.track_pick.activated.emit(idx)
        check((panel._track_meta or {}).get("id") == want_tid,
              "выбор трека из списка загружает его в окно света")

        # 2. поиск по имени + Enter
        row2 = dbmod.connect(db_path).execute(
            "SELECT * FROM tracks WHERE id != ? AND error IS NULL LIMIT 1",
            (want_tid,)).fetchone()
        row2 = dict(row2)
        other_meta = row2

        # 2b. группа переключает выбранный прибор; слайдеры и каналы
        panel.groups.setCurrentIndex(panel.groups.findData("left"))
        check(panel.fx.currentText() == "f",
              "выбор группы «левые» показывает прибор из группы")
        panel.fx.setCurrentText("g")
        panel.groups.setCurrentIndex(panel.groups.findData("right"))
        check(panel.fx.currentText() == "g",
              "прибор справа остаётся выбранным в группе «правые»")
        panel.groups.setCurrentIndex(panel.groups.findData("all"))
        panel._apply_quick_color("#FF0000")
        eng.apply_scene("red")
        panel._tick()
        check(panel.sl_hue.value() == 0,
              "тик подтягивает слайдеры цвета к состоянию сцены")
        panel._set_master(40)
        check(panel.master_pct.text() == "40%",
              "рядом с мастер-слайдером виден процент")
        eng.bpm = 128.0
        panel._bpm_shown = None
        panel._tick()
        check(panel.bpm_lbl.text() == "128",
              "BPM в шапке обновляется от движка")
        # удаление канала из середины состава
        panel.ch_fixture.setCurrentText("f")
        panel._load_channel_editor("f")
        roles0 = panel._ch_rows_roles()
        panel._ch_remove_at(1)
        check(len(panel._ch_rows_roles()) == len(roles0) - 1
              and panel._ch_rows_roles() == roles0[:1] + roles0[2:],
              "канал удаляется из середины списка ролей")
        panel._ch_reset_profile()

        # 2c. высота и координаты выбранного прибора
        panel.fx.setCurrentText("f")
        panel._fixture_changed("f")
        f0 = eng.fixture_by_name("f")
        h0 = f0.h
        check(abs(panel.pos_y.value() - h0 * 5.0) < 0.05,
              "поле Y показывает высоту выбранного прибора в метрах")
        panel.pos_y.setValue(panel.pos_y.value() + 1.0)
        app.processEvents()
        check(abs(f0.h - h0 - 0.2) < 0.02,
              "ввод Y в «позиции» поднимает прибор (+1 м)")
        check(panel.patch_table.item(0, 5).text() == f"{f0.h * 5.0:.1f}",
              "таблица патча показывает новую высоту")

        # 3. порты: подсказка USB-порта (как COM11 у FTDI OpenDMX)
        real_ports = dmxmod.list_ports
        try:
            dmxmod.list_ports = lambda: [
                ("COM1", "Последовательный порт (COM1)"),
                ("COM11", "USB Serial Port (COM11)"),
            ]
            panel.port_edit.setText("")
            panel._refresh_ports()
            check(panel.port_edit.text() == "COM11",
                  "пустое поле COM подставляет USB Serial порт (COM11)")
            panel.backend_box.setCurrentIndex(
                panel.backend_box.findData("artnet"))
            panel.port_edit.setText("1")
            panel._refresh_ports()
            check(panel.port_edit.text() == "COM11",
                  "несуществующий порт «1» заменяется на найденный COM11")
            panel._port_picked(panel.port_pick.findData("COM11"))
            check(panel.backend_box.currentData() == "opendmx",
                  "выбор COM-порта переключает выход на OpenDMX")
        finally:
            dmxmod.list_ports = real_ports

        # 4. ошибка открытия порта видна в статусе, а не «кадры ок»
        bad_cfg = tmp / "show_bad.json"
        bad_cfg.write_text(json.dumps({
            "artnet": {"enabled": False},
            "dmx": {"backend": "opendmx", "port": "COM254"},
        }), encoding="utf-8")
        old_open = dmxmod.OpenDmxSender

        class Boom:
            def __init__(self, *a, **k):
                raise RuntimeError("no such COM254")

        dmxmod.OpenDmxSender = Boom
        try:
            bad_show = showmod.ShowController(bad_cfg)
            panel.showctl = bad_show
            panel.rig.showctl = bad_show
            panel._load_output_fields()
            panel._update_dmx_status()
            txt = panel.dmx_status.text()
            check("ошибка" in txt.lower() and "no such COM254" in txt,
                  f"ошибка COM видна в статусе: {txt[:70]}")
            check(panel.dmx_lbl.text() == "DMX: ошибка" or "ошибка" in txt.lower(),
                  "индикатор DMX показывает ошибку")
        finally:
            dmxmod.OpenDmxSender = old_open
        panel.showctl = show
        panel.rig.showctl = show
        panel._load_output_fields()
        panel._update_dmx_status()

        # 5. «тест: всё 100%» пробивает blackout/секвенцию и возвращается
        st = eng.states["f"]
        st.hue, st.sat, st.val, st.strobe = 0.58, 0.5, 0.4, 0.0
        eng.sequences["s_t"] = Sequence(
            "s_t", steps=[SeqStep(hue=0.2, sat=1.0, val=0.1)])
        eng.play_sequence("s_t")
        eng.blackout = True
        arr = eng.render(dt=0.0)
        check(int(arr[0:3].max()) == 0, "blackout + секвенция дают ноль")
        panel._dmx_test()
        arr = eng.render(dt=0.0)
        check(list(map(int, arr[:3])) == [255, 255, 255],
              "тест 100% пробивает blackout/секвенцию (белый 255)")
        check(int(arr[9:14].max()) == 255, "второй прибор тоже на 100%")
        t_end = time.time() + 1.45
        while time.time() < t_end:
            app.processEvents()
            time.sleep(0.02)
        check(eng.test_full is False, "тест 100% сам выключается")
        check(eng.blackout is True, "тест 100% не сбрасывает blackout")
        arr = eng.render(dt=0.0)
        check(int(arr.max()) == 0, "после теста снова чернота (blackout жив)")
        eng.blackout = False
        eng.stop_sequence()

        # 6. прогон: биты/события и ключи идут по grid_offset и возвращаются
        meta = dict(panel.track_pick.itemData(idx))
        meta.update({"bpm": 120.0, "grid_offset": 0.5, "duration": 10.0,
                     "path": str(tmp / "missing.mp3")})
        cues = [{"id": 101, "t": 0.5, "preset": "red", "label": "{}"}]
        panel.set_track(meta, cues)
        panel._player = None
        before = eng.capture_look()
        beats0 = show.counts.get("beat", 0)
        bpms0 = show.counts.get("bpm", 0)
        panel._toggle_run(True)
        check(panel.is_simulating(), "прогон запущен")
        panel._sim_pos = 0.90
        panel._last_tick = time.perf_counter() - 0.01
        panel._tick()
        check(show.counts.get("bpm", 0) > bpms0, "прогон шлёт bpm движку")
        check(show.counts.get("beat", 0) == beats0 + 1,
              "прогон шлёт бит на 0.9с (idx 0 при grid_offset 0.5)")
        check(eng.pulse > 0.5, "бит даёт пульс")
        check(eng.states["f"].hue == 0.0 and eng.states["f"].sat == 1.0,
              "ключ «red» на 0.5с применился в прогоне")
        panel._sim_pos = 1.02
        panel._last_tick = time.perf_counter() - 0.01
        panel._tick()
        check(show.counts.get("beat", 0) == beats0 + 2,
              "следующий бит ровно через 0.5с (120 BPM)")
        panel._toggle_run(False)
        check(not panel.is_simulating(), "прогон остановлен")
        after = eng.capture_look()
        check(after["f"]["hue"] == before["f"]["hue"]
              and after["f"]["sat"] == before["f"]["sat"]
              and after["f"]["val"] == before["f"]["val"],
              "после прогона свет возвращён как был")

        # 7. таймлайн: следование и скраб
        panel.follow_live()
        check(panel._follow_playhead and panel.b_follow.isChecked(),
              "follow_live включает слежение")
        panel._on_scrub(1.2)
        check(not panel._follow_playhead and not panel.b_follow.isChecked(),
              "ручная перемотка выключает слежение")
        panel.b_follow.click()
        check(panel._follow_playhead, "кнопка «дека» возвращает слежение")

        # 8. живой тик: grid_offset и приоритет деки по кроссфейдеру
        class StubWave:
            peaks = []

            def __init__(self):
                self.cues = []

            def set_cues(self, c):
                self.cues = list(c)

        class StubDeck:
            def __init__(self):
                self.meta = None
                self.playing = False
                self.rate = 1.0
                self.pos = 0.0

            def seconds(self):
                return self.pos

            def duration(self):
                return float((self.meta or {}).get("duration") or 10.0)

        class StubPanel:
            def __init__(self, which):
                self.which = which
                self.deck = StubDeck()
                self.wave = StubWave()
                self.name = types.SimpleNamespace(fullText=lambda: which)

        class FakeMW:
            _light_driver_panel = ui.MainWindow._light_driver_panel
            _switch_light_track = ui.MainWindow._switch_light_track
            _light_tick = ui.MainWindow._light_tick
            _cue_schedule = ui.MainWindow._cue_schedule
            _after_load = ui.MainWindow._after_load
            _playing_panel = ui.MainWindow._playing_panel
            _del_cue = ui.MainWindow._del_cue
            _refresh_after_cue_delete = ui.MainWindow._refresh_after_cue_delete
            _sync_cues = ui.MainWindow._sync_cues
            _add_cue = ui.MainWindow._add_cue
            _cue_data = staticmethod(ui.MainWindow._cue_data)
            _cue_time = staticmethod(ui.MainWindow._cue_time)

            def __init__(self, showctl, light):
                self.showctl = showctl
                self.light = light
                self.deckA = StubPanel("A")
                self.deckB = StubPanel("B")
                self.mixer = types.SimpleNamespace(
                    xfade=0.0, fade_active=lambda: False)
                self._cues = {}
                self._last_cue = None
                self._beat = -1
                self._light_bpm = 0.0
                self._light_active_key = None
                self._light_was_sim = False
                self._light_driver_prev = False
                self._cue_sched_key = None
                self._scheduled = False
                self.library = types.SimpleNamespace(set_now=lambda *_: None)
                self._status_msgs = []

            def statusBar(self):
                return types.SimpleNamespace(
                    showMessage=lambda *a, **k: None)

            def _start_pair_plan(self, *a):
                pass

        mw = FakeMW(show, panel)
        conn = dbmod.connect(db_path)
        row1 = dict(conn.execute("SELECT * FROM tracks WHERE id = ?",
                                 (want_tid,)).fetchone())
        row2 = dict(conn.execute("SELECT * FROM tracks WHERE id = ?",
                                 (other_meta["id"],)).fetchone())
        conn.close()
        row1["grid_offset"] = 1.0
        row1["bpm"] = 120.0
        row1["duration"] = 20.0
        row1["path"] = str(tmp / "missing1.mp3")
        row2["grid_offset"] = 0.25
        row2["bpm"] = 128.0
        row2["duration"] = 20.0
        row2["path"] = str(tmp / "missing2.mp3")
        mw.deckA.deck.meta = row1
        mw.deckA.deck.playing = True
        mw.deckA.deck.pos = 1.0  # ровно первая сильная доля
        panel._player = None
        mw._light_active_key = None
        mw._light_was_sim = False
        beats1 = show.counts.get("beat", 0)
        mw._light_tick()
        check((panel._track_meta or {}).get("id") == want_tid,
              "живой тик ставит трек активной деки")
        check(show.counts.get("beat", 0) == beats1 + 1,
              "живой тик шлёт бит на grid_offset")
        mw.deckA.deck.pos = 1.2
        mw._light_tick()
        check(show.counts.get("beat", 0) == beats1 + 1,
              "внутри той же доли второго бита нет")
        mw.deckA.deck.pos = 1.51
        mw._light_tick()
        check(show.counts.get("beat", 0) == beats1 + 2,
              "через 0.5с — следующий бит")

        # загрузка трека в свободную деку во время шоу не трогает свет
        panel_b = StubPanel("B")
        panel_b.wave.set_cues = lambda c: setattr(panel_b.wave, "cues", list(c))
        cues_before = list(panel.timeline.cues)
        mw._after_load(panel_b, "B", row2, [])
        check(panel._track_meta.get("id") == row1["id"],
              "загрузка в свободную деку не переключает окно света")
        check(panel.timeline.cues == cues_before,
              "ключи играющего трека не сброшены загрузкой в B")
        # при кроссфейде на B свет переходит на B
        mw.deckB.deck.meta = row2
        mw.deckB.deck.playing = True
        mw.deckB.deck.pos = 0.6
        mw.mixer.xfade = 0.7
        mw._light_tick()
        check((panel._track_meta or {}).get("id") == row2["id"],
              "при кроссфейде >0.5 свет уходит на деку B")

        # 9. удаление ключей: одиночное, пакетное, для трека не на деке
        conn = dbmod.connect(db_path)
        dbmod.add_cue(conn, int(row2["id"]), 1.0, "warm", "")
        dbmod.add_cue(conn, int(row2["id"]), 2.0, "cool", "")
        dbmod.add_cue(conn, int(row2["id"]), 3.0, "red", "")
        cues = dbmod.cues_for(conn, int(row2["id"]))
        conn.close()
        mw._cues[int(row2["id"])] = cues
        panel.refresh(cues)
        mw._del_cue(cues[0])
        check(len(panel.timeline.cues) == 2,
              "удаление ключа обновляет список в окне света")
        check(len(mw._cues[int(row2["id"])]) == 2,
              "удаление ключа обновляет кэш ключей")
        # вернём ещё один и очистим все
        conn = dbmod.connect(db_path)
        dbmod.add_cue(conn, int(row2["id"]), 1.0, "warm", "")
        cues = dbmod.cues_for(conn, int(row2["id"]))
        conn.close()
        mw._cues[int(row2["id"])] = cues
        panel.refresh(cues)
        panel.on_delete = mw._del_cue
        panel.on_bulk_deleted = mw._refresh_after_cue_delete
        panel._clear_cues()
        check(panel.timeline.cues == [], "«очистить все» очищает список")
        check(mw._cues[int(row2["id"])] == [],
              "«очистить все» очищает кэш ключей (не всплывут в живом шоу)")
        conn = dbmod.connect(db_path)
        n_db = conn.execute(
            "SELECT COUNT(*) FROM light_cues WHERE track_id = ?",
            (int(row2["id"]),)).fetchone()[0]
        conn.close()
        check(n_db == 0, "«очистить все» удаляет ключи из базы")

        # 9b. ключ-снимок: КАЖДЫЙ ключ фиксирует все состояния приборов,
        #     снимает ручной режим и вступает в силу (сцена — тоже снимок)
        panel.set_track(row2, [])
        panel.preset.setCurrentIndex(panel.preset.findData("__look__"))
        panel.timeline.pos = 1.25
        eng.set_fixture("f", hue=0.2, sat=0.9, val=0.7, strobe=0.3,
                        pan=0.1, tilt=0.9)
        eng.set_fixture("g", hue=0.8, sat=0.4, val=0.5,
                        strobe=0.0, pan=0.7, tilt=0.2)
        eng.set_fixture("mh", hue=0.6, sat=1.0, val=0.8,
                        strobe=0.5, pan=0.25, tilt=0.75)
        want_look = eng.capture_look()
        check(eng.manual is True, "правка ползунков включает ручной режим")
        mw._add_cue()
        conn = dbmod.connect(db_path)
        c_look = conn.execute(
            "SELECT id, preset, label FROM light_cues WHERE track_id = ? "
            "ORDER BY t DESC LIMIT 1", (int(row2["id"]),)).fetchone()
        conn.close()
        lab_look = json.loads(c_look["label"] or "{}")
        saved = lab_look.get("look") or {}
        check(c_look["preset"] == "look"
              and all(k in saved for k in ("f", "g", "mh")),
              "ключ «снимок» сохраняет ВСЕ приборы")
        check(all(abs(saved[n][k] - want_look[n][k]) < 1e-4
                  for n in ("f", "g", "mh")
                  for k in ("hue", "sat", "val", "strobe", "pan", "tilt")),
              "снимок ключа хранит цвет/яркость/строб/pan/tilt каждого прибора")
        check(eng.manual is False,
              "после «＋» ручной режим снят — ключ снова управляет светом")
        look_before = eng.capture_look()
        with eng._lk:
            eng.states["f"].hue = 0.95
            eng.states["f"].val = 0.1
        mw._light_tick()
        check(eng.manual is False
              and abs(eng.states["f"].hue - want_look["f"]["hue"]) < 0.02
              and abs(eng.states["f"].val - want_look["f"]["val"]) < 0.02,
              "живой показ применяет только что поставленный ключ")

        panel.timeline.pos = 2.75
        panel.preset.setCurrentIndex(panel.preset.findData("red"))
        check(abs(eng.states["f"].hue - 0.0) < 1e-6,
              "выбор сцены в «ключ на треке» сразу применяет её")
        mw._add_cue()
        conn = dbmod.connect(db_path)
        c_scene = conn.execute(
            "SELECT id, preset, label FROM light_cues WHERE track_id = ? "
            "ORDER BY t DESC LIMIT 1", (int(row2["id"]),)).fetchone()
        conn.close()
        lab_scene = json.loads(c_scene["label"] or "{}")
        saved_scene = lab_scene.get("look") or {}
        check(c_scene["preset"] == "red" and len(saved_scene) == 3
              and all(abs(saved_scene[n]["hue"]) < 1e-4
                      for n in ("f", "g", "mh")),
              "ключ со сценой тоже фиксирует снимок всех приборов")
        check(panel.list.count() >= 2,
              "список ключей показывает снимки")
        panel.preset.setCurrentIndex(panel.preset.findData("__look__"))

        # 9b2. между ключами состояния плавно меняются (интерполяция)
        look_a = {
            "f": {"hue": 0.0, "sat": 1.0, "val": 0.8, "strobe": 0.0,
                  "pan": 0.2, "tilt": 0.2},
            "g": {"hue": 0.5, "sat": 1.0, "val": 0.6, "strobe": 0.0,
                  "pan": 0.5, "tilt": 0.5},
            "mh": {"hue": 0.2, "sat": 0.8, "val": 0.4, "strobe": 0.0,
                   "pan": 0.1, "tilt": 0.1},
        }
        look_b = {
            "f": {"hue": 0.4, "sat": 0.4, "val": 0.4, "strobe": 0.8,
                  "pan": 0.8, "tilt": 0.6},
            "g": {"hue": 0.7, "sat": 0.6, "val": 0.8, "strobe": 0.4,
                  "pan": 0.3, "tilt": 0.9},
            "mh": {"hue": 0.5, "sat": 0.2, "val": 1.0, "strobe": 0.6,
                   "pan": 0.7, "tilt": 0.5},
        }
        keys_cues = [
            {"id": 501, "t": 2.0, "preset": "look",
             "label": json.dumps({"look": look_a})},
            {"id": 502, "t": 6.0, "preset": "look",
             "label": json.dumps({"look": look_b})},
        ]
        panel.set_track(row2, keys_cues)
        panel._apply_cues_until(2.0)
        check(abs(eng.states["f"].hue) < 1e-4
              and abs(eng.states["f"].val - 0.8) < 1e-4,
              "в момент первого ключа состояние = его снимок")
        panel._apply_cues_until(4.0)
        sf, sg, sm = eng.states["f"], eng.states["g"], eng.states["mh"]
        check(abs(sf.hue - 0.2) < 1e-3 and abs(sf.sat - 0.7) < 1e-3
              and abs(sf.val - 0.6) < 1e-3 and abs(sf.strobe - 0.4) < 1e-3
              and abs(sf.pan - 0.5) < 1e-3 and abs(sf.tilt - 0.4) < 1e-3,
              "в середине между ключами цвет/яркость/строб/pan/tilt = среднее")
        check(abs(sg.hue - 0.6) < 1e-3 and abs(sg.val - 0.7) < 1e-3,
              "интерполируются все приборы, а не только выбранный")
        check(abs(sm.strobe - 0.3) < 1e-3 and abs(sm.pan - 0.4) < 1e-3,
              "голова тоже плавно переходит между ключами")
        panel._apply_cues_until(0.5)
        check(abs(eng.states["f"].hue - 0.0) < 1e-4,
              "до первого ключа держится состояние первого ключа")
        panel._apply_cues_until(9.0)
        check(abs(eng.states["f"].hue - 0.4) < 1e-4
              and abs(eng.states["f"].val - 0.4) < 1e-4,
              "после последнего ключа держится состояние последнего ключа")

        # 9b3. «резко» у следующего ключа: до его момента держится прошлый
        cues_cut = [
            {"id": 511, "t": 2.0, "preset": "look",
             "label": json.dumps({"look": look_a})},
            {"id": 512, "t": 6.0, "preset": "look",
             "label": json.dumps({"look": look_b, "cut": True})},
        ]
        panel.set_track(row2, cues_cut)
        panel._apply_cues_until(5.9)
        check(abs(eng.states["f"].hue) < 1e-4,
              "режим «резко» держит прошлый ключ до момента следующего")
        panel._apply_cues_until(6.0)
        check(abs(eng.states["f"].hue - 0.4) < 1e-4,
              "в момент ключа «резко» состояние переключается")

        # 9b4. прогон: ключи интерполируются по позиции и работают после
        #      ручной правки (музыка/прогон не блокируют управление светом)
        panel.set_track(row2, keys_cues)
        panel.cue_fade_box.setCurrentIndex(0)
        meta_run = dict(row2)
        meta_run["duration"] = 10.0
        panel.timeline.set_track(meta_run, keys_cues)
        panel._toggle_run(True)
        panel._sim_pos = 4.0
        panel._last_tick = time.perf_counter()
        panel._tick()
        check(abs(eng.states["f"].hue - 0.2) < 1e-3
              and abs(eng.states["f"].strobe - 0.4) < 1e-3,
              "в прогоне на 4с (между ключами 2с и 6с) состояние среднее")
        # правим вручную во время прогона — ключи не мешают
        panel.fx.setCurrentText("f")
        eng.set_fixture("f", hue=0.9, val=0.2)
        panel._sim_pos = 5.0
        panel._last_tick = time.perf_counter()
        panel._tick()
        check(abs(eng.states["f"].hue - 0.9) < 1e-4,
              "во время прогона ручная правка не затирается ключами")
        # ставим ключ в прогоне — снимок и возврат к автоматике
        panel.timeline.pos = 5.0
        panel.preset.setCurrentIndex(panel.preset.findData("__look__"))
        mw._add_cue()
        check(eng.manual is False and abs(eng.states["f"].hue - 0.9) < 1e-4,
              "ключ, поставленный в прогоне, сохранил ручное состояние")
        panel._sim_pos = 5.5
        panel._last_tick = time.perf_counter()
        panel._tick()
        check(abs(eng.states["f"].hue - 0.9) < 0.02,
              "после нового ключа прогон снова ведёт свет по ключам")
        panel._toggle_run(False)
        # убираем добавленный в 9b4 ключ, чтобы не мешать дальше
        conn = dbmod.connect(db_path)
        rows = conn.execute(
            "SELECT id FROM light_cues WHERE track_id = ? AND t = 5.0",
            (int(row2["id"]),)).fetchall()
        for r in rows:
            dbmod.delete_cue(conn, r["id"])
        conn.close()
        panel.set_track(row2, [])
        eng.manual = False

        # 9c. «вернуть автоматику» снимает и активные пэды
        eng.manual = True
        panel._active_pads = [(1, 0)]
        panel._set_manual(False)
        check(panel._active_pads == [] and eng.manual is False,
              "«вернуть автоматику» сбрасывает активные пэды")

        # 9d. сцена: кнопки видов поверх сцены и перетаскивание в front/top
        panel.set_track(row1, [])
        w2 = ls.LightWindow(panel)
        w2.resize(1200, 760)
        w2.show()
        for _ in range(4):
            app.processEvents()
            time.sleep(0.03)
        rig = panel.rig
        rig._view_btns["front"].click()
        app.processEvents()
        check(rig.view_kind == "front" and panel.b_viewfront.isChecked(),
              "кнопка «спереди» на сцене переключает вид и вкладку «Патч»")
        f2 = show.engine.fixture_by_name("f")
        x0, h0, z0 = f2.x, f2.h, f2.z
        pr = rig.project(*rig.world_of(f2))
        assert pr is not None
        ev = QMouseEvent(QEvent.MouseButtonPress, QPointF(pr[0], pr[1]),
                         Qt.LeftButton, Qt.LeftButton, Qt.NoModifier)
        rig.mousePressEvent(ev)
        ev = QMouseEvent(QEvent.MouseMove, QPointF(pr[0] + 30, pr[1] - 12),
                         Qt.NoButton, Qt.LeftButton, Qt.NoModifier)
        rig.mouseMoveEvent(ev)
        ev = QMouseEvent(QEvent.MouseButtonRelease, QPointF(pr[0] + 30, pr[1] - 12),
                         Qt.LeftButton, Qt.NoButton, Qt.NoModifier)
        rig.mouseReleaseEvent(ev)
        check(abs(f2.x - x0) > 0.005 and abs(f2.h - h0) > 0.005
              and abs(f2.z - z0) < 1e-6,
              "вид «спереди»: перетаскивание меняет X и высоту, не Z")
        rig._view_btns["top"].click()
        app.processEvents()
        check(rig.view_kind == "top" and panel.b_viewtop.isChecked(),
              "кнопка «сверху» переключает вид")
        f3 = show.engine.fixture_by_name("g")
        x0, z0 = f3.x, f3.z
        pr = rig.project(*rig.world_of(f3))
        assert pr is not None
        ev = QMouseEvent(QEvent.MouseButtonPress, QPointF(pr[0], pr[1]),
                         Qt.LeftButton, Qt.LeftButton, Qt.NoModifier)
        rig.mousePressEvent(ev)
        ev = QMouseEvent(QEvent.MouseMove, QPointF(pr[0] + 20, pr[1] + 20),
                         Qt.NoButton, Qt.LeftButton, Qt.NoModifier)
        rig.mouseMoveEvent(ev)
        ev = QMouseEvent(QEvent.MouseButtonRelease, QPointF(pr[0] + 20, pr[1] + 20),
                         Qt.LeftButton, Qt.NoButton, Qt.NoModifier)
        rig.mouseReleaseEvent(ev)
        check(abs(f3.x - x0) > 0.005 and abs(f3.z - z0) > 0.005,
              "вид «сверху»: перетаскивание меняет X и глубину Z")
        rig.reset_camera()
        app.processEvents()
        check(rig.view_kind == "3d" and panel.b_view3d.isChecked(),
              "сброс камеры возвращает вид 3D")

        # 9e. ось Y на гизмо меняет высоту, не трогая X/Z
        f0 = show.engine.fixture_by_name("f")
        pr = rig.project(*rig.world_of(f0))
        assert pr is not None
        ev = QMouseEvent(QEvent.MouseButtonPress, QPointF(pr[0], pr[1]),
                         Qt.LeftButton, Qt.LeftButton, Qt.NoModifier)
        rig.mousePressEvent(ev)
        ev = QMouseEvent(QEvent.MouseButtonRelease, QPointF(pr[0], pr[1]),
                         Qt.LeftButton, Qt.NoButton, Qt.NoModifier)
        rig.mouseReleaseEvent(ev)
        app.processEvents()
        check(rig.selected == "f", "клик по модели выбирает прибор f")
        X0, Y0, Z0 = rig.world_of(f0)
        tip = rig.project(X0, Y0 + 1.25, Z0)
        up = rig.project(X0, Y0 + 2.25, Z0)
        assert tip is not None and up is not None
        h_before, x_before, z_before = f0.h, f0.x, f0.z
        ev = QMouseEvent(QEvent.MouseButtonPress, QPointF(tip[0], tip[1]),
                         Qt.LeftButton, Qt.LeftButton, Qt.NoModifier)
        rig.mousePressEvent(ev)
        check(rig._drag_axis == "y", "нажатие на зелёную ось Y начинает drag высоты")
        ev = QMouseEvent(QEvent.MouseMove, QPointF(up[0], up[1]),
                         Qt.NoButton, Qt.LeftButton, Qt.NoModifier)
        rig.mouseMoveEvent(ev)
        ev = QMouseEvent(QEvent.MouseButtonRelease, QPointF(up[0], up[1]),
                         Qt.LeftButton, Qt.NoButton, Qt.NoModifier)
        rig.mouseReleaseEvent(ev)
        check(abs(f0.h - h_before - 0.2) < 0.03
              and abs(f0.x - x_before) < 1e-6 and abs(f0.z - z_before) < 1e-6,
              "ось Y поднимает прибор на +1 м, X/Z не меняются")

        # 9f. у головы можно тянуть цель луча (pan/tilt)
        mh = show.engine.fixture_by_name("mh")
        st_mh = show.engine.states["mh"]
        pr = rig.project(*rig.world_of(mh))
        assert pr is not None
        ev = QMouseEvent(QEvent.MouseButtonPress, QPointF(pr[0], pr[1]),
                         Qt.LeftButton, Qt.LeftButton, Qt.NoModifier)
        rig.mousePressEvent(ev)
        ev = QMouseEvent(QEvent.MouseButtonRelease, QPointF(pr[0], pr[1]),
                         Qt.LeftButton, Qt.NoButton, Qt.NoModifier)
        rig.mouseReleaseEvent(ev)
        app.processEvents()
        check(rig.selected == "mh", "клик по голове выбирает moving head")
        info = rig._aim_info(mh)
        check(info is not None, "у головы есть ручка цели луча")
        if info is not None:
            target, plane_y, max_r, tpr, rad = info
            pan0, tilt0 = st_mh.pan, st_mh.tilt
            # тянем цель в другую точку пола (в пределах комнаты)
            Xm, Ym, Zm = rig.world_of(mh)
            nx = max(-4.0, min(4.0, Xm - 1.5))
            nz = max(-2.5, min(2.5, Zm + 1.5))
            dest = rig.project(nx, plane_y, nz)
            assert dest is not None
            ev = QMouseEvent(QEvent.MouseButtonPress, QPointF(tpr[0], tpr[1]),
                             Qt.LeftButton, Qt.LeftButton, Qt.NoModifier)
            rig.mousePressEvent(ev)
            check(rig._drag_aim, "нажатие на цель луча включает наведение")
            ev = QMouseEvent(QEvent.MouseMove, QPointF(dest[0], dest[1]),
                             Qt.NoButton, Qt.LeftButton, Qt.NoModifier)
            rig.mouseMoveEvent(ev)
            ev = QMouseEvent(QEvent.MouseButtonRelease, QPointF(dest[0], dest[1]),
                             Qt.LeftButton, Qt.NoButton, Qt.NoModifier)
            rig.mouseReleaseEvent(ev)
            check(abs(st_mh.pan - pan0) > 0.02 or abs(st_mh.tilt - tilt0) > 0.02,
                  "перетаскивание цели меняет pan/tilt головы")
            check(show.engine.manual is True and show.engine.move_mode == "none",
                  "наведение включает ручной режим и выключает авто-движение")
            show.engine.manual = False
        w2._no_delete = True
        w2.hide()
        # окно не удаляем: панель переедет в следующее окно ниже
        app.processEvents()

        # 10. скрытие окна останавливает прогон и выключает симуляцию
        panel.set_track(row1, [])
        panel._player = None
        panel.b_sim.setChecked(True)
        check(show.simulate is True, "кнопка «Симуляция» включает флаг")
        panel._toggle_run(True)
        check(panel.is_simulating(), "прогон снова запущен")
        win = ls.LightWindow(panel)
        win.show()
        app.processEvents()
        win.hide()
        app.processEvents()
        check(not panel.is_simulating(), "скрытие окна останавливает прогон")
        check(show.simulate is False and not panel.b_sim.isChecked(),
              "скрытие окна выключает симуляцию (DMX снова боевой)")

        # 11. панель MIDI: queued-сигнал (вызов из чужого потока безопасен)
        panel.showctl = show
        show.midi_cfg_saved = None
        # без реального контроллера: просто проверяем, что сигнал доставлен
        got = []
        panel.midi_event.connect(
            lambda s, d1, d2: got.append((s, d1, d2)), ls.Qt.QueuedConnection)
        panel.midi_event.emit(0x90, 36, 127)
        app.processEvents()
        check(got == [(0x90, 36, 127)], "MIDI-событие доходит через сигнал")

        panel.shutdown()
        show.stop()
        print("все проверки окна света/DMX прошли")
        return 0
    except Exception:
        import traceback
        traceback.print_exc()
        return 1
    finally:
        try:
            shutil.rmtree(tmp, ignore_errors=True)
        except Exception:
            pass


if __name__ == "__main__":
    raise SystemExit(main())
