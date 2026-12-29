"""Большое окно света: сцена, секвенсор, ключи, таймлайн трека и прогон.

Идея — как в Lightkey/QLC+: одно окно, где видно сцену, палитру, секвенции
и ключи на таймлайне конкретного трека. Можно «прогнать» трек вслепую
(симуляция) и только потом включать реальный DMX.
"""

from __future__ import annotations

import colorsys
import json
import math
import time
from pathlib import Path

from PySide6.QtCore import QPoint, QRect, QRectF, Qt, QTimer, QUrl, Signal
from PySide6.QtGui import QColor, QIcon, QPainter, QPen, QPixmap
from PySide6.QtWidgets import (
    QAbstractItemView, QApplication, QCheckBox, QComboBox, QDialog,
    QDoubleSpinBox, QFrame, QGridLayout, QHBoxLayout, QHeaderView, QLabel,
    QLineEdit, QListWidget, QListWidgetItem, QPushButton, QScrollArea,
    QSizePolicy, QSlider, QSpinBox, QSplitter, QTabWidget, QTableWidget,
    QTableWidgetItem, QVBoxLayout, QWidget,
)

from .. import db as dbmod
from ..lights import (
    CHANNEL_ROLES, EFFECT_BUILDERS, PRESETS, PROFILES, SCENES, SeqStep, Sequence,
    beat_index, cue_label,
)
from ..show import ShowEvent
from .stage_view import StageView2D

APP_DB = "library.db"

CUE_FADE_CHOICES = [
    ("плавно", 0.0),
    ("резко", 1.0),
]


def fmt_time(t: float) -> str:
    t = max(0.0, float(t or 0))
    return f"{int(t) // 60}:{int(t) % 60:02d}"


class LightWindow(QWidget):
    """Отдельное окно света: при скрытии гасит только предпросмотр.

    Иначе «▶ прогон» продолжает играть звук и крутить свет в скрытом окне,
    а «Симуляция» оставляет живой DMX выключенным.
    """

    def __init__(self, panel, parent=None):
        super().__init__(parent)
        self.setObjectName("LightRoot")
        self.panel = panel
        lw = QVBoxLayout(self)
        lw.setContentsMargins(0, 0, 0, 0)
        if panel is not None:
            lw.addWidget(panel)
            # окно создаётся скрытым — не крутим таймеры сцены и слайдеров
            # в фоне, пока пользователь не откроет свет
            try:
                panel.pause_updates()
            except Exception:  # noqa: BLE001
                pass

    def hideEvent(self, e) -> None:  # noqa: N802
        try:
            self.panel.stop_preview()
        except Exception:  # noqa: BLE001
            pass
        try:
            self.panel.pause_updates()
        except Exception:  # noqa: BLE001
            pass
        super().hideEvent(e)

    def showEvent(self, e) -> None:  # noqa: N802
        try:
            self.panel.resume_updates()
        except Exception:  # noqa: BLE001
            pass
        super().showEvent(e)


class DmxMonitor(QWidget):
    """Живая полоса 512 каналов выбранной линии."""

    def __init__(self, panel, parent=None):
        super().__init__(parent)
        self.panel = panel
        self.setMinimumHeight(110)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)

    def paintEvent(self, e) -> None:  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, False)
        w, h = self.width(), self.height()
        p.fillRect(0, 0, w, h, QColor("#0B0E14"))
        eng = self.panel.showctl.engine
        uni = int(self.panel.mon_universe.currentData() or 1)
        try:
            with eng._lk:
                raw = eng.universes.get(uni)
                arr = raw.copy() if raw is not None else None
        except Exception:  # noqa: BLE001
            arr = eng.universes.get(uni)
        n = 512
        bw = max(1.0, w / n)
        if arr is None:
            p.setPen(QColor("#6B7482"))
            p.drawText(self.rect(), Qt.AlignCenter, "нет данных линии")
            return
        if not arr.any():
            p.setPen(QColor("#4B5563"))
            p.drawText(self.rect().adjusted(0, 0, 0, -18), Qt.AlignCenter,
                       f"линия {uni}: все каналы 0")
        for i in range(min(n, len(arr))):
            v = int(arr[i])
            if v == 0:
                continue
            x = int(i * bw)
            bh = int(v / 255.0 * (h - 14))
            if v > 200:
                col = QColor("#F59E0B")
            elif v > 120:
                col = QColor("#3B82F6")
            else:
                col = QColor(59, 130, 246, 150)
            p.fillRect(x, h - bh, max(1, int(bw)), bh, col)
        p.setPen(QColor("#6B7482"))
        f = p.font()
        f.setPointSize(7)
        p.setFont(f)
        p.drawText(4, h - 2, f"линия {uni} · {int(arr.max())} макс · "
                            f"{int((arr > 0).sum())} каналов активны")


def _hue_color(hue: float, sat: float, val: float) -> QColor:
    r, g, b = colorsys.hsv_to_rgb(hue % 1.0, max(0.0, min(1.0, sat)),
                                  max(0.0, min(1.0, val)))
    return QColor(int(r * 255), int(g * 255), int(b * 255))


class CueTimeline(QWidget):
    """Таймлайн трека: сетка тактов, ключи, бегунок, перетаскивание."""

    scrubbed = Signal(float)
    cue_selected = Signal(object)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumHeight(96)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.duration = 180.0
        self.cues: list[dict] = []
        self.pos = 0.0
        self.bpm = 120.0
        self.grid_offset = 0.0
        self.peaks: list = []
        self._drag = False
        self.setCursor(Qt.SizeHorCursor)
        self.setMouseTracking(True)

    def set_track(self, meta: dict | None, cues: list | None = None,
                  peaks: list | None = None) -> None:
        meta = meta or {}
        self.duration = max(1.0, float(meta.get("duration") or 180.0))
        self.bpm = float(meta.get("bpm") or 120.0)
        self.grid_offset = float(meta.get("grid_offset") or 0.0)
        if cues is not None:
            self.cues = list(cues)
        if peaks is not None:
            self.peaks = list(peaks)
        self.update()

    def set_cues(self, cues: list) -> None:
        self.cues = list(cues or [])
        self.update()

    def set_pos(self, t: float) -> None:
        self.pos = max(0.0, min(self.duration, float(t)))
        self.update()

    # ------------------------------------------------------------ отрисовка
    def paintEvent(self, e) -> None:  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, True)
        w, h = self.width(), self.height()
        p.fillRect(0, 0, w, h, QColor("#0B0E14"))

        # волна трека
        if self.peaks:
            mx = max(1e-6, max(abs(v[1]) for v in self.peaks))
            n = len(self.peaks)
            bw = max(1.0, w / n)
            wp = QPen(QColor(90, 110, 140, 130), 1)
            p.setPen(wp)
            mid = h * 0.62
            for i, v in enumerate(self.peaks):
                x = int(i * bw)
                y1 = mid - v[1] / mx * h * 0.28
                y2 = mid - v[0] / mx * h * 0.28
                p.drawLine(x, int(y1), x, int(y2))

        # сетка тактов
        bpm = max(1.0, self.bpm)
        bar = 4 * 60.0 / bpm
        if bar > 0 and w / max(1e-6, bar) < 900:
            k = 0
            off = self.grid_offset
            while off + k * bar < self.duration:
                t = off + k * bar
                if t >= 0:
                    x = int(t / self.duration * w)
                    strong = (k % 4 == 0)
                    p.setPen(QPen(QColor(255, 255, 255, 24 if strong else 10), 1))
                    p.drawLine(x, 0, x, h)
                k += 1

        # ключи
        for c in self.cues:
            try:
                t = float(c.get("t") or 0)
            except (TypeError, ValueError):
                continue
            if not (0 <= t <= self.duration):
                continue
            x = int(t / self.duration * w)
            preset = str(c.get("preset") or "")
            sc = SCENES.get(preset)
            col = (_hue_color(sc.hue, max(0.6, sc.sat), 1.0)
                   if sc else QColor("#3B82F6"))
            if sc is None:
                try:
                    data = json.loads(c.get("label") or "{}")
                    look = data.get("look") if isinstance(data, dict) else None
                    if isinstance(look, dict) and look:
                        hues = []
                        for v in look.values():
                            if isinstance(v, dict):
                                try:
                                    hues.append(float(v.get("hue", 0.58)))
                                except (TypeError, ValueError):
                                    pass
                        if hues:
                            col = _hue_color(
                                sum(hues) / len(hues), 0.9, 1.0)
                except Exception:  # noqa: BLE001
                    pass
            p.setPen(Qt.NoPen)
            p.setBrush(col)
            p.drawPolygon([QPoint(x - 5, h - 16), QPoint(x + 5, h - 16),
                           QPoint(x, h - 26)])
            p.setPen(QPen(col, 1, Qt.DashLine))
            p.drawLine(x, 0, x, h - 16)

        # бегунок
        xp = int(self.pos / self.duration * w)
        p.setPen(QPen(QColor("#FFFFFF"), 2))
        p.drawLine(xp, 0, xp, h)
        p.setBrush(QColor("#FFFFFF"))
        p.setPen(Qt.NoPen)
        p.drawPolygon([QPoint(xp - 5, 0), QPoint(xp + 5, 0), QPoint(xp, 9)])

        # подписи
        p.setPen(QColor("#8B95A6"))
        f = p.font()
        f.setPointSize(7)
        p.setFont(f)
        p.drawText(QRect(6, 2, 200, 12), Qt.AlignLeft | Qt.AlignVCenter,
                   f"{self.bpm:.0f} BPM · {fmt_time(self.duration)}")

    # ------------------------------------------------------------ мышь
    def _t_at(self, x: float) -> float:
        return max(0.0, min(self.duration,
                            x / max(1, self.width()) * self.duration))

    def mousePressEvent(self, e) -> None:  # noqa: N802
        if e.button() != Qt.LeftButton:
            return
        self._drag = True
        t = self._t_at(e.position().x())
        self.pos = t
        self.scrubbed.emit(t)
        self.update()

    def mouseMoveEvent(self, e) -> None:  # noqa: N802
        if not self._drag:
            return
        t = self._t_at(e.position().x())
        self.pos = t
        self.scrubbed.emit(t)
        self.update()

    def mouseReleaseEvent(self, e) -> None:  # noqa: N802
        self._drag = False


class LightShowPanel(QWidget):
    """Полное окно света: сцена + палитра + секвенсор + ключи + таймлайн."""

    take_deck = Signal()
    midi_event = Signal(int, int, int)

    def __init__(self, show, on_add, on_delete, on_seek, parent=None,
                 db_path: str | None = None):
        super().__init__(parent)
        self.setObjectName("LightRoot")
        self.showctl = show
        self.on_add = on_add
        self.on_delete = on_delete
        self.on_seek = on_seek
        self.db_path = str(db_path or APP_DB)
        self._lock = False
        self._edit_seq: Sequence | None = None
        self._sim_pos = 0.0
        self._sim_playing = False
        self._sim_saved: dict | None = None
        self._sim_beat_idx: int | None = None
        self._sim_bpm = 0.0
        self._sim_seek_target: float | None = None
        self._sim_seek_at = 0.0
        self._last_tick = time.perf_counter()
        self._last_applied = None
        self._track_meta: dict | None = None
        self._taps: list[float] = []
        self._bulk_delete = False
        self._ch_sliders: list[tuple[str, QSlider, QLabel]] = []
        self._follow_playhead = True
        self._last_scrub = 0.0
        self._next_name = ""
        self._test_gen = 0
        self._last_palette: str | None = None
        self._msg_seq = 0
        self._closed = False
        self._pos_loading = False
        self._pos_save_timer: QTimer | None = None

        self.setFocusPolicy(Qt.StrongFocus)

        root = QVBoxLayout(self)
        root.setContentsMargins(10, 8, 10, 8)
        root.setSpacing(6)

        # ---------------- шапка ----------------
        head = QHBoxLayout()
        head.setSpacing(8)
        title = QLabel("СВЕТ")
        title.setObjectName("tag")
        head.addWidget(title)

        self.b_sim = QPushButton("Симуляция")
        self.b_sim.setCheckable(True)
        self.b_sim.setToolTip("прогон без выхода в DMX: смотрите свет в окне, "
                              "на сцене ничего не меняется")
        self.b_sim.toggled.connect(self._set_simulate)
        head.addWidget(self.b_sim)

        self.b_black = QPushButton("BLACKOUT")
        self.b_black.setCheckable(True)
        self.b_black.setToolTip("мгновенно погасить всё (сцена/зал)")
        self.b_black.toggled.connect(self._set_blackout)
        head.addWidget(self.b_black)

        self.b_strobe = QPushButton("STROBE")
        self.b_strobe.setCheckable(True)
        self.b_strobe.setToolTip("общий строб на всех приборах")
        self.b_strobe.toggled.connect(self._set_strobe)
        head.addWidget(self.b_strobe)

        head.addStretch(1)
        self.dmx_lbl = QLabel("DMX: нет")
        self.dmx_lbl.setObjectName("dim")
        self.dmx_lbl.setToolTip("состояние выхода в линию — вкладка «Выход»")
        head.addWidget(self.dmx_lbl)
        self.b_tap = QPushButton("TAP")
        self.b_tap.setFixedWidth(52)
        self.b_tap.setToolTip("отбить темп: ударьте несколько раз в такт")
        self.b_tap.clicked.connect(self._tap_tempo)
        head.addWidget(self.b_tap)
        self.bpm_lbl = QLabel("—")
        self.bpm_lbl.setObjectName("dim")
        self.bpm_lbl.setFixedWidth(58)
        head.addWidget(self.bpm_lbl)

        master_lab = QLabel("мастер")
        master_lab.setObjectName("knob")
        self.sl_master = QSlider(Qt.Horizontal)
        self.sl_master.setRange(0, 100)
        self.sl_master.setValue(100)
        self.sl_master.setFixedWidth(140)
        self.sl_master.valueChanged.connect(self._set_master)
        head.addWidget(master_lab)
        head.addWidget(self.sl_master)
        self.master_pct = QLabel("100%")
        self.master_pct.setObjectName("dim")
        self.master_pct.setFixedWidth(38)
        head.addWidget(self.master_pct)

        self.b_full = QPushButton("⛶")
        self.b_full.setFixedWidth(36)
        self.b_full.setToolTip("полный экран (F11), выход — Esc")
        self.b_full.clicked.connect(self.toggle_fullscreen)
        head.addWidget(self.b_full)
        root.addLayout(head)

        # ---------------- тело ----------------
        split = QSplitter(Qt.Horizontal)
        split.setChildrenCollapsible(False)
        root.addWidget(split, 1)

        self.rig = StageView2D(show)
        self.rig.setToolTip("сцена: приборы можно двигать мышью по ферме")
        self.rig.fixtures_moved.connect(self._on_rig_moved)
        self.rig.fixture_aimed.connect(self._on_rig_aimed)
        self.rig.view_changed.connect(self._on_rig_view_changed)
        split.addWidget(self.rig)

        right = QWidget()
        rl = QVBoxLayout(right)
        rl.setContentsMargins(0, 0, 0, 0)
        rl.setSpacing(6)
        self.tabs = QTabWidget()
        rl.addWidget(self.tabs, 1)
        right.setMinimumWidth(430)
        right.setMaximumWidth(540)
        split.addWidget(right)
        split.setStretchFactor(0, 3)
        split.setStretchFactor(1, 2)
        split.setSizes([850, 440])

        # строка сообщений нужна уже при сборке вкладок (порты, импорт)
        self.msg_lbl = QLabel("")
        self.msg_lbl.setObjectName("dim")
        self.msg_lbl.setVisible(False)
        self._build_scene_tab()
        self._build_seq_tab()
        self._build_live_tab()
        self._build_output_tab()
        self._build_cues_tab()
        self._build_patch_tab()

        # ---------------- низ: трек + таймлайн ----------------
        bar = QHBoxLayout()
        bar.setSpacing(6)
        self.track_pick = QComboBox()
        self.track_pick.setEditable(True)
        self.track_pick.setInsertPolicy(QComboBox.NoInsert)
        self.track_pick.setToolTip("выберите трек, чтобы разметить свет")
        self.track_pick.lineEdit().setPlaceholderText("поиск трека…")
        self.track_pick.lineEdit().returnPressed.connect(self._pick_searched)
        self.track_pick.activated.connect(self._load_combo_track)
        bar.addWidget(QLabel("трек"), 0)
        bar.addWidget(self.track_pick, 1)

        self.b_take = QPushButton("⟳ из деки")
        self.b_take.setToolTip("взять трек, который играет сейчас")
        self.b_take.clicked.connect(self.take_deck.emit)
        bar.addWidget(self.b_take)

        self.b_follow = QPushButton("⇆ дека")
        self.b_follow.setCheckable(True)
        self.b_follow.setChecked(True)
        self.b_follow.setToolTip("таймлайн следует за играющей декой")
        self.b_follow.clicked.connect(self._on_follow_clicked)
        bar.addWidget(self.b_follow)

        self.b_run = QPushButton("▶ прогон")
        self.b_run.setCheckable(True)
        self.b_run.setToolTip("проиграть таймлайн без музыки, чтобы проверить свет")
        self.b_run.toggled.connect(self._toggle_run)
        bar.addWidget(self.b_run)

        self.time_lbl = QLabel("0:00 / 0:00")
        self.time_lbl.setObjectName("dim")
        bar.addWidget(self.time_lbl)

        self.next_lbl = QLabel("")
        self.next_lbl.setObjectName("dim")
        self.next_lbl.setToolTip("следующий трек в очереди")
        bar.addWidget(self.next_lbl)
        root.addLayout(bar)

        root.addWidget(self.msg_lbl)

        self.timeline = CueTimeline()
        self.timeline.scrubbed.connect(self._on_scrub)
        root.addWidget(self.timeline)

        self._reload_sequences()
        self._populate_tracks()
        try:
            self.refresh([])   # подсказка в пустом списке ключей
        except Exception:  # noqa: BLE001
            pass

        # аудио для прогона (тот же файл трека)
        self._player = None
        self._audio = None
        try:
            from PySide6.QtMultimedia import QAudioOutput, QMediaPlayer
            self._audio = QAudioOutput()
            self._audio.setVolume(0.85)
            self._player = QMediaPlayer()
            self._player.setAudioOutput(self._audio)
        except Exception:  # noqa: BLE001
            self._player = None
            self._audio = None

        self._timer = QTimer(self)
        self._timer.timeout.connect(self._tick)
        self._timer.start(40)

        # компактные кнопки-иконки: без внутренних отступов, иначе символ
        # в кнопке 28–36px обрезается
        for b in self.findChildren(QPushButton):
            try:
                if b.styleSheet():
                    continue
                if b.maximumWidth() <= 44:
                    b.setProperty("compact", True)
                    b.style().unpolish(b)
                    b.style().polish(b)
            except Exception:  # noqa: BLE001
                pass

    # ------------------------------------------------------------ вкладки
    def _build_scene_tab(self):
        page = QWidget()
        page.setObjectName("LightPage")
        # пока строим — не дёргать движок значениями по умолчанию
        self._lock = True
        lay = QVBoxLayout(page)
        lay.setContentsMargins(10, 6, 10, 8)
        lay.setSpacing(5)

        cap = QLabel("быстрый цвет")
        cap.setObjectName("knob")
        lay.addWidget(cap)
        pal = QHBoxLayout()
        pal.setSpacing(2)
        pal.setContentsMargins(0, 0, 0, 0)
        colors = [
            ("#FF0000", "красный"), ("#00FF00", "зелёный"),
            ("#0000FF", "синий"), ("#FFFF00", "жёлтый"),
            ("#FF00FF", "пурпурный"), ("#00FFFF", "голубой"),
            ("#FFFFFF", "белый"), ("#FF8800", "оранжевый"),
            ("#8800FF", "фиолетовый"), ("#000000", "выкл"),
        ]
        for hex_color, name in colors:
            b = QPushButton()
            b.setFixedSize(26, 26)
            b.setStyleSheet(
                f"background: {hex_color}; border: 1px solid #444;"
                " border-radius: 4px;")
            b.setToolTip(name)
            b.clicked.connect(
                lambda checked, c=hex_color: self._apply_quick_color(c))
            pal.addWidget(b)
        b_custom = QPushButton("🎨")
        b_custom.setFixedSize(26, 26)
        b_custom.setToolTip("свой цвет")
        b_custom.clicked.connect(self._choose_custom_color)
        pal.addWidget(b_custom)
        pal.addStretch(1)
        lay.addLayout(pal)

        # сохранённые палитры (сетка: не уезжают за край при 5+ палитрах)
        self.pal_row = QGridLayout()
        self.pal_row.setSpacing(3)
        lay.addLayout(self.pal_row)
        prow = QHBoxLayout()
        prow.setSpacing(4)
        b_psave = QPushButton("＋ палитра")
        b_psave.setToolTip("сохранить текущий цвет как палитру")
        b_psave.clicked.connect(lambda *_: self._palette_save())
        b_pdel = QPushButton("✕ палитру")
        b_pdel.setToolTip("удалить последнюю применённую палитру")
        b_pdel.clicked.connect(lambda *_: self._palette_delete())
        prow.addWidget(b_psave, 1)
        prow.addWidget(b_pdel, 1)
        lay.addLayout(prow)

        grp = QHBoxLayout()
        grp.setSpacing(4)
        gl = QLabel("группа")
        gl.setObjectName("knob")
        self.groups = QComboBox()
        self.groups.addItem("все", "all")
        self.groups.addItem("левые", "left")
        self.groups.addItem("правые", "right")
        self.groups.addItem("чётные", "even")
        self.groups.addItem("нечётные", "odd")
        self.groups.setToolTip("группа для быстрых цветов и палитр")
        self.groups.currentIndexChanged.connect(
            lambda *_: self._group_changed())
        b_gadd = QPushButton("＋")
        b_gadd.setFixedSize(26, 24)
        b_gadd.setStyleSheet("padding: 0px;")
        b_gadd.setToolTip("создать группу из выбранных строк в «Патче»")
        b_gadd.clicked.connect(lambda *_: self._group_add())
        b_gdel = QPushButton("✕")
        b_gdel.setFixedSize(26, 24)
        b_gdel.setStyleSheet("padding: 0px;")
        b_gdel.setToolTip("удалить выбранную группу")
        b_gdel.clicked.connect(lambda *_: self._group_del())
        grp.addWidget(gl)
        grp.addWidget(self.groups, 1)
        grp.addWidget(b_gadd)
        grp.addWidget(b_gdel)
        lay.addLayout(grp)

        mv = QHBoxLayout()
        mv.setSpacing(4)
        ml = QLabel("движение")
        ml.setObjectName("knob")
        self.move_mode = QComboBox()
        self.move_mode.addItem("нет", "none")
        self.move_mode.addItem("качание", "swing")
        self.move_mode.addItem("круг", "circle")
        self.move_mode.addItem("восьмёрка", "figure8")
        self.move_mode.addItem("свейп", "sweep")
        self.move_mode.currentIndexChanged.connect(
            lambda *_: self._apply_move())
        self.move_speed = QSlider(Qt.Horizontal)
        self.move_speed.setRange(10, 300)
        self.move_speed.setValue(100)
        self.move_speed.setFixedWidth(80)
        self.move_speed.setToolTip("скорость движения голов")
        self.move_speed.valueChanged.connect(lambda *_: self._apply_move())
        mv.addWidget(ml)
        mv.addWidget(self.move_mode, 1)
        mv.addWidget(self.move_speed)
        lay.addLayout(mv)

        fx_row = QHBoxLayout()
        fx_row.setSpacing(4)
        fl = QLabel("прибор")
        fl.setObjectName("knob")
        self.fx = QComboBox()
        self.fx.addItems([f.name for f in self.showctl.engine.fixtures])
        self.fx.currentTextChanged.connect(self._fixture_changed)
        b_spread = QPushButton("⇔")
        b_spread.setFixedWidth(32)
        b_spread.setToolTip("разложить приборы ровно по ферме")
        b_spread.clicked.connect(lambda *_: self._distribute())
        fx_row.addWidget(fl)
        fx_row.addWidget(self.fx, 1)
        fx_row.addWidget(b_spread)
        lay.addLayout(fx_row)
        self.rig.fixture_selected.connect(lambda n: self.fx.setCurrentText(n))

        # координаты выбранного прибора в метрах — высота меняется здесь,
        # а также за зелёную ось Y / Shift+ЛКМ на сцене
        pos_row = QHBoxLayout()
        pos_row.setSpacing(4)
        pl = QLabel("позиция")
        pl.setObjectName("knob")
        pos_row.addWidget(pl)
        self.pos_x = QDoubleSpinBox()
        self.pos_y = QDoubleSpinBox()
        self.pos_z = QDoubleSpinBox()
        for lab_txt, sp, tip in (
                ("X", self.pos_x, "X — влево/вправо, метры"),
                ("Y", self.pos_y, "Y — высота (0 — пол), метры"),
                ("Z", self.pos_z, "Z — глубина, метры")):
            ll = QLabel(lab_txt)
            ll.setObjectName("knob")
            ll.setFixedWidth(12)
            sp.setDecimals(2)
            sp.setSingleStep(0.25)
            sp.setRange(-50.0, 50.0)
            sp.setSuffix(" м")
            sp.setFixedWidth(86)
            sp.setKeyboardTracking(False)
            sp.setToolTip(tip)
            sp.valueChanged.connect(lambda *_: self._pos_changed())
            pos_row.addWidget(ll)
            pos_row.addWidget(sp)
        lay.addLayout(pos_row)

        self._pos_save_timer = QTimer(self)
        self._pos_save_timer.setSingleShot(True)
        self._pos_save_timer.timeout.connect(self._pos_save_soft)

        grid = QGridLayout()
        grid.setHorizontalSpacing(6)
        self.sl_hue = self._slider(grid, 0, "ЦВЕТ")
        self.sl_sat = self._slider(grid, 1, "НАСЫЩ")
        self.sl_val = self._slider(grid, 2, "ЯРКОСТЬ")
        self.sl_strb = self._slider(grid, 3, "СТРОБ")
        lay.addLayout(grid)

        pt = QGridLayout()
        pt.setHorizontalSpacing(6)
        self.sl_pan = self._slider(pt, 0, "PAN")
        self.sl_tilt = self._slider(pt, 1, "TILT")
        self.sl_pan.setToolTip("поворот головы (только приборы с pan/tilt)")
        self.sl_tilt.setToolTip("наклон головы (только приборы с pan/tilt)")
        self.sl_pan.setValue(50)
        self.sl_tilt.setValue(50)
        lay.addLayout(pt)

        ch_cap = QLabel("каналы прибора · ручное управление")
        ch_cap.setObjectName("knob")
        lay.addWidget(ch_cap)
        self.ch_fixture = QComboBox()
        self.ch_fixture.setToolTip("каналы выбранного прибора (синхронно с «прибор»)")
        self.ch_fixture.currentTextChanged.connect(self._on_ch_fixture_changed)
        lay.addWidget(self.ch_fixture)
        self.ch_scroll = QWidget()
        self.ch_scroll.setMinimumHeight(70)
        self.ch_grid = QGridLayout(self.ch_scroll)
        self.ch_grid.setContentsMargins(0, 2, 0, 2)
        self.ch_grid.setHorizontalSpacing(10)
        self.ch_grid.setVerticalSpacing(2)
        lay.addWidget(self.ch_scroll)
        b_rel = QPushButton("снять ручное управление")
        b_rel.setToolTip("вернуть прибор автоматике")
        b_rel.clicked.connect(lambda *_: self._release_overrides())
        lay.addWidget(b_rel)

        self.dmx_readout = QLabel("DMX: —")
        self.dmx_readout.setObjectName("dim")
        self.dmx_readout.setWordWrap(True)
        self.dmx_readout.setToolTip("что реально уходит в линию для этого прибора")
        lay.addWidget(self.dmx_readout)

        rrow = QHBoxLayout()
        rrow.setSpacing(4)
        b_test = QPushButton("тест: всё 100%")
        b_test.setToolTip("кратковременно зажечь все приборы")
        b_test.clicked.connect(lambda *_: self._dmx_test())
        b_auto = QPushButton("вернуть автоматику")
        b_auto.setToolTip("снова разрешить ключам управлять светом")
        b_auto.clicked.connect(lambda *_: self._set_manual(False))
        rrow.addWidget(b_test, 1)
        rrow.addWidget(b_auto, 1)
        lay.addLayout(rrow)

        pre = QLabel("ключ на треке")
        pre.setObjectName("knob")
        lay.addWidget(pre)
        crow = QHBoxLayout()
        crow.setSpacing(4)
        self.preset = QComboBox()
        self.preset.addItem("снимок (как сейчас)", "__look__")
        for _name in PRESETS:
            self.preset.addItem(_name, _name)
        self.preset.setCurrentIndex(0)
        self.preset.setToolTip(
            "ключ всегда сохраняет состояние ВСЕХ приборов как сейчас; "
            "сцена/секвенция дополнительно применяется перед снятием ключа")
        self.preset.currentIndexChanged.connect(
            lambda *_: self._preset_changed())
        self.cue_fade_box = QComboBox()
        for label, val in CUE_FADE_CHOICES:
            self.cue_fade_box.addItem(label, val)
        self.cue_hold_box = QComboBox()
        self.cue_hold_box.addItem("держать ∞", 0.0)
        self.cue_hold_box.addItem("держать 4 с", 4.0)
        self.cue_hold_box.addItem("держать 8 с", 8.0)
        self.cue_hold_box.addItem("держать 16 с", 16.0)
        self.cue_hold_box.setToolTip("сколько ключ держится до следующего")
        self.cue_follow = QCheckBox("дальше сам")
        self.cue_follow.setToolTip("по истечении «держать» перейти к следующему ключу")
        b_add = QPushButton("＋")
        b_add.setFixedWidth(34)
        b_add.setToolTip("поставить ключ в текущую секунду трека")
        b_add.clicked.connect(lambda *_: self.on_add())
        for cb in (self.preset, self.cue_fade_box, self.cue_hold_box):
            cb.setMinimumWidth(70)
            cb.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
            cb.setMinimumContentsLength(6)
        crow.addWidget(self.preset, 1)
        crow.addWidget(b_add)
        lay.addLayout(crow)

        crow2 = QHBoxLayout()
        crow2.setSpacing(4)
        crow2.addWidget(self.cue_fade_box, 1)
        crow2.addWidget(self.cue_hold_box, 1)
        crow2.addWidget(self.cue_follow)
        self.cue_fade_box.setToolTip(
            "как ключ меняет состояние: плавно перетекает к нему от "
            "предыдущего ключа или резко переключает в свой момент")
        lay.addLayout(crow2)
        lay.addStretch(1)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        scroll.setWidget(page)
        scroll.horizontalScrollBar().setRange(0, 0)
        self.tabs.addTab(scroll, "Сцена")
        self._lock = False
        self._reload_groups()
        self._reload_palettes()
        self._update_pos_ranges()
        self._fixture_changed(self.fx.currentText())

    def _build_seq_tab(self):
        page = QWidget()
        page.setObjectName("LightPage")
        lay = QVBoxLayout(page)
        lay.setContentsMargins(10, 6, 10, 8)
        lay.setSpacing(5)

        row = QHBoxLayout()
        row.setSpacing(4)
        self.seq_pick = QComboBox()
        self.seq_pick.currentTextChanged.connect(self._seq_selected)
        self.b_play = QPushButton("▶")
        self.b_play.setFixedWidth(32)
        self.b_play.setToolTip("играть секвенцию")
        self.b_play.clicked.connect(lambda *_: self._seq_play())
        self.b_stop = QPushButton("■")
        self.b_stop.setFixedWidth(32)
        self.b_stop.setToolTip("стоп")
        self.b_stop.clicked.connect(lambda *_: self._seq_stop())
        row.addWidget(self.seq_pick, 1)
        row.addWidget(self.b_play)
        row.addWidget(self.b_stop)
        lay.addLayout(row)

        eff = QHBoxLayout()
        eff.setSpacing(3)
        el = QLabel("эффект")
        el.setObjectName("knob")
        eff.addWidget(el)
        for name in EFFECT_BUILDERS:
            b = QPushButton(name)
            b.setStyleSheet("padding: 4px 6px; font-size: 11px;")
            b.setToolTip(f"создать секвенцию «{name}»")
            b.clicked.connect(lambda checked, n=name: self._make_effect(n))
            eff.addWidget(b)
        lay.addLayout(eff)

        meta = QHBoxLayout()
        meta.setSpacing(4)
        self.seq_mode = QComboBox()
        self.seq_mode.addItem("по битам", "beat")
        self.seq_mode.addItem("по времени", "time")
        self.seq_mode.currentIndexChanged.connect(lambda *_: self._seq_apply_meta())
        self.seq_len = QSpinBox()
        self.seq_len.setRange(1, 64)
        self.seq_len.setValue(4)
        self.seq_len.setFixedWidth(62)
        self.seq_len.setToolTip("длина шага: биты или секунды")
        self.seq_len.valueChanged.connect(lambda *_: self._seq_apply_meta())
        self.seq_trans = QComboBox()
        self.seq_trans.addItem("резко", "cut")
        self.seq_trans.addItem("плавно", "fade")
        self.seq_trans.currentIndexChanged.connect(lambda *_: self._seq_apply_meta())
        meta.addWidget(self.seq_mode)
        meta.addWidget(self.seq_len)
        meta.addWidget(self.seq_trans)
        lay.addLayout(meta)

        dir_row = QHBoxLayout()
        dir_row.setSpacing(4)
        dl = QLabel("ход")
        dl.setObjectName("knob")
        self.seq_dir = QComboBox()
        self.seq_dir.addItem("вперёд", "forward")
        self.seq_dir.addItem("назад", "reverse")
        self.seq_dir.addItem("туда-обратно", "bounce")
        self.seq_dir.addItem("случайно", "random")
        self.seq_dir.currentIndexChanged.connect(lambda *_: self._seq_apply_meta())
        dir_row.addWidget(dl)
        dir_row.addWidget(self.seq_dir, 1)
        lay.addLayout(dir_row)

        stag = QHBoxLayout()
        sl = QLabel("волна")
        sl.setObjectName("knob")
        self.seq_stagger = QSlider(Qt.Horizontal)
        self.seq_stagger.setRange(0, 100)
        self.seq_stagger.setToolTip("разнести шаги по приборам — бегущая волна")
        self.seq_stagger.valueChanged.connect(lambda *_: self._seq_apply_meta())
        stag.addWidget(sl)
        stag.addWidget(self.seq_stagger, 1)
        lay.addLayout(stag)

        self.steps_list = QListWidget()
        self.steps_list.setMinimumHeight(110)
        self.steps_list.setToolTip("шаги: цвет · яркость · строб")
        self.steps_list.itemDoubleClicked.connect(lambda *_: self._seq_step_refresh())
        lay.addWidget(self.steps_list, 1)

        sb = QHBoxLayout()
        sb.setSpacing(3)
        b_add = QPushButton("＋ шаг")
        b_add.setToolTip("добавить шаг из текущего цвета")
        b_add.clicked.connect(lambda *_: self._seq_step_add())
        b_upd = QPushButton("⟳")
        b_upd.setFixedWidth(32)
        b_upd.setToolTip("обновить шаг текущим цветом")
        b_upd.clicked.connect(lambda *_: self._seq_step_refresh())
        b_del = QPushButton("✕")
        b_del.setFixedWidth(32)
        b_del.setToolTip("удалить шаг")
        b_del.clicked.connect(lambda *_: self._seq_step_del())
        sb.addWidget(b_add, 1)
        sb.addWidget(b_upd)
        sb.addWidget(b_del)
        lay.addLayout(sb)

        tail = QHBoxLayout()
        tail.setSpacing(3)
        b_new = QPushButton("＋ новая")
        b_new.clicked.connect(lambda *_: self._seq_new())
        b_save = QPushButton("💾")
        b_save.setFixedWidth(36)
        b_save.setToolTip("сохранить в show.json")
        b_save.clicked.connect(lambda *_: self._seq_save())
        b_rm = QPushButton("🗑")
        b_rm.setFixedWidth(36)
        b_rm.setToolTip("удалить секвенцию")
        b_rm.clicked.connect(lambda *_: self._seq_remove())
        tail.addWidget(b_new, 1)
        tail.addWidget(b_save)
        tail.addWidget(b_rm)
        lay.addLayout(tail)

        self.seq_status = QLabel("секвенция не играет")
        self.seq_status.setObjectName("dim")
        self.seq_status.setWordWrap(True)
        lay.addWidget(self.seq_status)

        self.tabs.addTab(page, "Секвенсор")

    def _build_cues_tab(self):
        page = QWidget()
        page.setObjectName("LightPage")
        lay = QVBoxLayout(page)
        lay.setContentsMargins(10, 6, 10, 8)
        lay.setSpacing(6)

        cap = QLabel("ключи трека · двойной клик — перейти")
        cap.setObjectName("knob")
        lay.addWidget(cap)
        self.list = QListWidget()
        self.list.setToolTip("ключи: время · сцена/секвенция/снимок")
        self.list.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.list.setWordWrap(True)
        self.list.itemDoubleClicked.connect(self._cue_activated)
        lay.addWidget(self.list, 1)

        row = QHBoxLayout()
        b_del = QPushButton("удалить ключ")
        b_del.clicked.connect(lambda *_: self._delete())
        b_clear = QPushButton("очистить все")
        b_clear.setToolTip("удалить все ключи этого трека")
        b_clear.clicked.connect(lambda *_: self._clear_cues())
        row.addWidget(b_del, 1)
        row.addWidget(b_clear, 1)
        lay.addLayout(row)

        self.tabs.addTab(page, "Ключи")

    def _build_patch_tab(self):
        page = QWidget()
        page.setObjectName("LightPage")
        lay = QVBoxLayout(page)
        lay.setContentsMargins(10, 6, 10, 8)
        lay.setSpacing(5)

        cap = QLabel("патч приборов · адрес в линии DMX · размеры зала")
        cap.setObjectName("knob")
        lay.addWidget(cap)
        self.patch_warn = QLabel("")
        self.patch_warn.setObjectName("dim")
        self.patch_warn.setWordWrap(True)
        self.patch_warn.setVisible(False)
        lay.addWidget(self.patch_warn)

        room_row = QHBoxLayout()
        room_row.setSpacing(4)
        room_row.addWidget(QLabel("зал"))
        self.room_w = QSpinBox()
        self.room_w.setRange(2, 60)
        self.room_w.setSuffix(" м")
        self.room_d = QSpinBox()
        self.room_d.setRange(2, 60)
        self.room_d.setSuffix(" м")
        self.room_h = QSpinBox()
        self.room_h.setRange(2, 30)
        self.room_h.setSuffix(" м")
        for w, tip in ((self.room_w, "ширина"), (self.room_d, "глубина"),
                       (self.room_h, "высота")):
            w.setFixedWidth(80)
            w.setToolTip(tip)
            w.valueChanged.connect(lambda *_: self._room_changed())
            room_row.addWidget(w)
        room_row.addStretch(1)
        lay.addLayout(room_row)

        view_row = QHBoxLayout()
        view_row.setSpacing(4)
        vl = QLabel("вид")
        vl.setObjectName("knob")
        self.b_view3d = QPushButton("3D")
        self.b_viewfront = QPushButton("спереди")
        self.b_viewtop = QPushButton("сверху")
        for b in (self.b_view3d, self.b_viewfront, self.b_viewtop):
            b.setCheckable(True)
            b.setFixedHeight(24)
            view_row.addWidget(b)
        self.b_view3d.setChecked(True)
        self.b_view3d.clicked.connect(lambda *_: self._set_view("3d"))
        self.b_viewfront.clicked.connect(lambda *_: self._set_view("front"))
        self.b_viewtop.clicked.connect(lambda *_: self._set_view("top"))
        view_row.insertWidget(0, vl)
        view_row.addStretch(1)
        lay.addLayout(view_row)

        self.patch_table = QTableWidget(0, 7)
        self.patch_table.setObjectName("patchTable")
        _heads = (
            ("прибор", "имя прибора"),
            ("профиль", "профиль / карта каналов"),
            ("лин.", "линия DMX 1–4"),
            ("адрес", "адрес DMX, 1…512"),
            ("X,м", "X — влево/вправо, метры"),
            ("Y,м", "Y — высота, метры"),
            ("Z,м", "Z — глубина, метры"),
        )
        for col, (title, tip) in enumerate(_heads):
            it = QTableWidgetItem(title)
            it.setToolTip(tip)
            self.patch_table.setHorizontalHeaderItem(col, it)
        self.patch_table.verticalHeader().setVisible(False)
        self.patch_table.setShowGrid(False)
        hh = self.patch_table.horizontalHeader()
        hh.setSectionResizeMode(0, QHeaderView.ResizeToContents)
        hh.setSectionResizeMode(1, QHeaderView.Stretch)
        for col, width in ((2, 46), (3, 42), (4, 42), (5, 42), (6, 42)):
            hh.setSectionResizeMode(col, QHeaderView.Fixed)
            self.patch_table.setColumnWidth(col, width)
        self.patch_table.setMinimumHeight(196)
        self.patch_table.verticalHeader().setDefaultSectionSize(30)
        self.patch_table.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.patch_table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.patch_table.itemSelectionChanged.connect(self._patch_row_changed)
        lay.addWidget(self.patch_table, 1)

        prow = QHBoxLayout()
        prow.setSpacing(4)
        b_add = QPushButton("＋ прибор")
        b_add.setToolTip("добавить прибор в патч")
        b_add.clicked.connect(lambda *_: self._patch_add())
        b_del = QPushButton("✕")
        b_del.setFixedWidth(32)
        b_del.setToolTip("удалить прибор")
        b_del.clicked.connect(lambda *_: self._patch_del())
        b_hl = QPushButton("⇔ ровно")
        b_hl.setToolTip("разложить приборы равномерно")
        b_hl.clicked.connect(lambda *_: self._patch_distribute())
        b_apply = QPushButton("применить")
        b_apply.setToolTip("записать патч в show.json и перезапустить движок")
        b_apply.clicked.connect(lambda *_: self._patch_apply())
        b_import = QPushButton("＋ профиль…")
        b_import.setToolTip("импорт профиля прибора: QLC+ .qxf или OFL .json")
        b_import.clicked.connect(lambda *_: self._import_profile())
        prow2 = QHBoxLayout()
        prow2.setSpacing(4)
        prow2.addWidget(b_import, 1)
        prow2.addWidget(b_apply, 1)
        lay.addLayout(prow2)
        prow.addWidget(b_add, 1)
        prow.addWidget(b_del)
        prow.addWidget(b_hl)
        lay.addLayout(prow)

        # ---- состав каналов прибора ----
        ch_cap = QLabel("каналы прибора · состав и роли")
        ch_cap.setObjectName("knob")
        lay.addWidget(ch_cap)
        self.ch_editor = QWidget()
        self.ch_editor_lay = QVBoxLayout(self.ch_editor)
        self.ch_editor_lay.setContentsMargins(0, 0, 0, 0)
        self.ch_editor_lay.setSpacing(3)
        lay.addWidget(self.ch_editor)

        ch_btns = QHBoxLayout()
        ch_btns.setSpacing(4)
        b_ch_add = QPushButton("＋ канал")
        b_ch_add.clicked.connect(lambda *_: self._ch_add_role())
        b_ch_del = QPushButton("✕")
        b_ch_del.setFixedWidth(32)
        b_ch_del.setToolTip("убрать последний канал")
        b_ch_del.clicked.connect(lambda *_: self._ch_del_role())
        b_ch_reset = QPushButton("из профиля")
        b_ch_reset.setToolTip("взять каналы из профиля заново")
        b_ch_reset.clicked.connect(lambda *_: self._ch_reset_profile())
        b_ch_save = QPushButton("сохранить каналы")
        b_ch_save.clicked.connect(lambda *_: self._ch_apply())
        ch_btns.addWidget(b_ch_add, 1)
        ch_btns.addWidget(b_ch_del)
        ch_btns.addWidget(b_ch_reset)
        ch_btns.addWidget(b_ch_save, 1)
        lay.addLayout(ch_btns)

        ch_cap2 = QLabel("каналы прибора · ручное управление — на вкладке «Сцена»")
        ch_cap2.setObjectName("knob")
        lay.addWidget(ch_cap2)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        scroll.setWidget(page)
        scroll.horizontalScrollBar().setRange(0, 0)
        self.tabs.addTab(scroll, "Патч")
        self._load_room()
        self._patch_refresh()
        self._reload_warnings()

    def _msg(self, text: str, error: bool = False,
             timeout_ms: int | None = None) -> None:
        """Сообщение под таймлайном (видно с любой вкладки)."""
        try:
            self._msg_seq = int(getattr(self, "_msg_seq", 0)) + 1
            token = self._msg_seq
            self.msg_lbl.setText(str(text or ""))
            self.msg_lbl.setToolTip(str(text or ""))
            self.msg_lbl.setVisible(bool(text))
            self.msg_lbl.setStyleSheet(
                "color: #F87171;" if error else "color: #93C5FD;")
            if text:
                ms = timeout_ms if timeout_ms is not None else (
                    14000 if error else 7000)
                QTimer.singleShot(
                    int(ms), lambda tok=token: self._expire_msg(tok))
        except Exception:  # noqa: BLE001
            pass

    def _expire_msg(self, token: int) -> None:
        if int(getattr(self, "_msg_seq", 0)) != int(token):
            return
        try:
            self.msg_lbl.setText("")
            self.msg_lbl.setVisible(False)
        except Exception:  # noqa: BLE001
            pass

    def _profile_names(self) -> list[str]:
        names = list(PROFILES.keys())
        try:
            custom = self.showctl.cfg.get("profiles") or {}
        except Exception:  # noqa: BLE001
            custom = {}
        if isinstance(custom, dict):
            for n in custom:
                if n not in names:
                    names.append(str(n))
        return names

    def _custom_channels(self, name: str) -> list[str] | None:
        try:
            return self.showctl._profile_channels(name)
        except Exception:  # noqa: BLE001
            return None

    def _import_profile(self) -> None:
        """Импорт профиля из .qxf / OFL .json / своего json."""
        from PySide6.QtWidgets import QFileDialog, QInputDialog
        from .. import fixture_lib

        path, _ = QFileDialog.getOpenFileName(
            self, "Профиль прибора", "",
            "Профили (*.qxf *.xml *.json);;Все файлы (*)")
        if not path:
            return
        try:
            profiles = fixture_lib.load_profile_file(path)
        except Exception as e:  # noqa: BLE001
            self._msg(f"не удалось прочитать профиль: {e}", error=True)
            return
        if not profiles:
            self._msg("в файле не найдено каналов", error=True)
            return
        pick = 0
        if len(profiles) > 1:
            titles = [p.full_name for p in profiles]
            title, ok = QInputDialog.getItem(
                self, "Режим прибора", "Выбери режим:", titles, 0, False)
            if not ok:
                return
            pick = titles.index(title)
        prof = profiles[pick]
        try:
            cfg = self.showctl.cfg
            try:
                self.showctl.push_undo()
            except Exception:  # noqa: BLE001
                pass
            cfg.setdefault("profiles", {})
            base = prof.full_name
            name = base
            n = 2
            existing = cfg["profiles"]
            def _existing_channels(nm):
                v = existing.get(nm)
                if isinstance(v, list):
                    return [str(c) for c in v]
                if isinstance(v, dict) and isinstance(v.get("channels"), list):
                    return [str(c) for c in v["channels"]]
                return None
            while name in existing and _existing_channels(name) != list(prof.channels):
                name = f"{base} ({n})"
                n += 1
            cfg["profiles"][name] = {"channels": list(prof.channels),
                                     "source": prof.source}
            self.showctl._write()
        except Exception as e:  # noqa: BLE001
            self._msg(f"ошибка сохранения профиля: {e}", error=True)
            return
        self._patch_refresh()
        self._msg(
            f"профиль «{name}»: {len(prof.channels)} каналов — "
            + ", ".join(prof.channels)
            + " · выбери его прибору в таблице и нажми «применить»")

    def _profile_pick(self, fixture_name: str) -> None:
        """Смена профиля в таблице: применяем карту каналов сразу."""
        f = self.showctl.engine.fixture_by_name(fixture_name)
        if f is None:
            return
        row = -1
        for i in range(self.patch_table.rowCount()):
            it = self.patch_table.item(i, 0)
            if it is not None and it.text() == fixture_name:
                row = i
                break
        if row < 0:
            return
        w = self.patch_table.cellWidget(row, 1)
        if not isinstance(w, QComboBox):
            return
        name = w.currentText()
        if name in PROFILES:
            f.channels_override = None
        else:
            channels = self._custom_channels(name)
            if channels:
                f.channels_override = channels
            else:
                f.channels_override = None
                self._msg(
                    f"{fixture_name}: у профиля «{name}» нет каналов", error=True)
        f.profile = name
        if self.ch_fixture.currentText() == fixture_name:
            self._build_channel_sliders(fixture_name)
            self._load_channel_editor(fixture_name)
        self.rig.update()
        self._msg(
            f"{fixture_name}: профиль «{name}» — нажми «применить», чтобы "
            "сохранить в show.json")

    def _patch_refresh(self) -> None:
        eng = self.showctl.engine
        r = self._room_dims()
        self.patch_table.blockSignals(True)
        self.patch_table.setRowCount(0)
        for f in eng.fixtures:
            i = self.patch_table.rowCount()
            self.patch_table.insertRow(i)
            self.patch_table.setRowHeight(i, 30)
            self.patch_table.setItem(i, 0, QTableWidgetItem(f.name))
            prof = QComboBox()
            prof.addItems(self._profile_names())
            prof.setCurrentText(f.profile)
            prof.setToolTip(f"{f.name}: профиль «{f.profile}»")
            prof.currentTextChanged.connect(
                lambda *_a, n=f.name: self._profile_pick(n))
            self.patch_table.setCellWidget(i, 1, prof)
            uni = QComboBox()
            uni.addItems(["1", "2", "3", "4"])
            uni.setCurrentText(str(int(getattr(f, "universe", 1) or 1)))
            uni.setToolTip("линия DMX (1–4)")
            self.patch_table.setCellWidget(i, 2, uni)
            self.patch_table.setItem(i, 3, QTableWidgetItem(str(f.address)))
            self.patch_table.setItem(
                i, 4, QTableWidgetItem(f"{(f.x - 0.5) * r['w']:.1f}"))
            self.patch_table.setItem(
                i, 5, QTableWidgetItem(f"{f.h * r['h']:.1f}"))
            self.patch_table.setItem(
                i, 6, QTableWidgetItem(f"{(f.z - 0.5) * r['d']:.1f}"))
        self.patch_table.blockSignals(False)
        names = [f.name for f in eng.fixtures]
        cur = self.fx.currentText()
        if cur not in names:
            cur = names[0] if names else ""
        for combo in (self.fx, self.ch_fixture):
            combo.blockSignals(True)
            combo.clear()
            combo.addItems(names)
            if cur:
                combo.setCurrentText(cur)
            combo.blockSignals(False)
        self._build_channel_sliders(cur)
        self._load_channel_editor(cur)
        self._fixture_changed(cur)
        self._reload_groups()
        self._reload_warnings()

    def _on_rig_moved(self) -> None:
        """Прибор перетащили в 3D — таблица патча и координаты не должны врать."""
        try:
            self._patch_refresh()
        except Exception:  # noqa: BLE001
            pass
        self._sync_move_combo()

    def _on_rig_aimed(self) -> None:
        """Повернули голову на сцене — синхронизируем пульт и слайдеры."""
        self._sync_move_combo()
        try:
            self._fixture_changed(self.fx.currentText())
            self._refresh_readout()
            self.rig.update()
        except Exception:  # noqa: BLE001
            pass

    def _sync_move_combo(self) -> None:
        try:
            i = self.move_mode.findData(
                str(getattr(self.showctl.engine, "move_mode", "none")))
            if i >= 0:
                self.move_mode.blockSignals(True)
                self.move_mode.setCurrentIndex(i)
                self.move_mode.blockSignals(False)
        except Exception:  # noqa: BLE001
            pass

    def _reload_warnings(self) -> None:
        try:
            warns = list(getattr(self.showctl, "warnings", []) or [])
            err = str(getattr(self.showctl, "save_error", "") or "")
            if err:
                warns.append(f"show.json не записан: {err}")
        except Exception:  # noqa: BLE001
            warns = []
        txt = "\n".join("⚠ " + w for w in warns)
        for attr in ("patch_warn", "warn_lbl"):
            lab = getattr(self, attr, None)
            if lab is not None:
                lab.setText(txt)
                lab.setVisible(bool(txt))

    # ------------------------------------------------------------ зал и вид
    def _room_dims(self) -> dict:
        try:
            room = self.showctl.cfg.get("room") or {}
        except Exception:  # noqa: BLE001
            room = {}
        return {"w": float(room.get("w", 12.0)),
                "d": float(room.get("d", 8.0)),
                "h": float(room.get("h", 5.0))}

    def _update_pos_ranges(self) -> None:
        if not hasattr(self, "pos_x"):
            return
        r = self._room_dims()
        for sp, lo, hi in ((self.pos_x, -r["w"] / 2, r["w"] / 2),
                           (self.pos_y, 0.0, r["h"]),
                           (self.pos_z, -r["d"] / 2, r["d"] / 2)):
            sp.blockSignals(True)
            sp.setRange(float(lo), float(hi))
            sp.blockSignals(False)

    def _sync_pos_spins_from_fixture(self, name: str | None = None) -> None:
        if getattr(self, "_pos_loading", False) or not hasattr(self, "pos_x"):
            return
        if any(sp.hasFocus() for sp in (self.pos_x, self.pos_y, self.pos_z)):
            return
        f = self.showctl.engine.fixture_by_name(name or self.fx.currentText())
        if f is None:
            return
        r = self._room_dims()
        vals = ((self.pos_x, (f.x - 0.5) * r["w"]),
                (self.pos_y, f.h * r["h"]),
                (self.pos_z, (f.z - 0.5) * r["d"]))
        self._pos_loading = True
        try:
            for sp, val in vals:
                sp.blockSignals(True)
                sp.setValue(float(val))
                sp.blockSignals(False)
        finally:
            self._pos_loading = False

    def _pos_changed(self) -> None:
        if getattr(self, "_pos_loading", False):
            return
        f = self.showctl.engine.fixture_by_name(self.fx.currentText())
        if f is None:
            return
        r = self._room_dims()
        f.x = max(0.0, min(1.0, 0.5 + self.pos_x.value() / max(0.5, r["w"])))
        f.h = max(0.0, min(1.0, self.pos_y.value() / max(0.5, r["h"])))
        f.z = max(0.0, min(1.0, 0.5 + self.pos_z.value() / max(0.5, r["d"])))
        f.y = 1.0 - f.h
        self._sync_patch_cells(f)
        self.rig.update()
        try:
            self._pos_save_timer.start(350)
        except Exception:  # noqa: BLE001
            pass

    def _sync_patch_cells(self, f) -> None:
        r = self._room_dims()
        for i in range(self.patch_table.rowCount()):
            it = self.patch_table.item(i, 0)
            if it is None or it.text() != f.name:
                continue
            for col, val in ((4, (f.x - 0.5) * r["w"]),
                             (5, f.h * r["h"]),
                             (6, (f.z - 0.5) * r["d"])):
                cell = self.patch_table.item(i, col)
                if cell is not None:
                    cell.setText(f"{val:.1f}")
            break

    def _pos_save_soft(self) -> None:
        try:
            self.showctl.save_positions()
            self._reload_warnings()
        except Exception as e:  # noqa: BLE001
            self._msg(f"позиция не сохранилась: {e}", error=True)

    def _load_room(self) -> None:
        r = self._room_dims()
        for w, key in ((self.room_w, "w"), (self.room_d, "d"),
                       (self.room_h, "h")):
            w.blockSignals(True)
            w.setValue(int(round(r[key])))
            w.blockSignals(False)
        self._update_pos_ranges()
        self._sync_pos_spins_from_fixture()

    def _room_changed(self) -> None:
        r = {"w": float(self.room_w.value()), "d": float(self.room_d.value()),
             "h": float(self.room_h.value())}
        try:
            self.showctl.cfg["room"] = r
            self.showctl._write()
        except Exception:  # noqa: BLE001
            pass
        self._update_pos_ranges()
        self._patch_refresh()
        self.rig.update()

    def _on_rig_view_changed(self, kind: str) -> None:
        for b, k in ((self.b_view3d, "3d"), (self.b_viewfront, "front"),
                     (self.b_viewtop, "top")):
            try:
                b.blockSignals(True)
                b.setChecked(k == kind)
                b.blockSignals(False)
            except Exception:  # noqa: BLE001
                pass

    def _set_view(self, kind: str) -> None:
        for b, k in ((self.b_view3d, "3d"), (self.b_viewfront, "front"),
                     (self.b_viewtop, "top")):
            b.setChecked(k == kind)
        try:
            self.rig.set_view(kind)
        except Exception:  # noqa: BLE001
            pass

    # ------------------------------------------------------------ каналы
    def _load_channel_editor(self, name: str) -> None:
        while self.ch_editor_lay.count():
            item = self.ch_editor_lay.takeAt(0)
            w = item.widget()
            if w is not None:
                w.hide()
                w.setParent(None)
                w.deleteLater()
        self._ch_rows: list[QComboBox] = []
        f = self.showctl.engine.fixture_by_name(name)
        if f is None:
            return
        roles = list(f.channels)
        choices = list(CHANNEL_ROLES)
        for ch in roles:
            if ch not in choices:
                choices.append(ch)
        for i, ch in enumerate(roles):
            row = QWidget()
            rl = QHBoxLayout(row)
            rl.setContentsMargins(0, 0, 0, 0)
            rl.setSpacing(4)
            num = QLabel(str(i + 1))
            num.setObjectName("dim")
            num.setFixedWidth(18)
            cb = QComboBox()
            cb.addItems(choices)
            cb.setCurrentText(ch)
            cb.setStyleSheet("QComboBox { padding: 1px 6px; }")
            cb.setFixedHeight(24)
            cb.setToolTip(f"канал {i + 1}: роль «{ch}»")
            del_b = QPushButton("✕")
            del_b.setFixedSize(22, 22)
            del_b.setProperty("compact", True)
            del_b.setToolTip("убрать этот канал")
            del_b.clicked.connect(
                lambda _=False, idx=i: self._ch_remove_at(idx))
            rl.addWidget(num)
            rl.addWidget(cb, 1)
            rl.addWidget(del_b)
            self.ch_editor_lay.addWidget(row)
            self._ch_rows.append(cb)

    def _ch_rows_roles(self) -> list[str]:
        return [cb.currentText() for cb in getattr(self, "_ch_rows", [])]

    def _ch_remove_at(self, idx: int) -> None:
        name = self.ch_fixture.currentText()
        f = self.showctl.engine.fixture_by_name(name)
        if f is None:
            return
        roles = self._ch_rows_roles() or list(f.channels)
        if len(roles) <= 1:
            self._msg("у прибора должен остаться хотя бы один канал",
                      error=True)
            return
        if 0 <= idx < len(roles):
            roles.pop(idx)
        f.channels_override = roles
        self._load_channel_editor(name)
        self._msg("канал убран — нажми «сохранить каналы»")

    def _ch_add_role(self) -> None:
        name = self.ch_fixture.currentText()
        f = self.showctl.engine.fixture_by_name(name)
        if f is None:
            return
        roles = self._ch_rows_roles() or list(f.channels)
        if len(roles) >= 512:
            self._msg("у прибора не может быть больше 512 каналов", error=True)
            return
        f.channels_override = roles + ["dimmer"]
        self._load_channel_editor(name)
        self._msg("канал добавлен — нажми «сохранить каналы»")

    def _ch_del_role(self) -> None:
        name = self.ch_fixture.currentText()
        f = self.showctl.engine.fixture_by_name(name)
        if f is None:
            return
        roles = self._ch_rows_roles() or list(f.channels)
        if len(roles) <= 1:
            self._msg("у прибора должен остаться хотя бы один канал", error=True)
            return
        f.channels_override = roles[:-1]
        self._load_channel_editor(name)
        self._msg("канал убран — нажми «сохранить каналы»")

    def _ch_reset_profile(self) -> None:
        name = self.ch_fixture.currentText()
        f = self.showctl.engine.fixture_by_name(name)
        if f is None:
            return
        if f.profile in PROFILES:
            f.channels_override = None
        else:
            f.channels_override = self._custom_channels(f.profile)
        self._load_channel_editor(name)
        try:
            self.showctl.save_positions()
        except Exception as e:  # noqa: BLE001
            self._msg(f"не сохранилось: {e}", error=True)
        self._build_channel_sliders(name)
        self.rig.update()
        self._reload_warnings()
        self._msg(f"{name}: каналы взяты из профиля «{f.profile}»")

    def _ch_apply(self) -> None:
        name = self.ch_fixture.currentText()
        f = self.showctl.engine.fixture_by_name(name)
        if f is None:
            return
        roles = self._ch_rows_roles()
        if not roles:
            self._msg("нет каналов для сохранения", error=True)
            return
        f.channels_override = roles
        try:
            self.showctl.save_positions()
        except Exception as e:  # noqa: BLE001
            self._msg(f"не сохранилось: {e}", error=True)
        self._build_channel_sliders(name)
        self.rig.update()
        self._reload_warnings()
        self._msg(f"{name}: сохранено каналов — {len(roles)}")

    def _build_channel_sliders(self, name: str) -> None:
        while self.ch_grid.count():
            item = self.ch_grid.takeAt(0)
            w = item.widget()
            if w is not None:
                w.hide()
                w.setParent(None)
                w.deleteLater()
        self._ch_sliders = []
        f = self.showctl.engine.fixture_by_name(name)
        if f is None:
            return
        for i, ch in enumerate(f.channels):
            holder = QWidget()
            hl = QHBoxLayout(holder)
            hl.setContentsMargins(0, 0, 0, 0)
            hl.setSpacing(4)
            lab = QLabel(ch)
            lab.setObjectName("knob")
            lab.setFixedWidth(56)
            lab.setToolTip(f"роль канала «{ch}»")
            sl = QSlider(Qt.Horizontal)
            sl.setRange(0, 255)
            sl.setValue(self.showctl.engine.channel_value(f.name, ch))
            sl.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
            val = QLabel(str(sl.value()))
            val.setObjectName("dim")
            val.setFixedWidth(26)
            val.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
            sl.valueChanged.connect(
                lambda v, n=f.name, c=ch, lb=val: self._channel_moved(n, c, v, lb))
            hl.addWidget(lab)
            hl.addWidget(sl, 1)
            hl.addWidget(val)
            row, col = divmod(i, 2)
            self.ch_grid.addWidget(holder, row, col)
            self.ch_grid.setColumnStretch(col, 1)
            self._ch_sliders.append((ch, sl, val))
        # высота секции по числу строк: у 9-канальной головы 5 строк,
        # иначе строки наезжают друг на друга
        try:
            self.ch_grid.activate()
            need = self.ch_grid.sizeHint().height() + 6
            self.ch_scroll.setMinimumHeight(max(58, need))
        except Exception:  # noqa: BLE001
            pass

    def _on_ch_fixture_changed(self, name: str) -> None:
        if not name:
            return
        if self.fx.currentText() != name:
            self.fx.blockSignals(True)
            i = self.fx.findText(name)
            if i >= 0:
                self.fx.setCurrentIndex(i)
            self.fx.blockSignals(False)
            self._fixture_changed(name)
        self._build_channel_sliders(name)
        if hasattr(self, "ch_editor_lay"):
            self._load_channel_editor(name)

    def _group_changed(self) -> None:
        """При смене группы показываем прибор, на который она действует."""
        fixtures = self.showctl.engine.fixtures
        idxs = self._group_indices()
        names = [fixtures[i].name for i in idxs if i < len(fixtures)]
        cur = self.fx.currentText()
        if names and cur not in names:
            self.fx.blockSignals(True)
            self.fx.setCurrentText(names[0])
            self.fx.blockSignals(False)
        self._fixture_changed(self.fx.currentText())

    def _channel_moved(self, name: str, ch: str, v: int, lbl: QLabel) -> None:
        lbl.setText(str(v))
        self.showctl.engine.set_override(name, ch, v / 255.0)

    def _release_overrides(self) -> None:
        name = self.ch_fixture.currentText()
        self.showctl.engine.clear_overrides(name)
        f = self.showctl.engine.fixture_by_name(name)
        if f is not None:
            for ch, sl, _ in self._ch_sliders:
                sl.blockSignals(True)
                sl.setValue(self.showctl.engine.channel_value(f.name, ch))
                sl.blockSignals(False)
        self._msg(f"{name}: ручные каналы сняты — снова автоматика")

    def _patch_row_changed(self) -> None:
        row = self.patch_table.currentRow()
        eng = self.showctl.engine
        if 0 <= row < len(eng.fixtures):
            name = eng.fixtures[row].name
            if self.fx.currentText() != name:
                self.fx.blockSignals(True)
                i = self.fx.findText(name)
                if i >= 0:
                    self.fx.setCurrentIndex(i)
                self.fx.blockSignals(False)
            self._fixture_changed(name)
            self._build_channel_sliders(name)
            self._load_channel_editor(name)

    def _patch_add(self) -> None:
        eng = self.showctl.engine
        from ..lights import Fixture, FixtureState

        n = len(eng.fixtures) + 1
        while eng.fixture_by_name(f"par-{n}") is not None:
            n += 1
        name = f"par-{n}"
        # свободный адрес после занятых каналов линии 1
        addr = 1
        for f in eng.fixtures:
            if int(getattr(f, "universe", 1) or 1) == 1:
                addr = max(addr, int(f.address) + len(f.channels))
        if addr > 512:
            addr = 1
        eng.fixtures.append(Fixture(name, "par_rgb_strobe", address=addr,
                                    x=0.5, z=0.2, h=0.2))
        eng.states[name] = FixtureState()
        self._patch_refresh()
        self._msg(f"добавлен {name} (линия 1, адрес {addr}) — нажми «применить»")

    def _patch_del(self) -> None:
        eng = self.showctl.engine
        row = self.patch_table.currentRow()
        if not (0 <= row < len(eng.fixtures)):
            return
        if len(eng.fixtures) <= 1:
            self._msg("нельзя удалить последний прибор — зал останется без света",
                      error=True)
            return
        f = eng.fixtures.pop(row)
        eng.states.pop(f.name, None)
        eng.clear_overrides(f.name)
        self._patch_refresh()
        self._msg(f"удалён {f.name} — нажми «применить», чтобы сохранить")

    def _patch_distribute(self) -> None:
        """Разложить приборы по X (в метрах). Адреса не трогаем!"""
        rows = self.patch_table.rowCount()
        if not rows:
            return
        room = self._room_dims()
        for i in range(rows):
            it = self.patch_table.item(i, 4)   # колонка X,м
            if it is not None:
                x_m = (i + 1) / (rows + 1) * room["w"] - room["w"] / 2
                it.setText(f"{x_m:.1f}")
        self._patch_apply()

    def _patch_apply(self) -> None:
        """Собрать приборы из таблицы (метры -> нормированно) и применить."""
        eng = self.showctl.engine
        from ..lights import Fixture, FixtureState

        r = self._room_dims()

        def _num(item, default):
            try:
                v = float(str(item.text()).replace(",", "."))
            except Exception:  # noqa: BLE001
                return float(default)
            return v if math.isfinite(v) else float(default)

        new_fixtures = []
        seen: set[str] = set()
        for i in range(self.patch_table.rowCount()):
            name_item = self.patch_table.item(i, 0)
            if name_item is None:
                continue
            name = name_item.text().strip() or f"fx{i + 1}"
            if name in seen:
                self._msg(f"имя прибора «{name}» повторяется — исправь таблицу",
                          error=True)
                return
            seen.add(name)
            prof_w = self.patch_table.cellWidget(i, 1)
            profile = (prof_w.currentText() if isinstance(prof_w, QComboBox)
                       else "par_rgb")
            uni_w = self.patch_table.cellWidget(i, 2)
            try:
                universe = (int(uni_w.currentText())
                            if isinstance(uni_w, QComboBox) else 1)
            except (TypeError, ValueError):
                universe = 1
            addr = int(_num(self.patch_table.item(i, 3), 1))
            xm = _num(self.patch_table.item(i, 4), 0.0)
            ym = _num(self.patch_table.item(i, 5), 0.0)
            zm = _num(self.patch_table.item(i, 6), 0.0)
            prev = eng.fixture_by_name(name)
            # кастомные каналы при том же профиле не теряем; при смене
            # профиля берём карту выбранного профиля
            if prev is not None and prev.profile == profile:
                channels = prev.channels_override
            elif profile in PROFILES:
                channels = None
            else:
                channels = self._custom_channels(profile)
                if not channels:
                    self._msg(
                        f"{name}: у профиля «{profile}» нет каналов", error=True)
            hh = max(0.0, min(1.0, ym / max(0.5, r["h"])))
            new_fixtures.append(Fixture(
                name=name, profile=profile, address=max(1, addr),
                invert=prev.invert if prev else False,
                x=max(0.0, min(1.0, 0.5 + xm / max(0.5, r["w"]))),
                y=max(0.0, min(1.0, 1.0 - hh)),
                z=max(0.0, min(1.0, 0.5 + zm / max(0.5, r["d"]))),
                h=hh,
                channels_override=channels,
                universe=max(1, min(4, universe)),
            ))
        if not new_fixtures:
            self._msg("в патче нет приборов", error=True)
            return
        lk = getattr(eng, "_lk", None)
        if lk is not None:
            lk.acquire()
        try:
            eng.fixtures = new_fixtures
            for f in new_fixtures:
                if f.name not in eng.states:
                    eng.states[f.name] = FixtureState()
            for name in list(eng.states.keys()):
                if eng.fixture_by_name(name) is None:
                    eng.states.pop(name, None)
            eng.seq = None
            eng.seq_progress = 0.0
            eng._seq_beat_acc = 0.0
        finally:
            if lk is not None:
                lk.release()
        try:
            self.showctl.save_positions()
        except Exception as e:  # noqa: BLE001
            self._msg(f"не сохранилось: {e}", error=True)
        self._patch_refresh()
        self.rig.update()
        self._reload_warnings()
        w = getattr(self.showctl, "warnings", [])
        self._msg(f"патч сохранён: приборов {len(new_fixtures)}"
                  + (f", предупреждений {len(w)} — см. вкладку «Выход»"
                     if w else ""))

    def _build_output_tab(self):
        page = QWidget()
        page.setObjectName("LightPage")
        lay = QVBoxLayout(page)
        lay.setContentsMargins(10, 6, 10, 8)
        lay.setSpacing(6)

        self.dmx_status = QLabel("—")
        self.dmx_status.setWordWrap(True)
        lay.addWidget(self.dmx_status)
        self.warn_lbl = QLabel("")
        self.warn_lbl.setObjectName("dim")
        self.warn_lbl.setWordWrap(True)
        self.warn_lbl.setVisible(False)
        lay.addWidget(self.warn_lbl)

        row = QHBoxLayout()
        row.setSpacing(4)
        self.backend_box = QComboBox()
        self.backend_box.addItem("нет (только просмотр)", "none")
        self.backend_box.addItem("Art-Net (сеть)", "artnet")
        self.backend_box.addItem("OpenDMX / Ярило (COM)", "opendmx")
        row.addWidget(QLabel("выход"))
        row.addWidget(self.backend_box, 1)
        lay.addLayout(row)

        self.host_edit = QLineEdit()
        self.host_edit.setPlaceholderText("192.168.1.100")
        self.host_edit.setMinimumWidth(80)
        self.host_edit.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.port_edit = QLineEdit()
        self.port_edit.setPlaceholderText("COM3")
        self.port_pick = QComboBox()
        self.port_pick.setSizeAdjustPolicy(
            QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.port_pick.setMinimumContentsLength(6)
        self.port_pick.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.port_pick.setToolTip("найденные COM-порты (USB-DMX / FTDI)")
        self.port_pick.activated.connect(self._port_picked)
        b_ports = QPushButton("⟳")
        b_ports.setFixedWidth(28)
        b_ports.setToolTip("обновить список COM-портов")
        b_ports.clicked.connect(lambda *_: self._refresh_ports())
        r2 = QHBoxLayout()
        r2.setSpacing(4)
        r2.addWidget(QLabel("host"))
        r2.addWidget(self.host_edit, 2)
        r2.addWidget(QLabel("юниверс"))
        self.uni_spin = QSpinBox()
        self.uni_spin.setRange(0, 32764)
        self.uni_spin.setFixedWidth(74)
        self.uni_spin.setToolTip(
            "Art-Net universe линии 1 (для линий 1–4: база, база+1, …)")
        r2.addWidget(self.uni_spin)
        lay.addLayout(r2)

        r2b = QHBoxLayout()
        r2b.setSpacing(4)
        r2b.addWidget(QLabel("COM"))
        self.port_edit.setMaximumWidth(82)
        r2b.addWidget(self.port_edit)
        r2b.addWidget(self.port_pick, 1)
        r2b.addWidget(b_ports)
        lay.addLayout(r2b)

        r3 = QHBoxLayout()
        r3.setSpacing(4)
        b_apply = QPushButton("включить выход")
        b_apply.clicked.connect(lambda *_: self._apply_dmx_output())
        b_test = QPushButton("тест: всё 100%")
        b_test.setToolTip("кратковременно зажечь все приборы — проверить линию")
        b_test.clicked.connect(lambda *_: self._dmx_test())
        r3.addWidget(b_apply, 2)
        r3.addWidget(b_test, 1)
        lay.addLayout(r3)

        mrow = QHBoxLayout()
        mrow.addWidget(QLabel("линия"))
        self.mon_universe = QComboBox()
        for u in (1, 2, 3, 4):
            self.mon_universe.addItem(str(u), u)
        self.mon_universe.currentIndexChanged.connect(
            lambda *_: self.monitor.update())
        mrow.addWidget(self.mon_universe, 1)
        lay.addLayout(mrow)

        self.monitor = DmxMonitor(self)
        self.monitor.setMinimumHeight(100)
        lay.addWidget(self.monitor, 1)

        # ---------------- MIDI ----------------
        midi_cap = QLabel("MIDI-контроллер · APC / Launchpad / любой USB-MIDI")
        midi_cap.setObjectName("knob")
        lay.addWidget(midi_cap)

        mrow = QHBoxLayout()
        mrow.setSpacing(4)
        self.midi_dev = QComboBox()
        self.midi_dev.setMinimumWidth(100)
        self.midi_dev.setSizeAdjustPolicy(
            QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.midi_dev.setMinimumContentsLength(8)
        self.midi_dev.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        b_midi_ref = QPushButton("⟳")
        b_midi_ref.setFixedWidth(28)
        b_midi_ref.setToolTip("обновить список MIDI-устройств")
        b_midi_ref.clicked.connect(lambda *_: self._midi_refresh_devices())
        self.b_midi = QPushButton("включить MIDI")
        self.b_midi.setCheckable(True)
        self.b_midi.toggled.connect(self._midi_toggle)
        mrow.addWidget(self.midi_dev, 1)
        mrow.addWidget(b_midi_ref)
        mrow.addWidget(self.b_midi)
        lay.addLayout(mrow)

        self.midi_status = QLabel("MIDI: выключен")
        self.midi_status.setObjectName("dim")
        self.midi_status.setWordWrap(True)
        lay.addWidget(self.midi_status)

        lrow = QHBoxLayout()
        lrow.setSpacing(4)
        self.midi_target = QComboBox()
        for i in range(48):
            self.midi_target.addItem(f"пэд {i + 1}", f"pad:{i}")
        for name, val in (("мастер", "master"), ("BLACKOUT", "blackout"),
                          ("STROBE", "strobe"), ("GO", "go"),
                          ("назад", "back"), ("снять пэды", "release")):
            self.midi_target.addItem(name, val)
        self.midi_learn = QPushButton("обучение")
        self.midi_learn.setCheckable(True)
        self.midi_learn.setToolTip("нажми «обучение», затем нужную кнопку/фейдер")
        lrow.addWidget(self.midi_target, 1)
        lrow.addWidget(self.midi_learn)
        lay.addLayout(lrow)

        self.midi_map = QListWidget()
        self.midi_map.setMinimumHeight(54)
        self.midi_map.setMaximumHeight(90)
        lay.addWidget(self.midi_map)
        b_midi_clear = QPushButton("сбросить привязки MIDI")
        b_midi_clear.clicked.connect(lambda *_: self._midi_reset())
        lay.addWidget(b_midi_clear)

        self._midi_in = None
        self._midi_learn_key = None
        self.midi_event.connect(self._midi_message, Qt.QueuedConnection)
        self._load_midi_fields()
        try:
            app = QApplication.instance()
            if app is not None:
                app.aboutToQuit.connect(self._midi_close)
        except Exception:  # noqa: BLE001
            pass

        self._load_output_fields()
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        scroll.setWidget(page)
        scroll.horizontalScrollBar().setRange(0, 0)
        self.tabs.addTab(scroll, "Выход")
        self._update_dmx_status()

    def _load_output_fields(self) -> None:
        try:
            cfg = self.showctl.cfg
        except Exception:  # noqa: BLE001
            cfg = {}
        dmx = cfg.get("dmx") if isinstance(cfg.get("dmx"), dict) else {}
        art = cfg.get("artnet") if isinstance(cfg.get("artnet"), dict) else {}
        backend = str(dmx.get("backend") or "none").lower()
        if backend in ("opendmx", "enttec", "yarilo"):
            backend = "opendmx"
        elif art.get("enabled"):
            backend = "artnet"
        else:
            backend = "none"
        i = self.backend_box.findData(backend)
        self.backend_box.setCurrentIndex(max(0, i))
        self.host_edit.setText(str(art.get("host") or ""))
        try:
            self.uni_spin.setValue(int(art.get("universe", 0) or 0))
        except (TypeError, ValueError):
            self.uni_spin.setValue(0)
        self.port_edit.setText(str(dmx.get("port") or ""))
        self._refresh_ports(want=str(dmx.get("port") or ""))

    @staticmethod
    def _port_is_usb(desc: str) -> bool:
        s = str(desc or "").lower()
        return any(k in s for k in ("usb", "ftdi", "ch340", "cp210", "dmx",
                                    "enttec", "yarilo"))

    def _refresh_ports(self, want: str | None = None) -> None:
        try:
            from ..dmx import list_ports
            ports = list_ports()
        except Exception:  # noqa: BLE001
            ports = []
        cur = (self.port_edit.text().strip() if want is None
               else str(want or "").strip())
        self.port_pick.blockSignals(True)
        self.port_pick.clear()
        if not ports:
            self.port_pick.addItem("нет COM-портов", "")
        else:
            for dev, desc in ports:
                self.port_pick.addItem(
                    f"{dev} · {desc}" if desc else dev, dev)
        self.port_pick.blockSignals(False)
        usb = [dev for dev, desc in ports if self._port_is_usb(desc)]
        usb_pick = usb[0] if len(usb) == 1 else (
            ports[0][0] if not usb and len(ports) == 1 else "")
        self._detected_usb = usb_pick
        found = next((dev for dev, _ in ports if dev == cur), "")
        if cur and found:
            i = self.port_pick.findData(cur)
            if i >= 0:
                self.port_pick.setCurrentIndex(i)
            return
        if cur and not found:
            if usb_pick:
                self.port_edit.setText(usb_pick)
                self.port_pick.setCurrentIndex(
                    self.port_pick.findData(usb_pick))
                self._msg(f"COM-порт «{cur}» не найден — подставлен "
                          f"USB-DMX {usb_pick}; нажми «включить выход»")
            else:
                self._msg(f"COM-порт «{cur}» не найден — выбери из списка ⟳",
                          error=True)
            return
        if not cur and usb_pick:
            # подсказываем USB-DMX/FTDI-порт, если поле пустое
            self.port_edit.setText(usb_pick)
            self.port_pick.setCurrentIndex(self.port_pick.findData(usb_pick))
            if (self.backend_box.currentData() or "none") in ("none",):
                j = self.backend_box.findData("opendmx")
                if j >= 0:
                    self.backend_box.setCurrentIndex(j)
            self._msg(f"найден COM-порт {usb_pick} — нажми «включить выход»")

    def _port_picked(self, idx: int) -> None:
        dev = str(self.port_pick.itemData(idx) or "")
        if not dev:
            return
        self.port_edit.setText(dev)
        if (self.backend_box.currentData() or "none") != "opendmx":
            j = self.backend_box.findData("opendmx")
            if j >= 0:
                self.backend_box.setCurrentIndex(j)
        self._msg(f"COM-порт {dev}: нажми «включить выход»")

    def _apply_dmx_output(self) -> None:
        backend = self.backend_box.currentData() or "none"
        host = self.host_edit.text().strip()
        port = self.port_edit.text().strip()
        if backend == "artnet" and not host:
            self.dmx_status.setText(
                "ошибка: не указан host Art-Net-контроллера")
            self.dmx_status.setStyleSheet("color: #EF4444;")
            return
        if backend == "opendmx" and not port:
            self.dmx_status.setText(
                "ошибка: не указан COM-порт (выбери из списка или впиши)")
            self.dmx_status.setStyleSheet("color: #EF4444;")
            return
        try:
            cfg = self.showctl.cfg
            cfg.setdefault("dmx", {})
            cfg.setdefault("artnet", {})
            cfg["artnet"]["universe"] = int(self.uni_spin.value())
            if backend == "artnet":
                cfg["dmx"]["backend"] = "none"
                cfg["dmx"]["port"] = ""
                cfg["artnet"]["enabled"] = True
                cfg["artnet"]["host"] = host
            elif backend == "opendmx":
                cfg["artnet"]["enabled"] = False
                cfg["dmx"]["backend"] = "opendmx"
                cfg["dmx"]["port"] = port
            else:
                cfg["artnet"]["enabled"] = False
                cfg["dmx"]["backend"] = "none"
                cfg["dmx"]["port"] = ""
            self.showctl._write()
            err = self.showctl.reload_output()
        except Exception as e:  # noqa: BLE001
            self.dmx_status.setText(f"ошибка: {e}")
            self.dmx_status.setStyleSheet("color: #EF4444;")
            return
        self._update_dmx_status()
        if err:
            self._msg(f"выход не включён: {err}", error=True)
        elif backend == "none":
            self._msg("выход выключен — приборы не получают DMX")
        else:
            self._msg(
                "выход включён: " + ("Art-Net " + host
                                     if backend == "artnet"
                                     else "OpenDMX " + port))

    def _dmx_test(self) -> None:
        eng = self.showctl.engine
        self._test_gen = int(getattr(self, "_test_gen", 0) or 0) + 1
        gen = self._test_gen
        try:
            with eng._lk:
                eng.test_full = True
        except Exception:  # noqa: BLE001
            eng.test_full = True
        self.rig.update()
        self._msg("тест: все приборы на 100% белым (1.2 с) — смотри линию")

        def restore():
            if int(getattr(self, "_test_gen", 0) or 0) != gen:
                return
            try:
                cur_eng = self.showctl.engine
                with cur_eng._lk:
                    cur_eng.test_full = False
            except Exception:  # noqa: BLE001
                try:
                    eng.test_full = False
                except Exception:  # noqa: BLE001
                    pass
            self.rig.update()
            self._update_dmx_status()

        QTimer.singleShot(1200, restore)

    def _update_dmx_status(self) -> None:
        try:
            d = self.showctl.describe()
        except Exception:  # noqa: BLE001
            d = {}
        art = (d.get("artnet") or {})
        dmx = (d.get("dmx") or {})
        backend = str(dmx.get("backend") or "none")
        simulate = bool(d.get("simulate") or getattr(
            self.showctl, "simulate", False))
        output_error = str(d.get("output_error") or "")
        output_errors = int(d.get("output_errors") or 0)
        if backend == "artnet":
            txt = (f"ВЫХОД: Art-Net -> {art.get('host')} "
                   f"(база юниверса {art.get('universe')})")
            col = "#22C55E"
        elif backend == "opendmx":
            txt = f"ВЫХОД: OpenDMX -> {dmx.get('port') or '—'}"
            col = "#22C55E"
        else:
            txt = ("ВЫХОД: НЕТ — приборы не получают DMX. "
                   "Выбери Art-Net или OpenDMX и нажми «включить выход».")
            col = "#EF4444"
        if output_error and backend == "none":
            txt += f" · не включилось: {output_error[:120]}"
            col = "#EF4444"
        if simulate:
            txt += " · СИМУЛЯЦИЯ: в линию не отправляется"
            col = "#3B82F6"
        elif backend != "none":
            alive = False
            try:
                alive = self.showctl.output_alive(1.5)
            except Exception:  # noqa: BLE001
                alive = False
            if alive:
                txt += " · кадры: ок"
                if output_error or output_errors:
                    txt += (f" · было ошибок: {output_errors}"
                            + (f" ({output_error[:80]})" if output_error else ""))
                    col = "#F59E0B"
            else:
                txt += " · кадры: НЕТ (поток не шлёт)"
                col = "#EF4444"
        if output_error and backend != "none":
            txt += f" · ошибка: {output_error[:120]}"
            col = "#EF4444"
        err = ""
        try:
            err = str(getattr(self.showctl, "last_error", "") or "")
        except Exception:  # noqa: BLE001
            err = ""
        if err:
            txt += f" · ошибка потока: {err[:80]}"
            col = "#EF4444"
        try:
            usb_port = self.port_edit.text().strip()
        except Exception:  # noqa: BLE001
            usb_port = ""
        detected = str(getattr(self, "_detected_usb", "") or "")
        if backend != "opendmx" and detected and not simulate:
            txt += (f" · найден USB-DMX {detected}: переключи выход на "
                    "OpenDMX и нажми «включить выход»")
            if col == "#22C55E":
                col = "#F59E0B"
        elif (backend == "opendmx" and detected and usb_port
              and usb_port != detected and output_error):
            txt += f" · подключён USB-DMX {detected} (в поле сейчас «{usb_port}»)"
        self.dmx_status.setText(txt)
        self.dmx_status.setStyleSheet(f"color: {col};")
        self._reload_warnings()
        try:
            if simulate:
                self.dmx_lbl.setText("DMX: сим")
                self.dmx_lbl.setStyleSheet("color: #3B82F6;")
            elif backend == "none":
                self.dmx_lbl.setText("DMX: нет")
                self.dmx_lbl.setStyleSheet("color: #EF4444;")
            elif col == "#EF4444":
                self.dmx_lbl.setText("DMX: ошибка")
                self.dmx_lbl.setStyleSheet("color: #EF4444;")
            elif col == "#F59E0B":
                self.dmx_lbl.setText("DMX: сбои")
                self.dmx_lbl.setStyleSheet("color: #F59E0B;")
            else:
                self.dmx_lbl.setText("DMX: вкл")
                self.dmx_lbl.setStyleSheet("color: #22C55E;")
        except Exception:  # noqa: BLE001
            pass

    def _build_live_tab(self):
        page = QWidget()
        page.setObjectName("LightPage")
        lay = QVBoxLayout(page)
        lay.setContentsMargins(10, 6, 10, 6)
        lay.setSpacing(6)

        cap = QLabel("пуск · банк луков (живые пэды)")
        cap.setObjectName("knob")
        lay.addWidget(cap)

        # страницы банка
        pages = QHBoxLayout()
        pages.setSpacing(3)
        self.pad_page_buttons: list[QPushButton] = []
        for p in range(3):
            b = QPushButton(str(p + 1))
            b.setCheckable(True)
            b.setFixedSize(32, 26)
            b.clicked.connect(lambda _=False, n=p: self._pad_set_page(n))
            pages.addWidget(b)
            self.pad_page_buttons.append(b)
        b_rel = QPushButton("снять всё")
        b_rel.setToolTip("отпустить все пэды, вернуть ключи")
        b_rel.clicked.connect(lambda *_: self._pads_release_all())
        pages.addStretch(1)
        pages.addWidget(b_rel)
        lay.addLayout(pages)

        grid = QGridLayout()
        grid.setSpacing(4)
        self.pads: list[QPushButton] = []
        for i in range(16):
            b = QPushButton("—")
            b.setMinimumHeight(46)
            b.setStyleSheet("font-size: 10px;")
            b.setContextMenuPolicy(Qt.CustomContextMenu)
            b.customContextMenuRequested.connect(
                lambda pos, k=i: self._pad_menu(k, pos))
            b.pressed.connect(lambda k=i: self._pad_press(k))
            b.released.connect(lambda k=i: self._pad_release(k))
            grid.addWidget(b, i // 4, i % 4)
            self.pads.append(b)
        lay.addLayout(grid)

        row = QHBoxLayout()
        row.setSpacing(4)
        b_back = QPushButton("◀ назад")
        b_back.clicked.connect(lambda *_: self._cue_back())
        b_go = QPushButton("GO ▶")
        b_go.setMinimumHeight(34)
        b_go.clicked.connect(lambda *_: self._cue_go())
        b_stop = QPushButton("стоп")
        b_stop.clicked.connect(lambda *_: self._seq_stop())
        row.addWidget(b_back, 1)
        row.addWidget(b_go, 2)
        row.addWidget(b_stop, 1)
        lay.addLayout(row)

        self.live_status = QLabel("пэд: правый клик — назначить; "
                                  "защёлка держится, вспышка — пока держишь")
        self.live_status.setObjectName("dim")
        self.live_status.setWordWrap(True)
        lay.addWidget(self.live_status)
        lay.addStretch(1)

        self.tabs.addTab(page, "Пуск")
        self._pad_page = 0
        self._active_pads: list[tuple[int, int]] = []
        self.pad_page_buttons[0].setChecked(True)
        self._pad_refresh()

    # ------------------------------------------------------------ пэды
    @staticmethod
    def _pad_key(page: int, i: int) -> int:
        return int(page) * 16 + int(i)

    def _pads_data(self) -> dict:
        try:
            return self.showctl.pads()
        except Exception:  # noqa: BLE001
            return {}

    def _pad_get(self, key: int) -> dict | None:
        page, i = divmod(key, 16)
        raw = self._pads_data().get(str(page)) or []
        if 0 <= i < len(raw) and isinstance(raw[i], dict):
            return raw[i]
        return None

    def _pad_put(self, key: int, entry: dict | None) -> None:
        page, i = divmod(key, 16)
        data = {k: list(v) for k, v in self._pads_data().items()}
        lst = list(data.get(str(page)) or [])
        while len(lst) < 16:
            lst.append(None)
        lst[i] = entry
        data[str(page)] = lst
        try:
            self.showctl.save_pads(data)
        except Exception:  # noqa: BLE001
            pass

    def _pad_set_page(self, n: int) -> None:
        self._pad_page = int(n)
        for k, b in enumerate(self.pad_page_buttons):
            b.setChecked(k == self._pad_page)
        self._pad_refresh()

    def _pad_refresh(self) -> None:
        if not hasattr(self, "pads"):
            return
        for i, b in enumerate(self.pads):
            key = self._pad_key(self._pad_page, i)
            entry = self._pad_get(key)
            active = any(k == key for _p, k in self._active_pads)
            if not entry:
                b.setText("—")
                b.setStyleSheet("font-size: 10px; color: #6B7280;")
                continue
            kind = entry.get("kind")
            if kind == "scene":
                title = entry.get("name") or "сцена"
                sc = SCENES.get(title)
                col = _hue_color(sc.hue, max(0.5, sc.sat), 1.0) if sc \
                    else QColor("#3B82F6")
                b.setText(f"{title[:10]}")
            elif kind == "seq":
                title = entry.get("name") or "секв"
                col = QColor("#22C55E")
                b.setText(f"▶ {title[:9]}")
            else:
                look = entry.get("look") or {}
                title = entry.get("label") or "лук"
                hues = [v.get("hue", 0.58) for v in look.values()
                        if isinstance(v, dict)]
                hue = sum(hues) / len(hues) if hues else 0.58
                col = _hue_color(hue, 0.95, 1.0)
                b.setText(f"{title[:10]}")
            prio = int(entry.get("priority") or 1)
            mode = "◆" if entry.get("mode") == "flash" else "●"
            b.setText(f"{b.text()}\n{mode}{prio}")
            border = 2 if active else 1
            bg = "rgba(59,130,246,0.28)" if active else "transparent"
            b.setStyleSheet(
                "font-size: 10px; text-align: center;"
                f" border: {border}px solid {col.name()};"
                f" background: {bg}; border-radius: 4px;")

    def _pad_press(self, i: int) -> None:
        self._pad_press_key(self._pad_key(self._pad_page, i))

    def _pad_release(self, i: int) -> None:
        self._pad_release_key(self._pad_key(self._pad_page, i))

    def _pad_press_key(self, key: int) -> None:
        entry = self._pad_get(key)
        if not entry:
            return
        prio = int(entry.get("priority") or 1)
        if entry.get("mode") != "flash":
            # защёлка: повторное нажатие снимает
            if any(k == key for _p, k in self._active_pads):
                self._active_pads = [(p, k) for p, k in self._active_pads
                                     if k != key]
            else:
                self._active_pads = [(p, k) for p, k in self._active_pads
                                     if k != key]
                self._active_pads.append((prio, key))
        else:
            self._active_pads = [(p, k) for p, k in self._active_pads
                                 if k != key]
            self._active_pads.append((prio, key))
        self._apply_active_pads()
        self._pad_refresh()

    def _pad_release_key(self, key: int) -> None:
        entry = self._pad_get(key)
        if not entry or entry.get("mode") != "flash":
            return
        self._active_pads = [(p, k) for p, k in self._active_pads if k != key]
        self._apply_active_pads()
        self._pad_refresh()

    def _pads_release_all(self) -> None:
        self._active_pads = []
        self._apply_active_pads()
        self._pad_refresh()

    def _apply_active_pads(self) -> None:
        eng = self.showctl.engine
        if not self._active_pads:
            eng.manual = False
            try:
                eng.stop_sequence()
            except Exception:  # noqa: BLE001
                pass
            self._last_applied = None
            cb = getattr(self, "on_manual_off", None)
            if callable(cb):
                try:
                    cb()
                except Exception:  # noqa: BLE001
                    pass
            # сразу возвращаем текущий ключ, не дожидаясь тика деки
            try:
                self._apply_cues_until(self.timeline.pos)
            except Exception:  # noqa: BLE001
                pass
            self.live_status.setText("пэды сняты — снова работают ключи")
            return
        prio, key = sorted(self._active_pads)[-1]
        entry = self._pad_get(key)
        if not entry:
            return
        kind = entry.get("kind")
        if kind == "scene":
            ok = eng.apply_scene(str(entry.get("name") or ""), manual=True)
            if not ok:
                self.live_status.setText("пэд: сцена не найдена")
                return
        elif kind == "seq":
            if not eng.play_sequence(str(entry.get("name") or "")):
                self.live_status.setText("пэд: секвенция не найдена")
                return
            eng.manual = True
        else:
            look = entry.get("look") or {}
            eng.apply_look(look, manual=True)
            eng.manual = True
        self.live_status.setText(
            f"пэд активен: {(entry.get('label') or entry.get('name') or 'лук')}"
            f" · приоритет {prio}")

    def _pad_menu(self, i: int, pos) -> None:
        from PySide6.QtWidgets import QInputDialog, QMenu

        key = self._pad_key(self._pad_page, i)
        entry = self._pad_get(key) or {}
        menu = QMenu(self)
        act_look = menu.addAction("Сохранить текущий вид")
        act_scene = menu.addMenu("Назначить сцену")
        scene_actions = {}
        for name in SCENES.keys():
            scene_actions[act_scene.addAction(name)] = name
        act_seq = menu.addMenu("Назначить секвенцию")
        seq_actions = {}
        for name in self.showctl.engine.sequences.keys():
            seq_actions[act_seq.addAction(name)] = name
        menu.addSeparator()
        act_prio = menu.addMenu("Приоритет")
        prio_actions = {}
        for p in range(1, 5):
            prio_actions[act_prio.addAction(str(p))] = p
        act_mode = menu.addMenu("Режим")
        m_latch = act_mode.addAction("защёлка")
        m_flash = act_mode.addAction("вспышка")
        menu.addSeparator()
        act_clear = menu.addAction("Очистить пэд")

        chosen = menu.exec(self.pads[i].mapToGlobal(pos))
        if chosen is None:
            return
        if chosen is act_look:
            look = self.showctl.engine.capture_look()
            name, ok = QInputDialog.getText(self, "Имя лука", "Название:")
            label = (name or "").strip() or f"лук {i + 1}"
            if not ok:
                return
            self._pad_put(key, {"kind": "look", "look": look, "label": label,
                                "priority": int(entry.get("priority") or 1),
                                "mode": entry.get("mode") or "latch"})
        elif chosen in scene_actions:
            self._pad_put(key, {"kind": "scene",
                                "name": scene_actions[chosen],
                                "priority": int(entry.get("priority") or 1),
                                "mode": entry.get("mode") or "latch"})
        elif chosen in seq_actions:
            self._pad_put(key, {"kind": "seq", "name": seq_actions[chosen],
                                "priority": int(entry.get("priority") or 1),
                                "mode": entry.get("mode") or "latch"})
        elif chosen in prio_actions:
            if entry:
                entry = dict(entry)
                entry["priority"] = prio_actions[chosen]
                self._pad_put(key, entry)
        elif chosen is m_latch:
            if entry:
                entry = dict(entry)
                entry["mode"] = "latch"
                self._pad_put(key, entry)
        elif chosen is m_flash:
            if entry:
                entry = dict(entry)
                entry["mode"] = "flash"
                self._pad_put(key, entry)
        elif chosen is act_clear:
            self._pad_put(key, None)
            self._active_pads = [(p, k) for p, k in self._active_pads
                                 if k != key]
            self._apply_active_pads()
        self._pad_refresh()

    # ------------------------------------------------------------ MIDI
    def _midi_fill_devices(self, preferred: str = "") -> list[str]:
        from .. import midi_control

        names = midi_control.list_devices()
        self.midi_dev.blockSignals(True)
        self.midi_dev.clear()
        for name in names:
            self.midi_dev.addItem(name, name)
        if not names:
            self.midi_dev.addItem("нет MIDI-устройств", "")
        if preferred:
            i = self.midi_dev.findData(preferred)
            if i >= 0:
                self.midi_dev.setCurrentIndex(i)
        elif names:
            self.midi_dev.setCurrentIndex(0)
        self.midi_dev.blockSignals(False)
        self._midi_refresh_list()
        return names

    def _load_midi_fields(self) -> None:
        data = self.showctl.midi()
        desired = str(data.get("device") or "")
        names = self._midi_fill_devices(desired)
        if data.get("enabled") and names:
            if desired and desired not in names:
                self.midi_status.setText(
                    f"MIDI: «{desired}» не найден — выбери устройство и ⟳")
                self._midi_uncheck()
                return
            self.b_midi.blockSignals(True)
            self.b_midi.setChecked(True)
            self.b_midi.setText("MIDI вкл")
            self.b_midi.blockSignals(False)
            # включаем без повторного сохранения enabled (оно уже в файле)
            if not self._midi_start(str(self.midi_dev.currentData() or "")):
                data = self.showctl.midi()
                data["enabled"] = False
                self.showctl.save_midi(data)

    def _midi_refresh_devices(self) -> None:
        cur = str(self.midi_dev.currentData() or "")
        names = self._midi_fill_devices(cur)
        self._msg(f"MIDI: найдено устройств — {len(names)}")
        if self.b_midi.isChecked():
            if not cur or cur not in names:
                self._midi_close()
                self._midi_uncheck()
                self.midi_status.setText(
                    "MIDI: устройство отключено — выбери заново")
                data = self.showctl.midi()
                data["enabled"] = False
                self.showctl.save_midi(data)
            else:
                # могли воткнуть/выдернуть контроллер — переоткрываем вход
                self._midi_start(cur)

    def _midi_bindings(self) -> dict:
        return dict(self.showctl.midi().get("bindings") or {})

    def _midi_save_bindings(self, bindings: dict) -> None:
        data = self.showctl.midi()
        data["bindings"] = dict(bindings)
        data["device"] = self.midi_dev.currentData() or ""
        data["enabled"] = bool(self.b_midi.isChecked())
        self.showctl.save_midi(data)

    def _midi_refresh_list(self) -> None:
        if not hasattr(self, "midi_map"):
            return
        self.midi_map.clear()
        for key, target in sorted(self._midi_bindings().items()):
            self.midi_map.addItem(f"{key}  →  {self._midi_target_label(target)}")

    @staticmethod
    def _midi_target_label(target: str) -> str:
        if target.startswith("pad:"):
            return f"пэд {int(target.split(':')[1]) + 1}"
        return {"master": "мастер", "blackout": "BLACKOUT",
                "strobe": "STROBE", "go": "GO", "back": "назад",
                "release": "снять пэды"}.get(target, target)

    def _midi_uncheck(self) -> None:
        self.b_midi.blockSignals(True)
        self.b_midi.setChecked(False)
        self.b_midi.blockSignals(False)

    def _midi_start(self, name: str) -> bool:
        from .. import midi_control

        if not name:
            self.midi_status.setText("MIDI: устройство не выбрано")
            self._midi_uncheck()
            return False
        names = midi_control.list_devices()
        if name not in names:
            self.midi_status.setText("MIDI: устройство не найдено — нажми ⟳")
            self._midi_uncheck()
            return False
        self._midi_close()
        # сообщения winmm приходят из его потока — только через queued-signal,
        # GUI-виджеты трогаем исключительно в потоке Qt
        self._midi_in = midi_control.MidiInput(
            lambda s, d1, d2: self.midi_event.emit(int(s), int(d1), int(d2)))
        err = self._midi_in.open(names.index(name))
        if err:
            self.midi_status.setText(f"MIDI: ошибка — {err}")
            self._midi_close()
            self._midi_uncheck()
            return False
        self.b_midi.setText("MIDI вкл")
        self.midi_status.setText(f"MIDI: {name}")
        self._midi_make_defaults_if_empty(name)
        return True

    def _midi_toggle(self, on: bool) -> None:
        if on:
            name = str(self.midi_dev.currentData() or "")
            if not self._midi_start(name):
                return
            data = self.showctl.midi()
            data["enabled"] = True
            data["device"] = name
            self.showctl.save_midi(data)
        else:
            self._midi_close()
            self.b_midi.setText("включить MIDI")
            self.midi_status.setText("MIDI: выключен")
            data = self.showctl.midi()
            data["enabled"] = False
            data["device"] = self.midi_dev.currentData() or ""
            self.showctl.save_midi(data)

    def _midi_close(self) -> None:
        if self._midi_in is not None:
            try:
                self._midi_in.close()
            except Exception:  # noqa: BLE001
                pass
            self._midi_in = None
            try:
                self.b_midi.setText("включить MIDI")
            except Exception:  # noqa: BLE001
                pass

    def _midi_make_defaults_if_empty(self, name: str) -> None:
        """Для APC/Launchpad — сразу разложить пэды и мастер."""
        from .. import midi_control

        if self._midi_bindings():
            return
        notes = midi_control.default_layout(name)
        if not notes:
            return
        bindings = {}
        for k, note in enumerate(notes[:48]):
            bindings[f"n:{int(note)}"] = f"pad:{k}"
        if "apc" in name.lower():
            bindings["cc:48"] = "master"
        self._midi_save_bindings(bindings)
        self._midi_refresh_list()

    def _midi_message(self, status: int, d1: int, d2: int) -> None:
        from .. import midi_control

        kind, num, val = midi_control.parse(status, d1, d2)
        if kind == "other":
            return
        key = f"n:{num}" if kind in ("pad_on", "pad_off") else f"cc:{num}"
        # обучение: следующее сообщение привязываем к выбранной цели
        if self.midi_learn.isChecked():
            target = self.midi_target.currentData() or "master"
            bindings = self._midi_bindings()
            bindings[key] = target
            self._midi_save_bindings(bindings)
            self._midi_refresh_list()
            self.midi_learn.setChecked(False)
            self.midi_status.setText(
                f"MIDI: {key} → {self._midi_target_label(target)}")
            self._msg(
                f"MIDI: {key} привязано к «{self._midi_target_label(target)}»")
            return

        target = self._midi_bindings().get(key)
        if target is None:
            # значения по умолчанию для известных раскладок
            notes = midi_control.default_layout(
                self.midi_dev.currentData() or "")
            if notes and num in notes[:48]:
                target = f"pad:{notes.index(num)}"
        if target is None:
            return
        value = val / 127.0
        if kind == "pad_on":
            self._midi_apply(target, value, pressed=True)
        elif kind == "pad_off":
            self._midi_apply(target, 0.0, pressed=False)
        else:
            self._midi_apply(target, value, pressed=val > 0)

    def _midi_apply(self, target: str, value: float, pressed: bool) -> None:
        eng = self.showctl.engine
        if target.startswith("pad:"):
            key = int(target.split(":")[1])
            if pressed:
                self._pad_press_key(key)
            else:
                self._pad_release_key(key)
            return
        if target == "master":
            iv = int(round(max(0.0, min(1.0, value)) * 100))
            try:
                self.sl_master.blockSignals(True)
                self.sl_master.setValue(iv)
                self.sl_master.blockSignals(False)
            except Exception:  # noqa: BLE001
                pass
            self._set_master(iv)
        elif target == "blackout":
            self.b_black.setChecked(bool(pressed))
        elif target == "strobe":
            self.b_strobe.setChecked(bool(pressed))
        elif target == "go":
            if pressed:
                self._cue_go()
        elif target == "back":
            if pressed:
                self._cue_back()
        elif target == "release":
            if pressed:
                self._pads_release_all()

    def _midi_reset(self) -> None:
        self._midi_save_bindings({})
        self._midi_refresh_list()
        self.midi_status.setText("MIDI: привязки сброшены")

    def _set_follow_checked(self, on: bool) -> None:
        try:
            self.b_follow.blockSignals(True)
            self.b_follow.setChecked(bool(on))
            self.b_follow.blockSignals(False)
        except Exception:  # noqa: BLE001
            pass

    def _on_follow_clicked(self, on: bool) -> None:
        if on:
            self.follow_live()
        else:
            self._follow_playhead = False

    def _goto_cue(self, cue: dict) -> None:
        t = float(cue.get("t") or 0)
        self._follow_playhead = False
        self._set_follow_checked(False)
        self._sim_beat_idx = None
        self.timeline.set_pos(t)
        self.time_lbl.setText(
            f"{fmt_time(t)} / {fmt_time(self.timeline.duration)}")
        self._sim_seek_player(t)
        self._apply_cue_now(cue)
        self.live_status.setText(f"ключ: {fmt_time(t)} · {cue.get('preset')}")

    def _cue_go(self) -> None:
        cues = sorted(self.timeline.cues, key=lambda c: float(c.get("t") or 0))
        if not cues:
            return
        pos = self.timeline.pos
        nxt = None
        for c in cues:
            if float(c.get("t") or 0) > pos + 0.15:
                nxt = c
                break
        if nxt is None:
            nxt = cues[0]
        self._goto_cue(nxt)

    def _cue_back(self) -> None:
        cues = sorted(self.timeline.cues, key=lambda c: float(c.get("t") or 0))
        if not cues:
            return
        pos = self.timeline.pos
        prev = None
        for c in cues:
            if float(c.get("t") or 0) < pos - 0.15:
                prev = c
            else:
                break
        if prev is None:
            prev = cues[0]
        self._goto_cue(prev)

    def _release_pads_for_cue(self) -> None:
        """Явный переход/новый ключ снимает активные пэды (ручной режим)."""
        if getattr(self, "_active_pads", None):
            self._active_pads = []
            try:
                self._pad_refresh()
            except Exception:  # noqa: BLE001
                pass

    def _apply_cue_now(self, cue: dict) -> None:
        data = cue_label(cue)
        try:
            fade = float(data.get("fade") or 0.0)
        except (TypeError, ValueError):
            fade = 0.0
        if not math.isfinite(fade):
            fade = 0.0
        eng = self.showctl.engine
        self._release_pads_for_cue()
        self._last_applied = cue.get("id")
        # снимок (новые ключи и старые сцены) применяем как готовый кадр;
        # старые ключи-секвенции без снимка запускают секвенцию
        look = eng.resolve_cue_look(cue)
        if look:
            eng.apply_keyframe(look, manual=False)
            return
        eng.apply_cue(str(cue.get("preset") or ""),
                      fade=max(0.0, fade), look=data.get("look"))

    def cue_added(self, pos: float | None = None) -> None:
        """Ключ только что добавлен: снять ручной режим и показать таймлайн."""
        eng = self.showctl.engine
        self._release_pads_for_cue()
        eng.manual = False
        try:
            eng._cue_fade = None
        except Exception:  # noqa: BLE001
            pass
        self._last_applied = None
        p = self.timeline.pos if pos is None else float(pos)
        self._apply_cues_until(p)
        try:
            self.rig.update()
        except Exception:  # noqa: BLE001
            pass

    def refresh(self, cues: list) -> None:
        cues = list(cues or [])
        self.list.clear()
        seq_names = set(self.showctl.engine.sequences.keys())
        for c in cues:
            preset = str(c.get("preset") or "")
            mark = "▶ " if preset in seq_names else ""
            data = {}
            try:
                lab = c.get("label") or ""
                if lab:
                    data = json.loads(lab)
            except Exception:  # noqa: BLE001
                data = {}
            fade = float(data.get("fade") or 0.0)
            look = data.get("look")
            if isinstance(look, dict) and look:
                title = f"снимок {len(look)} приб."
                if preset and preset != "look":
                    title = f"{preset} · {title}"
            else:
                title = f"{mark}{preset}"
            bits = []
            if data.get("cut"):
                bits.append("резко")
            elif isinstance(look, dict) and look:
                bits.append("плавно")
            elif fade:
                bits.append(f"{fade:g} с")
            hold = float(data.get("hold") or 0.0)
            if hold:
                bits.append(f"держ {hold:g} с")
            if data.get("follow"):
                bits.append("дальше сам")
            tail = ("  ·  " + " · ".join(bits)) if bits else ""
            it = QListWidgetItem(f"{fmt_time(c.get('t'))} · {title}{tail}")
            it.setData(Qt.UserRole, c)
            sc = SCENES.get(preset)
            if isinstance(look, dict) and look:
                vals = [v.get("hue", 0.0) for v in look.values()
                        if isinstance(v, dict)]
                hue = sum(vals) / len(vals) if vals else 0.58
                col = _hue_color(hue, 0.9, 1.0)
            elif sc is not None:
                col = _hue_color(sc.hue, max(0.6, sc.sat), 1.0)
            elif preset in seq_names:
                col = QColor("#3B82F6")
            else:
                col = QColor("#6B7280")
            it.setIcon(self._swatch_icon(col))
            self.list.addItem(it)
        if not cues:
            hint = QListWidgetItem(
                "ключей пока нет — поставь ＋ на вкладке «Сцена»")
            hint.setFlags(Qt.NoItemFlags)
            hint.setForeground(QColor("#6B7280"))
            self.list.addItem(hint)
        self.timeline.set_cues(cues)
        self._pad_refresh()

    def _cue_activated(self, item) -> None:
        if item is None:
            return
        cue = item.data(Qt.UserRole)
        if isinstance(cue, dict):
            self.on_seek(cue)

    def current_track_id(self):
        meta = self._track_meta or {}
        return meta.get("id")

    def set_track(self, meta: dict | None, cues: list | None = None,
                  peaks: list | None = None) -> None:
        # смена трека во время прогона — сначала аккуратно остановить прогон
        if self._sim_playing or self._sim_saved is not None:
            self._toggle_run(False)
        self._track_meta = meta
        self._follow_playhead = True
        self._set_follow_checked(True)
        self._sim_pos = 0.0
        self._sim_beat_idx = None
        self._sim_bpm = 0.0
        self.timeline.set_track(meta, cues, peaks)
        self.timeline.set_pos(0.0)
        self._set_audio(meta)
        self._last_applied = None
        name = ""
        if meta:
            name = str(meta.get("name") or Path(str(meta.get("path") or "")).stem)
        self.time_lbl.setText(
            f"0:00 / {fmt_time(self.timeline.duration)}"
            + (f"  ·  {name[:34]}" if name else ""))
        if cues is not None:
            self.refresh(cues)
        self._select_track_combo(meta)

    def cue_fade(self) -> float:
        return float(self.cue_fade_box.currentData() or 0.0)

    def _preset_changed(self) -> None:
        """Выбор сцены/секвенции в «ключ на треке» сразу показывает её."""
        if getattr(self, "_lock", False):
            return
        preset = str(self.preset.currentData() or "__look__")
        if preset == "__look__":
            return
        eng = self.showctl.engine
        if preset in SCENES:
            eng.apply_scene(preset)
            self._fixture_changed(self.fx.currentText())
            self.rig.update()
            self._msg(f"сцена «{preset}» применена — «＋» сохранит снимок")
        elif preset in eng.sequences:
            eng.play_sequence(preset)
            self._msg(f"секвенция «{preset}» запущена — «＋» сохранит снимок")

    def cue_hold(self) -> float:
        return float(self.cue_hold_box.currentData() or 0.0)

    def cue_follow(self) -> bool:
        return bool(self.cue_follow.isChecked())

    def undo(self) -> bool:
        ok = False
        try:
            ok = self.showctl.undo()
        except Exception:  # noqa: BLE001
            ok = False
        if ok:
            self._load_output_fields()
            self._patch_refresh()
            self._reload_palettes()
            self._reload_sequences(self.seq_pick.currentText())
            self._pad_refresh()
            self._reload_warnings()
            self._fixture_changed(self.fx.currentText())
            self.rig.update()
            self._update_dmx_status()
            self._msg("отменено (Ctrl+Z)")
        else:
            self._msg("отменять нечего")
        return ok

    def set_playhead(self, pos: float, duration: float | None = None) -> None:
        """Живой прогресс играющего трека — только отображение."""
        if self._sim_playing or not self._follow_playhead:
            return
        if duration:
            self.timeline.duration = max(1.0, float(duration))
        self.timeline.set_pos(pos)
        self.time_lbl.setText(
            f"{fmt_time(pos)} / {fmt_time(self.timeline.duration)}")

    def set_next(self, name: str) -> None:
        self._next_name = name or ""
        self.next_lbl.setText(f"дальше: {name[:26]}" if name else "")

    def _set_audio(self, meta: dict | None) -> None:
        if self._player is None:
            return
        try:
            self._player.stop()
        except Exception:  # noqa: BLE001
            pass
        if not meta:
            return
        path = str(meta.get("path") or "")
        if not path:
            return
        try:
            from ..paths import to_abs
            p = to_abs(path)
        except Exception:  # noqa: BLE001
            p = Path(path)
        try:
            if Path(p).exists():
                self._player.setSource(QUrl.fromLocalFile(str(p)))
                return
        except Exception:  # noqa: BLE001
            pass

    def follow_live(self) -> None:
        """Вернуть таймлайн к живому прогрессу деки."""
        self._follow_playhead = True
        self._set_follow_checked(True)

    def _set_manual(self, on: bool) -> None:
        try:
            self.showctl.engine.manual = bool(on)
        except Exception:  # noqa: BLE001
            pass
        if not on:
            # «вернуть автоматику»: снимаем и активные пэды, иначе они
            # остались бы подсвеченными, а ключи уже перебивали бы их
            if getattr(self, "_active_pads", None):
                self._active_pads = []
                try:
                    self._pad_refresh()
                except Exception:  # noqa: BLE001
                    pass
            # пусть текущий ключ применится заново
            try:
                self.showctl.engine.stop_sequence()
            except Exception:  # noqa: BLE001
                pass
            self._last_applied = None
            cb = getattr(self, "on_manual_off", None)
            if callable(cb):
                try:
                    cb()
                except Exception:  # noqa: BLE001
                    pass
            try:
                self._apply_cues_until(self.timeline.pos)
            except Exception:  # noqa: BLE001
                pass
        self._refresh_readout()

    def _refresh_readout(self) -> None:
        eng = self.showctl.engine
        f = eng.fixture_by_name(self.fx.currentText())
        if f is None:
            self.dmx_readout.setText("DMX: —")
            return
        parts = []
        for ch in f.channels:
            parts.append(f"{ch} {eng.channel_value(f.name, ch)}")
        ov = list(dict.fromkeys(
            ch for (fn, ch) in eng.overrides.keys() if fn == f.name))
        mode = "ручной" if eng.manual else "авто"
        if ov:
            mode += " · каналы вручную: " + ", ".join(ov)
        if getattr(eng, "test_full", False):
            mode += " · ТЕСТ 100%"
        self.dmx_readout.setText(f"DMX ({mode}): " + " · ".join(parts))

    # ------------------------------------------------------------ мастер
    def _apply_move(self) -> None:
        eng = self.showctl.engine
        eng.move_mode = self.move_mode.currentData() or "swing"
        eng.move_speed = self.move_speed.value() / 100.0
        self.rig.update()

    def _tap_tempo(self) -> None:
        """TAP: средний интервал последних ударов → BPM движка."""
        now = time.time()
        self._taps = [t for t in self._taps if now - t < 2.5]
        self._taps.append(now)
        if len(self._taps) < 2:
            self.bpm_lbl.setText("ещё")
            return
        gaps = [b - a for a, b in zip(self._taps, self._taps[1:])]
        avg = sum(gaps) / len(gaps)
        if avg <= 0:
            return
        bpm = 60.0 / avg
        while bpm < 70:
            bpm *= 2
        while bpm > 190:
            bpm /= 2
        self.showctl.engine.bpm = float(bpm)
        self.bpm_lbl.setText(f"{bpm:.0f}")
        self._bpm_shown = int(round(bpm))

    def _set_master(self, v: int) -> None:
        v = max(0, min(100, int(v)))
        self.showctl.engine.master = v / 100.0
        try:
            self.master_pct.setText(f"{v}%")
            self._master_shown = v
        except Exception:  # noqa: BLE001
            pass
        self.rig.update()

    def _set_blackout(self, on: bool) -> None:
        self.showctl.engine.blackout = bool(on)
        self.rig.update()

    def _set_strobe(self, on: bool) -> None:
        self.showctl.engine.strobe_master = 1.0 if on else 0.0
        self.rig.update()

    def _set_simulate(self, on: bool) -> None:
        try:
            self.showctl.simulate = bool(on)
        except Exception:  # noqa: BLE001
            pass
        if on:
            self.b_sim.setText("Симуляция: вкл")
        else:
            self.b_sim.setText("Симуляция")
        self._update_dmx_status()

    def is_simulating(self) -> bool:
        return bool(self._sim_playing)

    def stop_preview(self) -> None:
        """Окно скрыли: остановить прогон и вернуть боевой DMX."""
        if self._sim_playing or self._sim_saved is not None:
            try:
                self._toggle_run(False)
            except Exception:  # noqa: BLE001
                pass
        if getattr(self, "b_sim", None) is not None and self.b_sim.isChecked():
            self.b_sim.blockSignals(True)
            self.b_sim.setChecked(False)
            self.b_sim.blockSignals(False)
            self._set_simulate(False)

    def pause_updates(self) -> None:
        """Окно скрыто — не тратим CPU на перерисовку сцены/слайдеров."""
        tmr = getattr(self, "_pos_save_timer", None)
        try:
            if tmr is not None and tmr.isActive():
                tmr.stop()
                self._pos_save_soft()
        except Exception:  # noqa: BLE001
            pass
        for t in (getattr(self, "_timer", None),
                  getattr(getattr(self, "rig", None), "_timer", None)):
            try:
                if t is not None and t.isActive():
                    t.stop()
            except Exception:  # noqa: BLE001
                pass

    def resume_updates(self) -> None:
        if getattr(self, "_closed", False):
            return
        try:
            self._last_tick = time.perf_counter()
        except Exception:  # noqa: BLE001
            pass
        for t, period in ((getattr(self, "_timer", None), 40),
                          (getattr(getattr(self, "rig", None), "_timer", None),
                           33)):
            try:
                if t is not None and not t.isActive():
                    t.start(period)
            except Exception:  # noqa: BLE001
                pass
        try:
            self.rig.update()
        except Exception:  # noqa: BLE001
            pass

    def shutdown(self) -> None:
        """Закрытие приложения: погасить предпросмотр, MIDI, таймеры."""
        self._closed = True
        try:
            self.stop_preview()
        except Exception:  # noqa: BLE001
            pass
        try:
            self._midi_close()
        except Exception:  # noqa: BLE001
            pass
        self.pause_updates()
        try:
            if self._player is not None:
                self._player.stop()
                self._player.setSource(QUrl())
        except Exception:  # noqa: BLE001
            pass

    def toggle_fullscreen(self) -> None:
        win = self.window()
        if win.isFullScreen():
            win.showNormal()
            self.b_full.setText("⛶")
        else:
            win.showFullScreen()
            self.b_full.setText("⤡")

    def keyPressEvent(self, e) -> None:  # noqa: N802
        if e.key() == Qt.Key_F11:
            self.toggle_fullscreen()
            return
        if e.key() == Qt.Key_Escape and self.window().isFullScreen():
            self.window().showNormal()
            self.b_full.setText("⛶")
            return
        if (e.key() == Qt.Key_Z and (e.modifiers() & Qt.ControlModifier)):
            self.undo()
            return
        if e.key() == Qt.Key_B:
            # аварийное затемнение одной клавишей
            self.b_black.setChecked(not self.b_black.isChecked())
            return
        super().keyPressEvent(e)

    # ------------------------------------------------------------ треки
    def _populate_tracks(self) -> None:
        self.track_pick.blockSignals(True)
        self.track_pick.clear()
        conn = None
        rows = []
        try:
            conn = dbmod.connect(self.db_path)
            rows = conn.execute(
                "SELECT id, path, bpm, duration FROM tracks "
                "WHERE error IS NULL AND bpm IS NOT NULL "
                "ORDER BY path LIMIT 800").fetchall()
        except Exception:  # noqa: BLE001
            rows = []
        finally:
            try:
                if conn is not None:
                    conn.close()
            except Exception:  # noqa: BLE001
                pass
        for r in rows:
            name = Path(str(r["path"])).stem
            self.track_pick.addItem(
                f"{name[:48]} · {float(r['bpm'] or 0):.0f}", dict(r))
        self.track_pick.blockSignals(False)
        self.track_pick.setCurrentIndex(-1)
        self.track_pick.setEditText("")

    def _select_track_combo(self, meta: dict | None) -> None:
        if not meta:
            return
        tid = meta.get("id")
        for i in range(self.track_pick.count()):
            data = self.track_pick.itemData(i) or {}
            if tid is not None and data.get("id") == tid:
                self.track_pick.blockSignals(True)
                self.track_pick.setCurrentIndex(i)
                self.track_pick.blockSignals(False)
                return
        # трек есть в базе, но не попал в первые 800 строк списка
        name = str(meta.get("name") or Path(str(meta.get("path") or "")).stem)
        self.track_pick.blockSignals(True)
        self.track_pick.setCurrentIndex(-1)
        self.track_pick.setEditText(name[:48] if name else "")
        self.track_pick.blockSignals(False)

    def _pick_searched(self) -> None:
        text = self.track_pick.currentText().strip().lower()
        if not text:
            return
        for i in range(self.track_pick.count()):
            if text in self.track_pick.itemText(i).lower():
                self.track_pick.setCurrentIndex(i)
                self._load_combo_track()
                return
        self._msg(f"трек «{text[:40]}» не найден в списке", error=True)

    def _load_combo_track(self, *_args) -> None:
        if (_args and isinstance(_args[0], int)
                and 0 <= _args[0] < self.track_pick.count()):
            self.track_pick.setCurrentIndex(_args[0])
        data = self.track_pick.currentData()
        if not isinstance(data, dict) or data.get("id") is None:
            return
        conn = None
        try:
            conn = dbmod.connect(self.db_path)
            row = conn.execute("SELECT * FROM tracks WHERE id = ?",
                               (data.get("id"),)).fetchone()
            if row is None:
                self._msg("трек не найден в базе", error=True)
                return
            cues = dbmod.cues_for(conn, int(data.get("id")))
        except Exception as e:  # noqa: BLE001
            self._msg(f"не удалось загрузить трек: {e}", error=True)
            return
        finally:
            try:
                if conn is not None:
                    conn.close()
            except Exception:  # noqa: BLE001
                pass
        self.set_track(dict(row), cues)
        self._msg(f"в окне света: {Path(str(row['path'])).stem[:48]}")

    # ------------------------------------------------------------ прогон
    def _snapshot_engine(self) -> dict:
        eng = self.showctl.engine
        with eng._lk:
            return {
                "look": {n: dict(v) for n, v in eng.capture_look().items()},
                "manual": bool(eng.manual),
                "cued": bool(eng.cued),
                "scene": getattr(eng.scene, "name", ""),
                "hue": float(eng.hue),
                "sat": float(eng.sat),
                "pulse": float(eng.pulse),
                "flash": float(eng.flash),
                "seq_name": eng.seq.name if eng.seq is not None else None,
                "seq_index": int(eng.seq_index),
                "seq_progress": float(eng.seq_progress),
                "seq_acc": float(eng._seq_beat_acc),
                "seq_dir": int(eng._seq_dir),
            }

    def _restore_engine(self, snap: dict | None) -> None:
        if not isinstance(snap, dict):
            return
        eng = self.showctl.engine
        look = snap.get("look") or {}
        with eng._lk:
            for name, st in eng.states.items():
                vals = look.get(name)
                if isinstance(vals, dict):
                    st.hue = float(vals.get("hue", st.hue)) % 1.0
                    for k in ("sat", "val", "strobe", "pan", "tilt"):
                        try:
                            setattr(st, k, max(0.0, min(
                                1.0, float(vals.get(k, getattr(st, k))))))
                        except (TypeError, ValueError):
                            pass
            eng.manual = bool(snap.get("manual"))
            eng.cued = bool(snap.get("cued"))
            sc = SCENES.get(str(snap.get("scene") or ""))
            if sc is not None:
                eng.scene = sc
            for k in ("hue", "sat", "pulse", "flash"):
                try:
                    setattr(eng, k, float(snap.get(k, getattr(eng, k))))
                except (TypeError, ValueError):
                    pass
            eng._cue_fade = None
            seq_name = snap.get("seq_name")
            seq = eng.sequences.get(seq_name) if seq_name else None
            if seq is not None and seq.steps:
                eng.seq = seq
                eng.seq_index = int(snap.get("seq_index", 0)) % len(seq.steps)
                for attr, key, lo, hi in (
                        ("seq_progress", "seq_progress", 0.0, 1.0),
                        ("_seq_beat_acc", "seq_acc", 0.0, 1e6)):
                    try:
                        setattr(eng, attr, max(lo, min(
                            hi, float(snap.get(key, getattr(eng, attr))))))
                    except (TypeError, ValueError):
                        pass
                d = int(snap.get("seq_dir", 1))
                eng._seq_dir = -1 if d < 0 else 1
            else:
                eng.seq = None
                eng.seq_progress = 0.0
                eng._seq_beat_acc = 0.0

    def _toggle_run(self, on: bool) -> None:
        on = bool(on)
        if on:
            if self._sim_playing:
                return
            if not self._track_meta:
                self._msg("сначала выбери трек в окне света", error=True)
                self.b_run.blockSignals(True)
                self.b_run.setChecked(False)
                self.b_run.blockSignals(False)
                return
            dur = max(1.0, float(self.timeline.duration or 0.0))
            pos = max(0.0, float(self.timeline.pos or 0.0))
            if pos >= dur - 0.15:
                pos = 0.0
            self._sim_saved = self._snapshot_engine()
            self._sim_pos = pos
            self._sim_playing = True
            self._sim_beat_idx = None
            self._sim_bpm = 0.0
            now = time.perf_counter()
            self._last_tick = now
            self._sim_seek_target = pos
            self._sim_seek_at = now
            self.timeline.set_pos(pos)
            self.time_lbl.setText(
                f"{fmt_time(pos)} / {fmt_time(self.timeline.duration)}")
            self.b_run.blockSignals(True)
            self.b_run.setChecked(True)
            self.b_run.blockSignals(False)
            self.b_run.setText("❚❚ стоп")
            if self._player is not None:
                try:
                    self._player.setPosition(int(pos * 1000))
                    self._player.play()
                except Exception:  # noqa: BLE001
                    pass
            self._msg(f"прогон с {fmt_time(pos)} — ключи идут по таймлайну")
        else:
            self._sim_playing = False
            self._sim_beat_idx = None
            self.b_run.blockSignals(True)
            self.b_run.setChecked(False)
            self.b_run.blockSignals(False)
            self.b_run.setText("▶ прогон")
            if self._player is not None:
                try:
                    self._player.pause()
                except Exception:  # noqa: BLE001
                    pass
            if self._sim_saved is not None:
                self._restore_engine(self._sim_saved)
                self._sim_saved = None
                self._last_applied = None
                self.rig.update()
                self._msg("прогон остановлен — свет возвращён как был")

    def _sim_seek_player(self, t: float) -> None:
        self._sim_pos = float(t)
        self._sim_seek_target = float(t)
        self._sim_seek_at = time.perf_counter()
        if self._player is not None:
            try:
                self._player.setPosition(int(float(t) * 1000))
            except Exception:  # noqa: BLE001
                pass

    def _on_scrub(self, t: float) -> None:
        # ручная перемотка отключает «слежение» за декой
        self._follow_playhead = False
        self._set_follow_checked(False)
        self._sim_beat_idx = None
        self._sim_seek_player(float(t))
        self.time_lbl.setText(
            f"{fmt_time(t)} / {fmt_time(self.timeline.duration)}")
        self._apply_cues_until(float(t))

    def _apply_cues_until(self, pos: float) -> None:
        """Применить состояние ключей на позиции pos (интерполяция)."""
        eng = self.showctl.engine
        if getattr(eng, "manual", False):
            return
        look = eng.apply_timeline(self.timeline.cues, pos)
        if look is None:
            self._last_applied = None
            return
        # активный ключ (для совместимости/статуса) — последний наступивший
        cur = None
        for t, c in eng.timeline_schedule(self.timeline.cues):
            if t <= float(pos) + 1e-9:
                cur = c
            else:
                break
        self._last_applied = (cur or {}).get("id")

    def _tick(self) -> None:
        eng = self.showctl.engine
        now = time.perf_counter()
        dt = max(0.0, min(0.5, now - float(getattr(
            self, "_last_tick", now))))
        self._last_tick = now
        if self._sim_playing:
            # позиция из аудио, если оно реально играет; иначе по часам
            advanced = False
            if self._player is not None:
                try:
                    if self._player.playbackState() == self._player.PlayingState:
                        ppos = self._player.position() / 1000.0
                        pending = False
                        if self._sim_seek_target is not None:
                            # после setPosition плеер ещё кадр-два отдаёт
                            # старую позицию — не откатываем таймлайн назад
                            elapsed = now - float(self._sim_seek_at)
                            if (abs(ppos - self._sim_seek_target) <= 0.6
                                    or elapsed >= 0.8):
                                self._sim_seek_target = None
                            else:
                                pending = True
                        if (not pending
                                and 0.0 <= ppos <= self.timeline.duration + 0.5):
                            self._sim_pos = ppos
                            advanced = True
                except Exception:  # noqa: BLE001
                    advanced = False
            if not advanced:
                self._sim_pos += dt
            if self._sim_pos >= self.timeline.duration:
                self._sim_pos = self.timeline.duration
                self.timeline.set_pos(self._sim_pos)
                self.time_lbl.setText(
                    f"{fmt_time(self._sim_pos)} / "
                    f"{fmt_time(self.timeline.duration)}")
                self._toggle_run(False)
                self._msg("прогон: конец трека")
            else:
                self.timeline.set_pos(self._sim_pos)
                self.time_lbl.setText(
                    f"{fmt_time(self._sim_pos)} / "
                    f"{fmt_time(self.timeline.duration)}")
                try:
                    bpm = float(self.timeline.bpm or 120.0)
                    if not math.isfinite(bpm) or bpm <= 1.0:
                        bpm = 120.0
                    if abs(bpm - float(self._sim_bpm)) > 0.05:
                        self._sim_bpm = bpm
                        self.showctl.handle(ShowEvent(
                            "bpm", data={"bpm": bpm}))
                    off = float(self.timeline.grid_offset or 0.0)
                    if not math.isfinite(off):
                        off = 0.0
                    idx = beat_index(self._sim_pos, bpm, off)
                    if idx != self._sim_beat_idx:
                        self._sim_beat_idx = idx
                        self.showctl.handle(ShowEvent(
                            "beat", data={"bar": idx // 4, "beat": idx % 4}))
                except Exception:  # noqa: BLE001
                    pass
                self._apply_cues_until(self._sim_pos)
        # статус секвенции
        seq = eng.seq
        if seq is None or not seq.steps:
            self.seq_status.setText("секвенция не играет")
        else:
            n = len(seq.steps)
            mode = "по битам" if seq.mode == "beat" else "по времени"
            tr = "резко" if seq.transition == "cut" else "плавно"
            prog = int(max(0.0, min(1.0, eng.seq_progress)) * 100)
            self.seq_status.setText(
                f"▶ {seq.name} · шаг {eng.seq_index + 1}/{n} · {prog}% · "
                f"{mode} · {tr}")
            if (not self.steps_list.hasFocus()
                    and 0 <= eng.seq_index < self.steps_list.count()
                    and self.steps_list.currentRow() != eng.seq_index):
                self.steps_list.setCurrentRow(eng.seq_index)
        # живые значения каналов и DMX выбранного прибора
        try:
            self._refresh_sliders_from_state()
            self._sync_pos_spins_from_fixture()
            f = eng.fixture_by_name(self.ch_fixture.currentText())
            if f is not None:
                for ch, sl, lbl in self._ch_sliders:
                    v = eng.channel_value(f.name, ch)
                    if not sl.isSliderDown() and sl.value() != v:
                        sl.blockSignals(True)
                        sl.setValue(v)
                        sl.blockSignals(False)
                        lbl.setText(str(v))
            try:
                b = int(round(float(eng.bpm)))
                if b != getattr(self, "_bpm_shown", None):
                    self._bpm_shown = b
                    self.bpm_lbl.setText(str(b))
                m = int(round(float(eng.master) * 100))
                if m != getattr(self, "_master_shown", None):
                    self._master_shown = m
                    self.master_pct.setText(f"{m}%")
            except Exception:  # noqa: BLE001
                pass
            self._refresh_readout()
            if hasattr(self, "monitor"):
                self.monitor.update()
            # раз в ~1 с обновляем статус выхода
            self._status_acc = getattr(self, "_status_acc", 0) + 1
            if self._status_acc % 25 == 0:
                self._update_dmx_status()
        except Exception:  # noqa: BLE001
            pass

    # ------------------------------------------------------------ сцена
    @staticmethod
    def _swatch_icon(col: QColor) -> QIcon:
        pm = QPixmap(12, 12)
        pm.fill(Qt.transparent)
        pint = QPainter(pm)
        pint.setRenderHint(QPainter.Antialiasing, True)
        pint.setPen(QPen(QColor(0, 0, 0, 120), 1))
        pint.setBrush(col)
        pint.drawEllipse(1, 1, 9, 9)
        pint.end()
        return QIcon(pm)

    def _slider(self, grid, col, text):
        lab = QLabel(text)
        lab.setObjectName("knob")
        s = QSlider(Qt.Horizontal)
        s.setRange(0, 100)
        s.setValue(0)
        s.setMinimumWidth(54)
        s.valueChanged.connect(self._apply)
        grid.addWidget(lab, 0, col, alignment=Qt.AlignHCenter)
        grid.addWidget(s, 1, col)
        return s

    def _fixture_changed(self, name: str) -> None:
        self._sync_pos_spins_from_fixture(name)
        st = self.showctl.engine.states.get(name)
        if st is None:
            return
        f = self.showctl.engine.fixture_by_name(name)
        self._lock = True
        self.sl_hue.setValue(int(st.hue * 100))
        self.sl_sat.setValue(int(st.sat * 100))
        self.sl_val.setValue(int(st.val * 100))
        self.sl_strb.setValue(int(st.strobe * 100))
        self.sl_pan.setValue(int(st.pan * 100))
        self.sl_tilt.setValue(int(st.tilt * 100))
        movable = bool(f and f.can_move)
        self.sl_pan.setEnabled(movable)
        self.sl_tilt.setEnabled(movable)
        self._lock = False
        # держим второй селектор приборов в синхроне с первым
        try:
            if self.ch_fixture.currentText() != name:
                self.ch_fixture.blockSignals(True)
                i = self.ch_fixture.findText(name)
                if i >= 0:
                    self.ch_fixture.setCurrentIndex(i)
                self.ch_fixture.blockSignals(False)
                self._build_channel_sliders(name)
                if hasattr(self, "ch_editor_lay"):
                    self._load_channel_editor(name)
        except Exception:  # noqa: BLE001
            pass

    def _refresh_sliders_from_state(self) -> None:
        """Тик: слайдеры выбранного прибора показывают реальное состояние."""
        eng = self.showctl.engine
        f = eng.fixture_by_name(self.fx.currentText())
        if f is None:
            return
        st = eng.states.get(f.name)
        if st is None:
            return
        pairs = ((self.sl_hue, st.hue), (self.sl_sat, st.sat),
                 (self.sl_val, st.val), (self.sl_strb, st.strobe))
        if f.can_move:
            pairs += ((self.sl_pan, st.pan), (self.sl_tilt, st.tilt))
        for sl, val in pairs:
            if sl.isSliderDown():
                continue
            try:
                iv = int(round(max(0.0, min(1.0, float(val))) * 100))
            except (TypeError, ValueError):
                continue
            if sl.value() != iv:
                sl.blockSignals(True)
                sl.setValue(iv)
                sl.blockSignals(False)

    def _apply(self) -> None:
        if self._lock:
            return
        name = self.fx.currentText()
        f = self.showctl.engine.fixture_by_name(name)
        kw = dict(
            hue=self.sl_hue.value() / 100.0,
            sat=self.sl_sat.value() / 100.0,
            val=self.sl_val.value() / 100.0,
            strobe=self.sl_strb.value() / 100.0,
        )
        if f is not None and f.can_move:
            kw["pan"] = self.sl_pan.value() / 100.0
            kw["tilt"] = self.sl_tilt.value() / 100.0
            # ручная поза главнее автодвижения
            self.showctl.engine.move_mode = "none"
            try:
                self.move_mode.setCurrentIndex(
                    max(0, self.move_mode.findData("none")))
            except Exception:  # noqa: BLE001
                pass
        self.showctl.engine.set_fixture(name, **kw)
        self._refresh_readout()

    def _group_indices(self) -> list[int]:
        fixtures = self.showctl.engine.fixtures
        n = len(fixtures)
        mode = self.groups.currentData() or "all"
        if isinstance(mode, str) and mode.startswith("g:"):
            names = set(self.showctl.groups().get(mode[2:], []) or [])
            return [i for i, f in enumerate(fixtures) if f.name in names]
        if mode == "left":
            return list(range(0, max(1, n // 2)))
        if mode == "right":
            return list(range(n // 2, n))
        if mode == "even":
            return list(range(0, n, 2))
        if mode == "odd":
            return list(range(1, n, 2))
        return list(range(n))

    # ------------------------------------------------------------ группы
    def _reload_groups(self) -> None:
        if not hasattr(self, "groups"):
            return
        cur = self.groups.currentData()
        self.groups.blockSignals(True)
        self.groups.clear()
        self.groups.addItem("все", "all")
        self.groups.addItem("левые", "left")
        self.groups.addItem("правые", "right")
        self.groups.addItem("чётные", "even")
        self.groups.addItem("нечётные", "odd")
        for name in self.showctl.groups().keys():
            self.groups.addItem(f"группа: {name}", f"g:{name}")
        i = self.groups.findData(cur)
        self.groups.setCurrentIndex(max(0, i))
        self.groups.blockSignals(False)

    def _group_add(self) -> None:
        from PySide6.QtWidgets import QInputDialog

        names = []
        try:
            rows = {it.row() for it in self.patch_table.selectedItems()}
        except Exception:  # noqa: BLE001
            rows = set()
        fixtures = self.showctl.engine.fixtures
        for r in sorted(rows):
            if 0 <= r < len(fixtures):
                names.append(fixtures[r].name)
        if not names:
            self._msg(
                "группа: выдели приборы в «Патче» (Ctrl+клик), потом ＋",
                error=True)
            return
        title, ok = QInputDialog.getText(self, "Новая группа", "Название:")
        title = (title or "").strip()
        if not ok or not title:
            return
        groups = self.showctl.groups()
        groups[title] = names
        try:
            self.showctl.save_groups(groups)
        except Exception as e:  # noqa: BLE001
            self._msg(str(e), error=True)
            return
        self._reload_groups()
        i = self.groups.findData(f"g:{title}")
        if i >= 0:
            self.groups.setCurrentIndex(i)
        self._msg(f"группа «{title}»: {', '.join(names)}")

    def _group_del(self) -> None:
        mode = self.groups.currentData() or ""
        if not str(mode).startswith("g:"):
            self._msg("выбери сохранённую группу, а не «все/левые/…»",
                      error=True)
            return
        name = str(mode)[2:]
        groups = self.showctl.groups()
        if groups.pop(name, None) is not None:
            try:
                self.showctl.save_groups(groups)
            except Exception as e:  # noqa: BLE001
                self._msg(str(e), error=True)
                return
            self._msg(f"группа «{name}» удалена")
        self._reload_groups()

    # ------------------------------------------------------------ палитры
    def _reload_palettes(self) -> None:
        if not hasattr(self, "pal_row"):
            return
        while self.pal_row.count():
            item = self.pal_row.takeAt(0)
            w = item.widget()
            if w is not None:
                w.hide()
                w.setParent(None)
                w.deleteLater()
        items = list(self.showctl.palettes().items())
        for i, (name, val) in enumerate(items):
            b = QPushButton(name[:14])
            try:
                col = _hue_color(float(val.get("hue", 0.0)),
                                 float(val.get("sat", 1.0)),
                                 float(val.get("val", 1.0)))
                b.setStyleSheet(
                    "font-size: 10px; border-left: 4px solid "
                    f"{col.name()}; padding: 4px 6px;")
            except Exception:  # noqa: BLE001
                pass
            b.setToolTip(f"палитра «{name}»")
            b.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
            b.clicked.connect(lambda _=False, n=name: self._palette_apply(n))
            r, c = divmod(i, 4)
            self.pal_row.addWidget(b, r, c)
        cols = min(4, max(1, len(items)))
        for c in range(4):
            self.pal_row.setColumnStretch(c, 1 if c < cols else 0)

    def _palette_save(self) -> None:
        from PySide6.QtWidgets import QInputDialog

        st = self.showctl.engine.states.get(self.fx.currentText())
        if st is None:
            return
        name, ok = QInputDialog.getText(self, "Новая палитра", "Название:")
        name = (name or "").strip()
        if not ok or not name:
            return
        pal = self.showctl.palettes()
        pal[name] = {"hue": st.hue, "sat": st.sat, "val": st.val,
                     "strobe": st.strobe}
        try:
            self.showctl.save_palettes(pal)
        except Exception as e:  # noqa: BLE001
            self._msg(str(e), error=True)
            return
        self._reload_palettes()
        self._msg(f"палитра «{name}» сохранена")

    def _palette_apply(self, name: str) -> None:
        val = self.showctl.palettes().get(name)
        if not val:
            self._msg(f"палитра «{name}» не найдена", error=True)
            return
        self._last_palette = name
        self.showctl.engine.stop_sequence()
        fixtures = self.showctl.engine.fixtures
        for i in self._group_indices():
            if i < len(fixtures):
                self.showctl.engine.set_fixture(
                    fixtures[i].name,
                    hue=val.get("hue", 0.0),
                    sat=val.get("sat", 1.0),
                    val=val.get("val", 1.0),
                    strobe=val.get("strobe", 0.0),
                )
        self._fixture_changed(self.fx.currentText())
        self._msg(f"палитра «{name}» применена")

    def _palette_delete(self) -> None:
        pal = self.showctl.palettes()
        if not pal:
            return
        last = (self._last_palette
                if self._last_palette in pal else list(pal.keys())[-1])
        pal.pop(last, None)
        if self._last_palette == last:
            self._last_palette = None
        try:
            self.showctl.save_palettes(pal)
        except Exception as e:  # noqa: BLE001
            self._msg(str(e), error=True)
            return
        self._reload_palettes()
        self._msg(f"палитра «{last}» удалена")

    def _apply_quick_color(self, hex_color: str) -> None:
        h = hex_color.lstrip("#")
        r, g, b = (int(h[0:2], 16) / 255, int(h[2:4], 16) / 255,
                   int(h[4:6], 16) / 255)
        hue, sat, val = colorsys.rgb_to_hsv(r, g, b)
        self.showctl.engine.stop_sequence()
        fixtures = self.showctl.engine.fixtures
        for i in self._group_indices():
            if i < len(fixtures):
                self.showctl.engine.set_fixture(
                    fixtures[i].name, hue=hue, sat=sat,
                    val=0.9 if val > 0 else 0.0)
        self._fixture_changed(self.fx.currentText())

    def _choose_custom_color(self) -> None:
        from PySide6.QtWidgets import QColorDialog
        color = QColorDialog.getColor()
        if not color.isValid():
            return
        hue, sat, val = color.hueF(), color.saturationF(), color.valueF()
        if val <= 0.0:
            val = 0.9
        self.showctl.engine.stop_sequence()
        fixtures = self.showctl.engine.fixtures
        for i in self._group_indices():
            if i < len(fixtures):
                self.showctl.engine.set_fixture(
                    fixtures[i].name, hue=hue, sat=sat, val=val)
        self._fixture_changed(self.fx.currentText())

    def _distribute(self) -> None:
        fixtures = self.showctl.engine.fixtures
        n = len(fixtures)
        if n == 0:
            return
        for i, f in enumerate(fixtures):
            f.x = round((i + 1) / (n + 1), 4)
        try:
            self.showctl.save_positions()
        except Exception:  # noqa: BLE001
            pass
        self.rig.update()
        try:
            self._patch_refresh()
        except Exception:  # noqa: BLE001
            pass

    # ------------------------------------------------------------ секвенсор
    def _current_step_color(self) -> SeqStep:
        st = self.showctl.engine.states.get(self.fx.currentText())
        if st is None:
            return SeqStep()
        return SeqStep(hue=st.hue, sat=st.sat, val=st.val, strobe=st.strobe)

    def _reload_sequences(self, select: str | None = None) -> None:
        eng = self.showctl.engine
        names = list(eng.sequences.keys())
        self.seq_pick.blockSignals(True)
        self.seq_pick.clear()
        self.seq_pick.addItems(names)
        if select and select in names:
            self.seq_pick.setCurrentText(select)
        self.seq_pick.blockSignals(False)
        cur_data = self.preset.currentData()
        cur_text = self.preset.currentText()
        self.preset.blockSignals(True)
        self.preset.clear()
        self.preset.addItem("снимок (как сейчас)", "__look__")
        for _name in PRESETS:
            self.preset.addItem(_name, _name)
        for _name in names:
            self.preset.addItem(_name, _name)
        i = self.preset.findData(cur_data) if cur_data is not None else -1
        if i < 0 and cur_text:
            i = self.preset.findText(cur_text)
        self.preset.setCurrentIndex(max(0, i) if i >= 0 else 0)
        self.preset.blockSignals(False)
        self._seq_selected(self.seq_pick.currentText())

    def _seq_selected(self, name: str) -> None:
        seq = self.showctl.engine.sequences.get(name)
        self._edit_seq = seq
        enabled = seq is not None
        for w in (self.seq_mode, self.seq_len, self.seq_trans,
                  self.seq_dir, self.seq_stagger, self.steps_list):
            w.setEnabled(enabled)
        if not enabled:
            self.steps_list.clear()
            return
        self._lock = True
        i = self.seq_mode.findData(seq.mode)
        self.seq_mode.setCurrentIndex(max(0, i))
        self.seq_len.setValue(int(max(1, round(
            seq.step_beats if seq.mode == "beat" else seq.step_seconds))))
        i = self.seq_trans.findData(seq.transition)
        self.seq_trans.setCurrentIndex(max(0, i))
        i = self.seq_dir.findData(seq.direction)
        self.seq_dir.setCurrentIndex(max(0, i))
        self.seq_stagger.setValue(int(seq.stagger * 100))
        self._lock = False
        self._seq_refresh_steps()

    def _seq_apply_meta(self) -> None:
        seq = self._edit_seq
        if seq is None or self._lock:
            return
        lk = getattr(self.showctl.engine, "_lk", None)
        if lk is not None:
            lk.acquire()
        try:
            seq.mode = self.seq_mode.currentData() or "beat"
            if seq.mode == "beat":
                seq.step_beats = float(self.seq_len.value())
            else:
                seq.step_seconds = float(self.seq_len.value())
            seq.transition = self.seq_trans.currentData() or "cut"
            seq.direction = self.seq_dir.currentData() or "forward"
            seq.stagger = self.seq_stagger.value() / 100.0
        finally:
            if lk is not None:
                lk.release()

    def _seq_refresh_steps(self) -> None:
        seq = self._edit_seq
        cur = self.steps_list.currentRow()
        self.steps_list.clear()
        if seq is None:
            return
        for i, s in enumerate(seq.steps, 1):
            col = _hue_color(s.hue, max(0.15, s.sat), max(0.15, s.val))
            txt = f"{i}.  ярк {int(s.val * 100)}%"
            if s.strobe > 0.01:
                txt += f" · строб {int(s.strobe * 100)}%"
            it = QListWidgetItem(txt)
            it.setIcon(self._swatch_icon(col))
            self.steps_list.addItem(it)
        if 0 <= cur < self.steps_list.count():
            self.steps_list.setCurrentRow(cur)
        elif self.steps_list.count():
            self.steps_list.setCurrentRow(0)

    def _seq_new(self) -> None:
        names = self.showctl.engine.sequences
        n = 1
        while f"seq{n}" in names:
            n += 1
        seq = Sequence(name=f"seq{n}", steps=[], mode="beat",
                       transition="cut", step_beats=4.0, step_seconds=2.0)
        names[seq.name] = seq
        self._edit_seq = seq
        self._reload_sequences(select=seq.name)
        try:
            self.showctl.save_sequences()
        except Exception:  # noqa: BLE001
            pass

    def _make_effect(self, kind: str) -> None:
        builder = EFFECT_BUILDERS.get(kind)
        if builder is None:
            return
        names = self.showctl.engine.sequences
        base = kind
        n = 1
        name = base
        while name in names:
            n += 1
            name = f"{base}{n}"
        st = self.showctl.engine.states.get(self.fx.currentText())
        hue = st.hue if st else 0.58
        sat = st.sat if st else 1.0
        try:
            if kind == "радуга":
                seq = builder()
            elif kind == "строб":
                seq = builder(hue=hue, sat=sat)
            elif kind in ("чейс", "метеор"):
                seq = builder(hue=hue, sat=sat) if kind == "метеор" else builder()
            else:
                seq = builder()
        except Exception:  # noqa: BLE001
            seq = builder()
        seq.name = name
        names[name] = seq
        self._edit_seq = seq
        self._reload_sequences(select=name)
        try:
            self.showctl.save_sequences()
        except Exception:  # noqa: BLE001
            pass

    def _seq_remove(self) -> None:
        seq = self._edit_seq
        if seq is None:
            return
        self.showctl.engine.sequences.pop(seq.name, None)
        if self.showctl.engine.seq is seq:
            self.showctl.engine.stop_sequence()
        self._edit_seq = None
        self._reload_sequences()
        try:
            self.showctl.save_sequences()
        except Exception:  # noqa: BLE001
            pass

    def _seq_save(self) -> None:
        self._seq_apply_meta()
        if self._edit_seq is not None:
            self.showctl.engine.sequences[self._edit_seq.name] = self._edit_seq
        try:
            self.showctl.save_sequences()
            self._msg(f"секвенция «{self._edit_seq.name if self._edit_seq else ''}» "
                      "сохранена")
        except Exception as e:  # noqa: BLE001
            self._msg(f"не сохранилось: {e}", error=True)

    def _seq_play(self) -> None:
        seq = self._edit_seq
        if seq is None or not seq.steps:
            self._msg("в секвенции нет шагов", error=True)
            return
        self._seq_apply_meta()
        if not self.showctl.engine.play_sequence(seq.name):
            self._msg("не удалось запустить секвенцию", error=True)
            return
        self.showctl.engine.cued = True
        self._msg(f"▶ секвенция «{seq.name}»")

    def _seq_stop(self) -> None:
        self.showctl.engine.stop_sequence()
        self._msg("секвенция остановлена")

    def _seq_step_add(self) -> None:
        seq = self._edit_seq or None
        if seq is None:
            self._seq_new()
            seq = self._edit_seq
        if seq is None:
            return
        lk = getattr(self.showctl.engine, "_lk", None)
        if lk is not None:
            lk.acquire()
        try:
            seq.steps.append(self._current_step_color())
        finally:
            if lk is not None:
                lk.release()
        self._seq_apply_meta()
        self._seq_refresh_steps()
        self.steps_list.setCurrentRow(len(seq.steps) - 1)
        self._msg(f"шаг добавлен — не забудь 💾 сохранить секвенцию")

    def _seq_step_refresh(self) -> None:
        seq = self._edit_seq
        row = self.steps_list.currentRow()
        if seq is None or not (0 <= row < len(seq.steps)):
            return
        lk = getattr(self.showctl.engine, "_lk", None)
        if lk is not None:
            lk.acquire()
        try:
            if 0 <= row < len(seq.steps):
                seq.steps[row] = self._current_step_color()
        finally:
            if lk is not None:
                lk.release()
        self._seq_refresh_steps()
        self._msg(f"шаг {row + 1} обновлён — не забудь 💾")

    def _seq_step_del(self) -> None:
        seq = self._edit_seq
        row = self.steps_list.currentRow()
        if seq is None or not (0 <= row < len(seq.steps)):
            return
        lk = getattr(self.showctl.engine, "_lk", None)
        if lk is not None:
            lk.acquire()
        try:
            del seq.steps[row]
        finally:
            if lk is not None:
                lk.release()
        self._seq_refresh_steps()

    # ------------------------------------------------------------ ключи
    def _delete(self) -> None:
        it = self.list.currentItem()
        cue = it.data(Qt.UserRole) if it is not None else None
        if isinstance(cue, dict):
            self.on_delete(cue)

    def _clear_cues(self) -> None:
        """Удалить все ключи показанного трека — без гонки со списком."""
        self._bulk_delete = True
        try:
            for c in list(self.timeline.cues):
                self.on_delete(c)
        finally:
            self._bulk_delete = False
        self.refresh([])
        self._last_applied = None
        cb = getattr(self, "on_bulk_deleted", None)
        if callable(cb):
            try:
                cb()
            except Exception:  # noqa: BLE001
                pass
        self._msg("ключи трека очищены")
