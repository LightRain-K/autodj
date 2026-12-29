"""Десктопное приложение: деки, микшер, очередь, библиотека."""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import sys
import time
from pathlib import Path

from PySide6.QtCore import QByteArray, QMimeData, QPoint, Qt, QTimer, Signal
from PySide6.QtGui import (QColor, QCursor, QIcon, QKeySequence, QPainter,
                           QPen, QPixmap, QShortcut)
from PySide6.QtWidgets import (
    QAbstractItemView, QApplication, QButtonGroup, QCheckBox, QComboBox, QDialog,
    QDialogButtonBox, QFileDialog, QFormLayout, QFrame, QGridLayout,
    QHBoxLayout, QHeaderView, QInputDialog, QLabel, QLineEdit, QListWidget,
    QListWidgetItem, QMainWindow, QMenu, QMessageBox, QPlainTextEdit,
    QPushButton, QScrollArea, QSizePolicy, QSlider, QSpinBox, QSplitter,
    QStackedWidget,
    QTabWidget, QTableWidget, QTableWidgetItem, QTextEdit, QTreeWidget,
    QTreeWidgetItem, QVBoxLayout, QWidget,
)

from .. import __version__, compat, db as dbmod
from ..lights import PRESETS, SeqStep, Sequence, beat_index
from ..paths import app_dir, music_dir
from ..show import ShowController, ShowEvent
from .engine import (
    Mixer, load_audio, output_description, peaks_bands_of, peaks_of,
    pick_output_device,
)
from .light_show import LightShowPanel, LightWindow
from .theme import QSS


def fmt_time(t: float) -> str:
    t = max(0, int(t or 0))
    return f"{t // 60}:{t % 60:02d}"


def fmt_bpm(v) -> str:
    try:
        return f"{float(v):.1f}"
    except (TypeError, ValueError):
        return "—"


_JUNK = re.compile(
    r"\s*[\(\[]\s*(?:www\.|zaycev|hitmo|muzmo|galamp3|muztron|lightaudio|"
    r"vk\.com|promodj|corporatedj|radio\.lol|event dj|mp3flamingo|pesnimp3|"
    r"hotplayer)[^)\]]*[\)\]]",
    re.I,
)


def pretty_name(path_or_name: str) -> str:
    """Имя файла → читаемое название без мусорных хвостов."""
    s = Path(path_or_name).stem
    s = re.sub(r"^\d{1,3}[\.\-\)]\s*", "", s)
    s = re.sub(r"^\s*\[[^\]]*\]\s*", "", s)
    s = re.sub(
        r"(?i)^(?:muzlome|muzmo|muzder|ruapporangespace|zaycev|hitmo|muztron|"
        r"galamp3|mp3flamingo|pesnimp3|hotplayer)"
        r"(?:[ _\-]*(?:ru|net|fm|vip|top))?[ _\-\.]+",
        "", s,
    )
    s = _JUNK.sub("", s)
    s = re.sub(r"[_\s]+\d{5,}\s*$", "", s)
    s = re.sub(r"\s*\(\d{1,2}\)\s*$", "", s)
    s = re.sub(r"\s*\(\d{5,}\)\s*$", "", s)
    s = s.replace("_", " ")
    s = re.sub(r"\s{2,}", " ", s).strip(" -_.")
    return s or Path(path_or_name).stem


def _q_track(row: dict, style: str | None = None) -> dict:
    """Компактная запись трека для очереди (с полями для compat)."""
    path = str(row.get("path") or "")
    return {
        "id": row.get("id"),
        "name": row.get("name") or pretty_name(path),
        "bpm": round(float(row.get("bpm") or 0.0), 1),
        "camelot": row.get("camelot"),
        "energy_mean": row.get("energy_mean"),
        "path": path,
        "style": style or row.get("style") or "blend",
    }


class Waveform(QWidget):
    seeked = Signal(float)

    def __init__(self, mixer: Mixer, which: str):
        super().__init__()
        self.mixer = mixer
        self.which = which
        self.peaks: list = []
        self.cues: list = []
        self.hot: dict = {}
        self.trans = None
        self.trans_label = None
        self.zoom = None
        self._drag = False
        self._press_x = 0.0
        self.hint = "перетащи трек сюда"
        self.setMinimumHeight(84)
        self.setMaximumHeight(220)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.setCursor(Qt.SizeHorCursor)
        
        # Анимация
        self._anim_phase = 0.0
        self._anim_timer = QTimer(self)
        self._anim_timer.timeout.connect(self._animate)
        self._anim_timer.start(50)  # 20 FPS для плавности
        self._glow_intensity = 0.0

    def deck(self):
        return self.mixer.A if self.which == "A" else self.mixer.B

    def _animate(self):
        """Обновление анимации — вызывается каждые 50мс"""
        self._anim_phase = (self._anim_phase + 0.2) % (2 * math.pi)
        # Свечение зависит от воспроизведения
        d = self.deck()
        if d.playing:
            # Яркое пульсирующее свечение при воспроизведении
            self._glow_intensity = 0.85 + 0.15 * abs(math.sin(self._anim_phase * 4))
        else:
            # Заметное свечение даже в покое
            self._glow_intensity = 0.3 + 0.2 * math.sin(self._anim_phase)
        self.update()

    def set_peaks(self, peaks: list) -> None:
        self.peaks = peaks
        self.update()

    def set_cues(self, cues: list) -> None:
        self.cues = cues or []
        self.update()

    def set_transition(self, a, b, label: str | None = None) -> None:
        new = None if a is None or b is None else (float(a), float(b))
        lab = label or ("MIX OUT" if self.deck().playing else "MIX IN")
        if new != self.trans or lab != getattr(self, "trans_label", None):
            self.trans = new
            self.trans_label = lab
            self.update()

    def mousePressEvent(self, e):  # noqa: N802
        if not self.peaks:
            return
        self._drag = True
        self._press_x = e.position().x()

    def mouseMoveEvent(self, e):  # noqa: N802
        if not self._drag:
            return
        if abs(e.position().x() - self._press_x) < 3:
            return
        self._seek_from_x(e.position().x())

    def mouseReleaseEvent(self, e):  # noqa: N802
        self._drag = False

    def _seek_from_x(self, x: float):
        dur = self.deck().duration()
        if dur <= 0:
            return
        t0, t1 = self._window()
        frac = max(0.0, min(1.0, x / max(1, self.width())))
        self.seeked.emit(t0 + frac * (t1 - t0))

    def _window(self):
        d = self.deck()
        dur = d.duration() or 1.0
        if not self.zoom or self.zoom >= dur * 0.98:
            return 0.0, dur
        pos = d.seconds()
        half = self.zoom / 2.0
        t0 = max(0.0, min(pos - half, dur - self.zoom))
        return t0, t0 + self.zoom

    def zoom_by(self, factor: float):
        dur = self.deck().duration() or 1.0
        z = self.zoom or dur
        z = max(4.0, min(dur, z * factor))
        self.zoom = None if z >= dur * 0.98 else z
        self.update()

    def zoom_reset(self):
        self.zoom = None
        self.update()

    def paintEvent(self, e):  # noqa: N802
        p = QPainter(self)
        w, h = self.width(), self.height()
        p.fillRect(0, 0, w, h, QColor("#0B0E14"))
        if not self.peaks:
            p.setPen(QColor("#4B5563"))
            f = p.font()
            f.setPointSize(11)
            f.setBold(True)
            p.setFont(f)
            p.drawText(self.rect(), Qt.AlignCenter, self.hint)
            p.setPen(QColor("#30343B"))
            f.setPointSize(8)
            f.setBold(False)
            p.setFont(f)
            p.drawText(self.rect().adjusted(0, 20, 0, 20), Qt.AlignCenter,
                       "двойной клик по треку в библиотеке")
            return
        d = self.deck()
        dur = d.duration() or 1.0
        pos = d.seconds()
        t0, t1 = self._window()
        span = max(0.001, t1 - t0)
        meta = d.meta or {}

        # сетка фраз: тонкие линии на границах 4 тактов
        bpm = float(meta.get("bpm") or 0.0) * max(0.01, d.rate)
        if bpm > 0:
            bar = 4 * 60.0 / bpm
            off = float(meta.get("grid_offset") or meta.get("offset") or 0.0)
            if bar > 0 and span / max(1e-6, bar) < 220:
                k = math.ceil((t0 - off) / (4 * bar))
                p.setPen(QPen(QColor("#1C222C"), 1))
                while off + k * 4 * bar < t1:
                    t = off + k * 4 * bar
                    if t >= t0:
                        x = int((t - t0) / span * w)
                        p.drawLine(x, 0, x, h)
                    k += 1

        n = len(self.peaks)
        i0 = max(0, int(t0 / dur * n))
        i1 = min(n, max(i0 + 1, int(t1 / dur * n)))
        seg = self.peaks[i0:i1]
        m = max(1, len(seg))
        bw = max(1.0, w / m)
        bands = len(seg[0]) >= 5

        def color_of(v, played: bool) -> QColor:
            if bands:
                lo_w, mid_w, hi_w = (float(v[2]), float(v[3]) * 0.85,
                                     float(v[4]) * 0.7)
                s = lo_w + mid_w + hi_w
                if s <= 1e-6:
                    lo_w, mid_w, hi_w, s = 0.4, 0.45, 0.15, 1.0
                r = (59 * lo_w + 34 * mid_w + 229 * hi_w) / s
                g = (130 * lo_w + 211 * mid_w + 231 * hi_w) / s
                b = (246 * lo_w + 238 * mid_w + 235 * hi_w) / s
            else:
                r = g = 160.0
                b = 210.0
            if played:
                return QColor(int(r), int(g), int(b))
            k = 0.30
            return QColor(int(54 + (r - 54) * k), int(60 + (g - 60) * k),
                          int(72 + (b - 72) * k))

        for i, v in enumerate(seg):
            x = int(i * bw)
            t = t0 + (i + 0.5) / m * span
            y1 = h / 2 - v[1] * h / 2 * 0.92
            y2 = h / 2 - v[0] * h / 2 * 0.92
            p.fillRect(x, int(y1), max(1, int(bw + 0.5)),
                       max(1, int(y2 - y1)), color_of(v, t < pos))

        def x_of(t: float) -> float:
            return (t - t0) / span * w

        # зона сведения
        if self.trans:
            a, b = self.trans
            if b > t0 and a < t1:
                x1 = int(max(0.0, x_of(a)))
                x2 = int(min(w, x_of(b)))
                if x2 > x1:
                    p.fillRect(x1, 0, x2 - x1, h, QColor(59, 130, 246, 34))
                    p.setPen(QPen(QColor(59, 130, 246, 150), 1))
                    p.drawLine(x1, 0, x1, h)
                    p.drawLine(x2 - 1, 0, x2 - 1, h)
                    if x2 - x1 > 58:
                        p.setPen(QColor("#93C5FD"))
                        f = p.font()
                        f.setPointSize(7)
                        f.setBold(True)
                        p.setFont(f)
                        p.drawText(x1 + 6, 12,
                                   getattr(self, "trans_label", None)
                                   or ("MIX OUT" if d.playing else "MIX IN"))

        for t, color in ((meta.get("mix_in"), "#22C55E"),
                         (meta.get("drop"), "#F59E0B")):
            if t and t0 <= t <= t1:
                p.setPen(QPen(QColor(color), 2))
                p.drawLine(int(x_of(t)), 0, int(x_of(t)), h)

        # ключи света: цвет по сцене + подпись
        try:
            from ..lights import SCENES as _LS
        except Exception:  # noqa: BLE001
            _LS = {}
        import colorsys as _cs

        vis_cues = []
        for cue in self.cues:
            ct = float(cue.get("t", 0))
            if t0 <= ct <= t1:
                vis_cues.append((int(x_of(ct)), cue))
        vis_cues.sort(key=lambda x: x[0])

        for idx, (cx, cue) in enumerate(vis_cues):
            preset = str(cue.get("preset") or "")
            sc = _LS.get(preset)
            if sc is not None:
                rr, gg, bb = _cs.hsv_to_rgb(sc.hue % 1.0, max(0.55, sc.sat), 1.0)
                col = QColor(int(rr * 255), int(gg * 255), int(bb * 255))
            else:
                col = QColor("#60A5FA")
            p.setPen(QPen(QColor(col.red(), col.green(), col.blue(), 185),
                          1, Qt.DashLine))
            p.drawLine(cx, 0, cx, h)
            p.setPen(Qt.NoPen)
            p.setBrush(QColor(col.red(), col.green(), col.blue(), 235))
            p.drawPolygon([QPoint(cx - 4, 0), QPoint(cx + 4, 0), QPoint(cx, 7)])
            # подпись сцены, если есть место до следующего ключа
            next_x = vis_cues[idx + 1][0] if idx + 1 < len(vis_cues) else w
            if next_x - cx > 34 and preset:
                p.setPen(QColor(col.red(), col.green(), col.blue(), 220))
                f = p.font()
                f.setPointSize(6)
                f.setBold(True)
                p.setFont(f)
                p.drawText(cx + 5, 10, preset[:8])

        for slot, t in (self.hot or {}).items():
            if t0 <= t <= t1:
                x = int(x_of(t))
                p.setPen(QPen(QColor("#F59E0B"), 2))
                p.drawLine(x, 0, x, h)
                p.setPen(QColor("#F59E0B"))
                p.drawText(x + 2, 10, str(slot))

        # бегунок с glow-эффектом
        xp = int(x_of(pos))
        # Яркое свечение вокруг playhead
        if self._glow_intensity > 0.1:
            # Широкий мягкий glow (15 слоёв)
            for offset in range(15, 0, -1):
                glow_alpha = int(80 * self._glow_intensity * (15 - offset) / 15)
                glow_color = QColor(59, 130, 246, glow_alpha)
                p.setPen(QPen(glow_color, offset * 4))
                p.drawLine(xp, 0, xp, h)
        # Основная линия (белая, толще)
        p.setPen(QPen(QColor("#FFFFFF"), 4))
        p.drawLine(xp, 0, xp, h)
        # Треугольник сверху
        p.setBrush(QColor("#FFFFFF"))
        p.setPen(Qt.NoPen)
        p.drawPolygon([QPoint(xp - 6, 0), QPoint(xp + 6, 0), QPoint(xp, 10)])


class Platter(QWidget):
    """Крутящаяся платформа в стиле винила с glow-эффектом."""

    seeked = Signal(float)

    def __init__(self, mixer: Mixer, which: str):
        super().__init__()
        self.mixer = mixer
        self.which = which
        self.setMinimumHeight(160)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.setCursor(Qt.OpenHandCursor)
        self._drag_angle = None
        self._drag_pos = 0.0
        self._anim_phase = 0.0
        self._anim_timer = QTimer(self)
        self._anim_timer.timeout.connect(self._animate)
        self._anim_timer.start(30)  # ~33 FPS
        self._glow = 0.0

    def deck(self):
        return self.mixer.A if self.which == "A" else self.mixer.B

    def _animate(self):
        """Анимация винила"""
        d = self.deck()
        if d.playing:
            self._anim_phase += 0.15 * (d.rate if abs(d.rate) > 0.01 else 1.0)
            self._glow = min(1.0, self._glow + 0.2)
        else:
            # Заметное свечение в покое
            self._glow = max(0.4, self._glow - 0.01)
        self.update()

    def paintEvent(self, e):  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, True)
        w, h = self.width(), self.height()
        size = min(w, h) - 14
        if size < 60:
            return
        cx, cy = w // 2, h // 2
        r = size // 2
        d = self.deck()
        
        # Внешний glow (яркое свечение)
        if self._glow > 0.2:
            # Очень яркое многослойное свечение (20 слоёв)
            for offset in range(20, 0, -2):
                glow_alpha = int(80 * self._glow * (20 - offset) / 20)
                glow_color = QColor(59, 130, 246, glow_alpha)
                p.setPen(QPen(glow_color, 4))
                p.setBrush(Qt.NoBrush)
                p.drawEllipse(cx - r - offset, cy - r - offset, 
                            2 * (r + offset), 2 * (r + offset))

        # Основной диск — тёмный винил
        p.setBrush(QColor("#141414"))
        p.setPen(QPen(QColor("#2A2A2A"), 2))
        p.drawEllipse(cx - r, cy - r, 2 * r, 2 * r)

        # Бороздки винила — концентрические круги с градиентом
        for k in range(1, 12):
            rr = int(r * (0.32 + 0.062 * k))
            alpha = 40 if k % 2 == 0 else 25
            p.setPen(QPen(QColor("#4A4A4A", alpha), 1))
            p.setBrush(Qt.NoBrush)
            p.drawEllipse(cx - rr, cy - rr, 2 * rr, 2 * rr)
        
        # Тонкие "блики" на виниле
        for k in range(0, 6):
            rr = int(r * (0.38 + 0.1 * k))
            p.setPen(QPen(QColor(58, 58, 58, 15), 1))
            p.setBrush(Qt.NoBrush)
            p.drawEllipse(cx - rr, cy - rr, 2 * rr, 2 * rr)

        # Вращение
        if d.playing:
            angle = (self._anim_phase * 180.0 / math.pi) % 360.0
        else:
            angle = 0.0
        p.save()
        p.translate(cx, cy)
        p.rotate(angle)
        
        # Индикатор (метка на виниле)
        p.setPen(QPen(QColor(59, 130, 246, 220), 3))
        p.setBrush(QColor(59, 130, 246, 180))
        # Маленький треугольник-метка
        marker_r = r * 0.85
        p.drawLine(0, int(-marker_r), 0, int(-r * 0.6))
        p.restore()

        # Центральная "этикетка"
        cr = int(r * 0.28)
        # Тень этикетки
        p.setBrush(QColor("#0A0A0A"))
        p.setPen(Qt.NoPen)
        p.drawEllipse(cx - cr - 1, cy - cr - 1, 2 * cr + 2, 2 * cr + 2)
        # Градиентная этикетка
        label_gradient = QColor("#1E1E1E")
        p.setBrush(label_gradient)
        p.setPen(QPen(QColor("#333333"), 2))
        p.drawEllipse(cx - cr, cy - cr, 2 * cr, 2 * cr)
        
        # Центральное отверстие
        hole_r = int(r * 0.08)
        p.setBrush(QColor("#0A0A0A"))
        p.setPen(Qt.NoPen)
        p.drawEllipse(cx - hole_r, cy - hole_r, 2 * hole_r, 2 * hole_r)

        # Время по центру
        p.setPen(QColor("#FFFFFF"))
        f = p.font()
        f.setBold(True)
        f.setPointSize(11)
        p.setFont(f)
        p.drawText(cx - 26, cy + 5, fmt_time(d.seconds()))

        if not d.playing and d.buf is not None:
            p.setPen(QColor("#7f8798"))
            p.drawText(cx - 18, cy + cr + 20, "пауза")

    def mousePressEvent(self, e):  # noqa: N802
        cx, cy = self.width() / 2.0, self.height() / 2.0
        self._drag_angle = math.atan2(e.position().y() - cy, e.position().x() - cx)
        self._drag_pos = self.deck().seconds()
        self.setCursor(Qt.ClosedHandCursor)

    def mouseMoveEvent(self, e):  # noqa: N802
        if self._drag_angle is None:
            return
        cx, cy = self.width() / 2.0, self.height() / 2.0
        a = math.atan2(e.position().y() - cy, e.position().x() - cx)
        d = a - self._drag_angle
        while d > math.pi:
            d -= 2 * math.pi
        while d < -math.pi:
            d += 2 * math.pi
        self._drag_angle = a
        # полный оборот = 2 секунды
        self._drag_pos += d / (2 * math.pi) * 2.0
        self.seeked.emit(self._drag_pos)

    def mouseReleaseEvent(self, e):  # noqa: N802
        self._drag_angle = None
        self.setCursor(Qt.OpenHandCursor)


class HotButton(QPushButton):
    rightClicked = Signal()

    def mousePressEvent(self, e):  # noqa: N802
        if e.button() == Qt.RightButton:
            self.rightClicked.emit()
        else:
            super().mousePressEvent(e)


class Knob(QWidget):
    """Плоская ручка с плавной анимацией и подсветкой."""

    valueChanged = Signal(float)

    def __init__(self, lo: float = 0.0, hi: float = 100.0,
                 value: float = 0.0, parent=None):
        super().__init__(parent)
        self._lo = float(lo)
        self._hi = float(hi)
        self._value = float(value)
        self._def = float(value)
        self._display_value = float(value)
        self._db = lo <= -10.0 and hi <= 20.0
        self._drag_y = None
        self._drag_v = 0.0
        self.setFixedSize(46, 46)
        self.setCursor(Qt.SizeVerCursor)
        self._update_tip()
        self._timer = QTimer(self)
        self._timer.timeout.connect(self._animate)
        self._timer.start(50)

    def _animate(self):
        """Плавная анимация значения"""
        diff = self._value - self._display_value
        if abs(diff) > 0.01:
            self._display_value += diff * 0.25
            self.update()

    def _update_tip(self) -> None:
        v = self._value
        if self._db:
            txt = "0.0 dB" if abs(v) < 0.05 else f"{v:+.1f} dB"
        elif self._hi >= 140:
            txt = f"{v:.0f}%"
        else:
            txt = f"{v:.0f}"
        self.setToolTip(f"{txt}\nдвойной клик — сброс")

    def reset(self) -> None:
        self.setValue(self._def)

    def value(self) -> float:
        return self._value

    def setValue(self, v: float) -> None:
        v = max(self._lo, min(self._hi, float(v)))
        if abs(v - self._value) < 1e-9:
            return
        self._value = v
        self._update_tip()
        self.update()
        if not self.signalsBlocked():
            self.valueChanged.emit(v)

    def setRange(self, lo: float, hi: float) -> None:
        self._lo, self._hi = float(lo), float(hi)

    def _frac(self) -> float:
        span = max(1e-9, self._hi - self._lo)
        return (self._value - self._lo) / span

    def paintEvent(self, e):  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, True)
        r = self.rect().adjusted(5, 5, -5, -5)
        cx, cy = r.center().x(), r.center().y()
        rad = min(r.width(), r.height()) / 2.0
        
        # Внешнее кольцо
        p.setPen(QPen(QColor("#2A2A2A"), 2))
        p.setBrush(QColor("#1E1E1E"))
        p.drawEllipse(r)
        
        # Используем плавное значение для отрисовки
        frac = max(0.0, min(1.0, (self._display_value - self._lo) / max(1e-9, self._hi - self._lo)))
        
        # Дуга-индикатор с градиентом - ярче и толще
        arc_color = QColor(59, 130, 246, 255)
        p.setPen(QPen(arc_color, 4, Qt.SolidLine, Qt.RoundCap))
        p.setBrush(Qt.NoBrush)
        p.drawArc(r, 225 * 16, int(-270 * 16 * frac))
        
        # Линия-индикатор
        f = self._lo + (self._hi - self._lo) * frac
        angle = math.radians(225.0 - 270.0 * frac)
        
        # Свечение линии при отклонении от центра - ярче
        deviation = abs(frac - 0.5) * 2  # 0 в центре, 1 на краях
        if deviation > 0.2:
            glow_alpha = int(150 * deviation)
            glow_color = QColor(59, 130, 246, glow_alpha)
            # Широкое свечение
            p.setPen(QPen(glow_color, 8, Qt.SolidLine, Qt.RoundCap))
            p.drawLine(int(cx + rad * 0.25 * math.cos(angle)),
                       int(cy - rad * 0.25 * math.sin(angle)),
                       int(cx + rad * 0.78 * math.cos(angle)),
                       int(cy - rad * 0.78 * math.sin(angle)))
        
        # Основная линия (белая, яркая)
        p.setPen(QPen(QColor("#FFFFFF"), 3, Qt.SolidLine, Qt.RoundCap))
        p.drawLine(int(cx + rad * 0.25 * math.cos(angle)),
                   int(cy - rad * 0.25 * math.sin(angle)),
                   int(cx + rad * 0.78 * math.cos(angle)),
                   int(cy - rad * 0.78 * math.sin(angle)))
        
        # Точка в центре если значение по умолчанию
        if abs(self._value - self._def) < 1e-6:
            p.setBrush(QColor("#3B82F6"))
            p.setPen(Qt.NoPen)
            p.drawEllipse(int(cx - 1.5), int(cy - 1.5), 3, 3)

    def mousePressEvent(self, e):  # noqa: N802
        self._drag_y = e.position().y()
        self._drag_v = self._value

    def mouseDoubleClickEvent(self, e):  # noqa: N802
        self.reset()

    def mouseMoveEvent(self, e):  # noqa: N802
        if self._drag_y is None:
            return
        span = self._hi - self._lo
        delta = (self._drag_y - e.position().y()) / 110.0 * span
        self.setValue(self._drag_v + delta)
        self._update_tip()
        if self.toolTip():
            from PySide6.QtWidgets import QToolTip

            QToolTip.showText(self.mapToGlobal(self.rect().center()),
                              self.toolTip(), self)

    def mouseReleaseEvent(self, e):  # noqa: N802
        self._drag_y = None

    def wheelEvent(self, e):  # noqa: N802
        step = max(0.1, (self._hi - self._lo) / 40.0)
        self.setValue(self._value + (step if e.angleDelta().y() > 0 else -step))


class ElideLabel(QLabel):
    """QLabel, который сам ставит многоточие, а не режет буквы."""

    def __init__(self, text: str = "", parent=None):
        super().__init__(parent)
        self._full = text
        super().setText(text)

    def setText(self, text: str) -> None:  # noqa: N802
        self._full = str(text)
        self._apply()

    def fullText(self) -> str:
        return self._full

    def resizeEvent(self, e):  # noqa: N802
        self._apply()
        super().resizeEvent(e)

    def _apply(self) -> None:
        w = max(16, self.width() - 2)
        super().setText(self.fontMetrics().elidedText(
            self._full, Qt.ElideRight, w))


class DeckPanel(QWidget):
    loaded = Signal(str, str)
    load_requested = Signal(dict)
    clicked = Signal(str)
    seeked = Signal(str)

    def __init__(self, mixer: Mixer, which: str):
        super().__init__()
        self.mixer = mixer
        self.which = which
        self.deck = mixer.A if which == "A" else mixer.B
        self.setObjectName("panel")
        self.setAttribute(Qt.WA_StyledBackground, True)
        self.setAcceptDrops(True)
        self._logged = False
        lay = QVBoxLayout(self)
        lay.setContentsMargins(14, 12, 14, 12)
        lay.setSpacing(8)

        top = QHBoxLayout()
        top.setSpacing(8)
        tag = QLabel(which)
        tag.setObjectName("tag")
        self.name = ElideLabel("— пусто —")
        self.name.setObjectName("deckname")
        self.name.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        self.name.setToolTip("— пусто —")
        self.bpm_lbl = QLabel("—")
        self.bpm_lbl.setObjectName("bpmChip")
        self.bpm_lbl.setToolTip("BPM трека")
        top.addWidget(tag)
        top.addWidget(self.name, 1)
        top.addWidget(self.bpm_lbl)
        lay.addLayout(top)

        self.meta = QLabel("выбери трек в библиотеке или перетащи сюда")
        self.meta.setObjectName("dim")
        lay.addWidget(self.meta)

        self.platter = Platter(mixer, which)
        self.platter.seeked.connect(self._on_seek)

        self.wave = Waveform(mixer, which)
        self.wave.seeked.connect(self._on_seek)
        lay.addWidget(self.wave, 1)

        trow = QHBoxLayout()
        trow.setSpacing(8)
        self.remain = QLabel("—:—")
        self.remain.setObjectName("remain")
        self.remain.setToolTip("осталось до конца трека")
        self.time = QLabel("0:00 / 0:00")
        self.time.setObjectName("dim")
        trow.addWidget(self.remain)
        trow.addStretch(1)
        trow.addWidget(self.time, 0, Qt.AlignBottom)
        lay.addLayout(trow)

        row = QHBoxLayout()
        row.setSpacing(6)
        self.play = QPushButton("▶")
        self.play.setObjectName("play")
        self.play.clicked.connect(self.toggle)
        self.bcue = QPushButton("CUE")
        self.bcue.setToolTip("перейти на точку входа трека (mix_in)")
        self.bcue.clicked.connect(self.do_cue)
        self.bsync = QPushButton("SYNC")
        self.bsync.setToolTip("подогнать темп и фазу под играющий дек (или мастер-BPM)")
        self.bsync.clicked.connect(self.do_sync)
        self.bkey = QPushButton("KEY")
        self.bkey.setCheckable(True)
        self.bkey.setChecked(True)
        self.bkey.setToolTip("сохранять тональность при смене темпа (keylock)")
        self.bkey.toggled.connect(self._set_key)
        self.rate_lbl = QLabel("1.00x")
        self.rate_lbl.setObjectName("dim")
        row.addWidget(self.play)
        row.addWidget(self.bcue)
        row.addWidget(self.bsync)
        row.addWidget(self.bkey)
        row.addWidget(self.rate_lbl)
        row.addStretch(1)
        lay.addLayout(row)

        zrow = QHBoxLayout()
        zlab = QLabel("зум")
        zlab.setObjectName("knob")
        zrow.addWidget(zlab)
        for text, fn in (("−", lambda: self.wave.zoom_by(0.5)),
                         ("+", lambda: self.wave.zoom_by(2.0)),
                         ("всё", self.wave.zoom_reset)):
            b = QPushButton(text)
            b.setFixedHeight(22)
            b.setFixedWidth(40)
            b.clicked.connect(lambda *_, f=fn: f())
            zrow.addWidget(b)
        zrow.addStretch(1)

        self.advanced = QWidget()
        av = QVBoxLayout(self.advanced)
        av.setContentsMargins(0, 0, 0, 0)
        av.setSpacing(8)
        av.addLayout(zrow)

        self.hot = {}
        hrow = QHBoxLayout()
        hrow.setSpacing(3)
        self.hot_btns = []
        for i in range(1, 9):
            b = HotButton(str(i))
            b.setFixedHeight(22)
            b.setToolTip("клик — прыжок, правый клик — поставить точку")
            b.clicked.connect(lambda *_, s=i: self._jump_hot(s))
            b.rightClicked.connect(lambda s=i: self._set_hot(s))
            hrow.addWidget(b)
            self.hot_btns.append(b)
        av.addLayout(hrow)

        knobs = QGridLayout()
        knobs.setHorizontalSpacing(8)
        self.sl_gain = self._slider(knobs, 0, "GAIN", 0, 160, 100, self._set_gain)
        self.sl_low = self._slider(knobs, 1, "LOW", -24, 12, 0, lambda v: self._set_eq(0, v))
        self.sl_mid = self._slider(knobs, 2, "MID", -24, 12, 0, lambda v: self._set_eq(1, v))
        self.sl_high = self._slider(knobs, 3, "HIGH", -24, 12, 0, lambda v: self._set_eq(2, v))
        self.sl_filt = self._slider(knobs, 4, "FILTER", 0, 100, 0, self._set_filter)
        self.sl_echo = self._slider(knobs, 5, "ECHO", 0, 100, 0, self._set_echo)
        av.addLayout(knobs)
        lay.addWidget(self.advanced)

    def _labels(self, row: dict) -> None:
        bpm = row.get("bpm")
        self.bpm_lbl.setText(fmt_bpm(bpm) if bpm else "—")
        parts = []
        key = row.get("camelot") or "—"
        parts.append(str(key))
        if row.get("key_name"):
            parts.append(str(row["key_name"]))
        dur = float(row.get("duration") or 0.0)
        if dur:
            parts.append(fmt_time(dur))
        en = row.get("energy_mean")
        if en is not None:
            parts.append(f"энергия {float(en):.2f}")
        if row.get("grid_ok") in (0, False):
            parts.append("без сетки")
        self.meta.setText("  ·  ".join(parts))
        self.remain.setText("—:—" if not dur else f"-{fmt_time(dur)}")
        self._warn = False

    def set_simple(self, simple: bool) -> None:
        """Простой режим: большая волна и крупный таймер, без EQ и эффектов."""
        self.advanced.setVisible(not simple)
        self.bkey.setVisible(not simple)
        if simple:
            self.wave.setMinimumHeight(136)
            self.wave.setMaximumHeight(210)
        else:
            self.wave.setMinimumHeight(88)
            self.wave.setMaximumHeight(130)
        self._warn = False

    def _slider(self, grid, col, text, lo, hi, val, cb):
        lab = QLabel(text)
        lab.setObjectName("knob")
        k = Knob(lo, hi, val)
        k.valueChanged.connect(cb)
        grid.addWidget(lab, 0, col, alignment=Qt.AlignHCenter)
        grid.addWidget(k, 1, col, alignment=Qt.AlignHCenter)
        return k

    def _set_gain(self, v): self.deck.gain = v / 100.0

    def _on_seek(self, t: float):
        self.deck.seek(t)
        self.seeked.emit(self.which)

    def dragEnterEvent(self, e):  # noqa: N802
        if e.mimeData().hasFormat("application/x-autodj-track"):
            e.acceptProposedAction()

    def mousePressEvent(self, e):  # noqa: N802
        self.clicked.emit(self.which)
        super().mousePressEvent(e)

    def dropEvent(self, e):  # noqa: N802
        raw = bytes(e.mimeData().data("application/x-autodj-track"))
        try:
            row = json.loads(raw.decode("utf-8"))
        except Exception:
            return
        self.load_requested.emit(row)
        e.acceptProposedAction()

    def _set_eq(self, i, v):
        self.deck.eq[i] = float(v)
        self.deck.dirty = True
    def _set_filter(self, v):
        self.deck.filter = v / 100.0
        self.deck.dirty = True

    def _set_echo(self, v):
        self.deck.echo_mix = v / 100.0

    def _set_key(self, on):
        self.deck.keylock = bool(on)
        try:
            self.deck._st_reset()
        except Exception:
            pass

    def refresh_keylock(self) -> None:
        st = bool(getattr(self.deck, "st_on", False))
        try:
            self.bkey.blockSignals(True)
            self.bkey.setEnabled(not st)
            self.bkey.setChecked(bool(self.deck.keylock) and not st)
            self.bkey.blockSignals(False)
            self.bkey.setToolTip(
                "стемы активны: keylock недоступен, темп ограничен ±2.5%"
                if st else "сохранять тональность при смене темпа (keylock)")
        except Exception:  # noqa: BLE001
            pass

    def toggle(self):
        if self.deck.buf is None:
            return
        if self.deck.playing:
            # короткий fade-out, чтобы пауза не щёлкала
            self.deck.fade_stop(0.015)
            self.play.setText("▶")
            return
        self.deck.playing = True
        try:
            self.deck.fade_in = max(int(self.deck.fade_in),
                                    int(0.012 * self.mixer.sr))
        except Exception:  # noqa: BLE001
            pass
        self.play.setText("❚❚")

    def do_cue(self):
        meta = self.deck.meta or {}
        self._on_seek(float(meta.get("mix_in") or 0.0))

    def do_sync(self):
        meta = self.deck.meta or {}
        bpm = meta.get("bpm")
        if not bpm:
            return
        other = self.mixer.B if self.which == "A" else self.mixer.A
        om = other.meta or {}
        target = float(self.mixer.master_bpm)
        if other.playing and om.get("bpm"):
            target = float(om["bpm"]) * max(0.01, other.rate)
        r = target / float(bpm)
        stems_on = bool(getattr(self.deck, "st_on", False)
                        or getattr(other, "st_on", False))
        lo, hi = (0.975, 1.025) if stems_on else (0.92, 1.08)
        if not (lo <= r <= hi):
            self.bsync.setToolTip(
                "темп слишком далёк — не подгоняю"
                + (" (стемы: ±2.5%)" if stems_on else ""))
            return
        self.deck.rate = r
        self.rate_lbl.setText(f"{r:.2f}x")

        # фаза: если другой дек играет, ставим бит в бит
        if other.playing and om.get("bpm") and meta.get("bpm"):
            beat_o = 60.0 / float(om["bpm"])
            beat_s = 60.0 / float(meta["bpm"])
            off_o = float(om.get("grid_offset") or 0.0)
            off_s = float(meta.get("grid_offset") or 0.0)
            phase_o = ((other.seconds() - off_o) / beat_o) % 1.0
            phase_s = ((self.deck.seconds() - off_s) / beat_s) % 1.0
            delta = ((phase_o - phase_s + 0.5) % 1.0) - 0.5
            if abs(delta) > 0.02:
                newpos = self.deck.seconds() + delta * beat_s
                newpos = max(0.0, min(newpos, self.deck.duration() - 0.05))
                self._on_seek(newpos)
            self.bsync.setToolTip("темп и фаза выровнены по играющему деку")

    def _jump_hot(self, slot: int):
        t = self.hot.get(slot)
        if t is not None:
            self._on_seek(float(t))

    def _set_hot(self, slot: int):
        tid = (self.deck.meta or {}).get("id")
        if tid is None:
            return
        try:
            conn = dbmod.connect(APP_DB)
            dbmod.set_hot_cue(conn, tid, slot, self.deck.seconds())
        except Exception:
            return
        self._load_hot()
        self.refresh_keylock()

    def _load_hot(self):
        tid = (self.deck.meta or {}).get("id")
        self.hot = {}
        if tid is not None:
            try:
                conn = dbmod.connect(APP_DB)
                self.hot = dbmod.hot_cues_for(conn, tid)
            except Exception:
                self.hot = {}
        for i, b in enumerate(self.hot_btns, 1):
            t = self.hot.get(i)
            b.setText(str(i))
            b.setToolTip(
                f"точка {fmt_time(t)} — клик: прыжок, правый клик: переставить"
                if t is not None else
                "клик: пусто, правый клик: поставить точку"
            )
            b.setProperty("hot", "true" if t is not None else "false")
            b.style().unpolish(b)
            b.style().polish(b)
        self.wave.hot = dict(self.hot)
        self.wave.update()

    def load(self, row: dict, peaks: list):
        name = row.get("name") or pretty_name(row["path"])
        self.deck.load(row["path"], meta=row, sr=self.mixer.sr)
        self.name.setText(name)
        self.name.setToolTip(row["path"])
        self._logged = False
        self._labels(row)
        self.wave.set_peaks(peaks)
        self.play.setText("▶")
        self.rate_lbl.setText("1.00x")
        self.sl_gain.setValue(100)
        for s in (self.sl_low, self.sl_mid, self.sl_high, self.sl_filt, self.sl_echo):
            s.setValue(0)
        self.loaded.emit(self.which, name)
        self._load_hot()
        self.refresh_keylock()

    def apply_buffer(self, row: dict, y, peaks: list):
        """Ставит трек из фоновой загрузки (без декодирования в UI-потоке)."""
        name = row.get("name") or pretty_name(row["path"])
        self.deck.set_buffer(y, meta=row)
        self.name.setText(name)
        self.name.setToolTip(row["path"])
        self._logged = False
        self._labels(row)
        self.wave.set_peaks(peaks)
        self.play.setText("▶")
        self.rate_lbl.setText("1.00x")
        self.sl_gain.setValue(100)
        for s in (self.sl_low, self.sl_mid, self.sl_high, self.sl_filt, self.sl_echo):
            s.setValue(0)
        self.loaded.emit(self.which, name)
        self._load_hot()
        self.refresh_keylock()


class LevelMeter(QWidget):
    """Полоска уровня с плавной анимацией и падающими пиками."""

    def __init__(self, height: int = 12):
        super().__init__()
        self.val = 0.0
        self.peak = 0.0
        self.clip = False
        self.setFixedHeight(height)
        self.setMinimumWidth(110)
        # Плавная анимация
        self._display_val = 0.0
        self._display_peak = 0.0
        self._peak_fall = 0.0  # Падающий пик
        self._timer = QTimer(self)
        self._timer.timeout.connect(self._animate)
        self._timer.start(33)  # ~30 FPS

    def _animate(self):
        """Плавная анимация уровней"""
        # Плавное приближение к целевому значению
        self._display_val += (self.val - self._display_val) * 0.3
        # Пик медленно падает
        if self._peak_fall > self._display_val:
            self._peak_fall -= 0.02
        else:
            self._peak_fall = self._display_val
        # Обновляем если есть изменения
        if (abs(self._display_val - self.val) > 0.005 or 
            abs(self._peak_fall - self._display_val) > 0.005 or
            abs(self._display_peak - self.peak) > 0.005):
            self.update()

    def set_level(self, val: float, peak: float = 0.0, clip: bool = False) -> None:
        self.val = max(0.0, min(1.0, float(val)))
        self.peak = max(0.0, min(1.0, float(peak)))
        self.clip = bool(clip)
        # Быстрая реакция на пики
        self._display_peak = self.peak
        if self.peak > self._peak_fall:
            self._peak_fall = self.peak

    def paintEvent(self, e):  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, True)
        w, h = self.width(), self.height()
        
        # Фон с градиентом
        bg = QColor("#1A1A1A")
        p.fillRect(0, 0, w, h, bg)
        
        # Сегменты
        segs = max(10, min(40, w // 5))
        gap = 1.0
        sw = (w - (segs - 1) * gap) / segs
        lit = int(round(self._display_val * segs))
        
        for i in range(segs):
            frac = (i + 0.5) / segs
            # Яркие цвета с градиентом
            if frac > 0.9:
                on = QColor(239, 68, 68, 255)
                glow = QColor(239, 68, 68, 100)
            elif frac > 0.72:
                on = QColor(245, 158, 11, 255)
                glow = QColor(245, 158, 11, 90)
            else:
                on = QColor(59, 130, 246, 255)
                glow = QColor(59, 130, 246, 80)
            off = QColor("#2A2A2A")
            x = i * (sw + gap)
            
            if i < lit:
                # Активный сегмент с ярким свечением
                p.fillRect(int(x), 0, int(sw) + 1, h, glow)
                p.fillRect(int(x) + 1, 1, int(sw) - 1, h - 2, on)
            else:
                p.fillRect(int(x), 0, int(sw) + 1, h, off)
        
        # Падающий пик (яркая белая линия)
        if self._peak_fall > 0.01:
            px = int(self._peak_fall * w) - 1
            # Широкое свечение вокруг пика
            p.fillRect(max(0, px - 2), 0, 6, h, QColor(255, 255, 255, 100))
            p.fillRect(max(0, px), 0, 3, h, QColor("#FFFFFF"))
        
        # Клиппинг — яркая красная рамка с пульсацией
        if self.clip:
            p.setPen(QPen(QColor(239, 68, 68, 200), 3))
            p.drawRect(0, 0, w - 1, h - 1)


class MixerPanel(QWidget):
    mix_now = Signal()
    next_requested = Signal()
    rated = Signal(int)

    def __init__(self, mixer: Mixer):
        super().__init__()
        self.mixer = mixer
        self.setObjectName("panel")
        self.setAttribute(Qt.WA_StyledBackground, True)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(12, 12, 12, 12)
        lay.setSpacing(8)

        self.top_box = QWidget()
        top = QHBoxLayout(self.top_box)
        top.setContentsMargins(0, 0, 0, 0)
        col_a = QVBoxLayout()
        col_a.addWidget(self._label("A"), alignment=Qt.AlignHCenter)
        self.chA = QSlider(Qt.Vertical)
        self.chA.setRange(0, 100)
        self.chA.setValue(100)
        self.chA.valueChanged.connect(self._set_a)
        col_a.addWidget(self.chA, 1, Qt.AlignHCenter)

        col_b = QVBoxLayout()
        col_b.addWidget(self._label("B"), alignment=Qt.AlignHCenter)
        self.chB = QSlider(Qt.Vertical)
        self.chB.setRange(0, 100)
        self.chB.setValue(100)
        self.chB.valueChanged.connect(self._set_b)
        col_b.addWidget(self.chB, 1, Qt.AlignHCenter)

        top.addLayout(col_a)
        top.addLayout(col_b)
        lay.addWidget(self.top_box, 1)

        lay.addWidget(self._label("уровень"))
        self.meter = LevelMeter()
        lay.addWidget(self.meter)

        lay.addWidget(self._label("кроссфейдер"))
        self.xf = QSlider(Qt.Horizontal)
        self.xf.setRange(0, 100)
        self.xf.setValue(50)
        self.xf.valueChanged.connect(self._set_x)
        lay.addWidget(self.xf)

        lay.addWidget(self._label("мастер"))
        self.master = QSlider(Qt.Horizontal)
        self.master.setRange(0, 100)
        self.master.setValue(90)
        self.master.valueChanged.connect(self._set_master)
        lay.addWidget(self.master)

        self.next_card = QWidget()
        self.next_card.setObjectName("nextCard")
        self.next_card.setAttribute(Qt.WA_StyledBackground, True)
        nc = QVBoxLayout(self.next_card)
        nc.setContentsMargins(8, 7, 8, 7)
        nc.setSpacing(3)
        cap = QLabel("СЛЕДУЮЩИЙ")
        cap.setObjectName("knob")
        self.next_name = QLabel("очередь не собрана")
        self.next_name.setObjectName("nextName")
        self.next_name.setWordWrap(True)
        self.next_meta = QLabel("—")
        self.next_meta.setObjectName("dim")
        self.next_meta.setWordWrap(True)
        nr = QHBoxLayout()
        nr.setSpacing(4)
        self.balt = QPushButton("↻ другой")
        self.balt.setToolTip("предложить другой следующий трек")
        self.balt.clicked.connect(self.next_requested.emit)
        self.bgood = QPushButton("👍")
        self.bgood.setObjectName("rateGood")
        self.bgood.setToolTip("переход понравился — запомнить")
        self.bgood.clicked.connect(lambda *_: self.rated.emit(1))
        self.bbad = QPushButton("👎")
        self.bbad.setObjectName("rateBad")
        self.bbad.setToolTip("переход не понравился — запомнить")
        self.bbad.clicked.connect(lambda *_: self.rated.emit(-1))
        nr.addWidget(self.balt, 1)
        nr.addWidget(self.bgood)
        nr.addWidget(self.bbad)
        nc.addWidget(cap)
        nc.addWidget(self.next_name)
        nc.addWidget(self.next_meta)
        nc.addLayout(nr)
        lay.addWidget(self.next_card)

        self.mixbtn = QPushButton("Свести сейчас")
        self.mixbtn.setObjectName("mixbig")
        self.mixbtn.setMinimumHeight(46)
        self.mixbtn.setToolTip("автоматический переход на следующий трек очереди")
        self.mixbtn.clicked.connect(self.mix_now.emit)
        lay.addWidget(self.mixbtn)

        self.mic_box = QWidget()
        ml = QVBoxLayout(self.mic_box)
        ml.setContentsMargins(0, 0, 0, 0)
        ml.setSpacing(8)
        ml.addWidget(self._label("MIC"))
        self.micg = QSlider(Qt.Horizontal)
        self.micg.setRange(0, 200)
        self.micg.setValue(100)
        self.micg.valueChanged.connect(self._set_mic)
        ml.addWidget(self.micg)
        self.mic_meter = LevelMeter(8)
        ml.addWidget(self.mic_meter)
        self.bduck = QPushButton("duck")
        self.bduck.setCheckable(True)
        self.bduck.setChecked(True)
        self.bduck.setToolTip("приглушать музыку под микрофон")
        self.bduck.toggled.connect(self._set_duck)
        ml.addWidget(self.bduck)
        lay.addWidget(self.mic_box)

    def set_simple(self, simple: bool) -> None:
        self.top_box.setVisible(not simple)
        self.mic_box.setVisible(not simple)

    def set_next(self, name: str, detail: str) -> None:
        self.next_name.setText(name or "очередь не собрана")
        self.next_meta.setText(detail or "—")

    def set_rating_enabled(self, on: bool) -> None:
        self.bgood.setEnabled(bool(on))
        self.bbad.setEnabled(bool(on))

    def update_levels(self) -> None:
        m = self.mixer
        self.meter.set_level(min(1.0, m.peak), m.peak, m.samples < m.clip_until)
        mic = float(m.mic.level or 0.0) * float(m.mic.gain or 1.0)
        self.mic_meter.set_level(min(1.0, mic * 2.0), mic * 2.0, mic >= 0.99)

    def _label(self, t):
        lab = QLabel(t)
        lab.setObjectName("knob")
        lab.setAlignment(Qt.AlignHCenter)
        return lab

    def _set_a(self, v): self.mixer.A.channel = v / 100.0
    def _set_b(self, v): self.mixer.B.channel = v / 100.0
    def _set_x(self, v): self.mixer.xfade = v / 100.0
    def _set_master(self, v): self.mixer.master = v / 100.0
    def _set_mic(self, v): self.mixer.mic.gain = v / 100.0
    def _set_duck(self, on): self.mixer.mic.duck = bool(on)


class LibTable(QTableWidget):
    """Таблица библиотеки с перетаскиванием трека на дек."""

    def __init__(self):
        super().__init__(0, 6)
        self.setHorizontalHeaderLabels(
            ["", "BPM", "Тон", "Энергия", "Время", "Название"])
        self.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.setDragEnabled(True)
        self.setDragDropMode(QAbstractItemView.DragOnly)
        self.setDefaultDropAction(Qt.CopyAction)
        self.verticalHeader().setVisible(False)
        self.setShowGrid(False)
        self.setSortingEnabled(False)
        self.horizontalHeader().setStretchLastSection(True)
        self.setColumnWidth(0, 24)
        self.setColumnWidth(1, 62)
        self.setColumnWidth(2, 52)
        self.setColumnWidth(3, 74)
        self.setColumnWidth(4, 58)

    def mimeData(self, items):  # noqa: N802
        md = QMimeData()
        if items:
            cell = self.item(items[0].row(), 1)
            row = cell.data(Qt.UserRole) if cell is not None else None
            if row:
                md.setData("application/x-autodj-track",
                           json.dumps(row, ensure_ascii=False).encode("utf-8"))
        return md


class SamplerPanel(QWidget):
    trigger = Signal(int)
    cleared = Signal(int)

    def __init__(self):
        super().__init__()
        self.setObjectName("panel")
        self.setAttribute(Qt.WA_StyledBackground, True)
        self.setFixedHeight(70)
        lay = QHBoxLayout(self)
        lay.setContentsMargins(10, 8, 10, 8)
        lay.setSpacing(6)
        lab = QLabel("сэмплер")
        lab.setObjectName("knob")
        lay.addWidget(lab)

        self.btns = []
        for i in range(8):
            b = QPushButton("—")
            b.setMinimumHeight(38)
            b.setContextMenuPolicy(Qt.CustomContextMenu)
            b.clicked.connect(lambda *_, k=i: self.trigger.emit(k))
            b.customContextMenuRequested.connect(lambda _p, k=i: self._menu(k))
            lay.addWidget(b, 1)
            self.btns.append(b)

        self.setToolTip("1–8 — пэды · правый клик — очистить · "
                        "назначить: правый клик по треку в библиотеке")

    def _menu(self, i: int):
        m = QMenu(self)
        act = m.addAction("очистить")
        if m.exec(self.btns[i].mapToGlobal(self.btns[i].rect().center())) is act:
            self.cleared.emit(i)

    def set_sample(self, i: int, name: str | None):
        b = self.btns[i]
        b.setText(name[:16] if name else "—")
        b.setToolTip(name or "пусто")
        b.setProperty("hot", "true" if name else "false")
        b.style().unpolish(b)
        b.style().polish(b)


class HistoryPanel(QWidget):
    """Что уже играло: время, дек, BPM, тональность."""

    def __init__(self, on_load):
        super().__init__()
        self.on_load = on_load
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(6)

        bar = QHBoxLayout()
        lab = QLabel("история проигранного · двойной клик — поставить на активный дек")
        lab.setObjectName("dim")
        self.count = QLabel("—")
        self.count.setObjectName("dim")
        brefresh = QPushButton("↻")
        brefresh.setFixedWidth(32)
        brefresh.setToolTip("обновить историю")
        brefresh.clicked.connect(self.refresh)
        bclear = QPushButton("очистить")
        bclear.clicked.connect(self._clear)
        bexp = QPushButton("экспорт")
        bexp.setToolTip("сохранить историю в CSV")
        bexp.clicked.connect(self._export)
        bar.addWidget(lab, 1)
        bar.addWidget(self.count)
        bar.addWidget(bexp)
        bar.addWidget(brefresh)
        bar.addWidget(bclear)
        lay.addLayout(bar)

        self.table = QTableWidget(0, 5)
        self.table.setHorizontalHeaderLabels(["Когда", "Название", "Дек", "BPM", "Key"])
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.verticalHeader().setVisible(False)
        self.table.setShowGrid(False)
        self.table.horizontalHeader().setStretchLastSection(False)
        self.table.setColumnWidth(0, 110)
        self.table.setColumnWidth(2, 44)
        self.table.setColumnWidth(3, 62)
        self.table.setColumnWidth(4, 48)
        self.table.horizontalHeader().setSectionResizeMode(1, QHeaderView.Stretch)
        self.table.cellDoubleClicked.connect(self._on_double)
        lay.addWidget(self.table, 1)

    def refresh(self):
        try:
            conn = dbmod.connect(APP_DB)
            rows = dbmod.history(conn)
        except Exception:
            rows = []
        self.table.setRowCount(0)
        for r in rows:
            i = self.table.rowCount()
            self.table.insertRow(i)
            ts = (r.get("ts") or "").replace("T", " ")[5:16]
            self.table.setItem(i, 0, QTableWidgetItem(ts))
            name_item = QTableWidgetItem(r.get("name") or pretty_name(r.get("path") or ""))
            name_item.setData(Qt.UserRole, r)
            self.table.setItem(i, 1, name_item)
            self.table.setItem(i, 2, QTableWidgetItem(r.get("deck") or ""))
            self.table.setItem(i, 3, QTableWidgetItem(fmt_bpm(r.get("bpm"))))
            self.table.setItem(i, 4, QTableWidgetItem(r.get("camelot") or "—"))
        n = len(rows)
        if n:
            from datetime import datetime
            try:
                ts = [datetime.fromisoformat(r["ts"]) for r in rows if r.get("ts")]
                span = (max(ts) - min(ts)).total_seconds() if len(ts) > 1 else 0
            except Exception:
                span = 0
            bpm = [float(r["bpm"]) for r in rows if r.get("bpm")]
            avg = sum(bpm) / len(bpm) if bpm else 0.0
            hours = int(span // 3600)
            mins = int((span % 3600) // 60)
            self.count.setText(
                f"{n} · {hours}:{mins:02d} · ср. {avg:.0f} BPM"
            )
        else:
            self.count.setText("пусто")

    def _export(self):
        path, _ = QFileDialog.getSaveFileName(
            self, "Сохранить историю", "history.csv", "CSV (*.csv)")
        if not path:
            return
        import csv

        try:
            conn = dbmod.connect(APP_DB)
            rows = dbmod.history(conn, limit=100000)
            with open(path, "w", encoding="utf-8-sig", newline="") as f:
                w = csv.writer(f)
                w.writerow(["время", "трек", "дек", "bpm", "key", "path"])
                for r in rows:
                    w.writerow([r.get("ts"), r.get("name"), r.get("deck"),
                                r.get("bpm"), r.get("camelot"), r.get("path")])
        except Exception:
            pass

    def _on_double(self, row: int, col: int):
        item = self.table.item(row, 1)
        rec = item.data(Qt.UserRole) if item else None
        if not rec:
            return
        tid = rec.get("track_id")
        try:
            conn = dbmod.connect(APP_DB)
            r = conn.execute("SELECT * FROM tracks WHERE id = ?", (tid,)).fetchone()
            if not r and rec.get("path"):
                r = conn.execute("SELECT * FROM tracks WHERE path = ?",
                                 (rec["path"],)).fetchone()
        except Exception:
            r = None
        if r:
            self.on_load(dict(r))

    def _clear(self):
        try:
            dbmod.clear_history(dbmod.connect(APP_DB))
        except Exception:
            pass
        self.refresh()


class Library(QWidget):
    scan_requested = Signal()
    autolib_requested = Signal()
    lyrics_requested = Signal(dict)
    playlists_changed = Signal()
    notice = Signal(str)

    def __init__(self, on_load, on_mix, on_sampler, on_chain=None):
        super().__init__()
        self.on_load = on_load
        self.on_mix = on_mix
        self.on_sampler = on_sampler
        self.on_chain = on_chain
        self.rows: list[dict] = []
        self.folder = ""
        self.now_meta: dict | None = None
        self._now_id: int | None = None
        self._similar_seed: dict | None = None
        self._sim_scores: dict[str, float] = {}
        self._semantic_active: bool = False
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(6)

        bar = QHBoxLayout()
        self.search = QLineEdit()
        self.search.setPlaceholderText("поиск: название, исполнитель…")
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.setInterval(250)
        self._timer.timeout.connect(self.refresh)
        self.search.textChanged.connect(lambda _: self._timer.start())
        self.kind = QComboBox()
        self.kind.addItems(["танцпол", "все роли", "вставки", "фон", "без сетки"])
        self.kind.setFixedWidth(105)
        self.kind.currentIndexChanged.connect(lambda *_: self.refresh())
        self.sort = QComboBox()
        self.sort.addItem("BPM ↑", "bpm ASC")
        self.sort.addItem("BPM ↓", "bpm DESC")
        self.sort.addItem("энергия", "energy_mean DESC")
        self.sort.addItem("название", "path ASC")
        self.sort.setFixedWidth(95)
        self.sort.currentIndexChanged.connect(lambda *_: self.refresh())
        self.bpmr = QComboBox()
        for label, lo, hi in (("BPM: любой", 0, 999), ("<100", 0, 100),
                              ("100–110", 100, 110), ("110–120", 110, 120),
                              ("120–130", 120, 130), ("130–140", 130, 140),
                              ("140+", 140, 999)):
            self.bpmr.addItem(label, (lo, hi))
        self.bpmr.setFixedWidth(100)
        self.bpmr.currentIndexChanged.connect(lambda *_: self.refresh())
        self.count = QLabel("—")
        self.count.setObjectName("dim")
        self.count.setFixedWidth(72)
        bscan = QPushButton("＋ папка")
        bscan.setFixedWidth(90)
        bscan.setToolTip("добавить папку в библиотеку (анализ в фоне)")
        bscan.clicked.connect(self.scan_requested.emit)
        brefresh = QPushButton("↻")
        brefresh.setFixedWidth(32)
        brefresh.setToolTip("обновить список")
        brefresh.clicked.connect(self.refresh)
        bauto = QPushButton("Наполнить…")
        bauto.setFixedWidth(82)
        bauto.setToolTip(
            "Авто-библиотека: легально скачать CC/PD треки (Jamendo / "
            "Internet Archive, приоритет — русская музыка) на D: и "
            "автоматически разобрать их. Watcher также сам подхватывает "
            "новые файлы в music/.")
        bauto.clicked.connect(self.autolib_requested.emit)
        bsense = QPushButton("🔎")
        bsense.setFixedWidth(32)
        bsense.setToolTip("Смысловой поиск по текстам и описанию песен "
                          "(bge-m3): «про любовь», «лето», «Новый год»…")
        bsense.clicked.connect(lambda *_: self._semantic_search())
        bar1 = QHBoxLayout()
        bar1.setSpacing(6)
        bar1.addWidget(self.search, 1)
        bar1.addWidget(brefresh)
        bar1.addWidget(bsense)
        bar1.addWidget(bauto)
        bar1.addWidget(self.count)
        bar2 = QHBoxLayout()
        bar2.setSpacing(6)
        bar2.addWidget(self.kind)
        bar2.addWidget(self.bpmr)
        bar2.addWidget(self.sort)
        bar2.addStretch(1)
        self.bsimilar = QPushButton("✕ похожие")
        self.bsimilar.setFixedWidth(90)
        self.bsimilar.setToolTip("сбросить фильтр похожих треков")
        self.bsimilar.clicked.connect(self.clear_similar)
        self.bsimilar.hide()
        bar2.addWidget(self.bsimilar)
        bar2.addWidget(bscan)
        lay.addLayout(bar1)
        lay.addLayout(bar2)

        self.table = LibTable()
        self.table.setAlternatingRowColors(True)
        self.table.setShowGrid(False)
        self.table.cellDoubleClicked.connect(self._on_double)
        self.table.setContextMenuPolicy(Qt.CustomContextMenu)
        self.table.customContextMenuRequested.connect(self._context)
        lay.addWidget(self.table, 1)

    def refresh(self):
        if self._semantic_active:
            return
        if self._similar_seed is not None:
            self._refresh_similar()
            return
        kinds = ["track", "all", "sting", "background", "unstable"]
        kind = kinds[self.kind.currentIndex()]
        q = self.search.text().strip().lower()
        tokens = [t for t in q.split() if t]
        conn = dbmod.connect(APP_DB)
        sql = ("SELECT id, path, bpm, camelot, key_name, duration, energy_mean, "
               "kind, grid_ok, grid_offset, mix_in, drop_at, mix_out "
               "FROM tracks WHERE error IS NULL AND bpm IS NOT NULL")
        args: list = []
        if kind != "all":
            sql += " AND kind = ?"
            args.append(kind)
        if self.folder:
            sql += " AND replace(path, '\\', '/') LIKE ?"
            args.append(self.folder.replace("\\", "/").rstrip("/") + "/%")
        for tok in tokens:
            sql += " AND lower(path) LIKE ?"
            args.append(f"%{tok}%")
        lo, hi = self.bpmr.currentData() or (0, 999)
        sql += " AND bpm >= ? AND bpm < ?"
        args += [lo, hi]
        order = self.sort.currentData() or "bpm ASC"
        sql += f" ORDER BY {order} LIMIT 5000"
        self.rows = [dict(r) for r in conn.execute(sql, args)]
        self._render_rows()

    def _refresh_similar(self) -> None:
        """Режим «похожие»: vec3 по треку + sec3 (аутро seed ↔ интро кандидата)."""
        try:
            from ..similar import get_index

            idx = get_index()
        except Exception:
            idx = None
        self._sim_scores = {}
        self.rows = []
        if idx is None:
            self._render_rows()
            return
        ranked = idx.similar(self._similar_seed, k=80, section=True)
        ids = [r["id"] for r in ranked if str(r["id"]).isdigit()]
        if not ids:
            self._render_rows()
            return
        conn = dbmod.connect(APP_DB)
        marks = ",".join("?" * len(ids))
        sql = ("SELECT id, path, bpm, camelot, key_name, duration, energy_mean, "
               "kind, grid_ok, grid_offset, mix_in, drop_at, mix_out "
               f"FROM tracks WHERE error IS NULL AND id IN ({marks})")
        by_id = {str(r["id"]): dict(r) for r in conn.execute(sql, ids)}
        for r in ranked:
            row = by_id.get(str(r["id"]))
            if row is None:
                continue
            self.rows.append(row)
            self._sim_scores[str(r["id"])] = float(r.get("score") or 0.0)
        self._render_rows()

    def show_similar(self, row: dict) -> None:
        self._semantic_active = False
        self._similar_seed = dict(row or {})
        self.bsimilar.setText("✕ похожие")
        self.bsimilar.show()
        self.refresh()

    def clear_similar(self) -> None:
        self._similar_seed = None
        self._semantic_active = False
        self._sim_scores = {}
        self.bsimilar.hide()
        self.refresh()

    def _semantic_search(self):
        q, ok = QInputDialog.getText(
            self, "Смысловой поиск",
            "Что ищем? (своими словами: про любовь, лето и море, "
            "новогодняя, грустная…)")
        q = str(q or "").strip()
        if not ok or not q:
            return
        try:
            self.notice.emit("смысловой поиск (bge-m3)…")
            from ..text_embed import BgeEncoder, TextIndex

            idx = TextIndex()
            qv = BgeEncoder(device="cpu").encode([q])[0]
            ranked = idx.search_vec(qv, k=80)
            ids = [str(r["id"]) for r in ranked]
            if not ids:
                self.notice.emit("смысловой поиск: пусто")
                return
            conn = dbmod.connect(APP_DB)
            marks = ",".join("?" * len(ids))
            sql = ("SELECT id, path, bpm, camelot, key_name, duration, "
                   "energy_mean, kind, grid_ok, grid_offset, mix_in, drop_at, "
                   "mix_out FROM tracks WHERE error IS NULL AND "
                   f"id IN ({marks})")
            by_id = {str(r["id"]): dict(r) for r in conn.execute(sql, ids)}
            rows, scores = [], {}
            for r in ranked:
                row = by_id.get(str(r["id"]))
                if row is None:
                    continue
                rows.append(row)
                scores[str(r["id"])] = float(r.get("score") or 0.0)
            if not rows:
                self.notice.emit("смысловой поиск: нет совпадений")
                return
            self._similar_seed = None
            self._semantic_active = True
            self._sim_scores = scores
            self.rows = rows
            self.bsimilar.setText("✕ смысл")
            self.bsimilar.show()
            self._render_rows()
            self.notice.emit(f"смысловой поиск «{q}»: {len(rows)} треков")
        except Exception as e:  # noqa: BLE001
            self.notice.emit(f"смысловой поиск: {e}")

    def _render_rows(self) -> None:
        self.table.clearSpans()
        self.table.setRowCount(0)
        for r in self.rows:
            i = self.table.rowCount()
            self.table.insertRow(i)
            self._set_fit(i, r)
            score = self._sim_scores.get(str(r.get("id")))
            if score is not None:
                fit_item = self.table.item(i, 0)
                fit_item.setText(f"{score:.2f}")
                fit_item.setForeground(QColor(
                    "#22C55E" if score >= 0.65 else "#F59E0B"))
                fit_item.setToolTip(
                    f"ML-похожесть {score:.3f} (70% тембр v3 + 30% аутро↔интро)")
            bpm_item = QTableWidgetItem()
            bpm_item.setData(Qt.DisplayRole, round(float(r["bpm"]), 1))
            bpm_item.setData(Qt.UserRole, r)
            self.table.setItem(i, 1, bpm_item)
            self.table.setItem(i, 2, QTableWidgetItem(r.get("camelot") or "—"))
            en = QTableWidgetItem()
            en.setData(Qt.DisplayRole, round(float(r.get("energy_mean") or 0.0), 3))
            self.table.setItem(i, 3, en)
            self.table.setItem(i, 4, QTableWidgetItem(fmt_time(r["duration"])))
            name_item = QTableWidgetItem(pretty_name(r["path"]))
            name_item.setToolTip(r["path"])
            self.table.setItem(i, 5, name_item)
        self.count.setText(
            f"{len(self.rows)} найдено"
            if (self._semantic_active or self._similar_seed is not None)
            else f"{len(self.rows)} треков")
        if self.rows:
            self.table.selectRow(0)
        else:
            self.table.setRowCount(1)
            self.table.clearSpans()
            hint = QTableWidgetItem(
                "ничего не найдено — измени фильтр или перетащи папку с музыкой в окно")
            hint.setFlags(Qt.ItemIsEnabled)
            hint.setTextAlignment(Qt.AlignCenter)
            hint.setForeground(QColor("#6B7280"))
            self.table.setItem(0, 0, hint)
            self.table.setSpan(0, 0, 1, 6)

    @staticmethod
    def _camelot_score(a, b) -> int:
        info = compat.key_compat(a, b)
        if info["raw"] >= 2.0:
            return 2
        if info["raw"] >= 1.0:
            return 1
        return 0

    def _fit(self, r: dict):
        if not self.now_meta:
            return None
        if r.get("id") == self._now_id:
            return ("▶", "#3B82F6", "играет сейчас")
        now = self.now_meta
        try:
            bn = float(now.get("bpm") or 0)
            br = float(r.get("bpm") or 0)
        except (TypeError, ValueError):
            return None
        if not bn or not br:
            return None
        c = compat.transition_compat(now, r)
        level = c["level"]
        badge = "●" if level in ("green", "yellow") else "✕"
        tip = f"{c['label']} ({c['score']:.2f})\n" + "\n".join(c["reasons"])
        return (badge, compat.compat_color(level), tip)

    def _set_fit(self, i: int, r: dict) -> None:
        fit = self._fit(r)
        item = QTableWidgetItem(fit[0] if fit else "")
        item.setTextAlignment(Qt.AlignCenter)
        item.setFlags(Qt.ItemIsEnabled | Qt.ItemIsSelectable)
        if fit:
            item.setForeground(QColor(fit[1]))
            item.setToolTip(fit[2])
        self.table.setItem(i, 0, item)

    def set_now(self, meta: dict | None) -> None:
        self.now_meta = meta
        self._now_id = int(meta["id"]) if meta and meta.get("id") is not None else None
        for i, r in enumerate(self.rows):
            if i < self.table.rowCount():
                self._set_fit(i, r)

    def set_folder(self, rel: str, reset: bool = True) -> None:
        self.folder = rel or ""
        if reset:
            self.kind.blockSignals(True)
            self.bpmr.blockSignals(True)
            self.kind.setCurrentIndex(1)
            self.bpmr.setCurrentIndex(0)
            self.kind.blockSignals(False)
            self.bpmr.blockSignals(False)
        self.refresh()

    def set_kind(self, index: int, reset: bool = True) -> None:
        self.folder = ""
        self.kind.blockSignals(True)
        self.kind.setCurrentIndex(index)
        self.kind.blockSignals(False)
        if reset:
            self.bpmr.blockSignals(True)
            self.bpmr.setCurrentIndex(0)
            self.bpmr.blockSignals(False)
        self.refresh()

    def set_bpm(self, lo: float, hi: float, reset: bool = True) -> None:
        self.folder = ""
        self.bpmr.blockSignals(True)
        idx = next((i for i in range(self.bpmr.count())
                    if self.bpmr.itemData(i) == (lo, hi)), 0)
        self.bpmr.setCurrentIndex(idx)
        self.bpmr.blockSignals(False)
        if reset:
            self.kind.blockSignals(True)
            self.kind.setCurrentIndex(1)
            self.kind.blockSignals(False)
        self.refresh()

    def _on_double(self, row: int, col: int):
        item = self.table.item(row, 1)
        if item is not None:
            r = item.data(Qt.UserRole)
            if r:
                self.on_load(r)

    def _context(self, pos):
        item = self.table.itemAt(pos)
        if item is None:
            return
        idx = item.row()
        cell = self.table.item(idx, 1)
        row = cell.data(Qt.UserRole) if cell is not None else None
        if not row:
            return
        nxt_row = self.rows[idx + 1] if idx + 1 < len(self.rows) else None

        menu = QMenu(self)
        act_sim = menu.addAction("Похожие треки (ML)")
        act_lyrics = menu.addAction("Текст и о чём песня…")
        act_chain = menu.addAction("Собрать очередь от этого трека")
        act_mix = menu.addAction("Свести с следующей")
        act_mix.setEnabled(nxt_row is not None)
        act_smp = menu.addAction("В сэмплер")
        act_a = menu.addAction("В дек A")
        act_b = menu.addAction("В дек B")
        sub = menu.addMenu("В плейлист")
        pl_actions: dict = {}
        try:
            conn = dbmod.connect(APP_DB)
            names = dbmod.list_playlists(conn)
        except Exception:
            names = []
        for name in names:
            pl_actions[sub.addAction(name)] = name
        if names:
            sub.addSeparator()
        act_new_pl = sub.addAction("＋ новый плейлист…")
        chosen = menu.exec(self.table.mapToGlobal(pos))
        if chosen is act_sim:
            self.show_similar(row)
        elif chosen is act_lyrics:
            self.lyrics_requested.emit(row)
        elif chosen is act_chain and self.on_chain is not None:
            self.on_chain(row)
        elif chosen is act_mix and nxt_row is not None:
            self.on_mix(row, nxt_row)
        elif chosen is act_smp:
            self.on_sampler(row)
        elif chosen is act_a:
            self.on_load(row, "A")
        elif chosen is act_b:
            self.on_load(row, "B")
        elif chosen is act_new_pl:
            name, ok = QInputDialog.getText(self, "Новый плейлист", "Название:")
            name = (name or "").strip()
            if ok and name:
                self._add_to_playlist(name, row)
        elif chosen in pl_actions:
            self._add_to_playlist(pl_actions[chosen], row)

    def _add_to_playlist(self, name: str, row: dict) -> None:
        tid = row.get("id")
        if tid is None:
            return
        try:
            conn = dbmod.connect(APP_DB)
            dbmod.add_to_playlist(conn, name, [int(tid)])
        except Exception as e:  # noqa: BLE001
            self.notice.emit(str(e))
            return
        self.notice.emit(f"добавлено в плейлист «{name}»")
        self.playlists_changed.emit()


_PEAK_CACHE: dict[str, list] = {}


class CoverArt(QWidget):
    """Плоская «обложка» по хешу трека с анимацией появления."""

    def __init__(self, size: int = 66):
        super().__init__()
        self._rec: dict | None = None
        self._anim_progress = 1.0  # 0 = скрыто, 1 = показано
        self._target_progress = 1.0
        self.setFixedSize(size, size)
        self._timer = QTimer(self)
        self._timer.timeout.connect(self._animate)
        self._timer.start(40)

    def _animate(self):
        if abs(self._anim_progress - self._target_progress) > 0.01:
            self._anim_progress += (self._target_progress - self._anim_progress) * 0.15
            self.update()

    def set_track(self, rec: dict | None) -> None:
        old_path = (self._rec or {}).get("path")
        new_path = (rec or {}).get("path")
        if old_path != new_path:
            # Запускаем анимацию появления
            self._anim_progress = 0.0
            self._target_progress = 1.0
        self._rec = rec
        self.update()

    def paintEvent(self, e):  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, True)
        p.setOpacity(self._anim_progress)  # Плавное появление
        r = self.rect().adjusted(0, 0, -1, -1)
        path = (self._rec or {}).get("path") or "—"
        h = int(hashlib.md5(path.encode("utf-8", "ignore")).hexdigest()[:4], 16)
        hue = h % 360
        base = QColor.fromHsv(hue, 110, 92)
        edge = QColor.fromHsv((hue + 40) % 360, 120, 150)
        p.setBrush(base)
        p.setPen(QPen(edge, 1))
        p.drawRoundedRect(r, 6, 6)
        key = str((self._rec or {}).get("camelot") or "—")
        p.setPen(QColor(255, 255, 255, int(235 * self._anim_progress)))
        f = p.font()
        f.setPointSize(17)
        f.setBold(True)
        p.setFont(f)
        p.drawText(self.rect().adjusted(0, -6, 0, -6), Qt.AlignCenter, key)
        f.setPointSize(7)
        f.setBold(False)
        p.setFont(f)
        bpm = (self._rec or {}).get("bpm")
        sub = f"{float(bpm):.0f} BPM" if bpm else "—"
        p.setPen(QColor(255, 255, 255, int(175 * self._anim_progress)))
        p.drawText(self.rect().adjusted(0, 22, 0, 0), Qt.AlignCenter, sub)


class MiniWave(QWidget):
    """Маленькая волна выбранного трека; клик — точка прослушки."""

    clicked = Signal(float)

    def __init__(self):
        super().__init__()
        self.peaks: list = []
        self.frac = 0.15
        self.progress = None
        self.setFixedHeight(44)
        self.setCursor(Qt.PointingHandCursor)

    def set_peaks(self, peaks: list) -> None:
        self.peaks = peaks or []
        self.update()

    def set_frac(self, frac: float) -> None:
        self.frac = max(0.0, min(1.0, float(frac)))
        self.update()

    def paintEvent(self, e):  # noqa: N802
        p = QPainter(self)
        w, h = self.width(), self.height()
        p.fillRect(0, 0, w, h, QColor("#141414"))
        p.setPen(QPen(QColor("#262626"), 1))
        p.drawRect(0, 0, w - 1, h - 1)
        if not self.peaks:
            p.setPen(QColor("#4B5563"))
            p.drawText(self.rect(), Qt.AlignCenter, "…")
            return
        n = len(self.peaks)
        bw = max(1.0, w / n)
        mx_all = max(1e-6, max(abs(v[1]) for v in self.peaks))
        for i, v in enumerate(self.peaks):
            x = int(i * bw)
            y1 = h / 2 - v[1] / mx_all * h / 2 * 0.9
            y2 = h / 2 - v[0] / mx_all * h / 2 * 0.9
            p.fillRect(x, int(y1), max(1, int(bw + 0.5)),
                       max(1, int(y2 - y1)), QColor("#5B6B82"))
        x = int(self.frac * w)
        p.setPen(QPen(QColor("#3B82F6"), 2))
        p.drawLine(x, 0, x, h)

    def mousePressEvent(self, e):  # noqa: N802
        self.clicked.emit(max(0.0, min(1.0, e.position().x() / max(1, self.width()))))


class TrackInfo(QWidget):
    """Правая зона библиотеки: обложка, мини-волна, прослушка, деки."""

    preview_requested = Signal(dict, float)
    peaks_ready = Signal(str, object)

    def __init__(self, on_deck):
        super().__init__()
        self.on_deck = on_deck
        self.row: dict | None = None
        self._loading: set[str] = set()
        self.setObjectName("panel")
        self.setAttribute(Qt.WA_StyledBackground, True)
        self.setMinimumWidth(240)
        self.setMaximumWidth(360)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(12, 12, 12, 12)
        lay.setSpacing(7)

        cap = QLabel("ТРЕК")
        cap.setObjectName("section")
        lay.addWidget(cap)

        head = QHBoxLayout()
        head.setSpacing(10)
        self.cover = CoverArt(66)
        right = QVBoxLayout()
        right.setSpacing(4)
        self.name = ElideLabel("—")
        self.name.setObjectName("deckname")
        self.meta = QLabel("")
        self.meta.setObjectName("dim")
        self.meta.setWordWrap(True)
        right.addWidget(self.name)
        right.addWidget(self.meta)
        head.addWidget(self.cover, 0, Qt.AlignTop)
        head.addLayout(right, 1)
        lay.addLayout(head)

        self.wave = MiniWave()
        self.wave.clicked.connect(self._wave_clicked)
        lay.addWidget(self.wave)

        prow = QHBoxLayout()
        prow.setSpacing(6)
        self.bprev = QPushButton("▶ 10 с")
        self.bprev.setToolTip("прослушать выбранное место в мастере, не загружая в деку")
        self.bprev.clicked.connect(self._preview)
        self.bprev.setEnabled(False)
        self.pos = QSlider(Qt.Horizontal)
        self.pos.setRange(0, 1000)
        self.pos.setValue(150)
        self.pos.valueChanged.connect(self._pos_moved)
        self.postime = QLabel("0:00")
        self.postime.setObjectName("dim")
        self.postime.setFixedWidth(42)
        prow.addWidget(self.bprev)
        prow.addWidget(self.pos, 1)
        prow.addWidget(self.postime)
        lay.addLayout(prow)

        self.path = QLabel("")
        self.path.setObjectName("dim")
        self.path.setWordWrap(True)
        lay.addWidget(self.path)
        lay.addStretch(1)

        row = QHBoxLayout()
        self.ba = QPushButton("В деку A")
        self.bb = QPushButton("В деку B")
        self.ba.clicked.connect(lambda: self._load("A"))
        self.bb.clicked.connect(lambda: self._load("B"))
        self.ba.setEnabled(False)
        self.bb.setEnabled(False)
        row.addWidget(self.ba)
        row.addWidget(self.bb)
        lay.addLayout(row)

        self.peaks_ready.connect(self._on_peaks)

    def _load(self, which: str) -> None:
        if self.row is not None:
            self.on_deck(self.row, which)

    def _frac(self) -> float:
        return self.pos.value() / 1000.0

    def _pos_moved(self, _v: int) -> None:
        frac = self._frac()
        self.wave.set_frac(frac)
        dur = float((self.row or {}).get("duration") or 0.0)
        self.postime.setText(fmt_time(frac * dur))

    def _wave_clicked(self, frac: float) -> None:
        self.pos.setValue(int(frac * 1000))
        self._preview()

    def _preview(self) -> None:
        if not self.row:
            return
        dur = float(self.row.get("duration") or 0.0)
        start = self._frac() * max(0.0, dur - 10.0)
        self.preview_requested.emit(self.row, start)

    def _on_peaks(self, path: str, peaks) -> None:
        _PEAK_CACHE[path] = peaks or []
        while len(_PEAK_CACHE) > 240:
            _PEAK_CACHE.pop(next(iter(_PEAK_CACHE)))
        if self.row and self.row.get("path") == path:
            self.wave.set_peaks(peaks or [])

    def _request_peaks(self, path: str) -> None:
        if not path or path in _PEAK_CACHE:
            self.wave.set_peaks(_PEAK_CACHE.get(path, []))
            return
        self.wave.set_peaks([])
        if path in self._loading:
            return
        self._loading.add(path)
        import threading

        def work():
            try:
                peaks = peaks_of(path, 700)
            except Exception:
                peaks = []
            self._loading.discard(path)
            try:
                self.peaks_ready.emit(path, peaks)
            except RuntimeError:
                pass  # окно уже закрыто

        threading.Thread(target=work, daemon=True).start()

    def set_track(self, rec: dict | None) -> None:
        self.row = rec
        if not rec:
            self.name.setText("—")
            self.meta.setText("")
            self.path.setText("")
            self.cover.set_track(None)
            self.wave.set_peaks([])
            self.bprev.setEnabled(False)
            self.ba.setEnabled(False)
            self.bb.setEnabled(False)
            return
        self.name.setText(pretty_name(rec.get("path") or ""))
        self.name.setToolTip(rec.get("path") or "")
        bpm = rec.get("bpm")
        parts = [f"{fmt_bpm(bpm)} BPM", rec.get("camelot") or "—",
                 fmt_time(rec.get("duration") or 0),
                 f"энергия {float(rec.get('energy_mean') or 0):.2f}"]
        self.meta.setText(" · ".join(parts))
        self.path.setText(rec.get("path") or "")
        self.cover.set_track(rec)
        self.bprev.setEnabled(True)
        self.ba.setEnabled(True)
        self.bb.setEnabled(True)
        self._pos_moved(self.pos.value())
        self._request_peaks(rec.get("path") or "")


class LibraryPanel(QWidget):
    """Библиотека в три зоны: папки · треки · инфо."""

    def __init__(self, library: Library, on_deck, on_preview=None,
                 on_playlist=None):
        super().__init__()
        self.library = library
        self.on_preview = on_preview
        self.on_playlist = on_playlist
        self.root_dir: str | None = None
        self._folder_abs = False
        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(8)
        self.split = QSplitter(Qt.Horizontal)
        self.split.setChildrenCollapsible(False)

        self.tree = QTreeWidget()
        self.tree.setHeaderHidden(True)
        self.tree.setObjectName("panel")
        self.tree.setMinimumWidth(250)
        self.tree.setMaximumWidth(360)
        self.tree.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.tree.setTextElideMode(Qt.ElideRight)
        self.tree.setIndentation(10)
        self.info = TrackInfo(on_deck)
        if on_preview is not None:
            self.info.preview_requested.connect(on_preview)

        self.split.addWidget(self.tree)
        self.split.addWidget(library)
        self.split.addWidget(self.info)
        self.split.setStretchFactor(1, 1)
        self.split.setSizes([220, 700, 300])
        lay.addWidget(self.split)

        self._build_tree()
        self.tree.itemClicked.connect(self._clicked)
        library.table.itemSelectionChanged.connect(self._sync_info)
        library.playlists_changed.connect(self.refresh_playlists)
        library.notice.connect(self._notice)

    def _notice(self, text: str) -> None:
        win = self.window()
        if hasattr(win, "statusBar"):
            win.statusBar().showMessage(text)

    def set_root_dir(self, path: str | None) -> None:
        """Показать в дереве папок выбранную пользователем папку с музыкой."""
        self.root_dir = str(path) if path else None
        try:
            self.tree.clear()
            self._build_tree()
        except Exception:  # noqa: BLE001
            pass

    def _build_tree(self) -> None:
        folders = QTreeWidgetItem(["ПАПКИ"])
        folders.setFlags(Qt.ItemIsEnabled)
        self.tree.addTopLevelItem(folders)
        base = Path(self.root_dir) if self.root_dir else music_dir()
        try:
            base = Path(os.path.abspath(str(base)))
            app_music = Path(os.path.abspath(str(music_dir())))
            self._folder_abs = (
                os.path.normcase(str(base)) != os.path.normcase(str(app_music)))
        except Exception:  # noqa: BLE001
            self._folder_abs = False
        if base.exists():
            self._add_dirs(folders, base, base, 0)
        else:
            miss = QTreeWidgetItem([f"{base.name}/ не найдена"])
            miss.setFlags(Qt.ItemIsEnabled)
            folders.addChild(miss)

        presets = QTreeWidgetItem(["ПОДБОРКИ"])
        presets.setFlags(Qt.ItemIsEnabled)
        self.tree.addTopLevelItem(presets)
        items = [
            ("Все треки", ("kind", 1)),
            ("Танцпол", ("kind", 0)),
            ("Вставки", ("kind", 2)),
            ("Фон", ("kind", 3)),
            ("Без сетки", ("kind", 4)),
            ("BPM 110–120", ("bpm", 110, 120)),
            ("BPM 120–126", ("bpm", 120, 126)),
            ("BPM 126–132", ("bpm", 126, 132)),
            ("BPM 132+", ("bpm", 132, 999)),
        ]
        for label, data in items:
            it = QTreeWidgetItem([label])
            it.setData(0, Qt.UserRole, data)
            presets.addChild(it)
        folders.setExpanded(True)
        presets.setExpanded(True)
        self._playlists = QTreeWidgetItem(["МОИ ПЛЕЙЛИСТЫ"])
        self._playlists.setFlags(Qt.ItemIsEnabled)
        self.tree.addTopLevelItem(self._playlists)
        self._playlists.setExpanded(True)
        self.refresh_playlists()

    def refresh_playlists(self) -> None:
        if not hasattr(self, "_playlists"):
            return
        self._playlists.takeChildren()
        try:
            names = dbmod.list_playlists(dbmod.connect(APP_DB))
        except Exception:
            names = []
        if not names:
            hint = QTreeWidgetItem(["пока пусто — правый клик по треку"])
            hint.setFlags(Qt.ItemIsEnabled)
            self._playlists.addChild(hint)
            return
        for name in names:
            try:
                n = len(dbmod.playlist_ids(dbmod.connect(APP_DB), name))
            except Exception:
                n = 0
            it = QTreeWidgetItem([f"{name}  ({n})"])
            it.setData(0, Qt.UserRole, ("playlist", name))
            it.setToolTip(0, name)
            self._playlists.addChild(it)

    def _add_dirs(self, parent, base, path, depth: int) -> None:
        if depth >= 2:
            return
        try:
            dirs = sorted(p for p in path.iterdir() if p.is_dir())
        except OSError:
            return
        for p in dirs[:60]:
            try:
                rel = p.relative_to(base).as_posix()
            except ValueError:
                continue
            val = p.as_posix() if self._folder_abs else rel
            it = QTreeWidgetItem([p.name])
            it.setData(0, Qt.UserRole, ("folder", val))
            it.setToolTip(0, val)
            parent.addChild(it)
            self._add_dirs(it, base, p, depth + 1)

    def _clicked(self, item: QTreeWidgetItem, _col: int) -> None:
        data = item.data(0, Qt.UserRole)
        if not data:
            return
        if data[0] == "folder":
            self.library.set_folder(data[1])
        elif data[0] == "kind":
            self.library.set_kind(int(data[1]))
        elif data[0] == "bpm":
            self.library.set_bpm(float(data[1]), float(data[2]))
        elif data[0] == "playlist" and self.on_playlist is not None:
            self.on_playlist(data[1])

    def _sync_info(self) -> None:
        row = self.library.table.currentRow()
        item = self.library.table.item(row, 1) if row >= 0 else None
        rec = item.data(Qt.UserRole) if item is not None else None
        self.info.set_track(rec)


class QueueList(QListWidget):
    """Список очереди: перетаскивание на дек, из библиотеки и внутри очереди."""

    track_dropped = Signal(object, int)
    reorder = Signal(int, int)

    def __init__(self):
        super().__init__()
        self.setDragEnabled(True)
        self.setAcceptDrops(True)
        self.setDropIndicatorShown(True)
        self.setDragDropMode(QAbstractItemView.DragDrop)
        self.setDefaultDropAction(Qt.CopyAction)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.setTextElideMode(Qt.ElideRight)

    def dragEnterEvent(self, e):  # noqa: N802
        if e.mimeData().hasFormat("application/x-autodj-track"):
            e.acceptProposedAction()
        else:
            super().dragEnterEvent(e)

    def dragMoveEvent(self, e):  # noqa: N802
        if e.mimeData().hasFormat("application/x-autodj-track"):
            e.acceptProposedAction()
        else:
            super().dragMoveEvent(e)

    def dropEvent(self, e):  # noqa: N802
        md = e.mimeData()
        if not md.hasFormat("application/x-autodj-track"):
            super().dropEvent(e)
            return
        pos = e.position().toPoint()
        idx = self.indexAt(pos)
        target = idx.row() if idx.isValid() else self.count()
        if e.source() is self:
            src = self.currentRow()
            if src >= 0:
                if src < target:
                    target -= 1
                if target != src:
                    self.reorder.emit(src, target)
        else:
            try:
                row = json.loads(bytes(md.data("application/x-autodj-track"))
                                 .decode("utf-8"))
            except Exception:
                return
            self.track_dropped.emit(row, target)
        e.acceptProposedAction()

    @staticmethod
    def full_row(track: dict) -> dict:
        tid = (track or {}).get("id")
        if tid is None:
            return track or {}
        try:
            conn = dbmod.connect(APP_DB)
            r = conn.execute("SELECT * FROM tracks WHERE id = ?", (tid,)).fetchone()
            if r:
                return dict(r)
        except Exception:
            pass
        return track or {}

    def mimeData(self, items):  # noqa: N802
        md = QMimeData()
        if items:
            row = self.full_row(items[0].data(Qt.UserRole) or {})
            if row.get("path"):
                md.setData("application/x-autodj-track",
                           json.dumps(row, ensure_ascii=False).encode("utf-8"))
        return md


class Queue(QWidget):
    play_requested = Signal(int)
    plan_requested = Signal(int)
    template_requested = Signal(str, int)
    vibe_requested = Signal(int)
    lyrics_requested = Signal(dict)
    next_requested = Signal()
    save_requested = Signal(str)
    load_requested = Signal(str)
    deck_requested = Signal(dict, str)
    remove_requested = Signal(int)
    move_requested = Signal(int, int)
    insert_requested = Signal(dict, int)
    reorder_requested = Signal(int, int)

    def __init__(self):
        super().__init__()
        self.setObjectName("panel")
        self.setAttribute(Qt.WA_StyledBackground, True)
        self.tracks: list[dict] = []
        self.setMinimumHeight(260)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(10, 10, 10, 10)
        lay.setSpacing(6)

        head = QHBoxLayout()
        lab = QLabel("очередь")
        lab.setObjectName("knob")
        self.compat_lbl = QLabel("")
        self.compat_lbl.setObjectName("dim")
        self.target = QLabel("—")
        self.target.setObjectName("dim")
        head.addWidget(lab, 1)
        head.addWidget(self.compat_lbl)
        head.addWidget(self.target)
        lay.addLayout(head)

        trow = QHBoxLayout()
        tlab = QLabel("шаблон")
        tlab.setObjectName("dim")
        self.template = QComboBox()
        self.template.addItem("Авто (как раньше)", "")
        try:
            from ..set_templates import template_list

            for key, name, desc in template_list():
                self.template.addItem(name, key)
                self.template.setItemData(self.template.count() - 1, desc,
                                          Qt.ToolTipRole)
        except Exception:  # noqa: BLE001
            pass
        trow.addWidget(tlab)
        trow.addWidget(self.template, 1)
        lay.addLayout(trow)
        row = QHBoxLayout()
        self.count = QSpinBox()
        self.count.setRange(2, 40)
        self.count.setValue(8)
        bplan = QPushButton("Собрать")
        bplan.clicked.connect(lambda *_: self._emit_plan())
        row.addWidget(QLabel("треков"))
        row.addWidget(self.count, 1)
        row.addWidget(bplan)
        lay.addLayout(row)
        bvibe = QPushButton("✨ Собрать по описанию…")
        bvibe.setToolTip(
            "Опиши мероприятие своими словами: локальная LLM (9B/4B, без "
            "LM Studio) поймёт суть, CLAP сопоставит звучание треков, "
            "планировщик соберёт совместимые переходы")
        bvibe.clicked.connect(
            lambda *_: self.vibe_requested.emit(self.count.value()))
        lay.addWidget(bvibe)

        prow = QHBoxLayout()
        self.pname = QLineEdit()
        self.pname.setPlaceholderText("имя плейлиста")
        bsave = QPushButton("💾")
        bsave.setFixedWidth(32)
        bsave.setToolTip("сохранить очередь как плейлист")
        bsave.clicked.connect(lambda *_: self._save_pl())
        self.plist = QComboBox()
        self.plist.setToolTip("загрузить сохранённый плейлист")
        bload = QPushButton("↧")
        bload.setFixedWidth(32)
        bload.setToolTip("загрузить выбранный плейлист")
        bload.clicked.connect(lambda *_: self._load_pl())
        prow.addWidget(self.pname, 1)
        prow.addWidget(bsave)
        prow.addWidget(self.plist, 1)
        prow.addWidget(bload)
        lay.addLayout(prow)

        self.list = QueueList()
        self.list.itemDoubleClicked.connect(
            lambda it: self.play_requested.emit(self.list.row(it))
        )
        self.list.track_dropped.connect(self.insert_requested.emit)
        self.list.reorder.connect(self.reorder_requested.emit)
        self.list.setContextMenuPolicy(Qt.CustomContextMenu)
        self.list.customContextMenuRequested.connect(self._context)
        lay.addWidget(self.list, 1)

        row2 = QHBoxLayout()
        bplay = QPushButton("▶ играть")
        bplay.clicked.connect(lambda *_: self._play_selected())
        bnext = QPushButton("дальше")
        bnext.clicked.connect(lambda *_: self.next_requested.emit())
        row2.addWidget(bplay)
        row2.addWidget(bnext)
        lay.addLayout(row2)

    def _emit_plan(self):
        key = str(self.template.currentData() or "")
        if key:
            self.template_requested.emit(key, int(self.count.value()))
        else:
            self.plan_requested.emit(int(self.count.value()))

    def _play_selected(self):
        self.play_requested.emit(max(0, self.list.currentRow()))

    def _context(self, pos):
        it = self.list.itemAt(pos)
        if it is None:
            return
        t = it.data(Qt.UserRole) or {}
        row = QueueList.full_row(t)
        if not row.get("path"):
            return
        menu = QMenu(self)
        act_lyrics = menu.addAction("Текст и о чём песня…")
        menu.addSeparator()
        act_a = menu.addAction("В дек A")
        act_b = menu.addAction("В дек B")
        menu.addSeparator()
        act_up = menu.addAction("Выше")
        act_up.setEnabled(it is not None and self.list.row(it) > 0)
        act_down = menu.addAction("Ниже")
        act_down.setEnabled(it is not None and self.list.row(it) < self.list.count() - 1)
        act_remove = menu.addAction("Убрать из очереди")
        chosen = menu.exec(self.list.mapToGlobal(pos))
        idx = self.list.row(it) if it is not None else -1
        if chosen is act_lyrics:
            self.lyrics_requested.emit(row)
        elif chosen is act_a:
            self.deck_requested.emit(row, "A")
        elif chosen is act_b:
            self.deck_requested.emit(row, "B")
        elif chosen is act_up and idx > 0:
            self.move_requested.emit(idx, -1)
        elif chosen is act_down and idx >= 0:
            self.move_requested.emit(idx, 1)
        elif chosen is act_remove and idx >= 0:
            self.remove_requested.emit(idx)

    def set_plan(self, target: float, tracks: list):
        self.tracks = tracks
        self.target.setText(f"{target:.1f} BPM")
        self.list.clear()
        prev = None
        levels = {"green": 0, "yellow": 0, "red": 0}
        for i, t in enumerate(tracks, 1):
            ph = f"[{t['phase']}] " if t.get("phase") else ""
            item = QListWidgetItem(
                f"{i}. {ph}{t['name']}\n   {fmt_bpm(t.get('bpm'))} BPM · {t.get('camelot') or '—'}"
            )
            item.setData(Qt.UserRole, t)
            color = "#6B7280"
            if prev is not None:
                c = compat.transition_compat(prev, t)
                level = c["level"]
                levels[level] += 1
                color = compat.compat_color(level)
                item.setToolTip(
                    f"{c['label']} ({c['score']:.2f})\n"
                    + "\n".join(c["reasons"]))
            else:
                item.setToolTip("начало сета")
            item.setIcon(self._dot(color))
            self.list.addItem(item)
            prev = t
        total = sum(levels.values())
        if total:
            self.compat_lbl.setText(
                f"✓{levels['green']} ~{levels['yellow']} ✕{levels['red']}")
            self.compat_lbl.setToolTip(
                "совместимость стыков: "
                f"{levels['green'] * 100 // total}% зелёных, "
                f"{levels['yellow'] * 100 // total}% жёлтых, "
                f"{levels['red'] * 100 // total}% красных "
                f"({total} перех.)")
        else:
            self.compat_lbl.setText("")
            self.compat_lbl.setToolTip("")

    @staticmethod
    def _dot(color: str) -> QIcon:
        pm = QPixmap(10, 10)
        pm.fill(Qt.transparent)
        p = QPainter(pm)
        p.setRenderHint(QPainter.Antialiasing, True)
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(color))
        p.drawEllipse(1, 1, 8, 8)
        p.end()
        return QIcon(pm)

    def mark(self, idx: int):
        self.list.setCurrentRow(idx)

    def _save_pl(self):
        name = self.pname.text().strip()
        if name:
            self.save_requested.emit(name)

    def _load_pl(self):
        name = self.plist.currentText()
        if name:
            self.load_requested.emit(name)

    def refresh_playlists(self, names: list):
        cur = self.plist.currentText()
        self.plist.clear()
        self.plist.addItems(names)
        if cur:
            i = self.plist.findText(cur)
            if i >= 0:
                self.plist.setCurrentIndex(i)


APP_DB = "library.db"
CONFIG_PATH = app_dir() / "app.json"
SESSION_PATH = app_dir() / "session.json"


def _load_cfg() -> dict:
    try:
        return json.loads(CONFIG_PATH.read_text(encoding="utf-8-sig"))
    except Exception:
        return {}


def _save_cfg(cfg: dict) -> None:
    try:
        CONFIG_PATH.write_text(json.dumps(cfg, ensure_ascii=False, indent=2),
                               encoding="utf-8")
    except Exception:
        pass


class SettingsDialog(QDialog):
    def __init__(self, cfg: dict, parent=None, actual: str | None = None):
        super().__init__(parent)
        self.setWindowTitle("Настройки")
        self.cfg = dict(cfg)
        form = QFormLayout(self)

        if actual:
            lab = QLabel(actual)
            lab.setObjectName("dim")
            lab.setWordWrap(True)
            form.addRow("сейчас", lab)

        self.dev = QComboBox()
        self.dev.addItem("авто: лучшее качество (WASAPI)", None)
        try:
            import sounddevice as sd

            apis = sd.query_hostapis()
            for i, d in enumerate(sd.query_devices()):
                if d["max_output_channels"] > 0:
                    host = str(apis[d["hostapi"]]["name"])
                    sr = int(round(float(d.get("default_samplerate") or 0)))
                    self.dev.addItem(
                        f"{i}: {d['name'][:38]} · {host} · {sr} Гц", i)
        except Exception:
            pass
        cur = self.cfg.get("device")
        if cur is not None:
            idx = self.dev.findData(cur)
            if idx >= 0:
                self.dev.setCurrentIndex(idx)
        form.addRow("выход звука", self.dev)

        self.excl = QCheckBox("эксклюзивный WASAPI (лучшее качество, другие звуки могут пропасть)")
        self.excl.setChecked(bool(self.cfg.get("exclusive", False)))
        self.excl.setToolTip("монопольный доступ к устройству: без микшера Windows, "
                             "максимальное качество; включайте, если не нужны "
                             "одновременные звуки из браузера/плеера")
        form.addRow("", self.excl)

        self.buf = QComboBox()
        self.buf.addItem("1024 (низкая задержка)", 1024)
        self.buf.addItem("2048 (рекомендуется для USB)", 2048)
        self.buf.addItem("4096 (стабильность)", 4096)
        cur_block = int(self.cfg.get("blocksize", 2048))
        idx = self.buf.findData(cur_block)
        if idx >= 0:
            self.buf.setCurrentIndex(idx)
        self.buf.setToolTip("размер аудио-буфера в сэмплах; больше = стабильнее, "
                            "но выше задержка; для USB-карт (Behringer) ставьте 2048–4096")
        form.addRow("буфер", self.buf)

        self.micin = QComboBox()
        self.micin.addItem("нет", None)
        try:
            import sounddevice as sd

            for i, d in enumerate(sd.query_devices()):
                if d["max_input_channels"] > 0:
                    self.micin.addItem(f"{i}: {d['name'][:46]}", i)
        except Exception:
            pass
        curm = self.cfg.get("mic_device")
        if curm is not None:
            im = self.micin.findData(curm)
            if im >= 0:
                self.micin.setCurrentIndex(im)
        form.addRow("вход микрофона", self.micin)

        self.bars = QSpinBox()
        self.bars.setRange(2, 32)
        self.bars.setValue(int(self.cfg.get("xfade_bars", 8)))
        form.addRow("переход, тактов", self.bars)

        self.port = QLineEdit(str(self.cfg.get("dmx_port", "")))
        self.port.setPlaceholderText("COM3 (пусто — без DMX)")
        form.addRow("DMX порт", self.port)

        self.autolib_home = QCheckBox(
            "Авто-библиотека: режим «для дома» (можно любые CC/PD, включая NC/ND)")
        self.autolib_home.setChecked(bool(self.cfg.get("autolib_home_mode", True)))
        self.autolib_home.setToolTip(
            "Включено — для дома разрешены все явные лицензии Creative Commons "
            "и Public Domain (включая NC/ND).\nВыключено — для мероприятий: "
            "только коммерчески разрешённые (PD, CC0, CC-BY, CC-BY-SA; NC и ND "
            "исключаются).")
        form.addRow("авто-библиотека", self.autolib_home)
        self.autolib_dir = QLineEdit(
            str(self.cfg.get("autolib_dir") or "D:/AutoDJMusic"))
        self.autolib_dir.setToolTip(
            "Куда качать авто-библиотеку (подключается junction'ом music/_auto)")
        form.addRow("папка на D:", self.autolib_dir)
        self.jamendo = QLineEdit(str(self.cfg.get("jamendo_client_id", "")))
        self.jamendo.setPlaceholderText(
            "client_id с devportal.jamendo.com (для Jamendo)")
        form.addRow("Jamendo client_id", self.jamendo)

        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        form.addRow(bb)

    def result_cfg(self) -> dict:
        cfg = dict(self.cfg)
        cfg["device"] = self.dev.currentData()
        cfg["device_name"] = ""
        try:
            import sounddevice as sd

            idx = self.dev.currentData()
            if idx is not None:
                cfg["device_name"] = str(sd.query_devices(int(idx)).get("name")
                                         or "")
        except Exception:  # noqa: BLE001
            pass
        cfg["exclusive"] = bool(self.excl.isChecked())
        cfg["blocksize"] = self.buf.currentData()
        cfg["mic_device"] = self.micin.currentData()
        cfg["xfade_bars"] = self.bars.value()
        cfg["dmx_port"] = self.port.text().strip()
        cfg["autolib_home_mode"] = bool(self.autolib_home.isChecked())
        cfg["autolib_dir"] = self.autolib_dir.text().strip() or "D:/AutoDJMusic"
        cfg["jamendo_client_id"] = self.jamendo.text().strip()
        return cfg


class VibeDialog(QDialog):
    """Диалог «Собрать по описанию»: LLM понимает суть, CLAP — звучание."""

    EXAMPLES = [
        ("корпоратив", "корпоратив 40+, 22:00–02:00, начать спокойно, "
                       "к 23:30 танцпол, без тяжёлого рэпа, побольше "
                       "русской попсы и диско"),
        ("тёплый вечер", "хочется чего-то тёплого и душевного, как в старых "
                         "добрых фильмах, чтобы под конец все обнялись и "
                         "танцевали медляк"),
        ("тёмное техно", "дикая энергетика, тёмное техно для большого клуба, "
                         "без вокала, чтобы басы пробивали грудь"),
    ]

    def __init__(self, parent=None, default_count: int = 8):
        super().__init__(parent)
        self.setWindowTitle("Сет по описанию")
        self.resize(640, 430)
        self.result_text = ""
        self.result_n = 0
        lay = QVBoxLayout(self)
        hint = QLabel(
            "Опиши мероприятие и настроение своими словами — как рассказал бы "
            "DJ. Локальная LLM (9B/4B) поймёт суть, CLAP сопоставит её со "
            "звучанием треков, планировщик соберёт совместимые переходы.")
        hint.setWordWrap(True)
        hint.setObjectName("dim")
        lay.addWidget(hint)
        self.text = QPlainTextEdit()
        self.text.setPlaceholderText("например: " + self.EXAMPLES[0][1])
        lay.addWidget(self.text, 1)
        exrow = QHBoxLayout()
        exrow.addWidget(QLabel("примеры:"))
        for label, sample in self.EXAMPLES:
            b = QPushButton(label)
            b.setToolTip(sample)
            b.clicked.connect(
                lambda *_, s=sample: self.text.setPlainText(s))
            exrow.addWidget(b)
        exrow.addStretch(1)
        lay.addLayout(exrow)
        crow = QHBoxLayout()
        self.autoc = QCheckBox("треков: авто (по длительности из описания)")
        self.autoc.setChecked(True)
        self.count = QSpinBox()
        self.count.setRange(2, 40)
        self.count.setValue(max(2, min(40, int(default_count or 8))))
        self.count.setEnabled(False)
        self.autoc.toggled.connect(lambda on: self.count.setEnabled(not on))
        crow.addWidget(self.autoc)
        crow.addWidget(self.count)
        crow.addStretch(1)
        lay.addLayout(crow)
        note = QLabel(
            "Локальный Director: Qwen3.5-9B (наш llama-server, без LM Studio), "
            "фолбэк — Qwen3-4B+LoRA в процессе; CLAP и bge-m3 уже локально.")
        note.setObjectName("dim")
        note.setWordWrap(True)
        lay.addWidget(note)
        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        bb.button(QDialogButtonBox.Ok).setText("Собрать")
        bb.button(QDialogButtonBox.Cancel).setText("Отмена")
        bb.accepted.connect(self._ok)
        bb.rejected.connect(self.reject)
        lay.addWidget(bb)

    def _ok(self):
        t = self.text.toPlainText().strip()
        if not t:
            QMessageBox.warning(self, "Сет по описанию",
                                "Опиши мероприятие или желаемый вайб")
            return
        self.result_text = t
        self.result_n = 0 if self.autoc.isChecked() else int(self.count.value())
        self.accept()


class AutoLibDialog(QDialog):
    """Авто-библиотека: сначала «Найти» → список с галочками → скачать выбранные."""

    search_done = Signal(object)

    def __init__(self, parent=None, cfg: dict | None = None,
                 db_path: str = "library.db"):
        super().__init__(parent)
        self.cfg = dict(cfg or {})
        self.db_path = str(db_path)
        self._cands: list[dict] = []
        self._searching = False
        self.setWindowTitle("Авто-библиотека — поиск и выбор треков")
        self.resize(880, 620)
        lay = QVBoxLayout(self)
        home = bool(self.cfg.get("autolib_home_mode", True))
        adir = str(self.cfg.get("autolib_dir") or "D:/AutoDJMusic")
        jam = str(self.cfg.get("jamendo_client_id") or "").strip()
        mode = ("для дома — разрешены любые явные CC/PD (включая NC/ND)"
                if home else
                "для мероприятий — только коммерчески разрешённые "
                "(PD, CC0, CC-BY, CC-BY-SA; без NC/ND)")
        lbl = QLabel(
            f"Режим лицензий: {mode}. Папка: {adir} (junction music/_auto). "
            "Переключается в Настройках.")
        lbl.setWordWrap(True)
        lbl.setObjectName("dim")
        lay.addWidget(lbl)

        row = QHBoxLayout()
        self.source = QComboBox()
        self.source.addItem("Internet Archive — русская музыка (без ключа)",
                            "internet_archive")
        self.source.addItem("Jamendo — русскоязычные треки (нужен client_id)",
                            "jamendo")
        if not jam:
            self.source.setItemData(
                1, "client_id не указан в Настройках (Jamendo → devportal)",
                Qt.ToolTipRole)
        self.query = QLineEdit()
        self.query.setPlaceholderText(
            "уточнить: russian pop, disco, rock, folk… (пусто — популярное)")
        self.limit = QSpinBox()
        self.limit.setRange(5, 200)
        self.limit.setValue(30)
        self.limit.setPrefix("найти: ")
        self.limit.setToolTip("Сколько кандидатов запросить у источника "
                              "(скачаются только отмеченные)")
        self.bfind = QPushButton("Найти")
        self.bfind.setFixedWidth(78)
        self.bfind.clicked.connect(self._start_search)
        self.query.returnPressed.connect(self._start_search)
        row.addWidget(self.source, 2)
        row.addWidget(self.query, 2)
        row.addWidget(self.limit)
        row.addWidget(self.bfind)
        lay.addLayout(row)

        self.status = QLabel("Нажми «Найти» — покажу список треков с "
                             "лицензиями, дальше отметишь нужные.")
        self.status.setWordWrap(True)
        self.status.setObjectName("dim")
        lay.addWidget(self.status)
        from .activity import ActivityBar

        self.activity = ActivityBar(self, cancellable=False)
        lay.addWidget(self.activity)

        self.list = QListWidget()
        self.list.setAlternatingRowColors(True)
        self.list.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.list.itemChanged.connect(lambda *_: self._update_selection())
        lay.addWidget(self.list, 1)

        srow = QHBoxLayout()
        ball = QPushButton("✓ Все")
        ball.clicked.connect(lambda *_: self._set_all(Qt.Checked))
        bnone = QPushButton("✗ Снять все")
        bnone.clicked.connect(lambda *_: self._set_all(Qt.Unchecked))
        self.sel_lbl = QLabel("выбрано 0")
        self.sel_lbl.setObjectName("dim")
        srow.addWidget(ball)
        srow.addWidget(bnone)
        srow.addWidget(self.sel_lbl, 1)
        lay.addLayout(srow)

        note = QLabel(
            "Скачиваются только отмеченные треки с явной лицензией CC/PD "
            "(Jamendo — при audiodownload_allowed=true). Автор, лицензия и "
            "ссылка сохраняются в БД и в .json рядом с файлом; новые треки "
            "анализируются в фоне и появляются в библиотеке. Jamendo требует "
            "бесплатный client_id в Настройках.")
        note.setWordWrap(True)
        note.setObjectName("dim")
        lay.addWidget(note)

        self.bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        self.ok_btn = self.bb.button(QDialogButtonBox.Ok)
        self.ok_btn.setText("Скачать выбранные")
        self.ok_btn.setEnabled(False)
        self.bb.button(QDialogButtonBox.Cancel).setText("Закрыть")
        self.ok_btn.clicked.connect(self._accept_clicked)
        self.bb.rejected.connect(self.reject)
        lay.addWidget(self.bb)
        self.search_done.connect(self._on_search_done)

    def _start_search(self):
        if self._searching:
            return
        self._searching = True
        self._cands = []
        self.list.clear()
        self.bfind.setEnabled(False)
        self.ok_btn.setEnabled(False)
        self.sel_lbl.setText("выбрано 0")
        source = str(self.source.currentData())
        query = self.query.text().strip()
        limit = int(self.limit.value())
        self.status.setText("ищу треки у источника…")
        self.activity.begin("search", f"Ищу треки: {source}…", None,
                            cancellable=False)
        self.bb.button(QDialogButtonBox.Cancel).setEnabled(False)
        import threading

        threading.Thread(target=self._search_worker,
                         args=(source, query, limit), daemon=True).start()

    def _search_worker(self, source: str, query: str, limit: int):
        try:
            from ..autolib import AutoLibrary

            mgr = AutoLibrary(
                db_path=self.db_path,
                autolib_dir=self.cfg.get("autolib_dir") or "D:/AutoDJMusic",
                home_mode=bool(self.cfg.get("autolib_home_mode", True)),
                jamendo_client_id=str(self.cfg.get("jamendo_client_id") or ""))
            cands = mgr.search(source, query, limit)
            self.search_done.emit({"ok": True, "cands": cands})
        except Exception as e:  # noqa: BLE001
            self.search_done.emit({"ok": False, "error": str(e)})

    def _on_search_done(self, payload):
        self._searching = False
        self.bfind.setEnabled(True)
        try:
            self.bb.button(QDialogButtonBox.Cancel).setEnabled(True)
        except Exception:  # noqa: BLE001
            pass
        if not payload or not payload.get("ok"):
            err = (payload or {}).get("error") or "ошибка поиска"
            self.status.setText(f"поиск не удался: {err}")
            self.activity.end("search", False, f"Поиск не удался: {err}")
            self._update_selection()
            return
        self.activity.end("search", True, "Поиск завершён")
        cands = list(payload.get("cands") or [])
        self._cands = cands
        self.list.blockSignals(True)
        self.list.clear()
        for c in cands:
            dur = c.get("duration") or 0
            try:
                dur_s = (f"{int(float(dur)) // 60}:{int(float(dur)) % 60:02d}"
                         if float(dur) > 0 else "—")
            except (TypeError, ValueError):
                dur_s = "—"
            tags = c.get("tags") or []
            tag_s = (" · " + ", ".join(str(t) for t in tags[:5])) if tags else ""
            it = QListWidgetItem(
                f"{c.get('artist') or 'Unknown'} — {c.get('title') or 'track'}\n"
                f"   {c.get('license') or '?'} · {dur_s} · "
                f"{c.get('source') or ''}{tag_s}")
            it.setFlags(it.flags() | Qt.ItemIsUserCheckable
                        | Qt.ItemIsSelectable | Qt.ItemIsEnabled)
            it.setCheckState(Qt.Checked)
            it.setData(Qt.UserRole, c)
            it.setToolTip(
                f"Лицензия: {c.get('license') or '?'}\n"
                f"{c.get('license_url') or ''}\n"
                f"Страница: {c.get('source_url') or ''}\n"
                f"Файл: {c.get('download_url') or ''}")
            self.list.addItem(it)
        self.list.blockSignals(False)
        if cands:
            self.status.setText(
                f"найдено {len(cands)}. Сними галочки с ненужных (или нажми "
                "«Снять все» и отметь нужные), затем «Скачать выбранные».")
        else:
            self.status.setText(
                "ничего не найдено — измени запрос, лимит или источник")
        self._update_selection()

    def _set_all(self, state):
        self.list.blockSignals(True)
        for i in range(self.list.count()):
            self.list.item(i).setCheckState(state)
        self.list.blockSignals(False)
        self._update_selection()

    def _selected(self) -> list[dict]:
        out = []
        for i in range(self.list.count()):
            it = self.list.item(i)
            if it.checkState() == Qt.Checked:
                c = it.data(Qt.UserRole)
                if isinstance(c, dict):
                    out.append(c)
        return out

    def _update_selection(self):
        n = len(self._selected())
        total = len(self._cands)
        self.sel_lbl.setText(f"выбрано {n} из {total}")
        self.ok_btn.setEnabled(bool(n) and not self._searching)
        self.ok_btn.setText(f"Скачать выбранные ({n})" if n
                            else "Скачать выбранные")

    def _accept_clicked(self):
        if not self._selected():
            QMessageBox.warning(self, "Авто-библиотека",
                                "Отметь хотя бы один трек для скачивания")
            return
        self.accept()

    def result_data(self) -> dict:
        return {"candidates": self._selected(),
                "source": str(self.source.currentData()),
                "query": self.query.text().strip()}


class LyricsDialog(QDialog):
    """Текст песни и краткое описание смысла."""

    def __init__(self, row: dict, data: dict | None, parent=None):
        super().__init__(parent)
        row = row or {}
        self.setWindowTitle("Текст и о чём песня")
        self.resize(740, 660)
        lay = QVBoxLayout(self)
        title = QLabel(pretty_name(str(row.get("path") or "трек")))
        title.setWordWrap(True)
        try:
            title.setStyleSheet("font-size: 15px; font-weight: 600;")
        except Exception:  # noqa: BLE001
            pass
        lay.addWidget(title)
        sub = QLabel(f"{fmt_bpm(row.get('bpm'))} BPM · "
                     f"{row.get('camelot') or '—'}")
        sub.setObjectName("dim")
        lay.addWidget(sub)
        if not data:
            msg = QLabel(
                "Текст этой песни ещё не распознан. Он появится после "
                "обработки библиотеки (tools\\build_lyrics.py) или "
                "автоматически для новых треков.")
            msg.setWordWrap(True)
            lay.addWidget(msg)
        else:
            summary = str(data.get("summary_ru") or "").strip()
            plain = str(data.get("plain") or "").strip()
            if not summary:
                summary = ("Описание ещё не готово." if plain else
                           "Текст не распознан — вероятно, инструментальная "
                           "композиция.")
            head = QLabel("О чём песня")
            head.setObjectName("dim")
            lay.addWidget(head)
            sl = QLabel(summary)
            sl.setWordWrap(True)
            sl.setTextInteractionFlags(Qt.TextSelectableByMouse)
            lay.addWidget(sl)
            themes = data.get("themes") or []
            if themes:
                tl = QLabel("Темы: " + ", ".join(str(x) for x in themes))
                tl.setWordWrap(True)
                tl.setObjectName("dim")
                lay.addWidget(tl)
            meta = QLabel(
                f"язык: {data.get('lang') or '—'} · уверенность "
                f"{float(data.get('confidence') or 0.0):.2f} · строк: "
                f"{len(data.get('lines') or [])} · обновлено: "
                f"{data.get('updated_at') or '—'}")
            meta.setObjectName("dim")
            meta.setWordWrap(True)
            lay.addWidget(meta)
            txt = QPlainTextEdit()
            txt.setReadOnly(True)
            txt.setPlainText(plain or "—")
            lay.addWidget(txt, 1)
        bb = QDialogButtonBox(QDialogButtonBox.Close)
        bb.button(QDialogButtonBox.Close).setText("Закрыть")
        bb.rejected.connect(self.reject)
        lay.addWidget(bb)


class MainWindow(QMainWindow):
    preload_done = Signal(int, object)
    manual_load_done = Signal(int, object)
    scan_progress = Signal(int, int, str)
    scan_done = Signal(int, int)
    preview_done = Signal(str)
    pair_plan_ready = Signal(object, object)
    vibe_plan_ready = Signal(object)
    autolib_progress = Signal(str)
    autolib_done = Signal(object)
    director_result = Signal(str, object)
    director_progress = Signal(str, str, float)
    extend_ready = Signal(object)
    alt_next_ready = Signal(object)
    preview_state = Signal(bool, str)

    def __init__(self):
        super().__init__()
        self.setWindowTitle(f"autodj {__version__}")
        self.resize(1400, 860)
        self.setMinimumSize(1024, 640)
        self.setAcceptDrops(True)
        self.cfg = _load_cfg()
        self.out_device, out_sr = pick_output_device(self.cfg.get("device"), str(self.cfg.get("device_name") or ""))
        out_block = max(1024, int(self.cfg.get("blocksize", 2048)))
        self.mixer = Mixer(sr=out_sr, blocksize=out_block)
        self.out_sr = out_sr
        self.out_block = out_block
        g = self.cfg.get("geometry")
        if g:
            try:
                self.restoreGeometry(QByteArray.fromBase64(g.encode("ascii")))
            except Exception:
                pass
        try:
            scr = QApplication.primaryScreen().availableGeometry()
            if self.width() > scr.width() or self.height() > scr.height():
                self.resize(min(self.width(), int(scr.width() * 0.94)),
                            min(self.height(), int(scr.height() * 0.94)))
            fg = self.frameGeometry()
            if not scr.contains(fg.center()):
                self.move(scr.center() - fg.center() + fg.topLeft())
        except Exception:
            pass
        self.xfade_bars = int(self.cfg.get("xfade_bars", 8))
        self.mixer.master_bpm = 121.0
        self.active = "A"
        self.showctl = ShowController()
        self.showctl.start()
        self._cues: dict = {}
        self._last_cue = None
        self._beat = -1
        self._light_active_key = None
        self._light_was_sim = False
        self._light_driver_prev = False

        root = QWidget()
        root.setObjectName("Root")
        root.setAttribute(Qt.WA_StyledBackground, True)
        self.setCentralWidget(root)
        lay = QVBoxLayout(root)
        lay.setContentsMargins(10, 10, 10, 10)
        lay.setSpacing(8)

        head = QHBoxLayout()
        title = QLabel(f"autodj {__version__}")
        title.setObjectName("tag")
        title.setToolTip("Space — play/pause · Q/P — деки A/B · S — sync · "
                         "C — cue · R — запись · 1–8 — сэмплер")
        self.bpm = QLineEdit("121")
        self.bpm.setFixedWidth(60)
        self.bpm.editingFinished.connect(self._set_bpm)
        self.bactive = QPushButton("Загрузка: A")
        self.bactive.clicked.connect(lambda *_: self._toggle_active())
        self.bplan = QPushButton("Собрать сет")
        self.bplan.clicked.connect(lambda *_: self._plan(8))
        self.bdirector = QPushButton("🎛 Director")
        self.bdirector.setToolTip(
            "ML-дирижёр вечера: понимает описание и время, ведёт фазы, "
            "энергию и смысл, общается в чате, учится на твоих оценках")
        self.bdirector.clicked.connect(lambda *_: self._open_director_window())
        self.bsimple = QPushButton("Режим: Автопилот")
        self.bsimple.setCheckable(True)
        self.bsimple.setChecked(bool(self.cfg.get("simple", True)))
        self.bsimple.setToolTip("Автопилот — минимум кнопок; DJ-пульт — EQ, эффекты, сэмплер")
        self.bsimple.toggled.connect(self._set_simple)
        self.bsampler = QPushButton("Сэмплер")
        self.bsampler.setCheckable(True)
        self.bsampler.setToolTip("отдельное окно сэмплера")
        self.bsampler.toggled.connect(self._toggle_sampler)
        self.blight = QPushButton("Свет")
        self.blight.setToolTip("окно света (DMX)")
        self.blight.clicked.connect(lambda *_: self._toggle_light())
        self.bauto = QPushButton("AUTO")
        self.bauto.setCheckable(True)
        self.bauto.setToolTip("авто-переход на следующий трек очереди")
        self.bauto.toggled.connect(self._set_auto)
        self.binf = QPushButton("∞ библиотека")
        self.binf.setCheckable(True)
        self.binf.setChecked(True)
        self.binf.setToolTip("когда очередь кончится, подбирать следующие треки из библиотеки")
        self.brec = QPushButton("REC")
        self.brec.setToolTip("записать сет в WAV")
        self.brec.clicked.connect(lambda *_: self._toggle_record())
        self.bset = QPushButton("⚙")
        self.bset.setToolTip("настройки: звук, переход, DMX")
        self.bset.clicked.connect(lambda *_: self._settings())
        head.addWidget(title)
        head.addSpacing(10)
        head.addWidget(QLabel("мастер BPM"))
        head.addWidget(self.bpm)
        head.addStretch(1)
        head.addWidget(self.bsimple)
        head.addWidget(self.bactive)
        head.addWidget(self.bdirector)
        head.addWidget(self.bplan)
        head.addWidget(self.bsampler)
        head.addWidget(self.blight)
        head.addWidget(self.bauto)
        head.addWidget(self.binf)
        head.addWidget(self.brec)
        head.addWidget(self.bset)
        head.setContentsMargins(10, 6, 10, 6)
        head_w = QWidget()
        head_w.setObjectName("Header")
        head_w.setAttribute(Qt.WA_StyledBackground, True)
        head_w.setLayout(head)
        lay.addWidget(head_w)

        self.info = QLabel("очередь не собрана")
        self.info.setObjectName("dim")
        info_w = QWidget()
        info_w.setObjectName("Info")
        info_w.setAttribute(Qt.WA_StyledBackground, True)
        il = QHBoxLayout(info_w)
        il.setContentsMargins(10, 6, 10, 6)
        il.addWidget(self.info)
        lay.addWidget(info_w)

        body = QHBoxLayout()
        body.setSpacing(8)
        self.deckA = DeckPanel(self.mixer, "A")
        self.mixpanel = MixerPanel(self.mixer)
        self.deckB = DeckPanel(self.mixer, "B")
        self.queue = Queue()
        self.light = LightShowPanel(self.showctl, self._add_cue, self._del_cue,
                                   self._seek_cue, db_path=APP_DB)
        self.light.take_deck.connect(self._light_take_deck)
        self.light.on_manual_off = self._light_manual_off
        self.light.on_bulk_deleted = self._refresh_after_cue_delete
        self.sampler_panel = SamplerPanel()

        # свет — отдельное окно: на сцене он нужен не всегда
        self.light_win = LightWindow(self.light)
        self.light_win.setWindowTitle("autodj — свет")
        self.light_win.resize(1320, 880)
        self.light_win.setMinimumSize(1080, 660)
        lg = self.cfg.get("light_geometry")
        if lg:
            try:
                self.light_win.restoreGeometry(QByteArray.fromBase64(lg.encode("ascii")))
            except Exception:
                pass
        try:
            scr = QApplication.primaryScreen().availableGeometry()
            if (self.light_win.width() > scr.width()
                    or self.light_win.height() > scr.height()):
                self.light_win.resize(int(scr.width() * 0.92),
                                      int(scr.height() * 0.9))
        except Exception:
            pass

        # деки + микшер: сетка, микшер строго по центру
        stage = QWidget()
        sg = QGridLayout(stage)
        sg.setContentsMargins(0, 0, 0, 0)
        sg.setSpacing(12)
        sg.addWidget(self.deckA, 0, 0)
        sg.addWidget(self.mixpanel, 0, 1, alignment=Qt.AlignTop)
        sg.addWidget(self.deckB, 0, 2)
        sg.setColumnStretch(0, 1)
        sg.setColumnStretch(2, 1)
        self.mixpanel.setFixedWidth(240)
        self.deckA.setMinimumWidth(320)
        self.deckB.setMinimumWidth(320)
        stage_box = stage

        # сэмплер — отдельное окно, не занимает место на пульте
        self.sampler_win = QWidget(None)
        self.sampler_win.setWindowTitle("autodj — сэмплер")
        sw = QVBoxLayout(self.sampler_win)
        sw.setContentsMargins(8, 8, 8, 8)
        sw.addWidget(self.sampler_panel)
        self.sampler_win.resize(560, 150)

        self.library = Library(self._load_from_library, self._mix_pair,
                               self._assign_sampler, self._chain_from)
        self.history = HistoryPanel(self._load_from_library)
        self.libpanel = LibraryPanel(self.library, self._load,
                                     self._preview_track, self._load_playlist)
        self.bottom = QTabWidget()
        self.bottom.setMinimumHeight(240)
        self.bottom.addTab(self.libpanel, "Библиотека")
        self.bottom.addTab(self.history, "История")
        self.bottom.currentChanged.connect(self._bottom_changed)
        try:
            bi = int(self.cfg.get("bottom_tab", 0))
            if 0 <= bi < self.bottom.count():
                self.bottom.setCurrentIndex(bi)
        except Exception:
            pass

        # слева: деки + сэмплер + библиотека; справа: очередь на всю высоту
        self.vsplit = QSplitter(Qt.Vertical)
        self.vsplit.setChildrenCollapsible(False)
        self.vsplit.addWidget(stage_box)
        self.vsplit.addWidget(self.bottom)
        self.vsplit.setStretchFactor(0, 3)
        self.vsplit.setStretchFactor(1, 1)
        vs = list(self.cfg.get("vsplit") or [520, 230])
        vs[1] = max(vs[1], 210)
        self.vsplit.setSizes(vs)

        self.queue.setMinimumWidth(290)
        self.hsplit = QSplitter(Qt.Horizontal)
        self.hsplit.setChildrenCollapsible(False)
        self.hsplit.addWidget(self.vsplit)
        self.hsplit.addWidget(self.queue)
        self.hsplit.setStretchFactor(0, 1)
        self.hsplit.setStretchFactor(1, 0)
        hs = list(self.cfg.get("hsplit") or [1000, 320])
        hs[1] = max(hs[1], 290)
        self.hsplit.setSizes(hs)
        lay.addWidget(self.hsplit, 1)

        # =================================================================
        # Фоновые задачи и отдельные окна-инструменты (Обзор/Коллекции/Модели).
        # Главное окно остаётся плеером/пультом, как раньше.
        # =================================================================
        from .activity import ActivityBar
        from .home_ui import TaskRunner, TaskStrip

        self.task_strip = TaskStrip()
        self.task_strip.hide()
        try:
            lay.insertWidget(2, self.task_strip)
        except Exception:  # noqa: BLE001
            lay.addWidget(self.task_strip)
        self.busy_bar = ActivityBar(self)
        self.busy_bar.hide()
        try:
            lay.insertWidget(3, self.busy_bar)
        except Exception:  # noqa: BLE001
            lay.addWidget(self.busy_bar)
        self._task_last: dict = {}
        self.tasks = TaskRunner(self)
        self._task_callbacks: dict = {}
        self._task_titles: dict = {}
        self._models_downloading = None
        self.tasks.progress.connect(self._on_task_progress)
        self.tasks.finished.connect(self._on_task_finished)
        self.task_strip.cancel_clicked.connect(self._on_task_cancel)
        self.task_strip.dismiss_clicked.connect(self.task_strip.dismiss)

        # отдельные окна-инструменты (создаются по требованию)
        self.home_win = None
        self.models_win = None
        self.collections_win = None
        self._current_page = "player"
        try:
            from ..workspace import resolve_music_dir as _resolve_mdir

            self.libpanel.set_root_dir(str(_resolve_mdir(self.cfg)))
        except Exception:  # noqa: BLE001
            pass

        # кнопка "Обзор" в шапке — открывает отдельное окно-панель
        try:
            self.bhub = QPushButton("☰ Обзор")
            self.bhub.setToolTip(
                "Панель управления: папка с музыкой, коллекции, модели, "
                "быстрый запуск Директора")
            self.bhub.setCursor(Qt.PointingHandCursor)
            self.bhub.clicked.connect(lambda *_: self._open_overview_window())
            hi = head.indexOf(self.bdirector)
            if hi >= 0:
                head.insertWidget(max(0, hi), self.bhub)
            else:
                head.addWidget(self.bhub)
        except Exception:  # noqa: BLE001
            pass

        self.timer = QTimer(self)
        self.timer.timeout.connect(self.tick)
        self.timer.start(33)
        # лёгкое живое обновление окна Директора (время/фаза/остаток)
        self.director_live_timer = QTimer(self)
        self.director_live_timer.timeout.connect(self._director_live_tick)
        self.director_live_timer.start(1000)
        # Space как play/pause даже когда фокус остался на кнопке
        self._space_sc = QShortcut(QKeySequence(Qt.Key_Space), self)
        self._space_sc.setContext(Qt.ApplicationShortcut)
        self._space_sc.activated.connect(self._on_space_shortcut)

        self._autosave = QTimer(self)
        self._autosave.timeout.connect(self._save_session)
        self._autosave.start(60_000)

        self.queue.play_requested.connect(self._play_queue)
        self.queue.plan_requested.connect(self._plan)
        self.queue.template_requested.connect(self._plan_template)
        self.queue.vibe_requested.connect(self._open_vibe_dialog)
        self.queue.lyrics_requested.connect(self._show_lyrics)
        self.vibe_plan_ready.connect(self._on_vibe_plan)
        self.library.autolib_requested.connect(self._open_autolib_dialog)
        self.library.lyrics_requested.connect(self._show_lyrics)
        self.autolib_progress.connect(self._on_autolib_progress)
        self.autolib_done.connect(self._on_autolib_done)
        self.director_result.connect(self._on_director_result)
        self.director_progress.connect(self._on_director_progress)
        self.extend_ready.connect(self._on_extend_ready)
        self.alt_next_ready.connect(self._on_alt_next_ready)
        self.queue.next_requested.connect(self._queue_next)
        self.queue.save_requested.connect(self._save_playlist)
        self.queue.load_requested.connect(self._load_playlist)
        self.queue.deck_requested.connect(self._load)
        self.mixpanel.mix_now.connect(self._mix_now)
        self.mixpanel.next_requested.connect(self._alt_next)
        self.mixpanel.rated.connect(self._rate_transition)
        self.queue.remove_requested.connect(self._queue_remove)
        self.queue.move_requested.connect(self._queue_move)
        self.queue.insert_requested.connect(self._queue_insert)
        self.queue.reorder_requested.connect(self._queue_reorder)
        self.sampler_panel.trigger.connect(self._trigger_pad)
        self.sampler_panel.cleared.connect(self._clear_pad)
        self.deckA.load_requested.connect(lambda row: self._load(row, "A"))
        self.deckB.load_requested.connect(lambda row: self._load(row, "B"))
        self.deckA.clicked.connect(self._set_active)
        self.deckB.clicked.connect(self._set_active)
        self.deckA.seeked.connect(self._on_deck_seek)
        self.deckB.seeked.connect(self._on_deck_seek)
        self.preload_done.connect(self._apply_preload)
        self.manual_load_done.connect(self._apply_manual_load)
        self.library.scan_requested.connect(self._scan_folder)
        self.library.playlists_changed.connect(self._refresh_playlists)
        self.preview_done.connect(self._on_preview_done)
        self.preview_state.connect(self._on_preview_state)
        self.pair_plan_ready.connect(self._on_pair_plan)
        self.scan_progress.connect(self._on_scan_progress)
        self.scan_done.connect(self._on_scan_done)

        self.queue_tracks: list = []
        self._q_idx = -1
        self._vibe_busy = False
        self._vibe_info = None
        self.director = None
        self.director_win = None
        self._director_busy = False
        self._director_chat_busy = False
        self._director_loading = False
        self._director_insight_busy = False
        self._director_llm_restarting = False
        self._alt_next_busy = False
        self._load_callbacks: dict = {}
        self._mix_pair_pending = None
        self._mix_now_loading = False
        self._director_play_skip = 0
        self._director_watch_timer = QTimer(self)
        self._director_watch_timer.timeout.connect(
            self._director_llm_watchdog)
        self._director_watch_timer.start(15000)
        self._autolib_busy = False
        self._autolib_started = False
        import threading as _threading
        self._autolib_stop = _threading.Event()
        QTimer.singleShot(1500, self._start_autolib_watcher)
        self.sampler_bufs: list = [None] * 8
        self.auto = False
        self._preloaded = None
        self._scheduled = False
        self._scorer = None
        self._scorer_tried = False
        self._preloading = False
        self._prev_panel = None
        self._sched_target = 0.0
        self._sched_desc = ""
        self._sched_fade = 0.0
        self._sched_b_which = None
        self._sched_pos_b = 0.0
        self._rate_pair = None
        self._last_next_txt = None
        self._preview_cache = None
        self._pair_key = None
        self._pair_plan = None
        self._pair_loading = False
        self._rec_start = None
        self._extending = False
        self._extend_tried = -1
        self._preload_fails = 0
        self._audio_retry = 0.0
        self._last_audio_err = None
        self._highlight_active()
        self._set_simple(self.bsimple.isChecked())
        self.mixpanel.set_rating_enabled(False)

        self.mixer.start(device=self.out_device,
                         exclusive=bool(self.cfg.get("exclusive", False)))
        if self.mixer.error:
            self.statusBar().showMessage("звук: " + self.mixer.error)
        else:
            self.statusBar().showMessage(
                "звук: " + output_description(self.out_device, self.mixer.sr)
                + f" · буфер {self.out_block}", 6000)
        err = self.mixer.start_mic(self.cfg.get("mic_device"))
        if err:
            self.statusBar().showMessage("микрофон: " + err)
        self.library.refresh()
        # постоянный индикатор качества звука (xrun/микрофон/запись)
        self.audio_stats = QLabel("")
        self.audio_stats.setObjectName("dim")
        try:
            self.statusBar().addPermanentWidget(self.audio_stats)
        except Exception:  # noqa: BLE001
            pass
        try:
            self.queue.refresh_playlists(dbmod.list_playlists(dbmod.connect(APP_DB)))
        except Exception:
            pass
        QTimer.singleShot(400, self._restore_session)
        QTimer.singleShot(700, self._load_sampler)
        QTimer.singleShot(2500, self._auto_scan_music)

    def _scan_folder(self):
        self._ui_choose_music_folder()

    def _start_scan(self, path: str, enrich: bool = True) -> bool:
        if getattr(self, "_scanning", False) or (
                getattr(self, "tasks", None) is not None
                and self.tasks.active):
            self.statusBar().showMessage(
                "Дождитесь завершения текущей задачи или нажмите «Отмена»", 5000)
            return False
        try:
            # НЕ .resolve(): папка music может быть junction'ом на другой диск;
            # раскрытие junction ломает относительные пути music/... в БД
            rp = Path(os.path.abspath(os.path.expanduser(str(path))))
        except Exception as e:  # noqa: BLE001
            self.statusBar().showMessage(f"Неверная папка: {e}", 6000)
            return False
        if not rp.exists():
            self.statusBar().showMessage(f"Папка не найдена: {rp}", 6000)
            return False
        from .. import workspace

        try:
            if not workspace._iter_audio(rp):
                self._director_notify(
                    "В папке не найдено аудиофайлов — выберите другую папку")
                return False
        except Exception:  # noqa: BLE001
            pass
        self.cfg["music_dir"] = str(rp)
        _save_cfg(self.cfg)
        try:
            self.libpanel.set_root_dir(str(rp))
        except Exception:  # noqa: BLE001
            pass
        self._scanning = True
        self._scan_quiet = False
        db_file = self._db_file()

        def _work(progress, cancel):
            return workspace.scan_library(db_file, str(rp), progress=progress,
                                          cancel=cancel, enrich=bool(enrich))

        def _done(res):
            self._scanning = False
            res = res or {}
            try:
                self.library.refresh()
            except Exception:  # noqa: BLE001
                pass
            self._refresh_tool_windows()
            if res.get("cancelled"):
                msg = (f"Скан отменён: добавлено {res.get('added', 0)}, "
                       f"пропущено {res.get('skipped', 0)}, ошибок {res.get('failed', 0)}")
            else:
                msg = (f"Скан готов: добавлено {res.get('added', 0)}, "
                       f"пропущено {res.get('skipped', 0)}, ошибок {res.get('failed', 0)}")
                if res.get("enrich_error"):
                    msg += f" · обогащение: {str(res.get('enrich_error'))[:120]}"
                if res.get("enriched") and not res.get("enrich_error"):
                    ms = (res.get("enriched") or {}).get("cards")
                    if ms:
                        msg += f" · карточек: {ms}"
            return msg

        ok = self._run_task("scan", "Сканирование музыки", _work, _done,
                            cancellable=True)
        if not ok:
            self._scanning = False
        return ok

    def _auto_scan_music(self):
        """Автоскан при старте: только выбранной папки/свежей пустой библиотеки."""
        if getattr(self, "tasks", None) is None:
            return
        try:
            mdir = str(self.cfg.get("music_dir") or "").strip()
            if mdir and Path(mdir).exists():
                self._start_scan(mdir, enrich=True)
                return
            cnt = 0
            try:
                conn = dbmod.connect(APP_DB)
                cnt = int(conn.execute(
                    "SELECT COUNT(*) FROM tracks WHERE kind='track' "
                    "AND error IS NULL").fetchone()[0] or 0)
                conn.close()
            except Exception:  # noqa: BLE001
                cnt = 0
            if cnt > 0:
                return
            folder = music_dir()
            if not folder.exists():
                return
            from ..audio import is_audio

            has_audio = any(p.is_file() and is_audio(p)
                            for p in folder.rglob("*"))
            if has_audio:
                self._start_scan(str(folder), enrich=True)
        except Exception:  # noqa: BLE001
            pass

    def _scan_worker(self, root):
        from ..analyze import analyze_file
        from ..audio import is_audio

        try:
            import os as _os
            rp = Path(_os.path.abspath(_os.path.expanduser(str(root))))
            if rp.is_file():
                files = [rp] if is_audio(rp) else []
            else:
                files = sorted(p for p in rp.rglob("*")
                               if p.is_file() and is_audio(p))
            conn = dbmod.connect(APP_DB)
        except Exception as e:  # noqa: BLE001
            self.scan_done.emit(-1, 0)
            return

        added = failed = 0
        n = len(files)
        for i, p in enumerate(files, 1):
            try:
                st = p.stat()
                if dbmod.is_fresh(conn, str(p), st.st_mtime):
                    continue
                dbmod.upsert(conn, analyze_file(p))
                added += 1
            except Exception as e:  # noqa: BLE001
                failed += 1
                try:
                    st = p.stat()
                    dbmod.upsert(conn, {
                        "path": str(p), "size": int(st.st_size),
                        "mtime": float(st.st_mtime),
                        "error": f"{type(e).__name__}: {e}",
                        "analyzer_version": __import__(
                            "autodj", fromlist=["ANALYZER_VERSION"]
                        ).ANALYZER_VERSION,
                    })
                except Exception:  # noqa: BLE001
                    pass
            if i % 3 == 0 or i == n:
                self.scan_progress.emit(i, n, p.name)
        self.scan_done.emit(added, failed)

    def _on_scan_progress(self, i: int, n: int, name: str):
        if getattr(self, "_scan_quiet", False):
            return
        self.statusBar().showMessage(f"скан {i}/{n}: {name}")

    def _on_scan_done(self, added: int, failed: int):
        self._scanning = False
        quiet = getattr(self, "_scan_quiet", False)
        self._scan_quiet = False
        if added < 0:
            return
        if added or failed:
            self.library.refresh()
        if quiet and not added and not failed:
            return
        self.statusBar().showMessage(
            f"скан готов: добавлено {added}, ошибок {failed}"
        )

    def _trigger_pad(self, i: int):
        buf = self.sampler_bufs[i]
        if buf is not None:
            self.mixer.sampler.trigger(buf)

    def _assign_sampler(self, row: dict):
        slot = None
        for i, b in enumerate(self.sampler_bufs):
            if b is None:
                slot = i
                break
        if slot is None:
            self.statusBar().showMessage("сэмплер заполнен")
            return
        try:
            buf = self.mixer.sampler.load(row["path"])
        except Exception as e:  # noqa: BLE001
            self.statusBar().showMessage(str(e))
            return
        self.sampler_bufs[slot] = buf
        name = pretty_name(row["path"])
        cfg = list(self.cfg.get("sampler") or [])
        while len(cfg) < 8:
            cfg.append(None)
        cfg[slot] = {"path": row["path"], "name": name}
        self.cfg["sampler"] = cfg
        _save_cfg(self.cfg)
        self.sampler_panel.set_sample(slot, name)
        self.statusBar().showMessage(f"сэмплер {slot + 1}: {name}")

    def _clear_pad(self, i: int):
        self.sampler_bufs[i] = None
        cfg = list(self.cfg.get("sampler") or [])
        while len(cfg) < 8:
            cfg.append(None)
        cfg[i] = None
        self.cfg["sampler"] = cfg
        _save_cfg(self.cfg)
        self.sampler_panel.set_sample(i, None)

    def _load_sampler(self):
        cfg = list(self.cfg.get("sampler") or [])
        for i, entry in enumerate(cfg[:8]):
            if not entry or not entry.get("path"):
                continue
            try:
                self.sampler_bufs[i] = self.mixer.sampler.load(entry["path"])
                self.sampler_panel.set_sample(
                    i, entry.get("name") or Path(entry["path"]).stem
                )
            except Exception:
                self.sampler_panel.set_sample(i, None)

    def _save_playlist(self, name: str):
        if not self.queue_tracks:
            self.statusBar().showMessage("очередь пуста")
            return
        try:
            conn = dbmod.connect(APP_DB)
            dbmod.save_playlist(conn, name, [t["id"] for t in self.queue_tracks])
            self.queue.refresh_playlists(dbmod.list_playlists(conn))
            self.statusBar().showMessage(f"плейлист «{name}» сохранён")
        except Exception as e:  # noqa: BLE001
            self.statusBar().showMessage(str(e))

    def _load_playlist(self, name: str):
        try:
            conn = dbmod.connect(APP_DB)
            ids = dbmod.playlist_ids(conn, name)
            rows = []
            for tid in ids:
                r = conn.execute("SELECT * FROM tracks WHERE id = ?", (tid,)).fetchone()
                if r:
                    rows.append(dict(r))
        except Exception as e:  # noqa: BLE001
            self.statusBar().showMessage(str(e))
            return
        self._clear_director("Director: загружен плейлист")
        self.queue_tracks = [_q_track(r) for r in rows]
        self._q_idx = -1
        self.queue.set_plan(self.mixer.master_bpm, self.queue_tracks)
        self.statusBar().showMessage(f"плейлист «{name}»: {len(rows)} треков")

    def _save_session(self):
        try:
            self.cfg["hsplit"] = self.hsplit.sizes()
            self.cfg["vsplit"] = self.vsplit.sizes()
            self.cfg["bottom_tab"] = self.bottom.currentIndex()
            self.cfg["simple"] = bool(self.bsimple.isChecked())
            self.cfg["geometry"] = bytes(self.saveGeometry().toBase64()).decode("ascii")
            self.cfg["light_geometry"] = bytes(
                self.light_win.saveGeometry().toBase64()).decode("ascii")
            _save_cfg(self.cfg)
        except Exception:
            pass
        data = {
            "a": (self.deckA.deck.meta or {}).get("path"),
            "b": (self.deckB.deck.meta or {}).get("path"),
            "queue": [t["id"] for t in self.queue_tracks],
            "queue_meta": [
                {"id": t.get("id"), "phase": t.get("phase"),
                 "phase_index": t.get("phase_index"), "why": t.get("why")}
                for t in self.queue_tracks
                if t.get("phase") or t.get("phase_index") is not None
            ],
            "bpm": self.mixer.master_bpm,
            "auto": self.auto,
            "director": None,
        }
        try:
            if self.director is not None:
                data["director"] = self.director.to_dict()
        except Exception:  # noqa: BLE001
            data["director"] = None
        try:
            SESSION_PATH.write_text(json.dumps(data, ensure_ascii=False, indent=2),
                                    encoding="utf-8")
        except Exception:
            pass

    def _restore_session(self):
        try:
            data = json.loads(SESSION_PATH.read_text(encoding="utf-8"))
        except Exception:
            return
        bpm = data.get("bpm")
        if bpm:
            self.mixer.master_bpm = float(bpm)
            self.bpm.setText(f"{float(bpm):.1f}")
        try:
            conn = dbmod.connect(APP_DB)
        except Exception:
            return
        self._restoring = True
        for which, path in (("A", data.get("a")), ("B", data.get("b"))):
            if not path:
                continue
            r = conn.execute("SELECT * FROM tracks WHERE path = ?", (path,)).fetchone()
            if r:
                self._load(dict(r), which, wait=False)
        ids = [int(i) for i in (data.get("queue") or [])]
        if ids:
            rows = [dict(r) for r in conn.execute(
                f"SELECT * FROM tracks WHERE id IN ({','.join('?' * len(ids))})", ids
            )]
            by_id = {r["id"]: r for r in rows}
            meta_by_id = {
                int(m["id"]): m for m in (data.get("queue_meta") or [])
                if isinstance(m, dict) and m.get("id") is not None
            }
            tracks = []
            for i in ids:
                if i not in by_id:
                    continue
                t = _q_track(by_id[i])
                m = meta_by_id.get(i) or {}
                for k in ("phase", "phase_index", "why"):
                    if m.get(k) is not None:
                        t[k] = m[k]
                tracks.append(t)
            self.queue_tracks = tracks
            self._q_idx = -1
            self.queue.set_plan(self.mixer.master_bpm, self.queue_tracks)
        if data.get("director"):
            try:
                from ..director import Director

                self.director = Director.from_dict(
                    conn, data["director"], db_path=APP_DB)
                # после перезапуска в очереди не должно быть уже сыгранных
                # треков/текущего — иначе автозапуск начнёт вечер заново
                try:
                    played = {str(k).replace("\\", "/").lower()
                              for k in (self.director.state.played or [])}
                    cur = str(self.director.state.current or "").replace(
                        "\\", "/").lower()
                    keep = [t for t in self.queue_tracks
                            if str(t.get("path") or "").replace(
                                "\\", "/").lower() not in played
                            and str(t.get("path") or "").replace(
                                "\\", "/").lower() != cur]
                    if len(keep) != len(self.queue_tracks):
                        self.queue_tracks = keep
                        self._q_idx = -1
                        self._preloaded = None
                        self.queue.set_plan(self.mixer.master_bpm,
                                            self.queue_tracks)
                except Exception:  # noqa: BLE001
                    pass
                self._director_sync_queued()
                if self.director_win is not None:
                    self.director_win.set_session_active(True)
                    self.director_win.sync_setup(self.director.state.to_dict())
                    try:
                        self.director_win.restore_chat(
                            self.director.state.chat_history,
                            self.director.state.session_id)
                    except Exception:  # noqa: BLE001
                        pass
                    self.director_win.set_status(
                        "Вечер восстановлен после перезапуска — нажмите "
                        "▶ Играть или ⏭ Дальше, чтобы продолжить.")
                    self._refresh_director_window()
            except Exception:  # noqa: BLE001
                self.director = None
        if data.get("auto"):
            self.bauto.setChecked(True)
        self._restoring = False

    def _set_bpm(self):
        try:
            self.mixer.master_bpm = float(self.bpm.text())
        except ValueError:
            pass

    def _set_simple(self, on: bool) -> None:
        on = bool(on)
        self.bsimple.setText("Режим: Автопилот" if on else "Режим: DJ-пульт")
        for w in (self.blight, self.brec, self.binf, self.bsampler):
            w.setVisible(not on)
        if on:
            self.bsampler.setChecked(False)
            self.sampler_win.hide()
        for p in (self.deckA, self.deckB):
            p.set_simple(on)
        self.mixpanel.set_simple(on)
        self.cfg["simple"] = on
        self.info.setStyleSheet(
            "font-size:14px; color:#e6e9f0; padding:2px 0;" if on else "")
        self.mixpanel.setFixedWidth(240)

    def _toggle_sampler(self, on: bool) -> None:
        self.sampler_win.setVisible(bool(on))
        if on:
            self.sampler_win.raise_()

    def _mix_now(self) -> None:
        """Кнопка «Свести сейчас»: следующий трек и ближайшая фраза."""
        panel = self._playing_panel()
        if panel is None or not panel.deck.meta:
            panel = (self.deckA if self.deckA.deck.meta
                     else self.deckB if self.deckB.deck.meta else None)
        if panel is None or not panel.deck.meta:
            self.statusBar().showMessage("сначала загрузи трек в деку")
            return
        if self.mixer.fade_active():
            self.statusBar().showMessage("переход уже идёт")
            self._main_end("mix_now", True, "Переход уже идёт")
            return
        if self._scheduled:
            self._cancel_planned_transition()
        idle = self.deckB if panel is self.deckA else self.deckA
        if not idle.deck.meta:
            if getattr(self, "_mix_now_loading", False):
                return
            idx = self._q_idx + 1 if self._q_idx >= 0 else 0
            if not (0 <= idx < len(self.queue_tracks)):
                if self.binf.isChecked():
                    self.statusBar().showMessage("подбираю следующий трек…")
                    self._mix_now_after_extend = True
                    self._extend_queue()
                else:
                    self.statusBar().showMessage(
                        "очередь пуста — выбери трек в библиотеке")
                    self._main_end("mix_now", False, "Очередь пуста")
                return
            t = self.queue_tracks[idx]
            try:
                conn = dbmod.connect(APP_DB)
                r = conn.execute("SELECT * FROM tracks WHERE id = ?",
                                 (t["id"],)).fetchone()
            except Exception:  # noqa: BLE001
                r = None
            if not r:
                self.statusBar().showMessage("следующий трек не загрузился")
                self._main_end("mix_now", False, "Следующий трек не найден")
                return
            self._mix_now_loading = True
            self._mix_pending = (idx, idle.which, t, dict(r))
            name = str(t.get("name") or Path(str(r.get("path") or "")).name)
            self._main_begin("mix_now", f"Загружаю следующий трек: {name}…", None)
            self._load(dict(r), idle.which, wait=False,
                       on_done=self._on_mix_now_loaded,
                       on_fail=self._on_mix_now_failed)
            return
        if not panel.deck.playing:
            panel.deck.playing = True
        meta = panel.deck.meta or {}
        dur = panel.deck.duration()
        pos = panel.deck.seconds()
        nmeta = idle.deck.meta or {}
        self._start_pair_plan(meta, nmeta)
        plan = self._pick_plan(meta, nmeta, pos, min_lead=2.0, max_ahead=30.0)
        if plan is None and self._pair_loading and self._pair_key == (
                meta.get("id"), nmeta.get("id")):
            self._mix_wait = getattr(self, "_mix_wait", 0) + 1
            if self._mix_wait <= 6:
                self._main_update("mix_now", "Выбираю точку перехода…", None)
                self.statusBar().showMessage("выбираю точку перехода…")
                QTimer.singleShot(120, self._mix_now)
                return
        self._mix_wait = 0
        if plan is not None:
            target = float(plan["point"])
            at = (self.mixer.samples / self.mixer.sr
                  + (target - pos) / max(1e-6, panel.deck.rate))
            self._schedule_transition(panel, target, at,
                                      plan.get("style"), plan=plan)
            self._main_end("mix_now", True, "Переход запланирован")
            return
        bpm = float(meta.get("bpm") or 120.0) * max(0.01, panel.deck.rate)
        bar = 4 * 60.0 / max(1.0, bpm)
        off = float(meta.get("grid_offset") or meta.get("offset") or 0.0)
        step = 8 * bar
        target = off + math.ceil((max(pos + 1.0, pos) - off) / step) * step
        if target - pos < 2.0 * bar:
            target += step
        if target > dur - 1.0:
            target = max(off + bar, dur - 1.0)
        at = (self.mixer.samples / self.mixer.sr
              + (target - pos) / max(1e-6, panel.deck.rate))
        self._schedule_transition(panel, target, at)
        self._main_end("mix_now", True, "Переход запланирован")

    def _on_mix_now_loaded(self, _payload=None, _panel=None) -> None:
        self._mix_now_loading = False
        pend = getattr(self, "_mix_pending", None)
        self._mix_pending = None
        if pend:
            idx, _which, _t, _r = pend
            if 0 <= idx < len(self.queue_tracks):
                self._q_idx = idx
                self.queue.mark(idx)
        self._main_update("mix_now", "Выбираю точку перехода…", 80)
        QTimer.singleShot(0, self._mix_now)

    def _on_mix_now_failed(self, _payload=None) -> None:
        self._mix_now_loading = False
        self._mix_pending = None
        self.statusBar().showMessage("следующий трек не загрузился")
        self._main_end("mix_now", False, "Следующий трек не загрузился")

    def _toggle_active(self):
        self.active = "B" if self.active == "A" else "A"
        self.bactive.setText(f"Загрузка: {self.active}")
        self._highlight_active()

    def _set_active(self, which: str):
        self.active = which
        self.bactive.setText(f"Загрузка: {which}")
        self._highlight_active()

    def _highlight_active(self) -> None:
        for name, panel in (("A", self.deckA), ("B", self.deckB)):
            panel.setProperty("active", "true" if name == self.active else "false")
            panel.style().unpolish(panel)
            panel.style().polish(panel)

    def _active_panel(self):
        return self.deckA if self.active == "A" else self.deckB

    def _toggle_record(self):
        if self.mixer._rec is not None:
            self.mixer.stop_record()
            self.brec.setText("REC")
            self._rec_start = None
            self.statusBar().showMessage("запись остановлена")
        else:
            out = Path("out")
            out.mkdir(exist_ok=True)
            name = out / f"record_{time.strftime('%Y%m%d_%H%M%S')}.wav"
            self.mixer.start_record(name)
            self._rec_start = time.time()
            self.brec.setText("■ 0:00")
            self.statusBar().showMessage(f"пишу в {name.name}")

    def _toggle_light(self):
        if self.light_win.isVisible():
            self.light_win.hide()
        else:
            self.light_win.show()
            self.light_win.raise_()
            self.light_win.activateWindow()
            try:
                self.light._update_dmx_status()
            except Exception:  # noqa: BLE001
                pass

    def _settings(self):
        dlg = SettingsDialog(
            self.cfg, self,
            actual=output_description(self.out_device, self.mixer.sr))
        if dlg.exec() != QDialog.Accepted:
            return
        self.cfg = dlg.result_cfg()
        _save_cfg(self.cfg)
        self.xfade_bars = int(self.cfg.get("xfade_bars", 8))
        self.out_device, out_sr = pick_output_device(self.cfg.get("device"), str(self.cfg.get("device_name") or ""))
        new_block = max(1024, int(self.cfg.get("blocksize", 2048)))
        if out_sr != self.out_sr:
            self.statusBar().showMessage(
                f"устройство работает на {out_sr} Гц, движок на {self.mixer.sr} Гц "
                "— перезапустите приложение, чтобы сменить частоту", 12000)
            out_sr = self.out_sr
        self.out_sr = out_sr
        self.out_block = new_block
        err = self.mixer.restart_stream(
            device=self.out_device,
            exclusive=bool(self.cfg.get("exclusive", False)),
            blocksize=new_block,
        )
        if err:
            self.statusBar().showMessage("звук: " + err)
        else:
            self.statusBar().showMessage(
                "звук: " + output_description(self.out_device, self.mixer.sr)
                + f" · буфер {new_block}", 6000)
        err = self.mixer.start_mic(self.cfg.get("mic_device"))
        if err:
            self.statusBar().showMessage("микрофон: " + err)
        self._apply_dmx()

    def _apply_dmx(self):
        """Настройки → show.json → тот же контроллер (без пересоздания).

        Раньше здесь создавался новый ShowController: окно света оставалось
        со старыми объектами секвенций/пэдов, а поток DMX перезапускался.
        """
        port = (self.cfg.get("dmx_port") or "").strip()
        p = Path("show.json")
        cfg = None
        try:
            cfg = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
            if not isinstance(cfg, dict):
                cfg = {}
            dmx_cfg = cfg.get("dmx") if isinstance(cfg.get("dmx"), dict) else {}
            art_cfg = cfg.get("artnet") if isinstance(cfg.get("artnet"), dict) else {}
            cfg["dmx"], cfg["artnet"] = dmx_cfg, art_cfg
            cur = str(dmx_cfg.get("backend") or "none").lower()
            if port:
                # явно задали порт в настройках — включаем OpenDMX
                dmx_cfg["backend"] = "opendmx"
                dmx_cfg["port"] = port
                art_cfg["enabled"] = False
            elif cur not in ("opendmx", "enttec", "yarilo") and not art_cfg.get(
                    "enabled"):
                dmx_cfg["backend"] = "none"
                dmx_cfg["port"] = ""
            # иначе выход уже настроен в окне света — не выключаем его
            tmp = p.with_suffix(".json.tmp")
            tmp.write_text(json.dumps(cfg, ensure_ascii=False, indent=2),
                           encoding="utf-8")
            os.replace(tmp, p)
        except Exception as e:  # noqa: BLE001
            self.statusBar().showMessage(f"show.json: {e}")
        try:
            scfg = self.showctl.cfg
            dmx_sc = scfg.setdefault("dmx", {})
            art_sc = scfg.setdefault("artnet", {})
            if isinstance(cfg, dict):
                if isinstance(cfg.get("dmx"), dict):
                    dmx_sc.clear()
                    dmx_sc.update(cfg["dmx"])
                if isinstance(cfg.get("artnet"), dict):
                    art_sc.clear()
                    art_sc.update(cfg["artnet"])
            try:
                self.showctl._sanitize_cfg(scfg)
            except Exception:  # noqa: BLE001
                pass
            err = self.showctl.reload_output()
            if hasattr(self, "light"):
                self.light._load_output_fields()
                self.light._update_dmx_status()
                if err:
                    self.light._msg(f"DMX: {err}", error=True)
            if err:
                self.statusBar().showMessage("свет: " + err)
        except Exception as e:  # noqa: BLE001
            self.statusBar().showMessage(f"DMX: {e}")

    def _on_deck_seek(self, which: str):
        if self._scheduled and self.mixer.cancel_pending():
            self._scheduled = False
            self.statusBar().showMessage("переход отменён перемоткой — пересчитаю")

    def _on_space_shortcut(self) -> None:
        fw = QApplication.focusWidget()
        if isinstance(fw, QLineEdit):
            fw.insert(" ")
            return
        if isinstance(fw, (QPlainTextEdit, QTextEdit)):
            fw.insertPlainText(" ")
            return
        panel = self.deckA if self.active == "A" else self.deckB
        panel.toggle()

    def keyPressEvent(self, e):  # noqa: N802
        if e.key() == Qt.Key_Space and not isinstance(
                self.focusWidget(), (QLineEdit, QPlainTextEdit, QTextEdit)):
            self._on_space_shortcut()
            return
        if e.key() == Qt.Key_Q:
            self.deckA.toggle()
            return
        if e.key() == Qt.Key_P:
            self.deckB.toggle()
            return
        if e.key() == Qt.Key_S:
            self._active_panel().do_sync()
            return
        if e.key() == Qt.Key_C:
            self._active_panel().do_cue()
            return
        if e.key() == Qt.Key_R:
            if not self.bsimple.isChecked():
                self._toggle_record()
            return
        if (Qt.Key_1 <= e.key() <= Qt.Key_8
                and not isinstance(self.focusWidget(), QLineEdit)):
            self._trigger_pad(e.key() - Qt.Key_1)
            return
        super().keyPressEvent(e)

    def _deck(self, which=None):
        return self.deckA if (which or self.active) == "A" else self.deckB

    def _refresh_playlists(self) -> None:
        try:
            names = dbmod.list_playlists(dbmod.connect(APP_DB))
        except Exception:
            names = []
        self.queue.refresh_playlists(names)

    def _on_preview_done(self, text: str) -> None:
        self.statusBar().showMessage(text)

    def _preview_track(self, row: dict, start: float) -> None:
        """10 секунд выбранного места — мимо дек, прямо в мастер."""
        path = (row or {}).get("path")
        if not path:
            return
        cache = getattr(self, "_preview_cache", None)
        if cache and cache[0] == path:
            self.mixer.preview_start(cache[1], float(start), 10.0)
            self._on_preview_done("прослушка: 10 секунд")
            return
        self.statusBar().showMessage("прослушка: читаю файл…")
        import threading

        def work():
            try:
                y = load_audio(path, self.mixer.sr)
            except Exception as e:  # noqa: BLE001
                self.preview_done.emit(f"прослушка: {e}")
                return
            self._preview_cache = (path, y)
            self.mixer.preview_start(y, float(start), 10.0)
            self.preview_done.emit("прослушка: 10 секунд")

        threading.Thread(target=work, daemon=True).start()

    def _load_from_library(self, row, which=None):
        if which is None and self.bsimple.isChecked():
            playing = self._playing_panel()
            if playing is self.deckA:
                which = "B"
            elif playing is self.deckB:
                which = "A"
            elif not self.deckA.deck.meta:
                which = "A"
            elif not self.deckB.deck.meta:
                which = "B"
        self._load(row, which or self.active)

    def _mix_pair(self, row_a, row_b):
        if getattr(self, "_mix_pair_pending", None):
            self.statusBar().showMessage("пара ещё загружается…")
            return
        try:
            conn = dbmod.connect(APP_DB)
            a = conn.execute("SELECT * FROM tracks WHERE id = ?", (row_a["id"],)).fetchone()
            b = conn.execute("SELECT * FROM tracks WHERE id = ?", (row_b["id"],)).fetchone()
        except Exception as e:  # noqa: BLE001
            self.statusBar().showMessage(str(e))
            return
        if not a or not b:
            return
        a, b = dict(a), dict(b)
        self._mix_pair_pending = {"a": a, "b": b}
        self._main_begin("mix_pair", "Свожу выбранную пару: загружаю деку A…", 15)

        def _load_b(_payload=None, _panel=None):
            self._main_update("mix_pair", "Свожу выбранную пару: загружаю деку B…", 55)
            self._load(b, "B", wait=False, on_done=_finish_pair,
                       on_fail=_pair_failed)

        self._load(a, "A", wait=False, on_done=_load_b, on_fail=_pair_failed)

    def _pair_failed(self, _payload=None):
        self._mix_pair_pending = None
        self._main_end("mix_pair", False, "Не удалось загрузить пару — битый файл")
        self.statusBar().showMessage("не удалось загрузить пару — битый файл")

    def _finish_pair(self, _payload=None, _panel=None):
        pend = getattr(self, "_mix_pair_pending", None) or {}
        a = pend.get("a") or {}
        b = pend.get("b") or {}
        self._mix_pair_pending = None
        self._main_update("mix_pair", "Планирую переход…", 85)
        self.deckA.deck.playing = False
        self.deckB.deck.playing = False
        self.queue_tracks = [
            _q_track(a, "blend"),
            _q_track(b, "filter"),
        ]
        self.queue.set_plan(self.mixer.master_bpm, self.queue_tracks)
        self._q_idx = 0
        self._preloaded = 1
        self._scheduled = False
        self.auto = True
        self.bauto.setChecked(True)
        self.deckA.deck.playing = True
        self._start_pair_plan(a, b)
        self._main_end("mix_pair", True, "Пара готова — свожу выбранную с следующей")
        self.statusBar().showMessage("свожу выбранную с следующей")

    def _load(self, row, which, wait: bool = False,
              on_done=None, on_fail=None):
        """Загрузка в дек. По умолчанию в фоне (UI не замирает).

        wait=True — синхронно, только для редких мест, где результат нужен
        немедленно; основные потоки (Director, сведение, восстановление) идут
        через фон и показывают индикатор в busy_bar.
        """
        gens = getattr(self, "_load_gen", None)
        if not isinstance(gens, dict):
            gens = {"A": 0, "B": 0}
        gens[which] = gens.get(which, 0) + 1
        self._load_gen = gens
        gen = gens[which]
        row = dict(row)
        if wait:
            payload = self._load_payload(which, row)
            return bool(self._apply_manual_load(gen, payload))
        if on_done is not None or on_fail is not None:
            try:
                self._load_callbacks[(which, gen)] = (on_done, on_fail)
            except Exception:  # noqa: BLE001
                self._load_callbacks = {(which, gen): (on_done, on_fail)}
        name = str(row.get("name") or Path(str(row.get("path") or "")).name
                   or "трек")
        self._main_begin(f"load:{which}:{gen}",
                         f"Загружаю в деку {which}: {name}…", None)
        import threading

        threading.Thread(target=self._manual_load_worker,
                         args=(gen, which, row), daemon=True).start()
        return True

    def _load_payload(self, which, row):
        y, peaks = None, []
        stems = None
        try:
            y = load_audio(row["path"], self.mixer.sr)
            try:
                peaks = peaks_bands_of(row["path"])
            except Exception:  # noqa: BLE001
                try:
                    peaks = peaks_of(row["path"])
                except Exception:  # noqa: BLE001
                    peaks = []
            try:
                from .. import stems_lib

                if stems_lib.available(row):
                    stems = stems_lib.load(row, self.mixer.sr)
            except Exception as e:  # noqa: BLE001
                print(f"STEMS: {type(e).__name__}: {e}")
        except Exception:  # noqa: BLE001
            y, peaks = None, []
        return {"which": which, "row": row, "y": y, "peaks": peaks,
                "stems": stems}

    def _manual_load_worker(self, gen, which, row):
        payload = self._load_payload(which, row)
        self.manual_load_done.emit(gen, payload)

    def _apply_manual_load(self, gen, payload):
        row = payload.get("row") or {}
        which = payload.get("which") or "A"
        key = f"load:{which}:{gen}"
        cb = None
        try:
            cb = (self._load_callbacks or {}).pop((which, gen), None)
        except Exception:  # noqa: BLE001
            cb = None
        on_done, on_fail = cb if cb else (None, None)
        gens = getattr(self, "_load_gen", {})
        if not isinstance(gens, dict) or gen != gens.get(which, 0):
            self.busy_bar.discard(key) if hasattr(
                self.busy_bar, "discard") else None
            if on_fail is not None:
                try:
                    on_fail({"stale": True, "which": which, "row": row})
                except Exception:  # noqa: BLE001
                    pass
            return False     # на эту деку уже загружают другой трек
        panel = self.deckA if which == "A" else self.deckB
        y = payload.get("y")
        peaks = payload.get("peaks") or []
        if y is None:
            self._main_end(key, False,
                           f"Не читается: {Path(str(row.get('path', ''))).name}")
            self.statusBar().showMessage(
                f"не читается: {Path(str(row.get('path', ''))).name}")
            if on_fail is not None:
                try:
                    on_fail(payload)
                except Exception:  # noqa: BLE001
                    pass
            return False
        try:
            self.mixer.cancel_deck(which)
            panel.apply_buffer(row, y, peaks)
            if payload.get("stems"):
                self.mixer.set_stems(which, *payload["stems"])
            panel.refresh_keylock()
        except Exception as e:  # noqa: BLE001
            self._main_end(key, False,
                           f"Не читается: {Path(str(row.get('path', ''))).name} — {e}")
            self.statusBar().showMessage(
                f"не читается: {Path(str(row.get('path', ''))).name} — {e}")
            if on_fail is not None:
                try:
                    on_fail(payload)
                except Exception:  # noqa: BLE001
                    pass
            return False
        self._after_load(panel, which, row, peaks)
        self._main_end(key, True,
                       f"Деку {which}: {row.get('name') or Path(str(row.get('path') or '')).name}")
        if on_done is not None:
            try:
                on_done(payload, panel)
            except Exception as e:  # noqa: BLE001
                self.statusBar().showMessage(f"загрузка: {e}")
        return True

    def _after_load(self, panel, which, row, peaks):
        tid = row.get("id")
        cues = []
        if tid is not None:
            conn = None
            try:
                conn = dbmod.connect(APP_DB)
                cues = dbmod.cues_for(conn, int(tid))
            except Exception:  # noqa: BLE001
                cues = []
            finally:
                try:
                    if conn is not None:
                        conn.close()
                except Exception:  # noqa: BLE001
                    pass
            self._cues[tid] = cues
        panel.wave.set_cues(cues)
        # Свет ведём по реально играющей деке. Загрузка трека в свободную
        # деку во время шоу не должна останавливать секвенцию/ключи и
        # переключать окно света на ещё не играющий трек.
        driver = self._light_driver_panel()
        if driver is None:
            self._switch_light_track(panel, row, cues, peaks)
        if self._playing_panel() is None:
            self.library.set_now(row)
        other = self.deckB if which == "A" else self.deckA
        if (not self._scheduled and not self.mixer.fade_active()
                and other.deck.playing and other.deck.meta):
            self._start_pair_plan(other.deck.meta, row)
        return True

    def _chain_from(self, row):
        from ..planner import plan_chain

        try:
            conn = dbmod.connect(APP_DB)
            seed = conn.execute("SELECT * FROM tracks WHERE id = ?",
                                (row["id"],)).fetchone()
            if not seed:
                return
            seed = dict(seed)
            slots = plan_chain(conn, seed, n_tracks=7)
        except Exception as e:  # noqa: BLE001
            self.statusBar().showMessage(str(e))
            return
        if not slots:
            self.statusBar().showMessage("нет похожих треков для продолжения")
            return
        self._clear_director("Director: очередь собрана по похожести")
        tracks = [_q_track(seed)]
        tracks += [_q_track(s) for s in slots]
        self.queue_tracks = tracks
        self._q_idx = -1
        self._preloaded = None
        self.queue.set_plan(self.mixer.master_bpm, tracks)
        self.statusBar().showMessage(
            f"очередь от трека: {len(tracks)} шт., дальше — по темпу и тональности"
        )

    # --- Director (ML-дирижёр вечера) -------------------------------------
    # =====================================================================
    # Новый каркас: навигация, фоновые задачи, папка, коллекции, модели
    # =====================================================================

    def APP_DB_REF(self) -> str:
        return str(APP_DB)

    def _db_file(self) -> str:
        try:
            return str(Path(APP_DB).resolve())
        except Exception:  # noqa: BLE001
            return str(APP_DB)

    def _open_overview_window(self) -> None:
        """Отдельное окно «Обзор» (панель управления), не заменяет плеер."""
        try:
            from .home_ui import HomePage, ToolWindow

            if getattr(self, "home_win", None) is None:
                self.home_win = ToolWindow(HomePage, self, "autodj — Обзор",
                                           (1160, 800))
            self._sync_task_to_window(self.home_win)
            self.home_win.show()
            self.home_win.raise_()
            self.home_win.activateWindow()
            self.home_win.refresh()
        except Exception as e:  # noqa: BLE001
            self.statusBar().showMessage(f"Обзор: {e}", 7000)

    def _open_models_window(self) -> None:
        try:
            from .home_ui import ModelsPage, ToolWindow

            if getattr(self, "models_win", None) is None:
                self.models_win = ToolWindow(ModelsPage, self,
                                             "autodj — Модели и компоненты",
                                             (1080, 760))
            self._sync_task_to_window(self.models_win)
            self.models_win.show()
            self.models_win.raise_()
            self.models_win.activateWindow()
            self.models_win.refresh()
        except Exception as e:  # noqa: BLE001
            self.statusBar().showMessage(f"Модели: {e}", 7000)

    def _open_collections_window(self) -> None:
        try:
            from .home_ui import CollectionsPage, ToolWindow

            if getattr(self, "collections_win", None) is None:
                self.collections_win = ToolWindow(
                    CollectionsPage, self, "autodj — Авто-коллекции",
                    (1080, 760))
            self._sync_task_to_window(self.collections_win)
            self.collections_win.show()
            self.collections_win.raise_()
            self.collections_win.activateWindow()
            self.collections_win.refresh()
        except Exception as e:  # noqa: BLE001
            self.statusBar().showMessage(f"Коллекции: {e}", 7000)

    def _refresh_tool_windows(self) -> None:
        for attr in ("home_win", "models_win", "collections_win"):
            w = getattr(self, attr, None)
            if w is None:
                continue
            try:
                if w.isVisible():
                    w.refresh()
            except Exception:  # noqa: BLE001
                pass

    def _show_page(self, name: str, save: bool = True) -> None:
        # совместимость со старым названием: теперь это отдельные окна
        self._ui_open_page(name)

    def _refresh_shell_status(self) -> None:
        self._refresh_tool_windows()

    def _main_begin(self, key: str, text: str = "", pct=None) -> None:
        try:
            self.busy_bar.begin(str(key), str(text or "Выполняется…"), pct)
        except Exception:  # noqa: BLE001
            pass

    def _main_update(self, key: str, text: str | None = None, pct=None) -> None:
        try:
            val = None if pct is None else float(pct)
            if val is not None and val < 0:
                val = None
            self.busy_bar.update(str(key), text, val)
        except Exception:  # noqa: BLE001
            pass

    def _main_end(self, key: str, ok: bool = True, text: str = "") -> None:
        try:
            self.busy_bar.end(str(key), bool(ok), str(text or ""))
        except Exception:  # noqa: BLE001
            pass

    def _tool_windows(self):
        out = []
        for attr in ("home_win", "models_win", "collections_win"):
            w = getattr(self, attr, None)
            if w is not None:
                out.append(w)
        return out

    def _broadcast_task_start(self, title: str, detail: str = "",
                              cancellable: bool = True) -> None:
        self._task_last = {"title": str(title), "detail": str(detail or ""),
                           "pct": None, "cancellable": bool(cancellable)}
        for w in self._tool_windows():
            try:
                w.begin_activity(title, detail, None, cancellable=cancellable)
            except Exception:  # noqa: BLE001
                pass

    def _broadcast_task_progress(self, detail: str, pct: float) -> None:
        self._task_last["detail"] = str(detail or "")
        self._task_last["pct"] = float(pct)
        for w in self._tool_windows():
            try:
                w.update_activity(detail, pct)
            except Exception:  # noqa: BLE001
                pass

    def _broadcast_task_finish(self, ok: bool, text: str) -> None:
        for w in self._tool_windows():
            try:
                w.finish_activity(ok, text)
            except Exception:  # noqa: BLE001
                pass

    def _sync_task_to_window(self, w) -> None:
        task = getattr(self, "tasks", None)
        if task is None or not task.active:
            return
        last = dict(getattr(self, "_task_last", {}) or {})
        title = str(last.get("title") or self._task_titles.get(task.active, "Задача"))
        detail = str(last.get("detail") or "Подготовка…")
        try:
            w.begin_activity(title, detail, last.get("pct"),
                             cancellable=bool(last.get("cancellable", True)))
        except Exception:  # noqa: BLE001
            pass

    def _on_task_progress(self, task_id: str, detail: str, pct: float) -> None:
        if hasattr(self, "task_strip"):
            self.task_strip.update_progress(detail, pct)
        self._broadcast_task_progress(detail, pct)
        if detail:
            try:
                self.statusBar().showMessage(str(detail))
            except Exception:  # noqa: BLE001
                pass

    def _on_task_cancel(self) -> None:
        try:
            if getattr(self, "tasks", None) is not None:
                self.tasks.cancel()
            if hasattr(self, "task_strip"):
                self.task_strip.cancel_button_clicked()
        except Exception:  # noqa: BLE001
            pass

    def _on_task_finished(self, task_id: str, ok: bool, msg: str, result) -> None:
        cb = getattr(self, "_task_callbacks", {}).pop(task_id, None)
        title = getattr(self, "_task_titles", {}).pop(task_id, "Задача")
        summary = ""
        cancelled_task = isinstance(result, dict) and bool(result.get("cancelled"))
        models_errors = False
        if str(task_id).startswith("models") and isinstance(result, list):
            bad = [r for r in result if isinstance(r, dict) and r.get("error")]
            models_errors = bool(bad)
            if models_errors:
                ok = False
                good = [r for r in result if isinstance(r, dict)
                        and not r.get("error") and not r.get("skipped")]
                msg = (f"Скачано: {len(good)}; ошибки ({len(bad)}): "
                       + "; ".join(str(r.get("error"))[:120] for r in bad[:2]))
        if cb is not None and (ok or cancelled_task):
            try:
                r = cb(result)
                if isinstance(r, str):
                    summary = r
            except Exception as e:  # noqa: BLE001
                ok = False
                msg = f"{type(e).__name__}: {e}"
        if cancelled_task:
            ok = False
            msg = str(summary or msg or "Отменено")
        if task_id == "scan" and not ok:
            self._scanning = False
        if str(task_id).startswith("models"):
            self._models_downloading = None
            self._refresh_tool_windows()
        finish_ok = bool(ok)
        finish_txt = str(summary or msg or ("Готово" if ok else "Ошибка"))
        if not ok:
            txt = str(msg or summary or "Ошибка")
            cancelled = "отмен" in txt.lower()
            finish_txt = txt
            if hasattr(self, "task_strip"):
                self.task_strip.finish(False, txt, title="Отменено" if cancelled else "")
            try:
                self.statusBar().showMessage(txt, 12000)
            except Exception:  # noqa: BLE001
                pass
        else:
            txt = str(summary or msg or "Готово")
            finish_txt = txt
            if hasattr(self, "task_strip"):
                self.task_strip.finish(True, txt, title=f"{title}: готово")
            try:
                self.statusBar().showMessage(txt, 9000)
            except Exception:  # noqa: BLE001
                pass
        self._broadcast_task_finish(finish_ok, finish_txt)
        self._task_last = {}
        try:
            self._refresh_shell_status()
        except Exception:  # noqa: BLE001
            pass

    def _run_task(self, task_id: str, title: str, fn, on_done=None,
                  cancellable: bool = True) -> bool:
        tasks = getattr(self, "tasks", None)
        if tasks is None:
            return False
        if not tasks.run(task_id, title, fn, cancellable):
            self.statusBar().showMessage(
                f"Уже выполняется: {self._task_titles.get(tasks.active, 'задача')} — "
                "дождитесь завершения или нажмите «Отмена»", 7000)
            return False
        self._task_callbacks[task_id] = on_done
        self._task_titles[task_id] = title
        if hasattr(self, "task_strip"):
            self.task_strip.start(title, "Подготовка…", cancellable=cancellable)
        self._broadcast_task_start(title, "Подготовка…", cancellable=cancellable)
        return True

    def _raise_library(self, focus_music: bool = False) -> None:
        try:
            if focus_music:
                if hasattr(self, "bottom") and hasattr(self, "libpanel"):
                    idx = self.bottom.indexOf(self.libpanel)
                    if idx >= 0:
                        self.bottom.setCurrentIndex(idx)
                if hasattr(self, "libpanel"):
                    try:
                        self.libpanel.library.search.setFocus()
                    except Exception:  # noqa: BLE001
                        pass
            self.show()
            self.raise_()
            self.activateWindow()
        except Exception:  # noqa: BLE001
            pass

    def _ui_open_page(self, name: str) -> None:
        name = str(name or "")
        if name == "models":
            self._open_models_window()
        elif name == "collections":
            self._open_collections_window()
        elif name == "home":
            self._open_overview_window()
        elif name == "music":
            self._raise_library(focus_music=True)
        else:
            self._raise_library(focus_music=False)

    def _ui_choose_music_folder(self) -> None:
        from ..workspace import resolve_music_dir

        start = resolve_music_dir(self.cfg)
        if not start.exists():
            cand = Path(str(self.cfg.get("music_dir") or ""))
            start = cand if cand.exists() else Path.home()
        path = QFileDialog.getExistingDirectory(
            self, "Выберите папку с музыкой", str(start))
        if path:
            self._start_scan(path, enrich=True)

    def _ui_scan_current(self) -> None:
        from ..workspace import resolve_music_dir

        mdir = resolve_music_dir(self.cfg)
        if not mdir.exists():
            self._ui_choose_music_folder()
            return
        self._start_scan(str(mdir), enrich=True)

    def _ui_enrich_library(self) -> None:
        from .. import workspace

        if getattr(self, "tasks", None) is not None and self.tasks.active:
            self.statusBar().showMessage("Дождитесь завершения текущей задачи", 5000)
            return

        def _work(progress, cancel):
            return workspace.enrich_library(self._db_file(), progress=progress,
                                            cancel=cancel, rebuild=True,
                                            force_heavy=True)

        def _done(res):
            res = res or {}
            try:
                self.library.refresh()
            except Exception:  # noqa: BLE001
                pass
            self._refresh_tool_windows()
            if res.get("cancelled"):
                return "Обогащение отменено"
            return (f"Обогащение готово: карточек {res.get('cards', 0)}, "
                    f"CLAP {res.get('clap', 0)}, смысл {res.get('text', 0)}, "
                    f"вайбы: {res.get('vibes', 'ок')}, дубли: {res.get('dups', 'ок')}")

        self._run_task("enrich", "Обогащение библиотеки", _work, _done,
                       cancellable=True)

    def _ui_build_collections(self, out_dir: str, kinds: list[str],
                              mode: str, include_all: bool = True) -> None:
        from .. import organizer

        if getattr(self, "tasks", None) is not None and self.tasks.active:
            self.statusBar().showMessage("Дождитесь завершения текущей задачи", 5000)
            return
        try:
            safe = Path(out_dir).expanduser().resolve()
        except Exception as e:  # noqa: BLE001
            self.statusBar().showMessage(f"Неверная папка коллекций: {e}", 7000)
            return
        self.cfg["collections_dir"] = str(safe)
        _save_cfg(self.cfg)

        def _work(progress, cancel):
            return organizer.build_collections(
                self._db_file(), safe, kinds=kinds, mode=mode,
                include_all=bool(include_all), progress=progress, cancel=cancel)

        def _done(res):
            if not isinstance(res, dict):
                return ""
            if res.get("cancelled"):
                txt = (f"Отменено: успело создаться {len(res.get('files') or [])} "
                       f"файлов в {res.get('output')}")
            elif str(res.get("mode")) == "m3u8":
                txt = (f"Готово: {res.get('playlists', 0)} плейлистов, "
                       f"{res.get('playlist_tracks', 0)} вхождений треков. "
                       f"Папка: {res.get('output')}")
            else:
                txt = (f"Готово: скопировано {res.get('copied', 0)}, "
                       f"ссылок {res.get('linked', 0)}, пропущено "
                       f"{res.get('skipped', 0)}, ошибок {res.get('missing', 0)}. "
                       f"Папка: {res.get('output')}")
            try:
                cw = getattr(self, "collections_win", None)
                if cw is not None:
                    cw.page.set_result(txt)
                    cw.refresh()
            except Exception:  # noqa: BLE001
                pass
            self._refresh_tool_windows()
            return txt

        self._run_task("collections", "Сборка коллекций", _work, _done,
                       cancellable=True)

    def _ui_download_models(self, ids: list[str]) -> None:
        from .. import models_manager

        ids = [str(x) for x in (ids or []) if x]
        if not ids:
            self.statusBar().showMessage("Нечего скачивать", 4000)
            return
        if getattr(self, "tasks", None) is not None and self.tasks.active:
            self.statusBar().showMessage("Дождитесь завершения текущей задачи", 5000)
            return
        self._models_downloading = ids[0] if len(ids) == 1 else "batch"

        def _work(progress, cancel):
            return models_manager.download_components(
                ids, progress=progress, cancel=cancel)

        def _done(res):
            rows = res or []
            errs = [r for r in rows if isinstance(r, dict) and r.get("error")]
            good = [r for r in rows if isinstance(r, dict) and not r.get("error")]
            if errs:
                msg = (f"Скачано: {len(good)}; ошибки ({len(errs)}): "
                       + "; ".join(str(r.get("error"))[:120] for r in errs[:2]))
            else:
                msg = f"Готово: скачано/проверено компонентов — {len(good)}"
            self._models_downloading = None
            self._refresh_tool_windows()
            return msg

        self._run_task("models:" + ",".join(ids),
                       "Скачивание моделей", _work, _done, cancellable=True)

    def _ui_download_missing_models(self) -> None:
        from .. import models_manager

        miss = models_manager.missing_downloadable(include_optional=False)
        if not miss:
            # если обязательные уже стоят, предложим рекомендуемые (например Whisper)
            miss = [c for c in models_manager.missing_downloadable(include_optional=True)
                    if c.get("id") != "conductor_4b"]
        if not miss:
            self.statusBar().showMessage(
                "Все обязательные модели уже установлены", 6000)
            return
        self._ui_download_models([c["id"] for c in miss])

    def _ui_open_director_quick(self, template_key: str, desc: str,
                                n_tracks: int = 14) -> None:
        self._open_director_window()
        w = getattr(self, "director_win", None)
        if w is None:
            return
        if self.director is not None:
            self.statusBar().showMessage(
                "Вечер уже идёт — управляйте в окне Директора", 6000)
            return
        try:
            w.sync_setup({
                "description": str(desc or ""),
                "template_key": str(template_key or ""),
                "n_tracks": int(n_tracks or 14),
                "mode": "advisor",
                "learn_from_user": True,
                "target_bpm": None,
            })
            w._on_start()
        except Exception as e:  # noqa: BLE001
            self.statusBar().showMessage(f"Директор: {e}", 8000)

    def _open_director_window(self):
        from .director_ui import DirectorWindow

        if self.director_win is None:
            self.director_win = DirectorWindow()
            self.director_win.start_requested.connect(self._director_start)
            self.director_win.command_requested.connect(self._director_command)
            self.director_win.retry_llm_requested.connect(
                self._retry_director_llm)
        if self.director is not None:
            self.director_win.set_session_active(True)
            self.director_win.sync_setup(self.director.state.to_dict())
            try:
                self.director_win.restore_chat(
                    self.director.state.chat_history,
                    self.director.state.session_id)
            except Exception:  # noqa: BLE001
                pass
            try:
                if not any(p.deck.playing for p in (self.deckA, self.deckB)):
                    self.director_win.set_status(
                        "Вечер восстановлен — нажмите ▶ Играть или ⏭ Дальше.")
                else:
                    self.director_win.set_status(
                        "вечер идёт — управляй кнопками или напиши в чат")
            except Exception:  # noqa: BLE001
                pass
            self._refresh_director_window()
        # прогреваем 9B в фоне, чтобы первый чат/запрос не ждал загрузки модели
        if not getattr(self, "_director_warm_started", False):
            self._director_warm_started = True
            self.director_win.set_llm_status(None, "9B: загружаю…")
            import threading

            threading.Thread(target=self._warm_director_llm,
                             daemon=True).start()
        elif getattr(self, "_director_warm_done", False):
            self.director_win.set_llm_status(
                bool(getattr(self, "_director_warm_ok", False)),
                str(getattr(self, "_director_warm_msg", "") or ""))
        self.director_win.show()
        self.director_win.raise_()
        self.director_win.activateWindow()

    def _director_llm_watchdog(self) -> None:
        """Если наш llama-server умер — тихо перезапускаем в фоне."""
        if self.director is None or not getattr(
                self, "_director_warm_started", False):
            return
        if getattr(self, "_director_llm_restarting", False):
            return
        try:
            from .. import llama_runtime

            alive = llama_runtime.process_alive()
        except Exception:  # noqa: BLE001
            return
        if alive is not False:
            return
        self._director_llm_restarting = True
        self._director_warm_done = False
        if self.director_win is not None:
            self.director_win.set_llm_status(None, "9B: перезапуск…")
        import threading

        def work():
            try:
                from .. import llama_runtime as lr

                lr.ensure_server()
                self.director_result.emit("llm_ready", {"ok": True})
            except Exception as e:  # noqa: BLE001
                self.director_result.emit("llm_ready", {
                    "ok": False, "error": str(e)})
            finally:
                self._director_llm_restarting = False

        threading.Thread(target=work, daemon=True).start()

    def _retry_director_llm(self) -> None:
        """Ручной повтор запуска локальной 9B из окна Director."""
        if getattr(self, "_director_llm_restarting", False):
            return
        self._director_warm_started = True
        self._director_warm_done = False
        self._director_warm_ok = None
        self._director_warm_msg = "9B: перезапуск…"
        win = self.director_win
        if win is not None:
            win.set_llm_status(None, "9B: перезапуск…")
        import threading

        threading.Thread(target=self._warm_director_llm, daemon=True).start()

    def _warm_director_llm(self) -> None:
        try:
            from .. import llama_runtime

            if not llama_runtime.available():
                self.director_result.emit("llm_ready", {
                    "ok": False, "error": "рантайм 9B не найден (нужен "
                    "runtime/llama и модель Qwen3.5-9B-Q4_K_M)"})
                return
            llama_runtime.ensure_server()
            self.director_result.emit("llm_ready", {"ok": True})
        except Exception as e:  # noqa: BLE001
            self.director_result.emit("llm_ready", {
                "ok": False, "error": str(e)})

    def _clear_director(self, reason: str = ""):
        if self.director is None:
            return
        self.director = None
        if self.director_win is not None:
            self.director_win.set_session_active(False)
            self.director_win.proposal_bar.setVisible(False)
            self.director_win._pending_actions = []
            self.director_win.set_status(reason or "сессия Director завершена")

    @staticmethod
    def _director_q_track(s: dict) -> dict:
        t = _q_track(s)
        for k in ("phase", "phase_index", "why", "bonus", "phase_role",
                  "critic", "critic_score"):
            if s.get(k) is not None:
                t[k] = s[k]
        return t

    def _director_public_track(self, t: dict) -> dict:
        return {
            "id": t.get("id"),
            "key": str(t.get("path") or "").replace("\\", "/").lower(),
            "name": t.get("name") or pretty_name(str(t.get("path") or "")),
            "bpm": t.get("bpm"), "camelot": t.get("camelot"),
            "energy_mean": t.get("energy_mean"),
            "phase": t.get("phase"), "phase_index": t.get("phase_index"),
            "phase_role": t.get("phase_role"), "why": t.get("why") or "",
            "critic": t.get("critic"),
            "critic_score": t.get("critic_score"),
        }

    def _director_upcoming_tracks(self) -> list[dict]:
        if not self.queue_tracks:
            return []
        start = self._q_idx + 1 if self._q_idx >= 0 else 0
        return list(self.queue_tracks[start:])

    def _director_sync_queued(self) -> None:
        if self.director is None:
            return
        try:
            self.director.set_queued(self._director_upcoming_tracks())
        except Exception:  # noqa: BLE001
            pass

    def _on_director_progress(self, key: str, text: str, pct: float) -> None:
        win = getattr(self, "director_win", None)
        if win is None:
            return
        try:
            win.update_activity(str(key), str(text), pct)
        except Exception:  # noqa: BLE001
            pass

    def _director_notify(self, text: str, ms: int = 6000) -> None:
        try:
            self.statusBar().showMessage(str(text), int(ms))
        except Exception:  # noqa: BLE001
            pass
        win = getattr(self, "director_win", None)
        if win is not None:
            try:
                win.set_status(str(text))
            except Exception:  # noqa: BLE001
                pass

    def _director_live_tick(self) -> None:
        d = self.director
        win = self.director_win
        if d is None or win is None:
            return
        try:
            if not win.isVisible():
                return
            before = int(d.state.phase_idx)
            try:
                d.sync_time()
            except Exception:  # noqa: BLE001
                pass
            if int(d.state.phase_idx) != before:
                ph = d.active_phase().get("label") or ""
                self._director_notify(f"Director: фаза — «{ph}»")
                new_idx = int(d.state.phase_idx)
                head_n = self._q_idx + 1 if self._q_idx >= 0 else 0
                head = list(self.queue_tracks[:head_n])
                tail = list(self.queue_tracks[head_n:])

                def _pi(x):
                    try:
                        return int(x.get("phase_index", new_idx))
                    except (TypeError, ValueError):
                        return new_idx

                # убираем из очереди треки уже завершённой фазы, но сохраняем
                # треки следующих фаз (в т.ч. перенесённые вручную)
                kept = [t for t in tail if _pi(t) >= new_idx]
                kept_active = [t for t in kept if _pi(t) == new_idx]
                if len(kept) != len(tail):
                    self.queue_tracks = head + kept
                    self._preloaded = None
                    self.queue.set_plan(self.mixer.master_bpm,
                                        self.queue_tracks)
                    if self._q_idx >= 0:
                        self.queue.mark(self._q_idx)
                    self._director_sync_queued()
                if not getattr(self, "_director_busy", False) \
                        and not getattr(self, "_director_chat_busy", False) \
                        and not self.mixer.fade_active():
                    if kept_active:
                        self._director_replan_async(
                            "phase_time", desired=4, append=True)
                    else:
                        self._director_replan_async("phase_time")
            pr = d.progress()
            win.refresh_live({
                "progress": pr,
                "paused": bool(d.state.paused),
                "playing": any(p.deck.playing for p in (self.deckA, self.deckB)),
                "auto": bool(self.auto),
                "can_rate": bool(self._rate_pair),
            })
        except Exception:  # noqa: BLE001
            pass

    def _refresh_director_window(self) -> None:
        win = self.director_win
        if win is None:
            return
        d = self.director
        if d is None:
            win.set_session_active(False)
            return
        try:
            pr = d.progress()
            upcoming = [self._director_public_track(t)
                        for t in self._director_upcoming_tracks()]
            # смысл песен (summary/themes) для карточки и чата
            cur = pr.get("current") or {}
            ids = []
            for item in [cur] + upcoming[:8]:
                tid = item.get("id") if isinstance(item, dict) else None
                if tid is not None:
                    try:
                        ids.append(int(tid))
                    except (TypeError, ValueError):
                        pass
            cards = d._lyrics_cards(ids)
            for item in [cur] + upcoming:
                if not isinstance(item, dict) or item.get("id") is None:
                    continue
                try:
                    info = cards.get(int(item["id"])) or {}
                except (TypeError, ValueError):
                    info = {}
                if info.get("summary"):
                    item["summary"] = info["summary"]
                if info.get("themes"):
                    item["themes"] = info["themes"]
            # звуковой паспорт и архетип
            try:
                from .. import music_archetypes, sound_cards

                ai = music_archetypes.get_archetype_index()
                for item in [cur] + upcoming:
                    if not isinstance(item, dict):
                        continue
                    key = item.get("key") or item.get("path") or ""
                    sc = sound_cards.get_card({"path": key})
                    if sc:
                        desc = sound_cards.descriptor(sc)
                        if desc:
                            item["sound_desc"] = desc
                        item["dance_proxy"] = sc.get("dance_proxy")
                        item["vocal_frac"] = sc.get("vocal_frac")
                    if ai is not None:
                        an = ai.name({"path": key})
                        if an:
                            item["archetype"] = an
                    try:
                        from ..vibe_facets import vibe_names

                        vn = vibe_names({"path": key}, top=2)
                        if vn:
                            item["vibes"] = vn
                    except Exception:  # noqa: BLE001
                        pass
            except Exception:  # noqa: BLE001
                pass
            pr["current"] = cur
            liked = list(getattr(d.state, "liked", None) or [])
            win.refresh({"progress": pr, "upcoming": upcoming,
                         "paused": bool(d.state.paused),
                         "playing": any(p.deck.playing for p in
                                        (self.deckA, self.deckB)),
                         "liked": liked,
                         "can_rate": bool(self._rate_pair),
                         "auto": bool(self.auto)})
        except Exception as e:  # noqa: BLE001
            win.set_status(f"Director: ошибка обновления: {e}")

    def _warn_autolib_license(self) -> None:
        if getattr(self, "_license_warned", False):
            return
        try:
            if not self.cfg.get("autolib_home_mode", True):
                return
            conn = dbmod.connect(APP_DB)
            try:
                n = int(conn.execute(
                    "SELECT COUNT(*) FROM track_origin WHERE commercial_ok=0"
                ).fetchone()[0] or 0)
            finally:
                conn.close()
            if n <= 0:
                return
            self._license_warned = True
            msg = (f"Внимание: в библиотеке {n} трек(ов) авто-библиотеки с "
                   "лицензией NC/ND (режим «для дома»). Для коммерческого "
                   "мероприятия включите в настройках авто-библиотеки режим "
                   "«только для мероприятий» или не используйте эти треки.")
            win = getattr(self, "director_win", None)
            if win is not None:
                win._append_chat("system", msg)
                win.set_status(msg)
            self.statusBar().showMessage(msg, 12000)
        except Exception:  # noqa: BLE001
            pass

    def _director_start(self, payload: dict) -> None:
        if self._director_busy or self._director_chat_busy:
            return
        self._warn_autolib_license()
        self._director_busy = True
        if self.director_win is not None:
            if getattr(self, "_director_warm_done", False):
                msg = "Director думает: понимает вечер, строит фазы и смысловой план…"
            else:
                msg = ("Director думает: первый запуск — загружаю 9B "
                       "(~40–60 с), затем строю фазы и смысловой план…")
            self.director_win.set_busy(True, msg, 5)
        import threading

        threading.Thread(target=self._director_start_worker,
                         args=(dict(payload or {}),), daemon=True).start()

    def _director_start_worker(self, payload: dict) -> None:
        try:
            from ..director import Director

            desc = str(payload.get("description") or "").strip()
            key = str(payload.get("template_key") or "").strip()
            raw_n = payload.get("n_tracks")
            try:
                n_in = int(raw_n) if raw_n not in (None, "") else 0
            except (TypeError, ValueError):
                n_in = 0
            n = 0 if n_in <= 0 else max(2, min(40, n_in))
            mode = str(payload.get("mode") or "advisor")
            learn = bool(payload.get("learn", True))
            bpm = payload.get("target_bpm")
            bpm = float(bpm) if bpm else None
            if key:
                self.director_progress.emit(
                    "busy", "Строю фазы по шаблону…", 15.0)
                d = Director.start_from_template(
                    None, key, description=desc, n_tracks=n, target_bpm=bpm,
                    mode=mode, learn_from_user=learn, db_path=APP_DB)
            else:
                self.director_progress.emit(
                    "busy", "9B понимает описание и выбирает фазы…", 15.0)
                d = Director.start_from_description(
                    None, desc, n_tracks=n, target_bpm=bpm, mode=mode,
                    learn_from_user=learn, db_path=APP_DB)
            self.director_progress.emit(
                "busy", "Фазы готовы — подбираю треки и проверяю стыки…", 50.0)
            horizon = n
            if horizon <= 0:
                planned = sum(int(p.get("planned") or 0)
                              for p in d.state.phases)
                horizon = max(8, min(40, planned or 14))
                if not key and desc:
                    horizon = max(horizon, 8)
            picks = d.build_initial(horizon=horizon)
            self.director_progress.emit("busy", "Формирую очередь…", 92.0)
            if not picks:
                total = 0
                try:
                    from .. import db as _dbm

                    _c = _dbm.connect(APP_DB)
                    total = int(_c.execute(
                        "SELECT COUNT(*) FROM tracks WHERE error IS NULL "
                        "AND kind='track'").fetchone()[0])
                    _c.close()
                except Exception:  # noqa: BLE001
                    pass
                msg = ("В библиотеке нет треков для вечера. Откройте "
                       "«☰ Обзор» → «Выбрать папку с музыкой» и просканируйте её."
                       if total == 0 else
                       "Не удалось подобрать треки под этот шаблон/описание — "
                       "попробуйте другой шаблон или расширьте библиотеку.")
                self.director_result.emit("started", {"ok": False, "error": msg})
                return
            self.director_result.emit("started", {"ok": True, "director": d,
                                                   "picks": picks,
                                                   "target_bpm": bpm})
        except Exception as e:  # noqa: BLE001
            self.director_result.emit("started", {"ok": False, "error": str(e)})

    def _director_stop_playback(self) -> None:
        """Остановить текущие деки/запланированный переход перед новым вечером."""
        try:
            self.mixer.reset_transport()
        except Exception:  # noqa: BLE001
            pass
        self._scheduled = False
        self._prev_panel = None
        self._sched_desc = ""
        for p in (self.deckA, self.deckB):
            try:
                if p.deck.playing:
                    p.deck.playing = False
                    p.play.setText("▶")
            except Exception:  # noqa: BLE001
                pass
            try:
                self.mixer.cancel_deck(p.which)
                p.deck.reset_fx()
            except Exception:  # noqa: BLE001
                pass
        try:
            self.mixer.clear_ramps()
        except Exception:  # noqa: BLE001
            pass
        self._preloaded = None
        self._preload_fails = 0
        self._q_idx = -1

    def _apply_director_initial(self, picks: list, target_bpm=None) -> None:
        self._director_stop_playback()
        tracks = [self._director_q_track(s) for s in (picks or [])]
        self.queue_tracks = tracks
        self._q_idx = -1
        self._preloaded = None
        self._preload_fails = 0
        self._extend_tried = -1
        if target_bpm:
            try:
                self.mixer.master_bpm = float(target_bpm)
            except (TypeError, ValueError):
                pass
        elif tracks:
            try:
                bpm0 = float(tracks[0].get("bpm") or 0.0)
                if bpm0 > 0:
                    self.mixer.master_bpm = bpm0
            except (TypeError, ValueError):
                pass
        try:
            self.bpm.setText(f"{self.mixer.master_bpm:.1f}")
        except Exception:  # noqa: BLE001
            pass
        self.queue.set_plan(self.mixer.master_bpm, tracks)
        if self.director is not None:
            self.director.set_queued(tracks)

    def _on_director_result(self, kind: str, payload) -> None:
        win = self.director_win
        payload = payload or {}
        if kind == "llm_ready":
            ok = bool(payload.get("ok"))
            self._director_warm_done = True
            self._director_warm_ok = ok
            try:
                self._refresh_tool_windows()
            except Exception:  # noqa: BLE001
                pass
            if ok:
                self._director_warm_msg = ""
            else:
                err = str(payload.get("error") or "недоступна")
                has4b = False
                try:
                    from .. import local_llm

                    has4b = bool(local_llm.available())
                except Exception:  # noqa: BLE001
                    has4b = False
                self._director_warm_msg = (
                    "9B: фолбэк (4B)" if has4b else "9B: недоступна (правила)")
            if win is not None:
                if ok:
                    win.set_llm_status(True)
                    if not win.session_active:
                        win.set_status("9B готова — можно начинать вечер.")
                    elif getattr(self, "_director_llm_restarting", False):
                        win.set_status("9B снова на связи — чат готов.")
                else:
                    err = str(payload.get("error") or "недоступна")
                    win.set_llm_status(False, self._director_warm_msg)
                    fallback_txt = ("локальной 4B" if has4b
                                    else "встроенных правилах/эвристиках")
                    win._append_chat(
                        "system", "9B-модель не запустилась (" + err[:160]
                        + f"). Director работает на {fallback_txt}. "
                        "Можно нажать «↻ 9B» в шапке, чтобы повторить запуск.")
            if not ok:
                self.statusBar().showMessage(
                    "Director: 9B недоступна — " + str(payload.get("error") or "")[:120])
            return
        if kind == "insight":
            self._director_insight_busy = False
            if win is not None:
                if payload.get("ok"):
                    win.end_activity("insight", True, "Диагностика готова")
                    win.show_insight(payload.get("data") or {})
                else:
                    err = str(payload.get("error") or "ошибка диагностики")
                    win.end_activity("insight", False,
                                     "Диагностика: " + err[:70])
                    win._append_chat(
                        "system", "Не удалось собрать диагностику: " + err)
            return
        if kind == "started":
            self._director_busy = False
            if win is not None:
                win.set_busy(False)
            if not payload.get("ok"):
                err = str(payload.get("error") or "не удалось запустить вечер")
                if win is not None:
                    win.set_status("Director: " + err)
                    win._append_chat("system", "Не удалось начать вечер: " + err)
                self.statusBar().showMessage("Director: " + err)
                return
            d = payload["director"]
            picks = payload.get("picks") or []
            self.director = d
            self._apply_director_initial(picks, payload.get("target_bpm"))
            if win is not None:
                win.set_session_active(True)
                win.set_status("вечер идёт — управляй кнопками или напиши в чат")
                win._pending_actions = []
                win.proposal_bar.setVisible(False)
                ph = d.active_phase().get("label")
                desc = d.state.description or d.state.template_name
                win._append_chat(
                    "system",
                    f"Вечер начат: «{d.state.template_name}» · фаз: "
                    f"{len(d.state.phases)} · {desc[:140]}. В очереди "
                    f"{len(self.queue_tracks)} треков (фаза «{ph}»).")
                self._refresh_director_window()
            ph = d.active_phase().get("label")
            self.statusBar().showMessage(
                f"Director: «{d.state.template_name}» · "
                f"{len(self.queue_tracks)} треков · фаза «{ph}» · запускаю…")
            # Director-вечер сам играет и сводит очередь; AUTO включаем сразу
            if not self.bauto.isChecked():
                self.bauto.setChecked(True)
            else:
                self.auto = True
                if self.director_win is not None:
                    self._refresh_director_window()
            QTimer.singleShot(350, self._director_autostart)
            return

        if kind == "chat":
            self._director_chat_busy = False
            if win is not None:
                win.on_chat_result(payload)
            if payload.get("applied") and self.director is not None \
                    and not payload.get("error"):
                self._director_replan_async("chat")
            else:
                self._refresh_director_window()
            return

        if kind == "actions":
            self._director_busy = False
            applied = payload.get("applied") or []
            if win is not None:
                win.set_busy(False)
                if payload.get("error"):
                    win._append_chat("system", "Ошибка Director: "
                                     + str(payload["error"]))
                else:
                    win.on_actions_applied(applied, payload.get("warnings") or [])
            if self.director is not None and applied:
                self._director_replan_async("actions")
            else:
                self._refresh_director_window()
            return

        if kind == "replan":
            self._director_busy = False
            if win is not None:
                win.set_busy(False)
            if not payload.get("ok"):
                err = str(payload.get("error") or "не удалось пересобрать очередь")
                if win is not None:
                    win.set_status("Director: " + err)
                self.statusBar().showMessage("Director: " + err)
                self._refresh_director_window()
                return
            self._apply_director_replan(payload.get("picks") or [],
                                        bool(payload.get("append")))
            return

    def _director_replan_async(self, reason: str, desired: int | None = None,
                               append: bool = False) -> None:
        if self.director is None or self._director_busy:
            return
        self._director_busy = True
        _labels = {
            "fill": "Добираю треки в очередь…",
            "not_this": "Заменяю убранный трек…",
            "reject": "Подбираю замену отклонённому треку…",
            "phase_planned": "Перестраиваю очередь под фазу…",
            "set_phase": "Переключаю фазу и собираю очередь…",
            "diversify": "Разбавляю подборку другими песнями…",
            "extend": "Добираю следующие треки…",
            "resume": "Продолжаю план и добираю треки…",
            "extend_time": "Продлеваю вечер и добираю треки…",
            "settings": "Применяю настройки и пересобираю очередь…",
        }
        text = _labels.get(str(reason), "Director пересобирает очередь…")
        if self.director_win is not None:
            self.director_win.set_busy(True, text, 10)
        try:
            self.statusBar().showMessage(text)
        except Exception:  # noqa: BLE001
            pass
        head_n = self._q_idx + 1 if self._q_idx >= 0 else 0
        try:
            default_h = max(2, int(getattr(
                self.director.state, "auto_horizon", 4) or 4))
        except (TypeError, ValueError, AttributeError):
            default_h = 4
        if desired is None:
            desired = (default_h if append
                       else max(default_h, len(self.queue_tracks) - head_n))
        import threading

        threading.Thread(
            target=self._director_replan_worker,
            args=(self.director, int(desired), bool(append), str(reason)),
            daemon=True).start()

    def _director_replan_worker(self, d, desired: int, append: bool,
                                reason: str) -> None:
        try:
            self.director_progress.emit(
                "busy", "Подбираю треки и проверяю стыки…", 55.0)
            if append:
                picks = d.extend_queue(horizon=desired)
            else:
                d.set_queued([])
                picks = d.extend_queue(horizon=desired)
            self.director_progress.emit("busy", "Формирую очередь…", 95.0)
            self.director_result.emit("replan", {
                "ok": True, "picks": picks, "append": append, "reason": reason})
        except Exception as e:  # noqa: BLE001
            self.director_result.emit("replan", {"ok": False, "error": str(e)})

    def _apply_director_replan(self, picks: list, append: bool) -> None:
        d = self.director
        if d is None:
            return
        new_tracks = [self._director_q_track(s) for s in (picks or [])]
        head_n = self._q_idx + 1 if self._q_idx >= 0 else 0
        head = list(self.queue_tracks[:head_n])
        old_tail = list(self.queue_tracks[head_n:])
        if append:
            if new_tracks:
                head_n2 = head_n
                head2 = list(self.queue_tracks[:head_n2])
                tail2 = list(self.queue_tracks[head_n2:]) + new_tracks

                def _pi2(x):
                    try:
                        return int(x.get("phase_index"))
                    except (TypeError, ValueError):
                        return 10 ** 6

                if all(x.get("phase_index") is not None for x in tail2):
                    tail2 = sorted(tail2, key=_pi2)
                self.queue_tracks = head2 + tail2
                self.queue.set_plan(self.mixer.master_bpm, self.queue_tracks)
                if self._q_idx >= 0:
                    self.queue.mark(self._q_idx)
                self._director_sync_queued()
                self._director_notify(
                    f"Director: добавлено {len(new_tracks)} треков в очередь")
                if getattr(self, "_director_next_after_extend", False):
                    self._director_next_after_extend = False
                    QTimer.singleShot(
                        120, lambda: self._director_start_playing_index(
                            self._q_idx + 1, mode="next"))
            else:
                self._director_next_after_extend = False
                if reason == "extend":
                    self._director_notify(
                        "Director: в текущей фазе очередь уже заполнена")
                else:
                    self._director_notify(
                        "Director: в текущей фазе очередь уже заполнена")
            self._refresh_director_window()
            return
        if not new_tracks and old_tail:
            # пустой результат (например, пауза плана) не должен стирать хвост
            self._director_sync_queued()
            self._director_notify(
                "Director: план на удержании — очередь сохранена")
            self._refresh_director_window()
            if self.director_win is not None:
                self.director_win.set_busy(False)
            return
        self.queue_tracks = head + new_tracks
        self._preloaded = None
        self._preload_fails = 0
        self.queue.set_plan(self.mixer.master_bpm, self.queue_tracks)
        if self._q_idx >= 0:
            self.queue.mark(self._q_idx)
        self._director_sync_queued()
        ph = d.active_phase().get("label")
        self._director_notify(
            f"Director: очередь обновлена — {len(new_tracks)} впереди · фаза «{ph}»")
        if self.director_win is not None:
            self.director_win.set_busy(False)
        if (self.auto and self._q_idx >= 0 and new_tracks
                and not self.mixer.fade_active() and not self._scheduled):
            QTimer.singleShot(150, lambda: self._preload_next(self._q_idx + 1))
        self._refresh_director_window()

    def _director_chat_worker(self, d, text: str, upcoming: list) -> None:
        try:
            self.director_progress.emit(
                "chat", "Director думает над ответом…", -1.0)
            res = d.ask(text, upcoming=upcoming,
                        apply=(str(d.state.mode) == "auto"))
            self.director_progress.emit("chat", "Оформляю ответ…", 95.0)
            self.director_result.emit("chat", res)
        except Exception as e:  # noqa: BLE001
            self.director_result.emit("chat", {"error": str(e)})

    def _director_apply_worker(self, d, actions: list) -> None:
        try:
            self.director_progress.emit(
                "busy", "Director применяет действие…", 35.0)
            applied = d.apply_actions(actions)
            self.director_progress.emit("busy", "Готово", 95.0)
            self.director_result.emit("actions", {
                "applied": applied,
                "warnings": list(getattr(d, "last_apply_warnings", []) or [])})
        except Exception as e:  # noqa: BLE001
            self.director_result.emit("actions", {"applied": [], "error": str(e)})

    def _director_diagnose_worker(self, d, upcoming: list, now_ts: float,
                                  llm_info: dict) -> None:
        try:
            data = d.diagnose(now=now_ts, upcoming=upcoming)
            data["llm"] = dict(llm_info or {})
            self.director_result.emit("insight", {"ok": True, "data": data})
        except Exception as e:  # noqa: BLE001
            self.director_result.emit("insight", {"ok": False, "error": str(e)})

    def _director_apply_settings(self, settings: dict) -> None:
        d = self.director
        if d is None:
            return
        st = d.state
        s = dict(settings or {})
        try:
            old_replan_vals = (
                round(float(st.energy_shift or 0.0), 4),
                round(float(getattr(st, "diversify", 0.0) or 0.0), 4),
                st.target_bpm and round(float(st.target_bpm), 3),
                dict(getattr(st, "context_skips", {}) or {}),
            )
            if "adaptive" in s:
                st.adaptive = bool(s["adaptive"])
            if "learn_from_user" in s:
                st.learn_from_user = bool(s["learn_from_user"])
            if "energy_shift" in s:
                try:
                    st.energy_shift = max(-0.6, min(
                        0.6, float(s["energy_shift"])))
                except (TypeError, ValueError):
                    pass
            if "diversify" in s:
                try:
                    st.diversify = max(0.0, min(
                        1.0, float(s["diversify"])))
                except (TypeError, ValueError):
                    pass
            if "auto_horizon" in s:
                try:
                    st.auto_horizon = max(2, min(12, int(s["auto_horizon"])))
                except (TypeError, ValueError):
                    pass
            if "target_bpm" in s:
                raw = str(s.get("target_bpm") or "").strip().replace(",", ".")
                if not raw:
                    st.target_bpm = None
                else:
                    try:
                        bpm_v = float(raw)
                        if bpm_v > 0:
                            st.target_bpm = bpm_v
                    except ValueError:
                        pass
            if s.get("reset_context_skips"):
                st.context_skips = {}
            st.needs_replan = True
            st.updated_ts = time.time()
            if st.target_bpm:
                self.mixer.master_bpm = float(st.target_bpm)
                try:
                    self.bpm.setText(f"{float(st.target_bpm):.1f}")
                except Exception:  # noqa: BLE001
                    pass
            parts = [
                "адаптация " + ("вкл" if st.adaptive else "выкл"),
                "обучение " + ("вкл" if getattr(st, "learn_from_user", True)
                               else "выкл"),
                f"энергия {float(st.energy_shift or 0):+.2f}",
                f"разнообразие {float(getattr(st, 'diversify', 0.0) or 0):.2f}",
                "BPM " + (f"{float(st.target_bpm):.1f}" if st.target_bpm
                          else "авто"),
                f"очередь {int(getattr(st, 'auto_horizon', 4) or 4)}",
            ]
            if s.get("reset_context_skips"):
                parts.append("контекстные пропуски сброшены")
            msg = "Настройки Director: " + ", ".join(parts)
            win = self.director_win
            if win is not None:
                win.sync_setup(st.to_dict())
                win._append_chat("system", msg)
            self._director_notify("Director: " + msg)
            self._refresh_director_window()
            new_vals = (
                round(float(st.energy_shift or 0.0), 4),
                round(float(getattr(st, "diversify", 0.0) or 0.0), 4),
                st.target_bpm and round(float(st.target_bpm), 3),
                dict(getattr(st, "context_skips", {}) or {}),
            )
            if (old_replan_vals != new_vals
                    and not getattr(self, "_director_busy", False)
                    and not getattr(self, "_director_chat_busy", False)
                    and not getattr(st, "paused", False)):
                self._director_replan_async("settings")
        except Exception as e:  # noqa: BLE001
            self.statusBar().showMessage(f"Director настройки: {e}")

    def _finish_preview_activity(self, token: int, text: str) -> None:
        if token != getattr(self, "_preview_token", 0):
            return
        self._main_end("preview", True, str(text or "Прослушивание завершено"))
        win = getattr(self, "director_win", None)
        if win is not None:
            try:
                win.end_activity("preview", True,
                                 str(text or "Прослушивание завершено"))
            except Exception:  # noqa: BLE001
                pass

    def _on_preview_state(self, ok: bool, text: str) -> None:
        txt = str(text or "")
        try:
            self.statusBar().showMessage(txt)
        except Exception:  # noqa: BLE001
            pass
        win = getattr(self, "director_win", None)
        if not ok:
            self._main_end("preview", False, txt or "Прослушивание не удалось")
            if win is not None:
                try:
                    win.end_activity("preview", False,
                                     txt or "Прослушивание не удалось")
                except Exception:  # noqa: BLE001
                    pass
            return
        self._main_update("preview", txt, 100)
        if win is not None:
            try:
                win.update_activity("preview", txt, 100)
            except Exception:  # noqa: BLE001
                pass
        token = int(getattr(self, "_preview_token", 0))
        QTimer.singleShot(10100,
                          lambda t=token, m=txt: self._finish_preview_activity(t, m))

    def _director_preview_stop(self) -> None:
        try:
            self.mixer.preview_stop()
        except Exception:  # noqa: BLE001
            pass
        self._preview_token = int(getattr(self, "_preview_token", 0)) + 1
        self._main_end("preview", True, "Прослушивание остановлено")
        win = getattr(self, "director_win", None)
        if win is not None:
            try:
                win.end_activity("preview", True, "Прослушивание остановлено")
            except Exception:  # noqa: BLE001
                pass
        try:
            self.statusBar().showMessage("прослушка остановлена")
        except Exception:  # noqa: BLE001
            pass

    def _director_preview_key(self, key: str) -> None:
        if self.director is None:
            return
        k = str(key or "").replace("\\", "/").lower()
        if not k:
            self._director_notify("Director: выберите трек для прослушивания")
            return
        meta = None
        panel_match = None
        for p in (self.deckA, self.deckB):
            mm = p.deck.meta or {}
            if str(mm.get("path") or "").replace("\\", "/").lower() == k:
                meta = dict(mm)
                panel_match = p
                break
        if meta is None:
            for t in self.queue_tracks:
                if str(t.get("path") or "").replace("\\", "/").lower() == k:
                    meta = dict(t)
                    break
        if meta is None:
            cur = dict((self.director.state.current_meta or {}))
            if str(cur.get("path") or "").replace("\\", "/").lower() == k:
                meta = cur
        if meta is None:
            self._director_notify("Director: трек не найден для прослушивания")
            return
        path = str(meta.get("path") or "")
        if not path:
            self._director_notify("Director: у трека нет пути")
            return
        name = str(meta.get("name") or Path(path).name)
        start = 0.0
        if panel_match is not None:
            try:
                start = max(0.0, float(panel_match.deck.seconds() or 0.0))
            except Exception:  # noqa: BLE001
                start = 0.0
        else:
            try:
                mi = float(meta.get("mix_in") or 0.0)
                dur = float(meta.get("duration") or 0.0)
                start = mi if (dur <= 0 or mi < max(0.0, dur - 12.0)) else 0.0
            except (TypeError, ValueError):
                start = 0.0
        self._preview_token = int(getattr(self, "_preview_token", 0)) + 1
        msg = f"Прослушивание: {name} (10 с)…"
        self._main_begin("preview", msg, None)
        win = getattr(self, "director_win", None)
        if win is not None:
            try:
                win.begin_activity("preview", msg, None)
            except Exception:  # noqa: BLE001
                pass
        cache = getattr(self, "_preview_cache", None)
        if cache and cache[0] == path:
            try:
                self.mixer.preview_start(cache[1], start, 10.0)
                self._on_preview_state(True, f"Прослушивание: {name} (10 с)")
            except Exception as e:  # noqa: BLE001
                self._on_preview_state(False, f"Прослушивание не удалось: {e}")
            return
        import threading

        def work():
            try:
                y = load_audio(path, self.mixer.sr)
            except Exception as e:  # noqa: BLE001
                self.preview_state.emit(
                    False, f"Прослушивание не удалось: {e}")
                return
            self._preview_cache = (path, y)
            try:
                self.mixer.preview_start(y, start, 10.0)
            except Exception as e:  # noqa: BLE001
                self.preview_state.emit(
                    False, f"Прослушивание не удалось: {e}")
                return
            self.preview_state.emit(
                True, f"Прослушивание: {name} (10 с)")

        threading.Thread(target=work, daemon=True).start()

    def _director_observe_manual_skip(self, reason: str = "next") -> None:
        d = self.director
        if d is None:
            return
        panel = self._playing_panel()
        if panel is None or not panel.deck.meta:
            return
        meta = dict(panel.deck.meta)
        try:
            dur = float(panel.deck.duration() or meta.get("duration") or 0.0)
            secs = float(panel.deck.seconds() or 0.0)
        except (TypeError, ValueError):
            return
        if dur <= 15.0:
            return
        frac = secs / dur
        if frac >= 0.72:
            return
        try:
            d.observe_reaction(
                "skip", track=meta.get("path") or meta.get("key") or "",
                note=(f"вручную: {fmt_time(secs)} из {fmt_time(dur)} "
                      f"({int(round(frac * 100))}%)"),
                view_progress=round(frac, 2), reason=str(reason or "next"),
                now=time.time())
        except Exception:  # noqa: BLE001
            pass

    def _director_rate_transition(self, vote: int) -> None:
        if self.director is None:
            return
        if not self._rate_pair:
            self._director_notify(
                "Director: сейчас нет перехода для оценки — оцените после "
                "планирования/перехода")
            return
        self._rate_transition(int(vote))

    def _director_command(self, kind: str, value=None) -> None:
        if self.director is None:
            if self.director_win is not None:
                self.director_win.set_status("Сначала начни вечер.")
            return
        win = self.director_win
        kind = str(kind or "")
        if kind == "show_insight":
            if getattr(self, "_director_insight_busy", False):
                return
            self._director_insight_busy = True
            if win is not None:
                try:
                    win.begin_activity("insight",
                                       "Собираю, что видит Director…", None)
                except Exception:  # noqa: BLE001
                    pass
            if not getattr(self, "_director_warm_done", False):
                llm_info = {"ok": None, "text": "9B: загружается/прогревается…"}
            elif getattr(self, "_director_warm_ok", False):
                llm_info = {"ok": True, "text": "готова (9B)"}
            else:
                llm_info = {
                    "ok": False,
                    "text": str(getattr(self, "_director_warm_msg", "")
                                or "недоступна (правила)")}
            upcoming = [dict(t) for t in self._director_upcoming_tracks()]
            import threading

            threading.Thread(
                target=self._director_diagnose_worker,
                args=(self.director, upcoming, time.time(), llm_info),
                daemon=True).start()
            return
        if kind == "preview_selected":
            self._director_preview_key(str(value or ""))
            return
        if kind == "stop_preview":
            self._director_preview_stop()
            return
        if kind == "rate_transition":
            self._director_rate_transition(int(value or 0) or 1)
            return
        if kind == "apply_settings":
            self._director_apply_settings(dict(value or {}))
            return
        if kind == "transport_play_pause":
            self._director_play_pause()
            return
        if kind == "transport_next":
            self._director_play_next()
            return
        if kind == "play_track":
            self._director_play_key(value)
            return
        if kind == "set_auto":
            on = bool(value)
            if self.bauto.isChecked() != on:
                self.bauto.setChecked(on)
            else:
                self.auto = on
            if on and not any(p.deck.playing for p in
                              (self.deckA, self.deckB)):
                QTimer.singleShot(80, self._director_autostart)
            self._refresh_director_window()
            return
        if kind == "set_mode":
            mode = str(value or "advisor")
            if mode not in ("auto", "advisor", "manual"):
                return
            self.director.state.mode = mode
            self.director.state.updated_ts = time.time()
            names = {"auto": "Авто", "advisor": "Советник",
                     "manual": "Вручную"}
            msg = f"Режим Director: {names[mode]}"
            if win is not None:
                win._append_chat(
                    "system", msg + (" — предложения применяю сам."
                                     if mode == "auto" else
                                     " — действия предлагаю, применяешь кнопкой."
                                     if mode == "advisor" else
                                     " — только отвечаю и анализирую."))
                win.set_status(msg)
            self.statusBar().showMessage(msg)
            try:
                self.director._log_event("mode", mode=mode)
            except Exception:  # noqa: BLE001
                pass
            self._refresh_director_window()
            return
        if kind == "set_learn":
            on = bool(value)
            self.director.state.learn_from_user = on
            self.director.state.updated_ts = time.time()
            msg = "Обучение у диджея: " + ("включено" if on else "выключено")
            if win is not None:
                win._append_chat("system", msg + (
                    " — оценки и правила из чата учитываются в памяти."
                    if on else " — новый опыт не записываю."))
                win.set_status(msg)
            self.statusBar().showMessage("Director: " + msg)
            self._refresh_director_window()
            return
        if kind == "chat":
            if self._director_chat_busy or self._director_busy:
                return
            text = str(value or "").strip()
            if not text:
                return
            self._director_chat_busy = True
            if win is not None:
                if not getattr(self, "_director_warm_done", False):
                    win._append_chat(
                        "system",
                        "9B-модель ещё прогревается: первый ответ может занять "
                        "до минуты, дальше отвечает за 1–2 секунды.")
                win.set_chat_busy(True)
                try:
                    win.update_activity("chat", "Director думает над ответом…", None)
                except Exception:  # noqa: BLE001
                    pass
            upcoming = [self._director_public_track(t)
                        for t in self._director_upcoming_tracks()[:8]]
            import threading

            threading.Thread(
                target=self._director_chat_worker,
                args=(self.director, text, upcoming), daemon=True).start()
            return
        if kind == "apply_actions":
            if self._director_busy:
                return
            actions = list(value or [])
            if not actions:
                return
            self._director_busy = True
            if win is not None:
                win.set_busy(True, "Director применяет действие…", 20)
                try:
                    win.update_activity("busy", "Director применяет действие…", 20)
                except Exception:  # noqa: BLE001
                    pass
            import threading

            threading.Thread(
                target=self._director_apply_worker,
                args=(self.director, actions), daemon=True).start()
            return
        if self._director_busy or self._director_chat_busy:
            return
        if kind == "fill":
            try:
                want = int(value) if value else max(2, int(getattr(
                    self.director.state, "auto_horizon", 4) or 4))
            except (TypeError, ValueError):
                want = 4
            self._director_replan_async("fill", desired=want, append=True)
            return
        d = self.director
        now = time.time()
        if kind in ("not_this", "reject") and not value:
            self._director_notify(
                "Director: выберите трек в очереди, чтобы убрать его; "
                "для пропуска текущего напишите в чат «убери этот трек»")
            return
        try:
            if kind == "move_phase":
                info = value if isinstance(value, dict) else {}
                res = d.move_queued_to_phase(
                    info.get("key") if isinstance(info, dict) else None,
                    info.get("phase") if isinstance(info, dict) else None,
                    now=now)
            else:
                res = d.feedback(kind, value=value, now=now)
        except Exception as e:  # noqa: BLE001
            self.statusBar().showMessage(f"Director: {e}")
            return
        if kind in ("not_this", "reject"):
            if value:
                k = str(value).replace("\\", "/").lower()
                removed = False
                for i in range(len(self.queue_tracks) - 1,
                               max(self._q_idx, -1), -1):
                    if str(self.queue_tracks[i].get("path") or "").replace(
                            "\\", "/").lower() == k:
                        del self.queue_tracks[i]
                        removed = True
                        break
                if removed:
                    self._preloaded = None
                    self.queue.set_plan(self.mixer.master_bpm, self.queue_tracks)
                    if self._q_idx >= 0:
                        self.queue.mark(self._q_idx)
            say = str(res.get("say") or ("не то" if kind == "not_this"
                                         else "трек заменён"))
            if win is not None and kind == "reject":
                win._append_chat("system", "Director: " + say)
            self._director_notify(f"Director: {say}")
            self._director_replan_async(kind)
            return
        if kind == "move_phase":
            say = str(res.get("say") or "фаза трека не изменена")
            if res.get("ok") and res.get("changed"):
                info = value if isinstance(value, dict) else {}
                k = str(info.get("key") or "").replace("\\", "/").lower()
                try:
                    tgt = int(res.get("phase_idx"))
                except (TypeError, ValueError):
                    tgt = -1
                found = -1
                for i in range(len(self.queue_tracks) - 1,
                               max(self._q_idx, -1), -1):
                    if str(self.queue_tracks[i].get("path") or "").replace(
                            "\\", "/").lower() == k:
                        found = i
                        break
                if found >= 0 and 0 <= tgt < len(d.state.phases):
                    ph = d.state.phases[tgt]
                    t = self.queue_tracks[found]
                    t["phase"] = ph.get("label")
                    t["phase_index"] = tgt
                    roles = ph.get("roles") or ["main"]
                    t["phase_role"] = (roles[0] if isinstance(
                        roles, (list, tuple)) and roles else str(roles))
                    head_n = self._q_idx + 1 if self._q_idx >= 0 else 0
                    head = list(self.queue_tracks[:head_n])
                    tail = list(self.queue_tracks[head_n:])

                    def _pi(x):
                        try:
                            return int(x.get("phase_index"))
                        except (TypeError, ValueError):
                            return int(d.state.phase_idx)

                    tail = sorted(tail, key=_pi)
                    self.queue_tracks = head + tail
                    self._preloaded = None
                    self.queue.set_plan(self.mixer.master_bpm,
                                        self.queue_tracks)
                    if self._q_idx >= 0:
                        self.queue.mark(self._q_idx)
                    self._director_sync_queued()
                    self._director_notify(f"Director: {say}")
                else:
                    self._director_notify(f"Director: {say}")
            else:
                self._director_notify(f"Director: {say}")
            if win is not None:
                win._append_chat("system", "Director: " + say)
            self._refresh_director_window()
            return
        if kind in ("more_energy", "calmer", "next_phase", "diversify",
                    "phase_planned", "set_phase"):
            say = str(res.get("say") or kind)
            if win is not None and kind in ("diversify", "phase_planned",
                                             "set_phase"):
                win._append_chat("system", "Director: " + say)
            self._director_notify(f"Director: {say}")
            if kind == "phase_planned" and (
                    not res.get("ok") or "без изменений" in say):
                self._refresh_director_window()
                return
            self._director_replan_async(kind)
            return
        if kind in ("pause", "resume", "extend_time"):
            self._director_notify(f"Director: {res.get('say') or kind}")
            if kind == "resume":
                self._extend_tried = -1
                if (self._q_idx >= 0
                        and self._q_idx + 1 >= len(self.queue_tracks)
                        and not getattr(self, "_director_busy", False)
                        and not getattr(self, "_director_chat_busy", False)):
                    self._director_replan_async("resume", append=True)
            elif (kind == "extend_time"
                  and not getattr(self.director.state, "paused", False)
                  and not getattr(self, "_director_busy", False)
                  and not getattr(self, "_director_chat_busy", False)):
                self._director_replan_async("extend_time", append=True)
            self._refresh_director_window()
            return
        if kind in ("like", "dislike"):
            if win is not None and res.get("say"):
                win._append_chat("system", str(res.get("say")))
        self._director_notify(f"Director: {res.get('say') or kind}")
        self._refresh_director_window()

    def _director_track_started(self, track: dict, row: dict | None = None,
                                future: list | None = None) -> None:
        d = self.director
        if d is None:
            return
        meta = dict(track or {})
        if row:
            for k in ("id", "path", "duration", "bpm", "camelot",
                      "energy_mean"):
                if row.get(k) is not None:
                    meta[k] = row.get(k)
            if row.get("name") and not meta.get("name"):
                meta["name"] = row.get("name")
        try:
            d.on_track_started(meta, now=time.time())
        except Exception as e:  # noqa: BLE001
            self.statusBar().showMessage(f"Director: {e}")
            return
        if future is None:
            future = self._director_upcoming_tracks()
        try:
            d.set_queued(future)
        except Exception:  # noqa: BLE001
            pass
        self._refresh_director_window()

    def _director_auto_playing(self, meta: dict) -> None:
        d = self.director
        if d is None or not meta:
            return
        mid = meta.get("id")
        mpath = str(meta.get("path") or "").replace("\\", "/").lower()
        found = -1
        for i, t in enumerate(self.queue_tracks):
            if mid is not None and t.get("id") == mid:
                found = i
                break
            if (mpath and str(t.get("path") or "").replace("\\", "/").lower()
                    == mpath):
                found = i
                break
        if found < 0:
            return
        key = (str(self.queue_tracks[found].get("path") or "")
               .replace("\\", "/").lower() or mpath)
        if d.state.current == key:
            return
        self._director_track_started(self.queue_tracks[found], dict(meta),
                                     future=self.queue_tracks[found + 1:])

    def _director_autostart(self) -> None:
        """Запустить первый трек очереди Director, если ещё ничего не играет."""
        if self.director is None or not self.queue_tracks:
            return
        if any(p.deck.playing for p in (self.deckA, self.deckB)):
            return
        if self._q_idx >= 0:
            return
        if self.mixer.fade_active() or self._scheduled:
            QTimer.singleShot(600, self._director_autostart)
            return
        if getattr(self, "_director_loading", False):
            return
        # битые/обрезанные файлы не должны стопорить старт вечера: пропускаем
        self._director_start_playing_index(0, mode="autostart")

    def _director_start_playing_index(self, idx: int, mode: str = "next",
                                      skipped: int = 0) -> None:
        if self.director is None and mode != "queue":
            return
        if idx < 0 or idx >= len(self.queue_tracks):
            if mode == "next":
                self._director_notify("Director: следующих треков нет")
            elif mode == "autostart":
                self._director_notify("Director: очередь пуста")
            return
        if getattr(self, "_director_loading", False):
            return

        def _bad(_idx=None):
            if not (0 <= idx < len(self.queue_tracks)):
                return
            bad = self.queue_tracks.pop(idx)
            self._preload_fails = 0
            self.queue.set_plan(self.mixer.master_bpm, self.queue_tracks)
            if self._q_idx >= 0:
                self.queue.mark(self._q_idx)
            self._director_sync_queued()
            self._director_notify(
                f"не читается: {bad.get('name', 'трек')} — пропускаю")
            if mode == "key":
                self._refresh_director_window()
                return
            if skipped + 1 < 12 and idx < len(self.queue_tracks):
                QTimer.singleShot(
                    60, lambda: self._director_start_playing_index(
                        idx, mode=mode, skipped=skipped + 1))
            else:
                self._refresh_director_window()

        def _ok(_idx=None):
            self._refresh_director_window()

        if not self._play_queue_async(idx, on_ok=_ok, on_fail=_bad):
            _bad(idx)

    def _director_play_pause(self) -> None:
        if self.director is None:
            return
        if self.mixer.fade_active():
            self._director_notify(
                "Director: идёт переход — пауза будет доступна через секунду")
            return
        if self._scheduled:
            self._cancel_planned_transition()
        playing = [p for p in (self.deckA, self.deckB) if p.deck.playing]
        if playing:
            for p in playing:
                p.toggle()
            self._director_notify("Director: пауза")
        else:
            target = None
            cur_key = str(self.director.state.current or "").lower()
            if cur_key:
                for p in (self.deckA, self.deckB):
                    mp = str((p.deck.meta or {}).get("path") or "").replace(
                        "\\", "/").lower()
                    if p.deck.buf is not None and mp == cur_key:
                        target = p
                        break
            if target is None:
                cands = [p for p in (self.deckA, self.deckB)
                         if p.deck.buf is not None and p.deck.meta]
                if cands:
                    target = max(cands, key=lambda p: p.deck.seconds())
            if target is not None:
                try:
                    target.deck.fade_in = max(
                        int(target.deck.fade_in), int(0.012 * self.mixer.sr))
                except Exception:  # noqa: BLE001
                    pass
                target.toggle()
                self._director_notify("Director: продолжил воспроизведение")
            elif self.queue_tracks and self._q_idx < 0:
                self._director_autostart()
        self._refresh_director_window()

    def _director_play_next(self) -> None:
        if self.director is None:
            return
        if self.mixer.fade_active():
            self._director_notify("Director: переход уже идёт — секунду")
            return
        if self._scheduled:
            self._cancel_planned_transition()
        if self._q_idx < 0:
            self._director_autostart()
            return
        if self._q_idx + 1 >= len(self.queue_tracks):
            self._director_next_after_extend = True
            self._director_notify("Director: добираю следующие треки…")
            self._extend_director_queue()
            return
        # ручной «следующий» фиксирует реакцию, если текущий трек не дослушан
        self._director_observe_manual_skip("next")
        # ручной «следующий» тоже пропускает нечитаемые файлы
        self._director_start_playing_index(self._q_idx + 1, mode="next")

    def _director_play_key(self, key) -> None:
        if self.director is None:
            return
        k = str(key or "").replace("\\", "/").lower()
        if not k:
            return
        idx = -1
        for i, t in enumerate(self.queue_tracks):
            if str(t.get("path") or "").replace("\\", "/").lower() == k:
                idx = i
                break
        if idx < 0:
            self._director_notify("Director: трек не найден в очереди")
            return
        if idx == self._q_idx and any(p.deck.playing for p in
                                      (self.deckA, self.deckB)):
            return
        if self.mixer.fade_active():
            self._director_notify("Director: переход уже идёт — секунду")
            return
        if self._scheduled:
            self._cancel_planned_transition()
        self._director_observe_manual_skip("play_key")
        self._director_start_playing_index(idx, mode="key")

    def _play_queue_async(self, idx: int, on_ok=None, on_fail=None) -> bool:
        """Фоновая загрузка и запуск трека очереди (без фриза UI)."""
        if not self.queue_tracks or not (0 <= idx < len(self.queue_tracks)):
            return False
        t = self.queue_tracks[idx]
        try:
            conn = dbmod.connect(APP_DB)
            r = conn.execute("SELECT * FROM tracks WHERE id = ?",
                             (t["id"],)).fetchone()
        except Exception as e:  # noqa: BLE001
            self.statusBar().showMessage(f"трек: {e}")
            return False
        if not r:
            return False
        r = dict(r)
        which = "B" if self.deckA.deck.playing else "A"
        try:
            self.mixer.reset_transport()
        except Exception:  # noqa: BLE001
            pass
        self._cancel_planned_transition()
        token = int(getattr(self, "_play_token", 0)) + 1
        self._play_token = token
        self._director_loading = True
        name = str(t.get("name") or Path(str(r.get("path") or "")).name)
        win = getattr(self, "director_win", None)
        if win is not None:
            try:
                win.begin_activity("play", f"Загружаю трек: {name}…", None)
            except Exception:  # noqa: BLE001
                pass

        def _ok(_payload=None, _panel=None):
            if token != getattr(self, "_play_token", 0):
                return
            self._director_loading = False
            deck = self.mixer.A if which == "A" else self.mixer.B
            try:
                deck.fade_in = max(int(deck.fade_in),
                                   int(0.012 * self.mixer.sr))
            except Exception:  # noqa: BLE001
                pass
            self.deckA.deck.playing = which == "A"
            self.deckB.deck.playing = which == "B"
            self._q_idx = idx
            self.queue.mark(idx)
            self._scheduled = False
            self._prev_panel = None
            self._sched_desc = ""
            self._preloaded = None
            self._preload_fails = 0
            if self.director is not None:
                self._director_track_started(t, dict(r))
            if self.auto:
                QTimer.singleShot(200,
                                  lambda: self._preload_next(self._q_idx + 1))
            if win is not None:
                try:
                    win.end_activity("play", True,
                                     f"Играет: {t.get('name') or name}")
                except Exception:  # noqa: BLE001
                    pass
            if callable(on_ok):
                try:
                    on_ok(idx)
                except Exception as e:  # noqa: BLE001
                    self.statusBar().showMessage(f"запуск трека: {e}")

        def _fail(payload=None):
            if token != getattr(self, "_play_token", 0):
                return
            if isinstance(payload, dict) and payload.get("stale"):
                if token == getattr(self, "_play_token", 0):
                    self._director_loading = False
                    if win is not None:
                        try:
                            win.activity.discard("play")
                        except Exception:  # noqa: BLE001
                            pass
                return
            self._director_loading = False
            if win is not None:
                try:
                    win.end_activity(
                        "play", False,
                        f"Не читается: {Path(str(r.get('path') or '')).name}")
                except Exception:  # noqa: BLE001
                    pass
            if callable(on_fail):
                try:
                    on_fail(idx)
                except Exception as e:  # noqa: BLE001
                    self.statusBar().showMessage(f"трек не загрузился: {e}")

        self._load(r, which, wait=False, on_done=_ok, on_fail=_fail)
        return True

    def _extend_queue(self):
        if self._extending:
            return
        if self.director is not None:
            self._extend_director_queue()
            return
        if not self.queue_tracks:
            return
        self._extend_tried = self._q_idx
        from ..planner import plan_chain

        self._extending = True
        self._main_begin("extend", "Подбираю следующие треки из библиотеки…", None)
        snapshot = list(self.queue_tracks)
        import threading

        def work():
            try:
                conn = dbmod.connect(APP_DB)
                ids = [t.get("id") for t in snapshot if t.get("id")]
                paths: set[str] = set()
                if ids:
                    q = ",".join("?" * len(ids))
                    paths = {r["path"] for r in conn.execute(
                        f"SELECT path FROM tracks WHERE id IN ({q})", ids)}
                last_id = snapshot[-1].get("id") if snapshot else None
                row = conn.execute("SELECT * FROM tracks WHERE id = ?",
                                   (last_id,)).fetchone()
                if not row:
                    self.extend_ready.emit({"ok": True, "slots": []})
                    return
                slots = plan_chain(conn, dict(row), n_tracks=4,
                                   exclude=paths)
                self.extend_ready.emit({"ok": True, "slots": slots})
            except Exception as e:  # noqa: BLE001
                self.extend_ready.emit({"ok": False, "error": str(e)})

        threading.Thread(target=work, name="extend-queue", daemon=True).start()

    def _on_extend_ready(self, payload) -> None:
        self._extending = False
        payload = payload or {}
        if not payload.get("ok"):
            err = str(payload.get("error") or "ошибка")
            self._main_end("extend", False, f"авто-подбор: {err}")
            self.statusBar().showMessage(f"авто-подбор: {err}")
            return
        slots = list(payload.get("slots") or [])
        if not slots:
            self._main_end("extend", False, "Авто-подбор: подходящих треков нет")
            self.statusBar().showMessage("авто-подбор: подходящих треков нет")
            return
        for s in slots:
            self.queue_tracks.append(_q_track(s))
        self.queue.set_plan(self.mixer.master_bpm, self.queue_tracks)
        self.queue.mark(self._q_idx)
        self._main_end("extend", True,
                       f"Авто-подбор: добавлено {len(slots)} треков")
        self.statusBar().showMessage(
            f"авто-подбор: добавлено {len(slots)} треков из библиотеки"
        )
        if getattr(self, "_mix_now_after_extend", False):
            self._mix_now_after_extend = False
            QTimer.singleShot(80, self._mix_now)

    def _extend_director_queue(self):
        d = self.director
        if d is None:
            return
        if d.state.paused:
            self.statusBar().showMessage(
                "Director: план удерживается ⏸ — нажми «Продолжить»")
            return
        if d.state.current is None and self.queue_tracks:
            idx = self._q_idx if 0 <= self._q_idx < len(self.queue_tracks) \
                else len(self.queue_tracks) - 1
            self._director_track_started(self.queue_tracks[idx])
        if getattr(self, "_director_busy", False):
            return
        self._director_sync_queued()
        try:
            horizon = max(2, int(getattr(d.state, "auto_horizon", 4) or 4))
        except (TypeError, ValueError):
            horizon = 4
        self._director_replan_async("extend", desired=horizon, append=True)

    def _alt_next(self):
        """Другой следующий трек: пересобираем хвост от играющего трека."""
        if self.mixer.fade_active() or self._scheduled:
            self.statusBar().showMessage("переход уже идёт — подожди")
            return
        panel = self._playing_panel()
        if panel is None or not panel.deck.meta:
            panel = self.deckA if self.deckA.deck.meta else self.deckB
        if panel is None or not panel.deck.meta:
            self.statusBar().showMessage("сначала загрузи трек в деку")
            return
        meta = dict(panel.deck.meta)
        if self._q_idx < 0:
            self._chain_from(meta)
            return
        if getattr(self, "_alt_next_busy", False):
            return
        self._alt_next_busy = True
        self._main_begin("alt_next", "Подбираю другой следующий трек…", None)
        from ..planner import plan_chain

        exclude = {meta.get("path")}
        ids = [t.get("id") for t in self.queue_tracks if t.get("id")]
        import threading

        def work():
            try:
                conn = dbmod.connect(APP_DB)
                ex = set(exclude)
                if ids:
                    q = ",".join("?" * len(ids))
                    ex |= {r["path"] for r in conn.execute(
                        f"SELECT path FROM tracks WHERE id IN ({q})", ids)}
                slots = plan_chain(conn, meta, n_tracks=2, exclude=ex)
                self.alt_next_ready.emit({"ok": True, "slots": slots})
            except Exception as e:  # noqa: BLE001
                self.alt_next_ready.emit({"ok": False, "error": str(e)})

        threading.Thread(target=work, name="alt-next", daemon=True).start()

    def _on_alt_next_ready(self, payload) -> None:
        self._alt_next_busy = False
        payload = payload or {}
        if not payload.get("ok"):
            err = str(payload.get("error") or "ошибка")
            self._main_end("alt_next", False, f"другой трек: {err}")
            self.statusBar().showMessage(f"другой трек: {err}")
            return
        slots = list(payload.get("slots") or [])
        if not slots:
            self._main_end("alt_next", False, "другой трек: подходящих больше нет")
            self.statusBar().showMessage("другой трек: подходящих больше нет")
            return
        idx = self._q_idx + 1
        s = slots[0]
        t = _q_track(s)
        if idx < len(self.queue_tracks):
            self.queue_tracks[idx] = t
        else:
            self.queue_tracks.append(t)
        self._preloaded = None
        self.queue.set_plan(self.mixer.master_bpm, self.queue_tracks)
        self.queue.mark(self._q_idx)
        QTimer.singleShot(120, lambda: self._preload_next(idx))
        self._main_end("alt_next", True, f"Другой вариант: {t['name']}")
        self.statusBar().showMessage(f"другой вариант: {t['name']}")

    def _rate_transition(self, vote: int) -> None:
        """👍/👎 по последнему переходу — прямо в базу обучения."""
        pair = self._rate_pair
        if not pair:
            self.statusBar().showMessage("сначала собери переход, потом оценивай")
            return
        import uuid

        a, b, recipe = pair
        both_bad = ""
        if vote < 0:
            menu = QMenu(self)
            a_pair = menu.addAction("Пара треков не подходит")
            a_point = menu.addAction("Точка / тайминг перехода")
            a_recipe = menu.addAction("Рецепт / эффекты")
            menu.addSeparator()
            menu.addAction("Просто не понравилось")
            chosen = menu.exec(QCursor.pos())
            if chosen is a_pair:
                both_bad = "pair"
            elif chosen is a_point:
                both_bad = "point"
            elif chosen is a_recipe:
                both_bad = "recipe"
        try:
            conn = dbmod.connect(APP_DB)
            reasons = ["desktop", f"entry:{recipe.get('entry') or 'mix_in'}",
                       f"variant:{int(recipe.get('variant') or 0)}"]
            if both_bad:
                reasons.append(f"both_bad:{both_bad}")
            # Полный контекст рецепта — без него десктопные 👍/👎 не попадают в
            # preference-ранкер (dataset.features читает context.recipe).
            try:
                secs = a.get("sections_json")
                secs = json.loads(secs) if isinstance(secs, str) else (secs or [])
            except Exception:  # noqa: BLE001
                secs = []
            rec_ctx = {k: recipe.get(k) for k in (
                "style", "archetype", "anchor", "why", "start", "entry",
                "fade", "fade_bars", "bars", "rate_b", "filter_a",
                "filter_b", "low_cut_a", "echo", "roll", "chop", "cut",
                "vocal_swap", "variant", "lvl", "key_sim")}
            if rec_ctx.get("fade_bars") is None and rec_ctx.get("bars"):
                rec_ctx["fade_bars"] = rec_ctx.get("bars")
            if not rec_ctx.get("entry"):
                rec_ctx["entry"] = ("mix_in" if rec_ctx.get("anchor")
                                    else (rec_ctx.get("start") or "mix_in"))
            context = json.dumps({
                "engine": "live",
                "recipe": rec_ctx,
                "a_sections": [
                    {"label": s.get("label"), "bars": s.get("bars"),
                     "start": s.get("start"), "end": s.get("end"),
                     "energy": s.get("energy")}
                    for s in (secs if isinstance(secs, list) else [])
                    if isinstance(s, dict)
                ],
                "b_mix_in": b.get("mix_in"),
                "b_drop": b.get("drop_at"),
                "target_bpm": a.get("bpm"),
            }, ensure_ascii=False)
            rec = {
                "pair_id": uuid.uuid4().hex[:12],
                "track_a": a.get("path") or "",
                "track_b": b.get("path") or "",
                "a_bpm": a.get("bpm"),
                "b_bpm": b.get("bpm"),
                "a_key": a.get("camelot"),
                "b_key": b.get("camelot"),
                "a_energy": a.get("energy_mean"),
                "b_energy": b.get("energy_mean"),
                "style": recipe.get("style"),
                "point": recipe.get("point"),
                "fade": recipe.get("fade"),
                "context": context,
                "vote": 1 if vote > 0 else 0,
                "note": "point_bad" if both_bad == "point" else "desktop",
                "reasons": json.dumps(reasons, ensure_ascii=False),
            }
            dbmod.add_feedback(conn, rec)
        except Exception as e:  # noqa: BLE001
            self.statusBar().showMessage(f"оценка не сохранилась: {e}")
            return
        msg = ("оценка перехода сохранена: "
               + ("👍 понравился" if vote > 0 else "👎 нет"))
        if self.director is not None:
            try:
                note = ("переход 👍 понравился" if vote > 0
                        else "переход 👎 не понравился"
                        + (f" ({both_bad})" if both_bad else ""))
                self.director.observe_reaction(
                    "transition_like" if vote > 0 else "transition_dislike",
                    track=b.get("path") or "", note=note,
                    a=a.get("path") or "", b=b.get("path") or "",
                    both_bad=both_bad or "", now=time.time())
            except Exception:  # noqa: BLE001
                pass
            try:
                self._director_notify("Director: " + msg)
                self._refresh_director_window()
            except Exception:  # noqa: BLE001
                pass
        self.statusBar().showMessage(msg)
        self._rate_pair = None
        self.mixpanel.set_rating_enabled(False)

    def _plan(self, n: int = 8):
        from ..planner import plan_set

        try:
            conn = dbmod.connect(APP_DB)
            target, slots = plan_set(conn, n_tracks=n,
                                     target_bpm=self.mixer.master_bpm)
        except Exception as e:  # noqa: BLE001
            self.statusBar().showMessage(str(e))
            return
        self._clear_director("Director: обычная сборка сета")
        self.mixer.master_bpm = target
        self.bpm.setText(f"{target:.1f}")
        tracks = [_q_track(s) for s in slots]
        idx = -1
        panel = self._playing_panel()
        if self.auto and panel is not None and panel.deck.meta:
            cur = panel.deck.meta
            for i, t in enumerate(tracks):
                if t.get("id") == cur.get("id"):
                    idx = i
                    break
            if idx < 0:
                tracks.insert(0, _q_track(cur))
                idx = 0
        self.queue_tracks = tracks
        self._q_idx = idx
        self._preloaded = None
        self._preload_fails = 0
        self.queue.set_plan(target, tracks)
        if idx >= 0:
            self.queue.mark(idx)
            QTimer.singleShot(250, lambda: self._preload_next(idx + 1))

    def _open_vibe_dialog(self, default_count: int = 8):
        if self._vibe_busy:
            self.statusBar().showMessage("вайб-сет уже собирается…")
            return
        # прогрев CLAP text-энкодера (CPU), пока пользователь пишет описание
        import threading

        def _warm():
            try:
                from ..vibe import get_text_encoder

                get_text_encoder().encode(["warm up"])
            except Exception:  # noqa: BLE001
                pass

        threading.Thread(target=_warm, daemon=True).start()
        dlg = VibeDialog(self, default_count=default_count)
        if dlg.exec() != QDialog.Accepted:
            return
        self._plan_vibe(dlg.result_text, dlg.result_n)

    def _plan_vibe(self, text: str, n: int = 0):
        if self._vibe_busy:
            self.statusBar().showMessage("вайб-сет уже собирается…")
            return
        self._vibe_busy = True
        msg = "вайб-сет: LLM понимает описание, CLAP подбирает звучание…"
        self.statusBar().showMessage(msg)
        self._main_begin("vibe", msg, None)
        import threading

        master = float(self.mixer.master_bpm)
        threading.Thread(target=self._vibe_worker,
                         args=(text, int(n or 0), master),
                         daemon=True).start()

    def _vibe_worker(self, text: str, n: int, master: float):
        try:
            conn = dbmod.connect(APP_DB)
            from ..conductor import build_conductor_plan

            target, slots, info = build_conductor_plan(
                conn, text, n_tracks=n, target_bpm=master)
            self.vibe_plan_ready.emit(
                {"ok": True, "target": target, "slots": slots, "info": info})
        except Exception as e:  # noqa: BLE001
            self.vibe_plan_ready.emit({"ok": False, "error": str(e)})

    def _on_vibe_plan(self, payload):
        self._vibe_busy = False
        if not payload or not payload.get("ok"):
            err = (payload or {}).get("error") or "не удалось собрать вайб-сет"
            self.statusBar().showMessage(f"вайб-сет: {err}")
            self._main_end("vibe", False, f"вайб-сет: {err}")
            return
        self._main_end("vibe", True, "Вайб-сет собран")
        target = float(payload["target"])
        slots = payload["slots"]
        info = payload.get("info") or {}
        self._clear_director("Director: сет собран по описанию (CLAP)")
        self.mixer.master_bpm = target
        self.bpm.setText(f"{target:.1f}")
        tracks = []
        for s in slots:
            t = _q_track(s)
            if s.get("phase"):
                t["phase"] = s["phase"]
            tracks.append(t)
        idx = -1
        panel = self._playing_panel()
        if self.auto and panel is not None and panel.deck.meta:
            cur = panel.deck.meta
            for i, t in enumerate(tracks):
                if t.get("id") == cur.get("id"):
                    idx = i
                    break
            if idx < 0:
                ct = _q_track(cur)
                if tracks:
                    ct["phase"] = tracks[0].get("phase")
                tracks.insert(0, ct)
                idx = 0
        self.queue_tracks = tracks
        self._q_idx = idx
        self._preloaded = None
        self._preload_fails = 0
        self._vibe_info = info
        self.queue.set_plan(target, tracks)
        if idx >= 0:
            self.queue.mark(idx)
            QTimer.singleShot(250, lambda: self._preload_next(idx + 1))
        summary = (info.get("summary_ru")
                   or (info.get("intent") or {}).get("summary_ru") or "")
        caps = info.get("captions") or {}
        tip = []
        if summary:
            tip.append("вайб: " + summary)
        for key, lbl in (("warmup", "старт"), ("peak", "пик"),
                         ("closing", "финал")):
            if caps.get(key):
                tip.append(f"{lbl}: {caps[key]}")
        if tip:
            old = self.queue.compat_lbl.toolTip() or ""
            self.queue.compat_lbl.setToolTip(
                "\n".join(tip) + ("\n" + old if old else ""))
        lv = info.get("compat") or {}
        self.statusBar().showMessage(
            f"вайб-сет: {len(tracks)} треков · {summary[:120]} · "
            f"✓{lv.get('green', 0)} ~{lv.get('yellow', 0)} "
            f"✕{lv.get('red', 0)}")

    def _show_lyrics(self, row):
        tid = row.get("id") if isinstance(row, dict) else row
        if tid is None:
            return
        try:
            conn = dbmod.connect(APP_DB)
            data = None
            try:
                from .. import lyrics as lyrics_mod

                data = lyrics_mod.load_lyrics(conn, int(tid))
            except Exception:  # noqa: BLE001
                data = None
            if not isinstance(row, dict) or not row.get("path"):
                r = conn.execute("SELECT * FROM tracks WHERE id = ?",
                                 (int(tid),)).fetchone()
                if r is not None:
                    row = dict(r)
            conn.close()
        except Exception as e:  # noqa: BLE001
            self.statusBar().showMessage(f"текст: {e}")
            return
        LyricsDialog(row or {}, data, self).exec()

    def _plan_template(self, key: str, n: int = 12):
        from ..set_templates import plan_template

        try:
            conn = dbmod.connect(APP_DB)
            target, slots, info = plan_template(
                conn, key, n_tracks=max(2, int(n)),
                target_bpm=self.mixer.master_bpm)
        except Exception as e:  # noqa: BLE001
            self.statusBar().showMessage(str(e))
            return
        self._clear_director("Director: выбран готовый шаблон сета")
        self.mixer.master_bpm = target
        self.bpm.setText(f"{target:.1f}")
        tracks = []
        for s in slots:
            t = _q_track(s)
            if s.get("phase"):
                t["phase"] = s["phase"]
            tracks.append(t)
        idx = -1
        panel = self._playing_panel()
        if self.auto and panel is not None and panel.deck.meta:
            cur = panel.deck.meta
            for i, t in enumerate(tracks):
                if t.get("id") == cur.get("id"):
                    idx = i
                    break
            if idx < 0:
                ct = _q_track(cur)
                if tracks:
                    ct["phase"] = tracks[0].get("phase")
                tracks.insert(0, ct)
                idx = 0
        self.queue_tracks = tracks
        self._q_idx = idx
        self._preloaded = None
        self._preload_fails = 0
        self.queue.set_plan(target, tracks)
        if idx >= 0:
            self.queue.mark(idx)
            QTimer.singleShot(250, lambda: self._preload_next(idx + 1))
        phases = " → ".join(
            f"{p.get('label')}({p.get('planned')})"
            for p in (info.get("phases") or []) if p.get("planned"))
        lv = info.get("compat") or {}
        self.statusBar().showMessage(
            f"сет «{info.get('name', key)}»: {len(tracks)} треков · {phases} · "
            f"✓{lv.get('green', 0)} ~{lv.get('yellow', 0)} "
            f"✕{lv.get('red', 0)}")

    # --- авто-библиотека (легальные источники → D:/AutoDJMusic) ---------
    def _autolib_manager(self):
        from ..autolib import AutoLibrary

        return AutoLibrary(
            db_path=APP_DB,
            autolib_dir=self.cfg.get("autolib_dir") or "D:/AutoDJMusic",
            home_mode=bool(self.cfg.get("autolib_home_mode", True)),
            jamendo_client_id=str(self.cfg.get("jamendo_client_id") or ""),
            update_embeddings=True,
        )

    def _start_autolib_watcher(self):
        if self._autolib_started:
            return
        self._autolib_started = True
        import threading

        from ..autolib import watch_library

        threading.Thread(
            target=watch_library,
            args=(self._autolib_manager, self._autolib_stop,
                  lambda msg: self.autolib_progress.emit(str(msg))),
            kwargs={"interval": 25.0}, daemon=True).start()

    def _open_autolib_dialog(self):
        if self._autolib_busy:
            self.statusBar().showMessage("авто-библиотека уже качает…")
            return
        dlg = AutoLibDialog(self, self.cfg, db_path=APP_DB)
        if dlg.exec() != QDialog.Accepted:
            return
        data = dlg.result_data()
        cands = data.get("candidates") or []
        if not cands:
            return
        self._autolib_busy = True
        msg = f"авто-библиотека: скачиваю выбранные ({len(cands)})…"
        self.statusBar().showMessage(msg)
        self._main_begin("autolib", msg, None)
        import threading

        mgr = self._autolib_manager()
        threading.Thread(target=self._autolib_worker,
                         args=(mgr, data), daemon=True).start()

    def _on_autolib_progress(self, msg: str) -> None:
        txt = str(msg or "")
        try:
            self.statusBar().showMessage(txt)
        except Exception:  # noqa: BLE001
            pass
        if self._autolib_busy:
            self._main_update("autolib", txt, None)

    def _autolib_worker(self, mgr, data):
        try:
            res = mgr.download_selected(
                data.get("candidates") or [],
                progress=lambda msg: self.autolib_progress.emit(str(msg)),
                stop_event=self._autolib_stop)
            self.autolib_done.emit({"ok": True, "data": data, "result": res})
        except Exception as e:  # noqa: BLE001
            self.autolib_done.emit({"ok": False, "error": str(e)})

    def _on_autolib_done(self, payload):
        self._autolib_busy = False
        if not payload or not payload.get("ok"):
            err = (payload or {}).get("error") or "не удалось выполнить"
            self.statusBar().showMessage(f"авто-библиотека: {err}")
            self._main_end("autolib", False, f"авто-библиотека: {err}")
            return
        res = payload.get("result") or {}
        try:
            self.library.refresh()
        except Exception:  # noqa: BLE001
            pass
        try:
            import autodj.planner as _pl

            _pl._RANKER = None
        except Exception:  # noqa: BLE001
            pass
        parts = [f"авто-библиотека: скачано {res.get('downloaded', 0)}",
                 f"проанализировано {res.get('analyzed', 0)}"]
        if res.get("failed"):
            parts.append(f"ошибок анализа {res['failed']}")
        if res.get("skipped"):
            parts.append(f"пропущено {res['skipped']}")
        if res.get("index_error"):
            parts.append("индекс: " + str(res["index_error"])[:120])
        final = " · ".join(parts)
        self._main_end("autolib", True, final)
        self.statusBar().showMessage(final)

    def _play_queue(self, idx: int) -> bool:
        if not self.queue_tracks or not (0 <= idx < len(self.queue_tracks)):
            return False
        t = self.queue_tracks[idx]
        conn = dbmod.connect(APP_DB)
        r = conn.execute("SELECT * FROM tracks WHERE id = ?", (t["id"],)).fetchone()
        if not r:
            return False
        which = "B" if self.deckA.deck.playing else "A"
        try:
            self.mixer.reset_transport()
        except Exception:  # noqa: BLE001
            pass
        self._cancel_planned_transition()
        if not self._load(dict(r), which, wait=True):
            return False
        deck = self.mixer.A if which == "A" else self.mixer.B
        try:
            deck.fade_in = max(int(deck.fade_in), int(0.012 * self.mixer.sr))
        except Exception:  # noqa: BLE001
            pass
        self.deckA.deck.playing = which == "A"
        self.deckB.deck.playing = which == "B"
        self._q_idx = idx
        self.queue.mark(idx)
        self._scheduled = False
        self._prev_panel = None
        self._sched_desc = ""
        self._preloaded = None
        self._preload_fails = 0
        if self.director is not None:
            self._director_track_started(t, dict(r))
        if self.auto:
            QTimer.singleShot(200, lambda: self._preload_next(self._q_idx + 1))
        return True

    def _queue_next(self):
        idx = self._q_idx + 1
        if self.director is not None:
            self._director_play_next()
            return
        if not (0 <= idx < len(self.queue_tracks)):
            self._extend_queue()
            return

        def _bad(i):
            if not (0 <= i < len(self.queue_tracks)):
                return
            bad = self.queue_tracks.pop(i)
            self.queue.set_plan(self.mixer.master_bpm, self.queue_tracks)
            if self._q_idx >= 0:
                self.queue.mark(self._q_idx)
            self.statusBar().showMessage(
                f"не читается: {bad.get('name', 'трек')} — пропускаю")

        self._play_queue_async(idx, on_fail=_bad)
        return True

    def _queue_remove(self, idx: int):
        if not (0 <= idx < len(self.queue_tracks)):
            return
        if self.mixer.fade_active():
            self.statusBar().showMessage("идёт переход — подожди секунду")
            return
        if self._scheduled and self.mixer.cancel_pending():
            self._scheduled = False
        panel = self._playing_panel()
        if panel is not None and idx == self._q_idx:
            self.statusBar().showMessage("нельзя убрать трек, который играет")
            return
        del self.queue_tracks[idx]
        if idx < self._q_idx:
            self._q_idx -= 1
        elif idx == self._q_idx:
            self._q_idx = -1
        self._preloaded = None
        self.queue.set_plan(self.mixer.master_bpm, self.queue_tracks)
        if self._q_idx >= 0:
            self.queue.mark(self._q_idx)
        if self.director is not None:
            self._director_sync_queued()
            self._refresh_director_window()
        self.statusBar().showMessage("трек убран из очереди")

    def _queue_move(self, idx: int, delta: int):
        j = idx + delta
        if not (0 <= idx < len(self.queue_tracks)
                and 0 <= j < len(self.queue_tracks)):
            return
        if self.mixer.fade_active():
            self.statusBar().showMessage("идёт переход — подожди секунду")
            return
        self.queue_tracks[idx], self.queue_tracks[j] = (
            self.queue_tracks[j], self.queue_tracks[idx])
        if self._q_idx == idx:
            self._q_idx = j
        elif self._q_idx == j:
            self._q_idx = idx
        self._preloaded = None
        self.queue.set_plan(self.mixer.master_bpm, self.queue_tracks)
        if self._q_idx >= 0:
            self.queue.mark(self._q_idx)
        if self.director is not None:
            self._director_sync_queued()
            self._refresh_director_window()

    def _queue_insert(self, row: dict, idx: int) -> None:
        full = QueueList.full_row(row)
        if not full.get("path"):
            return
        t = _q_track(full)
        idx = max(0, min(int(idx), len(self.queue_tracks)))
        self.queue_tracks.insert(idx, t)
        if self._q_idx >= 0 and idx <= self._q_idx:
            self._q_idx += 1
        self._preloaded = None
        self.queue.set_plan(self.mixer.master_bpm, self.queue_tracks)
        if self._q_idx >= 0:
            self.queue.mark(self._q_idx)
        if self.director is not None:
            self._director_sync_queued()
            self._refresh_director_window()
        self.statusBar().showMessage(
            f"в очередь добавлен: {t['name']} (позиция {idx + 1})")

    def _queue_reorder(self, src: int, dst: int) -> None:
        if not (0 <= src < len(self.queue_tracks)):
            return
        if self.mixer.fade_active():
            self.statusBar().showMessage("идёт переход — подожди секунду")
            return
        cur_id = (self.queue_tracks[self._q_idx].get("id")
                  if 0 <= self._q_idx < len(self.queue_tracks) else None)
        t = self.queue_tracks.pop(src)
        dst = max(0, min(int(dst), len(self.queue_tracks)))
        self.queue_tracks.insert(dst, t)
        if cur_id is not None:
            self._q_idx = next(
                (i for i, x in enumerate(self.queue_tracks)
                 if x.get("id") == cur_id), -1)
        self._preloaded = None
        self.queue.set_plan(self.mixer.master_bpm, self.queue_tracks)
        if self._q_idx >= 0:
            self.queue.mark(self._q_idx)
        if self.director is not None:
            self._director_sync_queued()
            self._refresh_director_window()

    def _set_auto(self, on):
        self.auto = bool(on)
        if getattr(self, "_restoring", False):
            return
        if not self.auto and self._scheduled:
            try:
                if not self.mixer.fade_active():
                    self.mixer.cancel_pending()
            except Exception:  # noqa: BLE001
                pass
            self._scheduled = False
            self._prev_panel = None
            self._sched_desc = ""
        if self.auto and not self.queue_tracks and self.binf.isChecked():
            self._auto_start()
        if (self.auto and self.director is not None and self.queue_tracks
                and self._q_idx < 0
                and not any(p.deck.playing for p in (self.deckA, self.deckB))):
            QTimer.singleShot(80, self._director_autostart)
        elif (self.auto and self._q_idx >= 0
              and self._preloaded != self._q_idx + 1):
            QTimer.singleShot(100, lambda: self._preload_next(self._q_idx + 1))
        if self.director_win is not None and self.director is not None:
            self._refresh_director_window()

    def _auto_start(self):
        import random

        panel = self._playing_panel()
        if panel is not None and panel.deck.meta:
            self._chain_from(dict(panel.deck.meta))
            self._q_idx = 0
            self.queue.mark(0)
            self.statusBar().showMessage(
                "авто: очередь продолжена от играющего трека"
            )
            return

        try:
            conn = dbmod.connect(APP_DB)
            bpm = float(self.mixer.master_bpm)
            rows = [dict(r) for r in conn.execute(
                "SELECT * FROM tracks WHERE kind='track' AND grid_ok=1 "
                "AND bpm BETWEEN ? AND ? ORDER BY abs(energy_mean - 0.45) LIMIT 40",
                (bpm * 0.96, bpm * 1.04),
            )]
        except Exception as e:  # noqa: BLE001
            self.statusBar().showMessage(str(e))
            return
        if not rows:
            self.statusBar().showMessage("авто: нет треков рядом с мастер-темпом")
            return
        self._chain_from(random.choice(rows))
        self.statusBar().showMessage(
            "авто: очередь подобрана из библиотеки — нажми play на деке"
        )

    def _cancel_planned_transition(self) -> None:
        """Отменяет запланированный, но ещё не начавшийся переход."""
        try:
            if not self.mixer.fade_active():
                self.mixer.cancel_pending()
        except Exception:  # noqa: BLE001
            pass
        self._scheduled = False
        self._prev_panel = None
        self._sched_desc = ""

    def _playing_panel(self):
        pa, pb = self.deckA, self.deckB
        if pa.deck.playing and pb.deck.playing:
            # во время кроссфейда активна та дека, к которой ведёт xfade
            return pb if self.mixer.xfade >= 0.5 else pa
        if pb.deck.playing:
            return pb
        if pa.deck.playing:
            return pa
        return None

    def _start_pair_plan(self, a_meta: dict | None,
                         b_meta: dict | None) -> None:
        """Заранее считает лучшую точку перехода той же моделью, что и /rate."""
        if not a_meta or not b_meta:
            return
        key = (a_meta.get("id"), b_meta.get("id"))
        if key == self._pair_key and (self._pair_plan is not None
                                      or self._pair_loading):
            return
        self._pair_key = key
        self._pair_plan = None
        self._pair_loading = True
        scorer = self._get_scorer()
        if scorer is None:
            self._pair_loading = False
            return
        panel = self._playing_panel()
        pos = 0.0
        if panel is not None and (panel.deck.meta or {}).get("id") == a_meta.get("id"):
            pos = panel.deck.seconds()
        dur = float(a_meta.get("duration") or 0.0)
        point_min = max(pos + 6.0, dur * 0.45)
        emb = Path(APP_DB).parent / "embeddings.npz"
        emb_path = emb if emb.exists() else None
        import threading

        def work():
            try:
                from ..candidates import build_candidates

                cs = build_candidates(
                    a_meta, b_meta, scorer, n=40, emb_path=emb_path,
                    explore=False, point_min=point_min,
                )
                try:
                    from ..curve_opt import attach_opt

                    attach_opt(cs, a_meta, b_meta, top=2)
                except Exception as e:  # noqa: BLE001
                    print(f"EQ-оптимизация: {type(e).__name__}: {e}")
            except Exception as e:  # noqa: BLE001
                print(f"план перехода: {type(e).__name__}: {e}")
                cs = []
            self.pair_plan_ready.emit(key, cs)

        threading.Thread(target=work, daemon=True).start()

    def _on_pair_plan(self, key, candidates) -> None:
        if key != self._pair_key:
            return
        self._pair_loading = False
        self._pair_plan = list(candidates or [])

    def _pick_plan(self, a_meta: dict | None, b_meta: dict | None, pos: float,
                   min_lead: float = 4.0,
                   max_ahead: float | None = None) -> dict | None:
        if not a_meta or not b_meta:
            return None
        key = (a_meta.get("id"), b_meta.get("id"))
        if key != self._pair_key or not self._pair_plan:
            return None
        dur = float(a_meta.get("duration") or 0.0)
        for c in self._pair_plan:
            try:
                pt = float(c.get("point") or 0.0)
            except (TypeError, ValueError):
                continue
            lead = pt - pos
            if lead < min_lead or pt > dur - 1.0:
                continue
            if max_ahead is not None and lead > max_ahead:
                continue
            return c
        return None

    @staticmethod
    def _plan_fade(deck, point: float, bars: float, bar: float) -> float:
        """Та же длина фейда, что посчитает schedule_transition."""
        fade = max(0.2, float(bars) * bar)
        if fade > 16.0:
            whole = math.floor(16.0 / max(0.1, bar))
            if whole >= 1:
                fade = whole * bar
        tail = max(2.0, (deck.duration() - float(point))
                   / max(0.01, deck.rate))
        if fade > tail * 0.95:
            whole = math.floor(max(0.0, tail * 0.95) / bar) * bar
            fade = max(0.2, min(fade, whole))
        return fade

    def _preload_next(self, idx):
        if idx >= len(self.queue_tracks) or self._preloading:
            return
        if self._preloaded == idx or self._scheduled or self.mixer.fade_active():
            return
        panel = self._playing_panel()
        if panel is None:
            return
        idle = self.deckB if panel is self.deckA else self.deckA
        if idle.deck.playing:
            return
        self._preloading = True
        gen = int(getattr(self, "_preload_gen", 0)) + 1
        self._preload_gen = gen
        self._preload_idx = idx
        row = dict(self.queue_tracks[idx])
        try:
            conn = dbmod.connect(APP_DB)
            r = conn.execute("SELECT * FROM tracks WHERE id = ?", (row["id"],)).fetchone()
            if r:
                row = dict(r)
        except Exception:
            pass
        name = str(row.get("name") or Path(str(row.get("path") or "")).name)
        self._main_begin(f"preload:{gen}",
                         f"Подготавливаю следующий трек: {name}…", None)
        import threading

        threading.Thread(
            target=self._load_worker, args=(idx, row, gen), daemon=True
        ).start()

    def _load_worker(self, idx, row, gen=0):
        stems = None
        try:
            y = load_audio(row["path"], self.mixer.sr)
            try:
                peaks = peaks_bands_of(row["path"])
            except Exception:
                peaks = peaks_of(row["path"])
            try:
                from .. import stems_lib

                if stems_lib.available(row):
                    stems = stems_lib.load(row, self.mixer.sr)
            except Exception as e:  # noqa: BLE001
                print(f"STEMS: {type(e).__name__}: {e}")
        except Exception:
            y, peaks = None, []
        self.preload_done.emit(idx, {"row": row, "y": y, "peaks": peaks,
                                     "stems": stems, "gen": gen})

    def _apply_preload(self, idx, payload):
        self._preloading = False
        if not payload:
            return
        gen = payload.get("gen")
        pkey = f"preload:{gen}" if gen is not None else "preload"
        if gen is not None and gen != getattr(self, "_preload_gen", 0):
            try:
                self.busy_bar.discard(pkey)
            except Exception:  # noqa: BLE001
                pass
            return  # устаревший результат фоновой загрузки
        row = payload.get("row") or {}
        # очередь могла измениться, пока трек декодировался
        if not (0 <= idx < len(self.queue_tracks)):
            self._preloaded = None
            try:
                self.busy_bar.discard(pkey)
            except Exception:  # noqa: BLE001
                pass
            return
        cur = self.queue_tracks[idx]
        if row.get("id") is not None and cur.get("id") is not None \
                and cur.get("id") != row.get("id"):
            self._preloaded = None
            try:
                self.busy_bar.discard(pkey)
            except Exception:  # noqa: BLE001
                pass
            return
        if payload.get("y") is None:
            self._main_end(pkey, False,
                           f"Следующий трек не читается: {Path(str(row.get('path') or '')).name}")
            bad = self.queue_tracks.pop(idx)
            self._preload_fails = getattr(self, "_preload_fails", 0) + 1
            self._director_notify(
                f"не читается: {bad.get('name', 'трек')} — пропускаю")
            self.queue.set_plan(self.mixer.master_bpm, self.queue_tracks)
            if self._q_idx >= 0:
                self.queue.mark(self._q_idx)
            self._director_sync_queued()
            self._refresh_director_window()
            if self._preload_fails <= 50 and self.queue_tracks:
                QTimer.singleShot(80, lambda: self._preload_next(idx))
            return
        self._preload_fails = 0
        panel = self._playing_panel()
        if panel is None:
            try:
                self.busy_bar.discard(pkey)
            except Exception:  # noqa: BLE001
                pass
            return
        idle = self.deckB if panel is self.deckA else self.deckA
        try:
            self.mixer.cancel_deck(idle.which)
            idle.apply_buffer(payload["row"], payload["y"], payload["peaks"])
            if payload.get("stems"):
                self.mixer.set_stems(idle.which, *payload["stems"])
            idle.refresh_keylock()
        except Exception:  # noqa: BLE001
            self._main_end(pkey, False, "Следующий трек не загрузился")
            bad = self.queue_tracks.pop(idx)
            self._preloaded = None
            self._director_notify(
                f"не читается: {bad.get('name', 'трек')} — пропускаю")
            self.queue.set_plan(self.mixer.master_bpm, self.queue_tracks)
            if self._q_idx >= 0:
                self.queue.mark(self._q_idx)
            self._director_sync_queued()
            self._refresh_director_window()
            if self.queue_tracks:
                QTimer.singleShot(80, lambda: self._preload_next(idx))
            return
        self._preloaded = idx
        self._main_end(pkey, True,
                       f"Следующий готов: {row.get('name') or Path(str(row.get('path') or '')).name}")
        self._start_pair_plan(panel.deck.meta, payload["row"])

    def _next_style(self) -> str:
        style = "blend"
        if 0 <= self._q_idx + 1 < len(self.queue_tracks):
            style = self.queue_tracks[self._q_idx + 1].get("style") or "blend"
        if style == "echo":
            return "filter"
        if style == "roll":
            return "slam"
        return style

    def _transition_point(self, meta) -> float:
        from ..planner import transition_point

        return transition_point(meta, self._q_idx)

    def _auto_tick(self):
        if self._scheduled:
            if not self.mixer.fade_active():
                prev = self._prev_panel
                if prev is not None:
                    # уходящая дека уже с gain=0 — останавливаем, иначе она
                    # остаётся «играющей» и _playing_panel выбирает её
                    try:
                        prev.deck.playing = False
                        prev.play.setText("▶")
                    except Exception:  # noqa: BLE001
                        pass
                    self._prev_panel = None
                for p in (self.deckA, self.deckB):
                    p.deck.reset_fx()
                    for sl in (p.sl_low, p.sl_mid, p.sl_high,
                               p.sl_filt, p.sl_echo):
                        sl.blockSignals(True)
                        sl.setValue(0)
                        sl.blockSignals(False)
                self.mixer.clear_ramps()
                self._scheduled = False
                self._sched_desc = ""
                self._preloaded = None
                if self._q_idx >= 0:
                    self._q_idx += 1
                    self.queue.mark(self._q_idx)
                    if self._q_idx + 1 < len(self.queue_tracks):
                        QTimer.singleShot(
                            250, lambda: self._preload_next(self._q_idx + 1))
            return
        if not self.auto or self._q_idx < 0:
            return

        panel = self._playing_panel()
        if panel is None or not panel.deck.meta:
            return
        if (self.binf.isChecked() and self._preloaded != self._q_idx + 1
                and self._q_idx == len(self.queue_tracks) - 1
                and self._extend_tried != self._q_idx):
            self._extend_queue()
            return
        if self._preloaded != self._q_idx + 1:
            self._preload_next(self._q_idx + 1)
            return
        meta = panel.deck.meta
        dur = panel.deck.duration()
        pos = panel.deck.seconds()
        style = self._next_style()
        idle = self.deckB if panel is self.deckA else self.deckA
        nmeta = idle.deck.meta

        # страховка: трек уже кончается, а перехода нет — планируем сейчас
        if pos >= dur - 4.0:
            self._schedule_transition(
                panel, pos, self.mixer.samples / self.mixer.sr + 0.4, style
            )
            return

        plan = self._pick_plan(meta, nmeta, pos, min_lead=4.0)
        if plan is None and self._pair_loading and (
                self._pair_key == ((meta or {}).get("id"), (nmeta or {}).get("id"))):
            return

        bpm = float(meta.get("bpm") or 120.0) * max(0.01, panel.deck.rate)
        bar = 4 * 60.0 / bpm
        offset = float(meta.get("grid_offset") or meta.get("offset") or 0.0)

        if plan is not None:
            target = float(plan["point"])
            style = plan.get("style") or style
        else:
            # резерв, если модель недоступна: ближайшая граница 8 тактов
            tp = self._transition_point(meta)
            phrase = 8 * bar
            target = offset + round((tp - offset) / phrase) * phrase
            if target - pos < 2.0 * bar:
                target += phrase
            if target > dur - 1.0:
                target = max(offset + bar, dur - 1.0)

        if target - pos > 60:
            return
        at = (self.mixer.samples / self.mixer.sr
              + (target - pos) / max(1e-6, panel.deck.rate))
        self._schedule_transition(panel, target, at, style, plan=plan)

    def _get_scorer(self):
        """Ленивая загрузка модели: AUTO не платит за torch, пока не сводит."""
        if self._scorer_tried:
            return self._scorer
        self._scorer_tried = True
        try:
            from ..online import OnlineScorer
            from ..ranker import RankerScorer

            base = Path(APP_DB).parent
            self._scorer = OnlineScorer(
                Path(APP_DB).with_name(Path(APP_DB).stem + ".online.json")
            )
            rp, wp = base / "ranker.pt", base / "windows.npz"
            if not rp.exists():
                rp = Path("ranker.pt")
            if not wp.exists():
                wp = Path("windows.npz")
            have_model = rp.exists() or rp.with_suffix(".onnx").exists()
            if have_model and wp.exists():
                self._scorer.attach_ranker(RankerScorer(rp, wp))
                self.statusBar().showMessage("AUTO: ranker + окна MERT")
        except Exception as e:  # noqa: BLE001
            print(f"AUTO-модель: {type(e).__name__}: {e}")
            self._scorer = None
        return self._scorer

    def _apply_stems(self, which: str, meta: dict | None) -> bool:
        """Совместимость: подгружает стемы в деку, если они есть."""
        try:
            from .. import stems_lib

            if not stems_lib.available(meta):
                return False
            data = stems_lib.load(meta, self.mixer.sr)
            if data is None:
                return False
            self.mixer.set_stems(which, *data)
            return True
        except Exception as e:  # noqa: BLE001
            print(f"STEMS: {type(e).__name__}: {e}")
            return False

    def _transition_critic_report(self, a_meta, b_meta, point=None,
                                  entry=None, swap=False):
        try:
            from ..transition_critic import critique

            return critique(
                a_meta, b_meta, point_a=point, entry_b=entry,
                fade_bars=int(getattr(self, "xfade_bars", 8)),
                vocal_swap=bool(swap), row_a=a_meta, row_b=b_meta)
        except Exception:  # noqa: BLE001
            return None

    @staticmethod
    def _apply_critic_guard(j: dict, report: dict | None, swap: bool) -> dict:
        """Если Critic видит avoid — включаем vocal-swap/фильтр-бленд."""
        if not report or report.get("level") != "avoid":
            return j
        j = dict(j)
        comps = report.get("components") or {}
        if swap and not j.get("vocal_swap"):
            j["vocal_swap"] = True
        r_voc = float((comps.get("vocal") or {}).get("risk") or 0.0)
        r_spec = float((comps.get("spectral") or {}).get("risk") or 0.0)
        r_en = float((comps.get("energy") or {}).get("risk") or 0.0)
        if not swap and (r_voc >= 0.45 or r_spec >= 0.5):
            j["archetype"] = "filter_blend"
        elif r_en >= 0.6 and j.get("archetype") in (None, "", "smooth_bass_swap"):
            j["archetype"] = "filter_blend"
        return j

    def _schedule_transition(self, panel, target_buffer, at_out, style=None,
                             plan: dict | None = None):
        idle = self.deckB if panel is self.deckA else self.deckA
        nmeta = idle.deck.meta
        a_meta = panel.deck.meta or {}
        if not nmeta or not a_meta:
            return
        from ..live import schedule_anchor_transition, schedule_transition

        a_deck = self.mixer.A if panel.which == "A" else self.mixer.B
        b_deck = self.mixer.B if panel.which == "A" else self.mixer.A
        swap = bool(getattr(a_deck, "st_on", False)
                    and getattr(b_deck, "st_on", False))
        variant = max(0, self._q_idx)
        entry = None
        recipe = None
        critic_report = self._transition_critic_report(
            a_meta, nmeta, point=target_buffer,
            entry=float(nmeta.get("mix_in") or 0.0), swap=swap)
        if plan:
            variant = int(plan.get("variant") or 0)
            entry = plan.get("entry")
            style = plan.get("style") or style
            if plan.get("anchor"):
                j = dict(plan["anchor"])
                if swap:
                    j["vocal_swap"] = True
                j = self._apply_critic_guard(j, critic_report, swap)
                recipe = schedule_anchor_transition(
                    self.mixer, a_meta, nmeta, j,
                    which=panel.which, at_seconds=at_out)
        else:
            # Anchor Alignment: фраза A → ударная точка B, с учётом вокала
            scorer = self._get_scorer()
            try:
                from ..anchor_align import best_near

                joint = best_near(a_meta, nmeta, target_buffer, tol=16.0,
                                  scorer=scorer,
                                  avoid=getattr(self, "_last_anchor_style",
                                                None))
                if joint:
                    j = dict(joint)
                    if swap:
                        j["vocal_swap"] = True
                    j = self._apply_critic_guard(j, critic_report, swap)
                    recipe = schedule_anchor_transition(
                        self.mixer, a_meta, nmeta, j,
                        which=panel.which, at_seconds=at_out)
                    self._last_anchor_style = recipe.get("archetype")
            except Exception as e:  # noqa: BLE001
                print(f"ANCHOR: {type(e).__name__}: {e}")
            if recipe is None:
                if scorer is not None:
                    try:
                        from ..candidates import choose_variant

                        emb = Path(APP_DB).parent / "embeddings.npz"
                        best = choose_variant(
                            a_meta, nmeta, target_buffer, scorer,
                            emb_path=emb if emb.exists() else None,
                        )
                        if best:
                            variant = int(best["variant"])
                            entry = best.get("entry")
                    except Exception as e:  # noqa: BLE001
                        print(f"AUTO-выбор: {type(e).__name__}: {e}")

        if recipe is None:
            recipe = schedule_transition(
                self.mixer, a_meta, nmeta, target_buffer,
                at_seconds=at_out, xfade_bars=self.xfade_bars,
                which=panel.which, variant=variant, entry=entry,
            )
        if not recipe:
            return
        if critic_report:
            recipe["critic"] = critic_report
            if critic_report.get("level") == "avoid":
                try:
                    from ..transition_critic import describe

                    b = dict(nmeta)
                    recipe["why"] = list(recipe.get("why") or []) + [
                        "критик: " + describe(critic_report)]
                    if self.director is not None:
                        self.director._log_event(
                            "transition_critic", level="avoid",
                            score=critic_report.get("score"),
                            reasons=critic_report.get("reasons") or [],
                            a=(a_meta or {}).get("path"),
                            b=(nmeta or {}).get("path"))
                except Exception:  # noqa: BLE001
                    pass
        self._scheduled = True
        self._prev_panel = panel
        self._sched_target = target_buffer
        self._sched_fade = float(recipe.get("fade") or 0.0)
        self._sched_b_which = "B" if panel.which == "A" else "A"
        self._sched_pos_b = float(recipe.get("pos_b") or 0.0)
        self._rate_pair = (a_meta, nmeta, recipe)
        self.mixpanel.set_rating_enabled(True)
        entry_name = str(recipe.get("entry") or "mix_in")
        self._sched_desc = (f"{recipe.get('style')} · вход {entry_name} · "
                            f"на {fmt_time(target_buffer)}")
        left = max(0.0, target_buffer - panel.deck.seconds())
        why = "; ".join(recipe.get("why") or [])
        self.statusBar().showMessage(
            f"переход «{recipe.get('style')}» через {left:.0f} с"
            + (f" — {why}" if why else "")
        )

    def _seq_tick(self):
        if self.auto or self._q_idx < 0 or self._q_idx >= len(self.queue_tracks):
            return
        cur = self.queue_tracks[self._q_idx]
        for p in (self.deckA, self.deckB):
            meta = p.deck.meta
            if meta and meta.get("id") == cur.get("id"):
                if not p.deck.playing and p.deck.seconds() >= p.deck.duration() - 0.3:
                    self._queue_next()
                return

    def _auto(self):
        self.statusBar().showMessage("авто-переход — следующий шаг")

    def _solo_deck(self, which: str) -> None:
        """Если играет только одна дека, кроссфейдер — на её стороне."""
        val = 0 if which == "A" else 100
        if abs(self.mixer.xfade - val / 100.0) < 1e-4:
            return
        self.mixer.xfade = val / 100.0
        self.mixpanel.xf.blockSignals(True)
        self.mixpanel.xf.setValue(val)
        self.mixpanel.xf.blockSignals(False)

    def tick(self):
        try:
            clip_now = int(getattr(self.mixer, "limiter_hits", 0) or 0)
            if clip_now > getattr(self, "_clip_seen", 0):
                new_clips = clip_now - getattr(self, "_clip_seen", 0)
                self._clip_seen = clip_now
                if self.director is not None:
                    try:
                        self.director._log_event(
                            "audio_clip", count=new_clips, total=clip_now,
                            peak=round(float(getattr(self.mixer, "pre_peak", 0.0)
                                             or 0.0), 3))
                    except Exception:  # noqa: BLE001
                        pass
                self.statusBar().showMessage(
                    f"звук: лимитер сработал ({new_clips}) — проверь уровень", 4000)
                if new_clips >= 2:
                    cur = float(getattr(self.mixer, "master", 0.9) or 0.9)
                    if cur > 0.72:
                        self.mixer.master = max(0.72, cur - 0.03)
                        try:
                            sl = getattr(getattr(self, "mixpanel", None), "master", None)
                            if sl is not None:
                                sl.blockSignals(True)
                                sl.setValue(int(round(self.mixer.master * 100)))
                                sl.blockSignals(False)
                        except Exception:  # noqa: BLE001
                            pass
                        self.statusBar().showMessage(
                            f"звук: мастер снижен до {self.mixer.master:.2f} "
                            "— защита от перегруза", 5000)
        except Exception:  # noqa: BLE001
            pass
        for panel in (self.deckA, self.deckB):
            d = panel.deck
            was = getattr(panel, "_was_playing", False)
            if d.playing and not was:
                other = self.deckB if panel is self.deckA else self.deckA
                if not other.deck.playing:
                    self._solo_deck(panel.which)
                if self.director is not None and d.meta:
                    self._director_auto_playing(d.meta)
            panel._was_playing = bool(d.playing)
            panel.time.setText(f"{fmt_time(d.seconds())} / {fmt_time(d.duration())}")
            left = d.duration() - d.seconds()
            if d.buf is None:
                panel.remain.setText("—:—")
                warn = False
            else:
                panel.remain.setText(f"-{fmt_time(left)}")
                warn = bool(d.playing and left <= 30.0)
            if warn != getattr(panel, "_warn", False):
                panel._warn = warn
                panel.remain.setStyleSheet(
                    "color:#F59E0B; font-weight:800;" if warn else "")
            panel.wave.update()
            panel.platter.update()
            if d.playing and not panel._logged and d.meta:
                panel._logged = True
                self._log_history(panel.which, d.meta)
            if d.playing:
                panel.play.setText("❚❚")
            elif panel.play.text() != "▶":
                panel.play.setText("▶")
        x = self.mixpanel.xf.value() / 100.0
        if abs(x - self.mixer.xfade) > 0.01:
            self.mixpanel.xf.blockSignals(True)
            self.mixpanel.xf.setValue(int(self.mixer.xfade * 100))
            self.mixpanel.xf.blockSignals(False)

        if self.mixer._rec is not None and self._rec_start:
            self.brec.setText(f"■ {fmt_time(time.time() - self._rec_start)}")

        for p in (self.deckA, self.deckB):
            m = p.deck.meta
            if not m or not m.get("bpm"):
                p.wave.set_transition(None, None)
                continue
            bar = 4 * 60.0 / float(m["bpm"])
            if self._scheduled and p is self._prev_panel and self._sched_target:
                start = float(self._sched_target)
                p.wave.set_transition(start, start + max(0.5, self._sched_fade),
                                      "MIX OUT")
                continue
            if self._scheduled and p.which == self._sched_b_which:
                start = float(self._sched_pos_b)
                p.wave.set_transition(start, start + max(0.5, self._sched_fade),
                                      "MIX IN")
                continue
            other = self.deckB if p is self.deckA else self.deckA
            plan = None
            if other.deck.meta:
                if p.deck.playing:
                    plan = self._pick_plan(m, other.deck.meta, p.deck.seconds(),
                                           min_lead=0.0)
                elif other.deck.playing:
                    plan = self._pick_plan(other.deck.meta, m,
                                           other.deck.seconds(), min_lead=0.0)
            if p.deck.playing:
                if plan is not None:
                    start = float(plan["point"])
                    bars = float(plan.get("recipe", {}).get("fade_bars", 8))
                    fade = self._plan_fade(p.deck, start, bars, bar)
                    p.wave.set_transition(start, start + fade, "MIX OUT")
                else:
                    mo = float(m.get("mix_out") or 0.0)
                    xf = min(16 * bar, max(4 * bar,
                                           (p.deck.duration() - mo) * 0.9))
                    p.wave.set_transition(mo, mo + xf, "MIX OUT")
            else:
                pos_b = float(m.get("mix_in") or 0.0)
                fade_b = 16 * bar
                if plan is not None:
                    try:
                        from ..live import _entry_pos

                        entry = str(plan.get("entry") or "mix_in")
                        pos_b = _entry_pos(m, entry, bar)
                        off_b = float(m.get("grid_offset") or 0.0)
                        if bar > 0.1:
                            pos_b = off_b + round((pos_b - off_b) / bar) * bar
                        am = other.deck.meta or {}
                        bar_a = (4 * 60.0
                                 / max(1.0, float(am.get("bpm") or 120.0)
                                       * max(0.01, other.deck.rate)))
                        bars = float(plan.get("recipe", {}).get(
                            "fade_bars", 8))
                        fade_b = self._plan_fade(other.deck, float(plan["point"]),
                                                 bars, bar_a)
                    except Exception:
                        pass
                p.wave.set_transition(pos_b, pos_b + fade_b, "MIX IN")

        self._auto_tick()
        self._seq_tick()
        self._update_info()
        self._audio_watchdog()
        self.mixpanel.update_levels()
        self._light_tick()

    def _bottom_changed(self, idx: int) -> None:
        if self.bottom.widget(idx) is self.history:
            self.history.refresh()

    def _log_history(self, which: str, meta: dict) -> None:
        rec = {
            "track_id": meta.get("id"),
            "path": meta.get("path"),
            "name": pretty_name(meta.get("path") or ""),
            "deck": which,
            "bpm": meta.get("bpm"),
            "camelot": meta.get("camelot"),
        }
        try:
            dbmod.add_history(dbmod.connect(APP_DB), rec)
        except Exception:
            return
        self.library.set_now(meta)
        if self.bottom.currentWidget() is self.history:
            self.history.refresh()

    def _audio_watchdog(self):
        if getattr(self, "_stopping", False):
            return
        now = time.time()
        if now - self._audio_retry < 5.0:
            return
        self._audio_retry = now
        stream = self.mixer.stream
        if stream is not None and getattr(stream, "active", False):
            return
        err = self.mixer.restart_stream(
            self.out_device,
            bool(self.cfg.get("exclusive", False)),
            blocksize=self.out_block,
        )
        if err:
            if err != self._last_audio_err:
                self._last_audio_err = err
                self.statusBar().showMessage("звук: " + err)
        else:
            self._last_audio_err = None
            self.statusBar().showMessage("звук восстановлен")

    def _update_audio_stats(self):
        """Показывает xrun/переполнения микрофона и ошибку записи."""
        lbl = getattr(self, "audio_stats", None)
        if lbl is None:
            return
        m = self.mixer
        parts = []
        bad = False
        xr = int(getattr(m, "xruns", 0) or 0)
        if xr:
            parts.append(f"xrun {xr}")
            bad = True
        clips = int(getattr(m, "clip", 0) or 0)
        if clips:
            parts.append(f"clip {clips}")
        mu = int(getattr(m.mic, "underruns", 0) or 0)
        mo = int(getattr(m.mic, "overflows", 0) or 0)
        if mu or mo:
            parts.append(f"mic u{mu}/o{mo}")
            bad = True
        rec = getattr(m, "_rec", None)
        if rec is not None:
            err = getattr(rec, "error", "")
            if err:
                parts.append("запись: ошибка")
                bad = True
            else:
                parts.append(f"REC {rec.samples / max(1, m.sr):.0f} c")
        text = "  ·  ".join(parts)
        if lbl.text() != text:
            lbl.setText(text)
            lbl.setStyleSheet("color: #EF4444;" if bad else "color: #A0A0A0;")

    def _update_info(self):
        try:
            self._update_audio_stats()
        except Exception:  # noqa: BLE001
            pass
        if not self.queue_tracks:
            self.info.setText("очередь не собрана — выбери трек в библиотеке или нажми «Собрать»")
            try:
                self.light.set_next("")
            except Exception:  # noqa: BLE001
                pass
            if self._last_next_txt != ("—", "очередь не собрана"):
                self._last_next_txt = ("—", "очередь не собрана")
                self.mixpanel.set_next("—", "очередь не собрана")
            return
        cur = (self.queue_tracks[self._q_idx]
               if 0 <= self._q_idx < len(self.queue_tracks) else None)
        nxt = (self.queue_tracks[self._q_idx + 1]
               if 0 <= self._q_idx + 1 < len(self.queue_tracks) else None)
        parts = []
        if cur:
            parts.append(f"сейчас: {cur['name'][:38]}")
        panel = self._playing_panel()
        if panel is not None and panel.deck.meta:
            left = max(0.0, panel.deck.duration() - panel.deck.seconds())
            parts.append(f"осталось {fmt_time(left)}")
        if nxt:
            parts.append(f"дальше: {nxt['name'][:32]}")
        elif self.queue_tracks:
            parts.append("последний в очереди")
        if self._scheduled:
            parts.append("переход: " + getattr(self, "_sched_desc", "") )
        self.info.setText("    ·    ".join(parts))
        try:
            self.light.set_next(nxt["name"] if nxt else "")
        except Exception:  # noqa: BLE001
            pass

        if nxt:
            detail = (f"{fmt_bpm(nxt.get('bpm'))} BPM · "
                      f"{nxt.get('camelot') or '—'} · "
                      f"{nxt.get('style') or 'blend'}")
        elif self.queue_tracks:
            detail = "последний в очереди — нажми «Собрать»"
        else:
            detail = "собери очередь или загрузи трек"
        key = (nxt.get("name") if nxt else self.mixpanel.next_name.text(), detail)
        if key != self._last_next_txt:
            self._last_next_txt = key
            self.mixpanel.set_next(nxt.get("name") if nxt else "—", detail)

    def _light_driver_panel(self):
        """Какая дека сейчас «главная» для света (учитывая кроссфейдер)."""
        pa = bool(self.deckA.deck.playing and self.deckA.deck.meta)
        pb = bool(self.deckB.deck.playing and self.deckB.deck.meta)
        if pa and pb:
            try:
                x = float(self.mixer.xfade)
            except Exception:  # noqa: BLE001
                x = 0.0
            return self.deckB if x >= 0.5 else self.deckA
        if pa:
            return self.deckA
        if pb:
            return self.deckB
        return None

    def _switch_light_track(self, panel, meta: dict, cues: list | None = None,
                            peaks: list | None = None) -> None:
        """Переключить окно света и движок на трек активной деки."""
        if not isinstance(meta, dict) or meta.get("id") is None:
            return
        tid = meta.get("id")
        if cues is None:
            cues = self._cues.get(tid)
            if cues is None:
                conn = None
                try:
                    conn = dbmod.connect(APP_DB)
                    cues = dbmod.cues_for(conn, int(tid))
                except Exception:  # noqa: BLE001
                    cues = []
                finally:
                    try:
                        if conn is not None:
                            conn.close()
                    except Exception:  # noqa: BLE001
                        pass
            self._cues[tid] = list(cues or [])
            cues = self._cues[tid]
        if peaks is None:
            try:
                peaks = panel.wave.peaks
            except Exception:  # noqa: BLE001
                peaks = []
        self._light_active_key = (getattr(panel, "which", "?"), tid)
        self._beat = -1
        self._last_cue = None
        self._light_bpm = 0.0
        self._cue_sched_key = None
        if hasattr(self, "light"):
            self.light.set_track(meta, cues, peaks)
        try:
            self.showctl.handle(ShowEvent("track.load", data={
                "id": tid, "camelot": meta.get("camelot"),
                "bpm": meta.get("bpm"),
            }))
        except Exception:  # noqa: BLE001
            pass

    def _light_tick(self):
        # во время «прогона» окно света само ведёт движок по таймлайну
        if hasattr(self, "light") and self.light.is_simulating():
            self._light_was_sim = True
            return
        was_sim = bool(getattr(self, "_light_was_sim", False))
        was_playing = bool(getattr(self, "_light_driver_prev", False))
        panel = self._light_driver_panel()
        if panel is None or not panel.deck.meta:
            # не теряем признак «после прогона», пока дека не заиграет снова
            if was_sim:
                self._light_was_sim = True
            self._light_driver_prev = False
            self.light.rig.update()
            return
        self._light_was_sim = False
        self._light_driver_prev = True
        deck = panel.deck
        meta = deck.meta
        tid = meta.get("id")
        key = (panel.which, tid)
        # Ручной выбор другого трека в окне света (для разметки) не сбиваем
        # на каждом тике: переключаем при смене активной деки/трека, после
        # «прогона» и когда музыка только что заиграла.
        want_resync = (was_sim
                       or key != getattr(self, "_light_active_key", None)
                       or ((not was_playing)
                           and self.light.current_track_id() != tid))
        if want_resync:
            self._switch_light_track(panel, meta)
        try:
            bpm_src = float(meta.get("bpm") or 120.0)
        except (TypeError, ValueError):
            bpm_src = 120.0
        if not math.isfinite(bpm_src) or bpm_src <= 1.0:
            bpm_src = 120.0
        try:
            bpm_eff = bpm_src * max(0.01, float(deck.rate or 1.0))
        except (TypeError, ValueError):
            bpm_eff = bpm_src
        pos = float(deck.seconds())
        if abs(bpm_eff - float(getattr(self, "_light_bpm", 0.0))) > 0.05:
            self._light_bpm = bpm_eff
            self.showctl.handle(ShowEvent("bpm", data={"bpm": bpm_eff}))
        # биты считаем в исходном времени файла (без учёта питча) и от
        # первой сильной доли grid_offset — иначе свет уезжает на секунды
        off = float(meta.get("grid_offset") or 0.0)
        if not math.isfinite(off):
            off = 0.0
        idx = beat_index(pos, bpm_src, off)
        if idx != self._beat:
            self._beat = idx
            self.showctl.handle(ShowEvent("beat", data={
                "bar": idx // 4, "beat": idx % 4}))

        cues = self._cues.get(tid, [])
        if not getattr(self.showctl.engine, "manual", False):
            try:
                # каждый тик — ключи как кадры: состояние плавно перетекает
                # от одного ключа к следующему по позиции трека
                self.showctl.engine.apply_timeline(cues, pos)
            except Exception:  # noqa: BLE001
                pass
        # живой прогресс трека — только если окно света показывает этот же
        # трек (иначе пользователь размечает другой трек, не дёргаем его)
        if self.light.current_track_id() == tid:
            self.light.set_playhead(pos, deck.duration())
        self.light.rig.update()

    @staticmethod
    def _cue_data(cue: dict) -> dict:
        try:
            lab = cue.get("label") or ""
            data = json.loads(lab) if lab else {}
            return data if isinstance(data, dict) else {}
        except Exception:  # noqa: BLE001
            return {}

    @staticmethod
    def _cue_time(cue: dict) -> float:
        try:
            t = float(cue.get("t") or 0.0)
        except (TypeError, ValueError):
            t = 0.0
        return t if math.isfinite(t) else 0.0

    def _cue_schedule(self, cues: list) -> list:
        """Учитывает «держать» + «дальше сам»: когда включать каждый ключ."""
        cues = sorted(list(cues or []), key=self._cue_time)
        key = tuple((c.get("id"), c.get("t"), c.get("label")) for c in cues)
        if getattr(self, "_cue_sched_key", None) == key:
            return self._cue_sched
        sched: list = [[self._cue_time(c), c] for c in cues]
        for i in range(1, len(sched)):
            prev = cues[i - 1]
            data = self._cue_data(prev)
            try:
                hold = float(data.get("hold") or 0.0)
            except (TypeError, ValueError):
                hold = 0.0
            if not math.isfinite(hold) or hold < 0:
                hold = 0.0
            if data.get("follow") and hold > 0:
                sched[i][0] = self._cue_time(prev) + hold
            sched[i][0] = max(sched[i][0], sched[i - 1][0])
        self._cue_sched_key = key
        self._cue_sched = sched
        return sched

    def _add_cue(self):
        # ключ ставится туда, где стоит таймлайн света (или на играющую деку)
        meta = None
        pos = 0.0
        lmeta = getattr(self.light, "_track_meta", None)
        if lmeta and lmeta.get("id") is not None:
            meta = lmeta
            pos = float(self.light.timeline.pos)
        else:
            for p in (self.deckA, self.deckB):
                if p.deck.playing and p.deck.meta:
                    meta, pos = p.deck.meta, p.deck.seconds()
                    break
            if meta is None:
                p = self.deckA if self.deckA.deck.meta else self.deckB
                if p.deck.meta:
                    meta, pos = p.deck.meta, p.deck.seconds()
        if not meta:
            self.statusBar().showMessage("свет: сначала выбери трек в окне света")
            return
        tid = meta.get("id")
        if tid is None:
            return
        conn = None
        try:
            conn = dbmod.connect(APP_DB)
            label_data: dict = {}
            try:
                fade = float(self.light.cue_fade())
            except Exception:  # noqa: BLE001
                fade = 0.0
            try:
                hold = float(self.light.cue_hold())
            except Exception:  # noqa: BLE001
                hold = 0.0
            try:
                follow = bool(self.light.cue_follow())
            except Exception:  # noqa: BLE001
                follow = False
            if fade > 0:
                # «резко · в момент ключа»; по умолчанию ключи плавно
                # перетекают друг в друга на всём интервале между ними
                label_data["cut"] = True
            if hold > 0:
                label_data["hold"] = hold
            if follow:
                label_data["follow"] = True
            preset = str(self.light.preset.currentData() or "__look__")
            if preset == "__look__":
                preset = "look"
            # КЛЮЧ ВСЕГДА ФИКСИРУЕТ ВСЕ СОСТОЯНИЯ ВСЕХ ПРИБОРОВ в этот
            # момент: цвет, насыщенность, яркость, строб, pan/tilt; сцена
            # или секвенция в preset — только подпись/источник снимка
            try:
                look = self.showctl.engine.capture_look()
                if look:
                    label_data["look"] = look
            except Exception:  # noqa: BLE001
                pass
            label = json.dumps(label_data, ensure_ascii=False) if label_data else ""
            dbmod.add_cue(conn, int(tid), pos, preset, label)
            self._cues[tid] = dbmod.cues_for(conn, int(tid))
            self._cue_sched_key = None
        except Exception as e:  # noqa: BLE001
            self.statusBar().showMessage(str(e))
            return
        finally:
            try:
                if conn is not None:
                    conn.close()
            except Exception:  # noqa: BLE001
                pass
        self._sync_cues(tid)
        # новый ключ снимает ручной режим и сразу вступает в силу, даже
        # если музыка играет или идёт прогон; при разметке другого трека
        # под играющую музыку живой свет не трогаем
        drv = None
        try:
            drv = self._light_driver_panel()
        except Exception:  # noqa: BLE001
            drv = None
        drv_meta = drv.deck.meta if drv is not None and drv.deck.meta else None
        active_tid = drv_meta.get("id") if drv_meta else None
        if (hasattr(self, "light")
                and self.light.current_track_id() == tid
                and (active_tid is None or active_tid == tid)):
            try:
                self.light.cue_added(pos)
            except Exception:  # noqa: BLE001
                pass
        self.statusBar().showMessage(
            f"свет: ключ на {fmt_time(pos)} добавлен"
            f" (снимок {len(label_data.get('look') or {})} приб., авто)")

    def _del_cue(self, cue):
        conn = None
        try:
            conn = dbmod.connect(APP_DB)
            dbmod.delete_cue(conn, cue["id"])
        except Exception as e:  # noqa: BLE001
            self.statusBar().showMessage(str(e))
            return
        finally:
            try:
                if conn is not None:
                    conn.close()
            except Exception:  # noqa: BLE001
                pass
        if getattr(self.light, "_bulk_delete", False):
            return
        if self._last_cue == cue.get("id"):
            self._last_cue = None
        self._refresh_after_cue_delete()

    def _refresh_after_cue_delete(self):
        """После удаления ключей перечитать их для всех показанных треков
        (в т.ч. выбранного в окне света, но не загруженного в деку)."""
        self._cue_sched_key = None
        self._last_cue = None
        tids = set(self._cues.keys())
        panel_meta = getattr(self.light, "_track_meta", None) or {}
        if panel_meta.get("id") is not None:
            tids.add(panel_meta.get("id"))
        conn = None
        try:
            conn = dbmod.connect(APP_DB)
        except Exception:  # noqa: BLE001
            conn = None
        try:
            for tid in tids:
                if conn is None:
                    continue
                try:
                    self._cues[tid] = dbmod.cues_for(conn, int(tid))
                except Exception:  # noqa: BLE001
                    continue
                self._sync_cues(tid)
        finally:
            try:
                if conn is not None:
                    conn.close()
            except Exception:  # noqa: BLE001
                pass
        # если в окне света показан трек, его список мог не попасть в tids
        panel_meta = getattr(self.light, "_track_meta", None) or {}
        tid = panel_meta.get("id")
        if tid is not None and tid not in tids:
            self._sync_cues(tid)

    def _sync_cues(self, tid):
        cues = self._cues.get(tid, [])
        for p in (self.deckA, self.deckB):
            if p.deck.meta and p.deck.meta.get("id") == tid:
                p.wave.set_cues(cues)
        panel_meta = getattr(self.light, "_track_meta", None) or {}
        if panel_meta.get("id") == tid:
            self.light.refresh(cues)

    def _seek_cue(self, cue):
        if not isinstance(cue, dict):
            return
        tid = (getattr(self.light, "_track_meta", None) or {}).get("id")
        target = None
        for p in (self._playing_panel(), self.deckA, self.deckB):
            if p is None or not p.deck.meta:
                continue
            if tid is None or p.deck.meta.get("id") == tid:
                target = p
                break
        if target is not None:
            target._on_seek(float(cue.get("t") or 0.0))
            return
        # трек показан в окне света, но не загружен ни в одну деку:
        # двигаем только таймлайн света, боевой свет не трогаем
        t = float(cue.get("t") or 0.0)
        self.light._sim_pos = t
        self.light._sim_beat_idx = None
        self.light.timeline.set_pos(t)
        self.light.time_lbl.setText(
            f"{fmt_time(t)} / {fmt_time(self.light.timeline.duration)}")
        self.statusBar().showMessage(
            f"свет: ключ {fmt_time(t)} — трек не на деке (только таймлайн)")

    def _light_manual_off(self):
        """Сняли ручной режим — пусть текущий ключ снова вступит в силу."""
        self._last_cue = None

    def _light_take_deck(self):
        """Взять трек с играющей деки в окно света."""
        panel = (self._light_driver_panel() or self._playing_panel()
                 or self.deckA)
        meta = panel.deck.meta
        if not meta:
            self.statusBar().showMessage("на деке нет трека")
            return
        tid = meta.get("id")
        cues = []
        if tid is not None:
            conn = None
            try:
                conn = dbmod.connect(APP_DB)
                cues = dbmod.cues_for(conn, int(tid))
                self._cues[tid] = cues
            except Exception:  # noqa: BLE001
                cues = []
            finally:
                try:
                    if conn is not None:
                        conn.close()
                except Exception:  # noqa: BLE001
                    pass
        if (self._light_active_key == (getattr(panel, "which", "?"), tid)
                and self.light.current_track_id() == tid):
            # уже на этом треке: просто обновляем окно, шоу не перезапускаем
            self.light.set_track(meta, cues, panel.wave.peaks)
        else:
            self._switch_light_track(panel, meta, cues, panel.wave.peaks)
        self.statusBar().showMessage(f"свет: {panel.name.fullText()[:40]}")

    def dragEnterEvent(self, e):  # noqa: N802
        if e.mimeData().hasUrls():
            e.acceptProposedAction()
        else:
            super().dragEnterEvent(e)

    def dropEvent(self, e):  # noqa: N802
        for url in e.mimeData().urls():
            p = Path(url.toLocalFile())
            if p.is_dir() or p.is_file():
                self._start_scan(str(p))
                e.acceptProposedAction()
                return
        super().dropEvent(e)

    def closeEvent(self, e):  # noqa: N802
        self._stopping = True
        try:
            self._autolib_stop.set()
        except Exception:  # noqa: BLE001
            pass
        try:
            self.mixer.stop_record()
        except Exception:  # noqa: BLE001
            pass
        if not getattr(self, "_no_save", False):
            self._save_session()
        try:
            self.light.shutdown()
        except Exception:  # noqa: BLE001
            pass
        try:
            self.light_win.close()
        except Exception:
            pass
        try:
            self.sampler_win.close()
        except Exception:
            pass
        try:
            if self.director_win is not None:
                self.director_win.close()
        except Exception:  # noqa: BLE001
            pass
        for _attr in ("home_win", "models_win", "collections_win"):
            try:
                w = getattr(self, _attr, None)
                if w is not None:
                    w.close()
            except Exception:  # noqa: BLE001
                pass
        self.mixer.stop()
        try:
            self.showctl.stop()
        except Exception:
            pass
        super().closeEvent(e)


def main(db_path: str = "library.db", screenshot: str | None = None,
         tab: str = "queue") -> int:
    global APP_DB
    if getattr(sys, "frozen", False):
        import os
        from pathlib import Path as _P

        try:
            os.chdir(_P(sys.executable).parent)
        except Exception:
            pass
        if db_path == "library.db":
            db_path = str(_P(sys.executable).parent / "library.db")
    APP_DB = db_path
    app = QApplication([sys.argv[0]])
    app.setStyleSheet(QSS)
    w = MainWindow()
    w._no_save = screenshot is not None
    w.show()

    def _cleanup() -> None:
        for fn in (lambda: w.timer.stop(),
                   lambda: w.showctl.stop(),
                   lambda: w.mixer.stop()):
            try:
                fn()
            except Exception:
                pass

    app.aboutToQuit.connect(_cleanup)
    if screenshot:
        from PySide6.QtCore import QTimer

        def grab():
            if w.library.rows:
                w._load(w.library.rows[0], "A")
            w._plan(6)
            target = w
            if tab == "light":
                w.light_win.show()
                target = w.light_win
            elif tab == "sampler":
                target = w.sampler_panel
            QTimer.singleShot(1200, lambda: (target.grab().save(screenshot),
                                             app.quit()))

        QTimer.singleShot(600, grab)
    return app.exec()
