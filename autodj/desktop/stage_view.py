"""Настоящая 3D-сцена: перспективная камера, облёт, гизмо, сетка.

Мир в метрах: X — вправо, Y — вверх, Z — от зрителя в глубину.
Камера: цель (look-at), поворот вокруг вертикали, наклон, дистанция.
Управление:
    ЛКМ по прибору  — перетаскивание по полу (Y фиксируется)
    Shift + ЛКМ     — вверх/вниз
    ПКМ / средняя   — облёт камеры
    колесо          — приближение
    Ctrl при драге — привязка к 0.25 м
"""

from __future__ import annotations

import colorsys
import math
import time

from PySide6.QtCore import QPointF, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import (
    QColor, QLinearGradient, QPainter, QPen, QPolygonF, QRadialGradient,
)
from PySide6.QtWidgets import (
    QHBoxLayout, QPushButton, QSizePolicy, QWidget,
)

DEFAULT_ROOM = {"w": 12.0, "d": 8.0, "h": 5.0}
SNAP = 0.25


def _qcolor(hue: float, sat: float, val: float, alpha: int = 255) -> QColor:
    r, g, b = colorsys.hsv_to_rgb(hue % 1.0, max(0.0, min(1.0, sat)),
                                  max(0.0, min(1.0, val)))
    return QColor(int(r * 255), int(g * 255), int(b * 255), alpha)


class StageView2D(QWidget):
    """3D-редактор сцены с перспективной камерой."""

    fixture_selected = Signal(str)
    fixtures_moved = Signal()
    fixture_aimed = Signal()
    view_changed = Signal(str)

    def __init__(self, showctl, parent=None):
        super().__init__(parent)
        self.showctl = showctl
        self.setMinimumHeight(320)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.StrongFocus)

        # камера
        self.yaw = math.radians(-35.0)
        self.pitch = math.radians(22.0)
        self.dist = 18.0
        self.target = [0.0, 2.2, 0.0]
        self.fov = math.radians(52.0)
        self._dist_auto = True
        self.view_kind = "3d"

        # взаимодействие
        self.selected: str | None = None
        self._drag = None            # прибор
        self._drag_view = "3d"
        self._drag_start = (0.0, 0.0)
        self._drag_start_world = (0.0, 0.0, 0.0)
        self._drag_axis: str | None = None
        self._axis_drag: dict | None = None
        self._drag_aim = False
        self._aim_plane = 0.0
        self._orbit = False
        self._pan = False
        self._press = (0.0, 0.0)
        self._press_hit = (0.0, 0.0, 0.0)
        self._hover = None
        self._snap = False
        self._phase = 0.0

        # кнопки видов поверх сцены (доступны с любой вкладки)
        self._view_bar = QWidget(self)
        self._view_bar.setObjectName("StageBar")
        vb = QHBoxLayout(self._view_bar)
        vb.setContentsMargins(0, 0, 0, 0)
        vb.setSpacing(4)
        self._view_btns: dict[str, QPushButton] = {}
        for kind, label, tip in (
                ("3d", "3D", "объёмный вид"),
                ("front", "спереди", "вид спереди: тяни — X и высота"),
                ("top", "сверху", "вид сверху: тяни — X и глубина"),
        ):
            b = QPushButton(label)
            b.setCheckable(True)
            b.setToolTip(tip)
            b.setFocusPolicy(Qt.NoFocus)
            b.clicked.connect(lambda _=False, k=kind: self.set_view(k))
            vb.addWidget(b)
            self._view_btns[kind] = b
        b_reset = QPushButton("сброс")
        b_reset.setToolTip("сбросить камеру (или двойной клик по пустому месту)")
        b_reset.setFocusPolicy(Qt.NoFocus)
        b_reset.clicked.connect(lambda *_: self.reset_camera())
        vb.addWidget(b_reset)
        self._view_bar.adjustSize()
        self._update_view_buttons()

        self._timer = QTimer(self)
        self._timer.timeout.connect(self._tick)
        self._timer.start(33)

    def resizeEvent(self, e) -> None:  # noqa: N802
        super().resizeEvent(e)
        self._place_view_bar()

    def _place_view_bar(self) -> None:
        try:
            self._view_bar.adjustSize()
            x = max(8, self.width() - self._view_bar.width() - 10)
            self._view_bar.move(x, 8)
        except Exception:  # noqa: BLE001
            pass

    def _update_view_buttons(self) -> None:
        for kind, b in getattr(self, "_view_btns", {}).items():
            b.blockSignals(True)
            b.setChecked(kind == self.view_kind)
            b.blockSignals(False)

    # ------------------------------------------------------------ комната
    def room(self) -> dict:
        try:
            r = self.showctl.cfg.get("room") or {}
        except Exception:  # noqa: BLE001
            r = {}
        return {"w": float(r.get("w", DEFAULT_ROOM["w"])),
                "d": float(r.get("d", DEFAULT_ROOM["d"])),
                "h": float(r.get("h", DEFAULT_ROOM["h"]))}

    def world_of(self, f) -> tuple[float, float, float]:
        r = self.room()
        return ((float(f.x) - 0.5) * r["w"],
                float(f.h) * r["h"],
                (float(f.z) - 0.5) * r["d"])

    def _set_norm(self, f, X: float, Y: float, Z: float) -> None:
        r = self.room()
        f.x = max(0.0, min(1.0, X / max(0.5, r["w"]) + 0.5))
        f.h = max(0.0, min(1.0, Y / max(0.5, r["h"])))
        f.z = max(0.0, min(1.0, Z / max(0.5, r["d"]) + 0.5))
        f.y = 1.0 - f.h

    # ------------------------------------------------------------ камера
    def _auto_dist(self) -> float:
        r = self.room()
        return max(5.0, max(r["w"], r["d"]) * 1.0 + r["h"] * 0.45)

    def _cam_pos(self) -> tuple[float, float, float]:
        cp, sp = math.cos(self.pitch), math.sin(self.pitch)
        cy, sy = math.cos(self.yaw), math.sin(self.yaw)
        d = self.dist
        return (self.target[0] + d * cp * sy,
                self.target[1] + d * sp,
                self.target[2] + d * cp * cy)

    def _basis(self):
        cam = self._cam_pos()
        fwd = [self.target[0] - cam[0], self.target[1] - cam[1],
               self.target[2] - cam[2]]
        n = math.sqrt(sum(c * c for c in fwd)) or 1.0
        fwd = [c / n for c in fwd]
        up = [0.0, 1.0, 0.0]
        right = [fwd[1] * up[2] - fwd[2] * up[1],
                 fwd[2] * up[0] - fwd[0] * up[2],
                 fwd[0] * up[1] - fwd[1] * up[0]]
        rn = math.sqrt(sum(c * c for c in right)) or 1.0
        right = [c / rn for c in right]
        up2 = [right[1] * fwd[2] - right[2] * fwd[1],
               right[2] * fwd[0] - right[0] * fwd[2],
               right[0] * fwd[1] - right[1] * fwd[0]]
        return cam, fwd, right, up2

    def _focal(self) -> float:
        return (self.height() * 0.5) / math.tan(self.fov * 0.5)

    def project(self, X: float, Y: float, Z: float):
        """Мир -> экран. Возвращает (sx, sy, depth) или None за камерой."""
        cam, fwd, right, up2 = self._basis()
        dx, dy, dz = X - cam[0], Y - cam[1], Z - cam[2]
        z = dx * fwd[0] + dy * fwd[1] + dz * fwd[2]
        if z < 0.05:
            return None
        x = dx * right[0] + dy * right[1] + dz * right[2]
        y = dx * up2[0] + dy * up2[1] + dz * up2[2]
        f = self._focal()
        return (self.width() * 0.5 + x / z * f,
                self.height() * 0.5 - y / z * f, z)

    def _ray(self, sx: float, sy: float):
        cam, fwd, right, up2 = self._basis()
        f = self._focal()
        px = (sx - self.width() * 0.5) / f
        py = -(sy - self.height() * 0.5) / f
        d = [fwd[i] + right[i] * px + up2[i] * py for i in range(3)]
        n = math.sqrt(sum(c * c for c in d)) or 1.0
        return cam, [c / n for c in d]

    def _pick_plane(self, sx: float, sy: float,
                    plane_y: float) -> tuple[float, float, float] | None:
        cam, d = self._ray(sx, sy)
        if abs(d[1]) < 1e-6:
            return None
        t = (plane_y - cam[1]) / d[1]
        if t <= 0:
            return None
        return (cam[0] + d[0] * t, plane_y, cam[2] + d[2] * t)

    # ------------------------------------------------------------ виды
    def set_view(self, kind: str) -> None:
        r = self.room()
        self.view_kind = kind if kind in ("3d", "front", "top") else "3d"
        self._dist_auto = True
        if self.view_kind == "3d":
            self.yaw, self.pitch = math.radians(-35), math.radians(22)
        elif self.view_kind == "front":
            self.yaw, self.pitch = 0.0, math.radians(3)
        elif self.view_kind == "top":
            self.yaw, self.pitch = 0.0, math.radians(88)
        self.target = [0.0, r["h"] * 0.45, 0.0]
        self.dist = self._auto_dist()
        self._update_view_buttons()
        self._place_view_bar()
        self.view_changed.emit(self.view_kind)
        self.update()

    def reset_camera(self) -> None:
        self._dist_auto = True
        self.set_view("3d")

    def _tick(self) -> None:
        self._phase = (self._phase + 0.08) % (2 * math.pi)
        if self._dist_auto:
            self.dist = self._auto_dist()
        self.update()

    # ------------------------------------------------------------ отрисовка
    def paintEvent(self, e) -> None:  # noqa: N802
        p = QPainter(self)
        try:
            p.setRenderHint(QPainter.Antialiasing, True)
            self._paint(p)
        finally:
            p.end()

    def _poly(self, pts) -> QPolygonF:
        out = []
        for (X, Y, Z) in pts:
            pr = self.project(X, Y, Z)
            if pr is not None:
                out.append(QPointF(pr[0], pr[1]))
        return QPolygonF(out)

    def _paint(self, p: QPainter) -> None:
        eng = self.showctl.engine
        r = self.room()
        W, D, H = r["w"], r["d"], r["h"]
        hw, hd = W / 2, D / 2
        pulse = max(0.0, min(1.0, eng.pulse))
        flash = max(0.0, min(1.0, getattr(eng, "flash", 0.0)))
        black = bool(getattr(eng, "blackout", False))

        bg = QLinearGradient(0, 0, 0, self.height())
        bg.setColorAt(0.0, QColor("#05070B"))
        bg.setColorAt(1.0, QColor("#0C1017"))
        p.fillRect(self.rect(), bg)

        # пол
        floor = self._poly([(-hw, 0, -hd), (hw, 0, -hd),
                            (hw, 0, hd), (-hw, 0, hd)])
        p.setPen(QPen(QColor(90, 105, 130, 90), 1))
        p.setBrush(QColor(13, 17, 24, 230))
        if floor.count() == 4:
            p.drawPolygon(floor)

        # сетка 1 м
        p.setPen(QPen(QColor(70, 85, 110, 40), 1))
        x = -hw
        while x <= hw + 1e-6:
            a = self.project(x, 0, -hd)
            b = self.project(x, 0, hd)
            if a and b:
                p.drawLine(QPointF(a[0], a[1]), QPointF(b[0], b[1]))
            x += 1.0
        z = -hd
        while z <= hd + 1e-6:
            a = self.project(-hw, 0, z)
            b = self.project(hw, 0, z)
            if a and b:
                p.drawLine(QPointF(a[0], a[1]), QPointF(b[0], b[1]))
            z += 1.0

        # стены
        for quad, alpha in (
            ([(-hw, 0, hd), (hw, 0, hd), (hw, H, hd), (-hw, H, hd)], 150),
            ([(-hw, 0, -hd), (-hw, 0, hd), (-hw, H, hd), (-hw, H, -hd)], 90),
            ([(hw, 0, -hd), (hw, 0, hd), (hw, H, hd), (hw, H, -hd)], 70),
        ):
            poly = self._poly(quad)
            if poly.count() == 4:
                p.setBrush(QColor(20, 25, 34, alpha))
                p.setPen(QPen(QColor(70, 85, 110, 70), 1))
                p.drawPolygon(poly)

        # ферма (две балки в глубине)
        for zz in (hd * 0.6, -hd * 0.6):
            a = self.project(-hw * 0.94, H, zz)
            b = self.project(hw * 0.94, H, zz)
            if a and b:
                p.setPen(QPen(QColor(130, 142, 160, 160), 2))
                p.drawLine(QPointF(a[0], a[1]), QPointF(b[0], b[1]))
                n = 16
                for i in range(n):
                    t0, t1 = i / n, (i + 1) / n
                    x0 = a[0] + (b[0] - a[0]) * t0
                    y0 = a[1] + (b[1] - a[1]) * t0
                    x1 = a[0] + (b[0] - a[0]) * t1
                    y1 = a[1] + (b[1] - a[1]) * t1
                    p.setPen(QPen(QColor(110, 122, 140, 110), 1))
                    p.drawLine(QPointF(x0, y0), QPointF(x1, y1 + 5))
                    p.drawLine(QPointF(x1, y1 + 5), QPointF(x0, y0 + 5))

        # артист
        self._draw_artist(p, 0.0, 0.0)

        # приборы дальние раньше
        items = []
        for idx, f in enumerate(eng.fixtures):
            X, Y, Z = self.world_of(f)
            pr = self.project(X, Y, Z)
            depth = pr[2] if pr else 1e9
            items.append((depth, idx, f, X, Y, Z))
        items.sort(key=lambda t: t[0], reverse=True)
        for depth, idx, f, X, Y, Z in items:
            self._draw_fixture(p, f, idx, eng, X, Y, Z, pulse, flash, black)

        # гизмо и цель луча выбранного
        if self.selected:
            f = eng.fixture_by_name(self.selected)
            if f is not None:
                self._draw_aim_handle(p, eng, f)
                self._draw_gizmo(p, f)

        self._draw_hud(p, eng, pulse, black, r)

    # ------------------------------------------------------------ объекты
    def _draw_artist(self, p: QPainter, X: float, Z: float) -> None:
        base = self.project(X, 0, Z)
        if base is None:
            return
        s = self._focal() / max(1.0, base[2])
        hgt = max(30.0, s * 1.75)
        cx, cy = base[0], base[1]
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(0, 0, 0, 120))
        p.drawEllipse(QRectF(cx - hgt * 0.5, cy - hgt * 0.05,
                             hgt, hgt * 0.22))
        p.setBrush(QColor(12, 16, 22))
        p.drawEllipse(QRectF(cx - hgt * 0.09, cy - hgt * 0.64,
                             hgt * 0.18, hgt * 0.18))
        p.drawRoundedRect(QRectF(cx - hgt * 0.16, cy - hgt * 0.48,
                                 hgt * 0.32, hgt * 0.42),
                          hgt * 0.1, hgt * 0.1)
        p.setBrush(QColor(22, 28, 36))
        p.drawRoundedRect(QRectF(cx - hgt * 0.36, cy - hgt * 0.14,
                                 hgt * 0.72, hgt * 0.12), 3, 3)

    # ------------------------------------------------- 3D-модели и наведение
    def _beam_target(self, f, st, X: float, Y: float, Z: float):
        """Куда бьёт луч: (точка приёма, высота плоскости, макс. радиус).

        У голов с pan/tilt поворот головы крутит луч по XZ-плоскости
        (pan — азимут, tilt — наклон/вынос от вертикали). У обычных
        приборов направление фиксированное: напольные — вверх, подвесные — вниз.
        """
        r = self.room()
        plane_y = r["h"] * 0.96 if f.is_floor else 0.02
        can = bool(getattr(f, "can_move", False))
        pan = 0.5
        tilt = 0.5
        if st is not None:
            try:
                pan = max(0.0, min(1.0, float(st.pan)))
                tilt = max(0.0, min(1.0, float(st.tilt)))
            except (TypeError, ValueError):
                pan, tilt = 0.5, 0.5
        if not can:
            return (X, plane_y, Z), plane_y, 0.0
        max_r = max(1.0, min(r["w"], r["d"]) * 0.42)
        az = (pan - 0.5) * 2.0 * math.pi
        rad = max(0.0, min(1.0, tilt)) * max_r
        return ((X + math.cos(az) * rad, plane_y,
                 Z + math.sin(az) * rad), plane_y, max_r)

    def _aim_info(self, f):
        eng = self.showctl.engine
        st = eng.states.get(f.name)
        X, Y, Z = self.world_of(f)
        target, plane_y, max_r = self._beam_target(f, st, X, Y, Z)
        pr = self.project(*target)
        if pr is None:
            return None
        depth = pr[2] if pr[2] > 0.1 else max(1.0, self.dist)
        rad = max(9.0, min(18.0, self._focal() / max(1.0, depth) * 0.34))
        return target, plane_y, max_r, pr, rad

    def _aim_at(self, pos, f) -> bool:
        info = self._aim_info(f)
        if info is None:
            return False
        _target, _py, _mr, pr, rad = info
        return math.hypot(pos.x() - pr[0], pos.y() - pr[1]) <= rad + 5.0

    def _axis_geom(self, f, axis: str):
        X, Y, Z = self.world_of(f)
        L = 1.25
        if axis == "x":
            vec = (L, 0.0, 0.0)
        elif axis == "y":
            vec = (0.0, L, 0.0)
        else:
            vec = (0.0, 0.0, L)
        p0 = self.project(X, Y, Z)
        p1 = self.project(X + vec[0], Y + vec[1], Z + vec[2])
        if p0 is None or p1 is None:
            return None
        sx, sy = p1[0] - p0[0], p1[1] - p0[1]
        plen = math.hypot(sx, sy)
        if plen < 6.0:
            return None
        return {"p0": p0, "p1": p1, "ux": sx / plen, "uy": sy / plen,
                "plen": plen, "ppm": plen / L}

    def _axis_at(self, pos, f):
        best = None
        for axis in ("y", "x", "z"):
            g = self._axis_geom(f, axis)
            if g is None:
                continue
            px, py = pos.x(), pos.y()
            vx, vy = px - g["p0"][0], py - g["p0"][1]
            along = vx * g["ux"] + vy * g["uy"]
            perp = abs(vx * g["uy"] - vy * g["ux"])
            tip_d = math.hypot(px - g["p1"][0], py - g["p1"][1])
            if tip_d <= 13.0:
                score = tip_d
            elif 0.35 * g["plen"] <= along <= g["plen"] + 4.0 and perp <= 5.5:
                score = perp + 16.0
            else:
                continue
            if best is None or score < best[0]:
                best = (score, axis, g)
        return None if best is None else (best[1], best[2])

    def _draw_par_can(self, p: QPainter, f, fx: float, fy: float, s: float,
                      X: float, Y: float, Z: float, hue: float, sat: float,
                      vis: float, up: bool) -> None:
        r = max(6.0, min(34.0, s * 0.27))
        h = max(13.0, min(70.0, s * 0.66))
        # стойка / подвес
        if up:
            base = self.project(X, 0.0, Z)
            if base is not None:
                p.setPen(QPen(QColor(82, 92, 108, 210),
                              max(1.5, min(4.0, s * 0.05))))
                p.drawLine(QPointF(fx, fy + h * 0.45), QPointF(base[0], base[1]))
                e = max(4.0, min(18.0, s * 0.18))
                p.setPen(Qt.NoPen)
                p.setBrush(QColor(18, 22, 29, 225))
                p.drawEllipse(QRectF(base[0] - e, base[1] - e * 0.4,
                                     e * 2, e * 0.8))
        else:
            top = self.project(X, self.room()["h"], Z)
            if top is not None:
                p.setPen(QPen(QColor(82, 92, 108, 190),
                              max(1.5, min(4.0, s * 0.05))))
                p.drawLine(QPointF(fx, fy - h * 0.45), QPointF(top[0], top[1]))
        # дужка-крепление
        arm = r * 1.28
        y0, y1 = fy - h * 0.38, fy + h * 0.38
        p.setBrush(Qt.NoBrush)
        p.setPen(QPen(QColor(104, 116, 136),
                      max(1.6, min(4.5, s * 0.055))))
        p.drawLine(QPointF(fx - arm, y0), QPointF(fx - arm, y1))
        p.drawLine(QPointF(fx + arm, y0), QPointF(fx + arm, y1))
        p.drawLine(QPointF(fx - arm, y1), QPointF(fx + arm, y1))
        # корпус-цилиндр
        bg = QLinearGradient(fx - r, 0, fx + r, 0)
        bg.setColorAt(0.0, QColor("#0A0F15"))
        bg.setColorAt(0.28, QColor("#3D4858"))
        bg.setColorAt(0.55, QColor("#242C37"))
        bg.setColorAt(1.0, QColor("#080B10"))
        p.setPen(QPen(QColor("#5D6A7F"), max(1.0, min(2.5, s * 0.03))))
        p.setBrush(bg)
        p.drawRoundedRect(QRectF(fx - r, fy - h * 0.5, r * 2, h),
                          r * 0.34, r * 0.34)
        # линза на торце (сверху у напольного, снизу у подвесного)
        lens_y = fy - h * 0.5 if up else fy + h * 0.5
        lh = r * 0.42
        p.setPen(QPen(QColor("#6B778B"), max(1.0, min(2.5, s * 0.03))))
        p.setBrush(QColor("#0F141B"))
        p.drawEllipse(QRectF(fx - r, lens_y - lh, r * 2, lh * 2))
        lr = r * 0.78
        br = max(0.25, min(1.0, vis))
        lg = QRadialGradient(fx, lens_y, max(1.0, lr))
        lg.setColorAt(0.0, _qcolor(hue, sat, min(1.0, 0.58 + 0.42 * br), 255))
        lg.setColorAt(0.62, _qcolor(hue, sat, max(0.18, 0.34 + 0.36 * br), 255))
        lg.setColorAt(1.0, _qcolor(hue, sat, max(0.08, 0.14 + 0.18 * br), 255))
        p.setPen(QPen(QColor("#9AA8BD"), max(1.0, min(2.5, s * 0.025))))
        p.setBrush(lg)
        p.drawEllipse(QRectF(fx - lr, lens_y - lr * 0.52,
                             lr * 2, lr * 1.04))
        if vis > 0.05:
            p.setPen(Qt.NoPen)
            p.setBrush(_qcolor(hue, sat, 0.9, int(34 * vis)))
            p.drawRoundedRect(QRectF(fx - r * 0.68, fy - h * 0.36,
                                     r * 0.30, h * 0.46), 2, 2)

    def _draw_moving_head(self, p: QPainter, f, fx: float, fy: float,
                          s: float, X: float, Y: float, Z: float,
                          hue: float, sat: float, vis: float,
                          target, tp) -> None:
        base_r = max(9.0, min(28.0, s * 0.28))
        # крепление к потолку / стойка
        if f.is_floor:
            base = self.project(X, 0.0, Z)
            base_y = fy + base_r * 1.25
            if base is not None:
                p.setPen(QPen(QColor(76, 86, 102, 200),
                              max(1.5, min(4.0, s * 0.045))))
                p.drawLine(QPointF(fx, base_y), QPointF(base[0], base[1]))
                e = max(4.0, min(16.0, s * 0.16))
                p.setPen(Qt.NoPen)
                p.setBrush(QColor(18, 22, 29, 225))
                p.drawEllipse(QRectF(base[0] - e, base[1] - e * 0.4,
                                     e * 2, e * 0.8))
            arm_a, arm_b = base_y - base_r * 0.25, fy + base_r * 0.10
        else:
            top = self.project(X, self.room()["h"], Z)
            base_y = fy - base_r * 0.95
            if top is not None:
                p.setPen(QPen(QColor(76, 86, 102, 190),
                              max(1.5, min(4.0, s * 0.045))))
                p.drawLine(QPointF(fx, base_y - base_r * 0.35),
                           QPointF(top[0], top[1]))
            arm_a, arm_b = base_y + base_r * 0.25, fy - base_r * 0.10
        # основание (пластина у потолка / стойка)
        bg = QLinearGradient(fx - base_r, 0, fx + base_r, 0)
        bg.setColorAt(0.0, QColor("#0B0F15"))
        bg.setColorAt(0.35, QColor("#485363"))
        bg.setColorAt(1.0, QColor("#0C1016"))
        p.setPen(QPen(QColor("#68758A"), max(1.0, min(2.5, s * 0.03))))
        p.setBrush(bg)
        p.drawRoundedRect(QRectF(fx - base_r, base_y - base_r * 0.5,
                                 base_r * 2, base_r * 0.9),
                          base_r * 0.3, base_r * 0.3)
        # дужки
        arm = base_r * 1.42
        p.setPen(QPen(QColor(130, 143, 166), max(2.0, min(5.0, s * 0.06))))
        p.setBrush(Qt.NoBrush)
        p.drawLine(QPointF(fx - arm, arm_a), QPointF(fx - arm, arm_b))
        p.drawLine(QPointF(fx + arm, arm_a), QPointF(fx + arm, arm_b))
        # направление головы
        if tp is not None:
            ddx, ddy = tp[0] - fx, tp[1] - fy
            ln = math.hypot(ddx, ddy)
            if ln > 2.0:
                ux, uy = ddx / ln, ddy / ln
            else:
                ux, uy = 0.0, 1.0
        else:
            ux, uy = 0.0, 1.0
        # задняя часть корпуса головы
        hr = max(7.0, min(21.0, s * 0.30))
        hx, hy = fx - ux * hr * 0.30, fy - uy * hr * 0.30
        p.setPen(QPen(QColor("#0A0E14"), max(9.0, min(34.0, s * 0.46)),
                      Qt.SolidLine, Qt.RoundCap))
        p.drawLine(QPointF(hx, hy),
                   QPointF(hx + ux * hr * 0.35, hy + uy * hr * 0.35))
        p.setPen(QPen(QColor("#323B49"), max(7.0, min(28.0, s * 0.38)),
                      Qt.SolidLine, Qt.RoundCap))
        p.drawLine(QPointF(hx, hy),
                   QPointF(hx + ux * hr * 0.35, hy + uy * hr * 0.35))
        # линза на передней части головы
        lx = hx + ux * hr * 0.72
        ly = hy + uy * hr * 0.72
        lr = max(4.0, hr * 0.62)
        br = max(0.25, min(1.0, vis))
        lg = QRadialGradient(lx, ly, max(1.0, lr))
        lg.setColorAt(0.0, _qcolor(hue, sat, min(1.0, 0.62 + 0.38 * br), 255))
        lg.setColorAt(0.65, _qcolor(hue, sat, max(0.2, 0.36 + 0.34 * br), 255))
        lg.setColorAt(1.0, _qcolor(hue, sat, max(0.08, 0.14 + 0.18 * br), 255))
        p.setPen(QPen(QColor("#A4B2C8"), max(1.0, min(2.5, s * 0.025))))
        p.setBrush(lg)
        p.drawEllipse(QRectF(lx - lr, ly - lr, lr * 2, lr * 2))
        # блик-полукольцо на голове
        p.setPen(QPen(QColor(255, 255, 255, 45), 1))
        p.setBrush(Qt.NoBrush)
        p.drawEllipse(QRectF(hx - hr * 0.55, hy - hr * 0.55,
                             hr * 1.1, hr * 1.1))

    def _draw_fixture(self, p: QPainter, f, idx: int, eng, X, Y, Z,
                      pulse: float, flash: float, black: bool) -> None:
        st = eng.states.get(f.name)
        if getattr(eng, "seq", None) is not None:
            try:
                hue, sat, val, strobe = eng._seq_state(idx)
            except Exception:  # noqa: BLE001
                hue, sat, val, strobe = ((st.hue, st.sat, st.val, st.strobe)
                                         if st else (0.58, 0.6, 0.2, 0.0))
        else:
            hue, sat, val, strobe = ((st.hue, st.sat, st.val, st.strobe)
                                     if st else (0.58, 0.6, 0.2, 0.0))
        lit = val * (0.30 + 0.70 * pulse) + 0.25 * flash
        lit = max(0.0, min(1.4, lit)) * max(0.0, min(1.0, eng.master))
        if strobe > 0.02:
            hz = 6.0 + 10.0 * min(1.0, strobe)
            lit *= (1.0 - strobe) + strobe * (
                1.0 if (time.time() * hz) % 1.0 < 0.45 else 0.12)
        if black:
            lit = 0.0
        vis = min(1.0, max(0.0, lit))
        # на сцене луч/линза чуть ярче «тихого» DMX между ударами,
        # иначе направление головы не разглядеть (сам DMX не меняется)
        bvis = min(1.0, vis * 1.75)

        pr = self.project(X, Y, Z)
        if pr is None:
            return
        fx, fy, depth = pr
        s = self._focal() / max(1.0, depth)
        can_move = bool(getattr(f, "can_move", False))
        target, plane_y, max_r = self._beam_target(f, st, X, Y, Z)
        tp = self.project(*target)

        # луч (конус к точке приёма)
        if bvis > 0.03 and tp is not None:
            tx, ty, _td = tp
            tX, tY, tZ = target
            beam_r = 0.55 if can_move else 0.62
            perp = [(tX + math.cos(a) * beam_r, tY,
                     tZ + math.sin(a) * beam_r)
                    for a in (0, math.pi / 4, math.pi / 2, 3 * math.pi / 4,
                              math.pi, 5 * math.pi / 4, 3 * math.pi / 2,
                              7 * math.pi / 4)]
            base_pts = [self.project(*q) for q in perp]
            poly = QPolygonF()
            poly.append(QPointF(fx, fy))
            for q in base_pts:
                if q is not None:
                    poly.append(QPointF(q[0], q[1]))
            if poly.count() >= 3:
                grad = QLinearGradient(fx, fy, tx, ty)
                grad.setColorAt(0.0, _qcolor(hue, sat, 1.0, int(128 * bvis)))
                grad.setColorAt(0.72, _qcolor(hue, sat, 1.0, int(44 * bvis)))
                grad.setColorAt(1.0, _qcolor(hue, sat, 1.0, int(8 * bvis)))
                p.setPen(Qt.NoPen)
                p.setBrush(grad)
                p.drawPolygon(poly)
            # пятно на полу / потолке
            spot_r = max(5.0, min(60.0, s * 0.72))
            spot = QRadialGradient(tx, ty, spot_r)
            spot.setColorAt(0.0, _qcolor(hue, sat, 1.0, int(190 * bvis)))
            spot.setColorAt(1.0, _qcolor(hue, sat, 1.0, 0))
            p.setBrush(spot)
            p.setPen(Qt.NoPen)
            p.drawEllipse(QRectF(tx - spot_r, ty - spot_r * 0.45,
                                 spot_r * 2, spot_r * 0.9))

        # тень на полу под прибором
        fp = self.project(X, 0.01, Z)
        if fp is not None:
            sh = max(5.0, min(28.0, s * 0.42))
            p.setPen(Qt.NoPen)
            p.setBrush(QColor(0, 0, 0, 95))
            p.drawEllipse(QRectF(fp[0] - sh, fp[1] - sh * 0.4,
                                 sh * 2, sh * 0.8))

        # объёмная модель прибора
        if can_move:
            self._draw_moving_head(p, f, fx, fy, s, X, Y, Z,
                                   hue, sat, bvis, target, tp)
            body = max(12.0, min(34.0, s * 0.46))
        else:
            self._draw_par_can(p, f, fx, fy, s, X, Y, Z,
                               hue, sat, bvis, up=bool(f.is_floor))
            body = max(13.0, min(38.0, s * 0.48))

        # выделение
        if self.selected == f.name or self._hover == f.name:
            p.setPen(QPen(QColor(59, 130, 246, 220),
                          2.5 if self.selected == f.name else 1.5))
            p.setBrush(Qt.NoBrush)
            p.drawEllipse(QRectF(fx - body - 4, fy - body - 4,
                                 (body + 4) * 2, (body + 4) * 2))

        # подпись на тёмной плашке
        fnt = p.font()
        fnt.setPointSize(8)
        fnt.setBold(True)
        p.setFont(fnt)
        fm = p.fontMetrics()
        tw = max(24, fm.horizontalAdvance(f.name))
        th = fm.height()
        lx = fx - tw / 2 - 5
        ly = fy + body + 7
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(8, 11, 16, 195))
        p.drawRoundedRect(QRectF(lx, ly, tw + 10, th + 2), 4, 4)
        if self.selected == f.name:
            p.setPen(QPen(QColor(59, 130, 246, 220), 1))
            p.setBrush(Qt.NoBrush)
            p.drawRoundedRect(QRectF(lx, ly, tw + 10, th + 2), 4, 4)
        p.setPen(QColor("#D7E2F0")
                 if self.selected != f.name else QColor("#FFFFFF"))
        p.drawText(QRectF(lx, ly, tw + 10, th + 2),
                   Qt.AlignHCenter | Qt.AlignVCenter, f.name)

    def _draw_aim_handle(self, p: QPainter, eng, f) -> None:
        """Ручка наведения головы: перетаскивай цель луча по полу/потолку."""
        if not getattr(f, "can_move", False):
            return
        info = self._aim_info(f)
        if info is None:
            return
        target, plane_y, max_r, pr, rad = info
        tx, ty, td = pr
        st = eng.states.get(f.name)
        X, Y, Z = self.world_of(f)
        hue = getattr(st, "hue", 0.58) if st else 0.58
        sat = getattr(st, "sat", 0.8) if st else 0.8
        fp = self.project(X, Y, Z)
        # пунктир от головы к цели
        if fp is not None:
            p.setPen(QPen(QColor(224, 242, 254, 100), 1, Qt.DashLine))
            p.drawLine(QPointF(fp[0], fp[1]), QPointF(tx, ty))
        # кольцо поворота вокруг головы (горизонтальная плоскость)
        ring_pts = []
        ok = True
        for a in range(0, 360, 20):
            ang = math.radians(a)
            q = self.project(X + math.cos(ang) * 0.58, Y,
                             Z + math.sin(ang) * 0.58)
            if q is None:
                ok = False
                break
            ring_pts.append(QPointF(q[0], q[1]))
        if ok and len(ring_pts) > 2:
            p.setPen(QPen(QColor(59, 130, 246, 115), 1.5, Qt.DashLine))
            p.setBrush(Qt.NoBrush)
            for i in range(len(ring_pts)):
                p.drawLine(ring_pts[i], ring_pts[(i + 1) % len(ring_pts)])
        # сама цель-ручка
        p.setPen(QPen(QColor(8, 11, 16, 220), 5))
        p.setBrush(Qt.NoBrush)
        p.drawEllipse(QRectF(tx - rad, ty - rad, rad * 2, rad * 2))
        p.setPen(QPen(QColor("#E0F2FE"), 2))
        p.setBrush(_qcolor(hue, sat, 0.95, 90))
        p.drawEllipse(QRectF(tx - rad, ty - rad, rad * 2, rad * 2))
        p.setPen(QPen(QColor("#E0F2FE"), 2))
        p.drawLine(QPointF(tx - rad - 5, ty), QPointF(tx - rad + 4, ty))
        p.drawLine(QPointF(tx + rad - 4, ty), QPointF(tx + rad + 5, ty))
        p.drawLine(QPointF(tx, ty - rad - 5), QPointF(tx, ty - rad + 4))
        p.drawLine(QPointF(tx, ty + rad - 4), QPointF(tx, ty + rad + 5))
        p.setPen(Qt.NoPen)
        p.setBrush(QColor("#E0F2FE"))
        p.drawEllipse(QRectF(tx - 2.5, ty - 2.5, 5, 5))
        # подпись «цель луча»
        fnt = p.font()
        fnt.setPointSize(7)
        fnt.setBold(True)
        p.setFont(fnt)
        fm = p.fontMetrics()
        txt = "цель"
        tw = fm.horizontalAdvance(txt)
        lx = min(max(4.0, tx + rad + 5),
                 max(4.0, self.width() - tw - 14))
        ly = min(max(4.0, ty - 8), self.height() - 16)
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(8, 11, 16, 175))
        p.drawRoundedRect(QRectF(lx - 3, ly - 1, tw + 6, fm.height() + 2),
                          3, 3)
        p.setPen(QColor("#CFE0FF"))
        p.drawText(QRectF(lx, ly, tw + 4, fm.height()),
                   Qt.AlignLeft | Qt.AlignVCenter, txt)

    def _draw_gizmo(self, p: QPainter, f) -> None:
        X, Y, Z = self.world_of(f)
        L = 1.25
        o = self.project(X, Y, Z)
        if o is None:
            return
        fnt = p.font()
        fnt.setPointSize(8)
        fnt.setBold(True)
        p.setFont(fnt)
        for axis, dx, dy, dz, col, label in (
                ("x", L, 0, 0, QColor("#EF4444"), "X"),
                ("y", 0, L, 0, QColor("#22C55E"), "Y"),
                ("z", 0, 0, L, QColor("#3B82F6"), "Z")):
            tip = self.project(X + dx, Y + dy, Z + dz)
            if tip is None:
                continue
            active = self._drag_axis == axis
            p.setPen(QPen(QColor(0, 0, 0, 170), 5.5))
            p.drawLine(QPointF(o[0], o[1]), QPointF(tip[0], tip[1]))
            p.setPen(QPen(col, 3.2 if active else 2.4))
            p.drawLine(QPointF(o[0], o[1]), QPointF(tip[0], tip[1]))
            # стрелка на конце оси
            vx, vy = tip[0] - o[0], tip[1] - o[1]
            ln = math.hypot(vx, vy)
            if ln > 1.0:
                ux, uy = vx / ln, vy / ln
                px, py = -uy, ux
                ah = QPolygonF([
                    QPointF(tip[0], tip[1]),
                    QPointF(tip[0] - ux * 10 + px * 4.5,
                            tip[1] - uy * 10 + py * 4.5),
                    QPointF(tip[0] - ux * 10 - px * 4.5,
                            tip[1] - uy * 10 - py * 4.5),
                ])
                p.setPen(Qt.NoPen)
                p.setBrush(col)
                p.drawPolygon(ah)
            # ручка-захват и буква оси
            p.setPen(QPen(QColor("#0B0E14"), 1.5))
            p.setBrush(col)
            p.drawEllipse(QRectF(tip[0] - 4.5, tip[1] - 4.5, 9, 9))
            p.setPen(col)
            p.drawText(QRectF(tip[0] + ux * 7 - 6, tip[1] + uy * 7 - 8,
                              14, 14) if ln > 1.0 else
                       QRectF(tip[0] + 5, tip[1] - 8, 14, 14),
                       Qt.AlignCenter, label)

        # координаты в метрах — отдельной строкой подсказки слева сверху,
        # чтобы плашка не закрывала оси/цель у самого прибора
        r = self.room()
        mode = "тяни цель луча" if getattr(f, "can_move", False) \
            else "фикс. (нет pan/tilt)"
        txt = (f"{f.name}   X{(X):+.1f}  Y{Y:.1f}  Z{Z:+.1f} м"
               f"   · зал {r['w']:.0f}×{r['d']:.0f}×{r['h']:.0f}"
               f"   · {mode}")
        fnt = p.font()
        fnt.setPointSize(8)
        fnt.setBold(True)
        p.setFont(fnt)
        fm = p.fontMetrics()
        tw = fm.horizontalAdvance(txt)
        th = fm.height()
        bx = 12.0
        by = 55.0
        p.setPen(QPen(QColor(59, 130, 246, 150), 1))
        p.setBrush(QColor(8, 11, 16, 220))
        p.drawRoundedRect(QRectF(bx - 4, by - 2, tw + 10, th + 4), 4, 4)
        p.setPen(QColor("#CFE0FF"))
        p.drawText(QRectF(bx, by, tw + 4, th), Qt.AlignLeft | Qt.AlignVCenter,
                   txt)

    def _draw_hud(self, p: QPainter, eng, pulse: float, black: bool,
                  room: dict) -> None:
        seq = getattr(eng, "seq", None)
        if seq is not None and not getattr(seq, "steps", None):
            seq = None
        p.setPen(QColor("#5B6472"))
        fnt = p.font()
        fnt.setPointSize(7)
        fnt.setBold(True)
        p.setFont(fnt)
        p.drawText(QRectF(12, 8, 240, 14), Qt.AlignLeft | Qt.AlignVCenter,
                   "СЕКВЕНЦИЯ" if seq else "СЦЕНА")
        p.setPen(QColor("#E8EDF5"))
        fnt.setPointSize(11)
        p.setFont(fnt)
        title = (f"{seq.name} · {eng.seq_index + 1}/{len(seq.steps)}"
                 if seq else eng.scene.name.upper())
        p.drawText(QRectF(12, 20, 320, 18), Qt.AlignLeft | Qt.AlignVCenter, title)

        p.setPen(QColor("#8B98AD"))
        fnt.setPointSize(7)
        fnt.setBold(False)
        p.setFont(fnt)
        if self.view_kind == "front":
            hint = ("ЛКМ — X и высота · "
                    "ПКМ — облёт · колесо — зум · Ctrl — сетка 0.25 м")
        elif self.view_kind == "top":
            hint = ("ЛКМ — X и глубина · Shift+ЛКМ — высота · "
                    "ПКМ — облёт · колесо — зум · Ctrl — сетка 0.25 м")
        else:
            hint = ("ЛКМ — двигать по полу · Shift+ЛКМ — высота · "
                    "ПКМ — облёт · колесо — зум · Ctrl — сетка 0.25 м")
        p.drawText(QRectF(12, 38, max(200, self.width() - 260), 12),
                   Qt.AlignLeft | Qt.AlignVCenter, hint)

        if black:
            p.setPen(QColor("#EF4444"))
            fnt.setPointSize(10)
            fnt.setBold(True)
            p.setFont(fnt)
            p.drawText(QRectF(self.width() - 120, 10, 108, 20),
                       Qt.AlignRight | Qt.AlignVCenter, "BLACKOUT")

        bx, by, bw, bh = self.width() - 120, self.height() - 18, 108, 7
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(255, 255, 255, 18))
        p.drawRoundedRect(QRectF(bx, by, bw, bh), 3, 3)
        p.setBrush(QColor(59, 130, 246, 220))
        p.drawRoundedRect(QRectF(bx, by, bw * pulse, bh), 3, 3)

    # ------------------------------------------------------------ мышь
    def _fixture_at(self, pos):
        best, best_d = None, 1e9
        for f in self.showctl.engine.fixtures:
            X, Y, Z = self.world_of(f)
            pr = self.project(X, Y, Z)
            if pr is None:
                continue
            d = math.hypot(pos.x() - pr[0], pos.y() - pr[1])
            if d < 24 and d < best_d:
                best, best_d = f, d
        return best

    def mousePressEvent(self, e) -> None:  # noqa: N802
        self.setFocus()
        self._press = (e.position().x(), e.position().y())
        mods = e.modifiers()
        if e.button() in (Qt.RightButton, Qt.MiddleButton):
            self._orbit = e.button() == Qt.RightButton
            self._pan = e.button() == Qt.MiddleButton
            self.setCursor(Qt.ClosedHandCursor)
            return
        pos = e.position()
        eng = self.showctl.engine
        if self.selected:
            sf = eng.fixture_by_name(self.selected)
            if sf is not None:
                sfp = self.project(*self.world_of(sf))
                near_body = (sfp is not None and math.hypot(
                    pos.x() - sfp[0], pos.y() - sfp[1]) <= 11.0)
                if (getattr(sf, "can_move", False) and not near_body
                        and self._aim_at(pos, sf)):
                    info = self._aim_info(sf)
                    self._drag_aim = True
                    self._aim_plane = info[1] if info else 0.02
                    self._snap = bool(mods & Qt.ControlModifier)
                    self.setCursor(Qt.CrossCursor)
                    self.update()
                    return
                hit_ax = self._axis_at(pos, sf)
                if hit_ax is not None:
                    axis, g = hit_ax
                    X0, Y0, Z0 = self.world_of(sf)
                    self._drag_axis = axis
                    self._axis_drag = {"axis": axis, "start": (X0, Y0, Z0),
                                       "ux": g["ux"], "uy": g["uy"],
                                       "ppm": g["ppm"],
                                       "sx": pos.x(), "sy": pos.y()}
                    self._snap = bool(mods & Qt.ControlModifier)
                    self.setCursor(Qt.SizeAllCursor)
                    self.update()
                    return
        f = self._fixture_at(pos)
        if f is not None:
            self.selected = f.name
            self._drag = f
            self._drag_view = self.view_kind
            self._drag_start = (pos.x(), pos.y())
            self._drag_start_world = self.world_of(f)
            self._snap = bool(mods & Qt.ControlModifier)
            Y = self.world_of(f)[1]
            hit = self._pick_plane(pos.x(), pos.y(), Y)
            self._press_hit = hit or self.world_of(f)
            self.fixture_selected.emit(f.name)
            self.setCursor(Qt.ClosedHandCursor)
            self.update()

    def mouseMoveEvent(self, e) -> None:  # noqa: N802
        x, y = e.position().x(), e.position().y()
        dx, dy = x - self._press[0], y - self._press[1]
        if self._orbit:
            self.yaw -= dx * 0.008
            self.pitch = max(math.radians(-5),
                             min(math.radians(88),
                                 self.pitch + dy * 0.006))
            self._press = (x, y)
            self._dist_auto = False
            if self.view_kind != "free":
                self.view_kind = "free"
                self._update_view_buttons()
                self.view_changed.emit("free")
            self.update()
            return
        if self._pan:
            s = self.dist / max(200.0, self._focal())
            cp, sp = math.cos(self.pitch), math.sin(self.pitch)
            cy, sy = math.cos(self.yaw), math.sin(self.yaw)
            self.target[0] -= (-sy * dx - cy * sp * dy) * s * 0.9
            self.target[2] -= (cy * dx - sy * sp * dy) * s * 0.9
            self._press = (x, y)
            self._dist_auto = False
            self.update()
            return
        eng = self.showctl.engine
        if self._drag_aim:
            sf = (eng.fixture_by_name(self.selected)
                  if self.selected else None)
            if sf is not None:
                hit = self._pick_plane(x, y, self._aim_plane)
                if hit is not None:
                    X0, Y0, Z0 = self.world_of(sf)
                    dxw, dzw = hit[0] - X0, hit[2] - Z0
                    rad = math.hypot(dxw, dzw)
                    r = self.room()
                    max_r = max(1.0, min(r["w"], r["d"]) * 0.42)
                    if rad < 0.03:
                        pan, tilt = 0.5, 0.0
                    else:
                        tilt = max(0.0, min(1.0, rad / max_r))
                        pan = (math.atan2(dzw, dxw) /
                               (2.0 * math.pi) + 0.5) % 1.0
                    if self._snap:
                        pan = round(pan * 24.0) / 24.0
                        tilt = round(tilt * 24.0) / 24.0
                    eng.set_fixture(sf.name, pan=pan, tilt=tilt)
                    eng.move_mode = "none"
                    self.update()
            return
        if self._drag_axis is not None and self._axis_drag is not None:
            sf = (eng.fixture_by_name(self.selected)
                  if self.selected else None)
            ad = self._axis_drag
            if sf is not None:
                fwd = ((x - ad["sx"]) * ad["ux"]
                       + (y - ad["sy"]) * ad["uy"])
                delta = fwd / max(0.5, ad["ppm"])
                nx, ny, nz = ad["start"]
                r = self.room()
                if ad["axis"] == "x":
                    nx += delta
                elif ad["axis"] == "y":
                    ny += delta
                else:
                    nz += delta
                if self._snap:
                    nx = round(nx / SNAP) * SNAP
                    ny = round(ny / SNAP) * SNAP
                    nz = round(nz / SNAP) * SNAP
                nx = max(-r["w"] / 2, min(r["w"] / 2, nx))
                ny = max(0.0, min(r["h"], ny))
                nz = max(-r["d"] / 2, min(r["d"] / 2, nz))
                self._set_norm(sf, nx, ny, nz)
                self.update()
            return
        if self._drag is None:
            hover = self._fixture_at(e.position())
            self._hover = hover.name if hover else None
            self.setCursor(Qt.PointingHandCursor if hover else Qt.ArrowCursor)
            self.update()
            return

        f = self._drag
        # В видах «спереди» и «сверху» пол стоит ребром — тащим прибор
        # в плоскости экрана, иначе объект прыгает на десятки метров.
        if self._drag_view in ("front", "top") \
                and not (e.modifiers() & Qt.ShiftModifier):
            X0, Y0, Z0 = self._drag_start_world
            pr0 = self.project(X0, Y0, Z0)
            depth = pr0[2] if pr0 and pr0[2] > 0.1 else max(1.0, self.dist)
            ppm = max(1.0, self._focal() / max(1.0, depth))
            ddx = x - self._drag_start[0]
            ddy = y - self._drag_start[1]
            r = self.room()
            if self._drag_view == "front":
                nx = X0 + ddx / ppm
                ny = Y0 - ddy / ppm
                nz = Z0
                if self._snap:
                    nx = round(nx / SNAP) * SNAP
                    ny = round(ny / SNAP) * SNAP
            else:  # top: экранный X -> мир X, экранный Y (вниз) -> мир Z
                nx = X0 + ddx / ppm
                nz = Z0 + ddy / ppm
                ny = Y0
                if self._snap:
                    nx = round(nx / SNAP) * SNAP
                    nz = round(nz / SNAP) * SNAP
            nx = max(-r["w"] / 2, min(r["w"] / 2, nx))
            ny = max(0.0, min(r["h"], ny))
            nz = max(-r["d"] / 2, min(r["d"] / 2, nz))
            self._set_norm(f, nx, ny, nz)
            self.update()
            return

        if e.modifiers() & Qt.ShiftModifier:
            # высота
            X, Y, Z = self.world_of(f)
            pr = self.project(X, Y, Z)
            base = self.project(X, 0, Z)
            ppm = abs(pr[1] - base[1]) / max(0.2, Y) if pr and base and Y > 0.1 \
                else self._focal() / max(1.0, pr[2] if pr else 10)
            newY = Y - dy / max(4.0, ppm)
            newY = max(0.0, min(self.room()["h"], newY))
            if self._snap:
                newY = round(newY / SNAP) * SNAP
            self._set_norm(f, X, newY, Z)
            self._press = (x, y)
            self.update()
            return

        hit = self._pick_plane(x, y, self._press_hit[1])
        if hit is None:
            return
        dX = hit[0] - self._press_hit[0]
        dZ = hit[2] - self._press_hit[2]
        X0, Y0, Z0 = self.world_of(f)
        nx, nz = X0 + dX, Z0 + dZ
        if self._snap:
            nx = round(nx / SNAP) * SNAP
            nz = round(nz / SNAP) * SNAP
        r = self.room()
        nx = max(-r["w"] / 2, min(r["w"] / 2, nx))
        nz = max(-r["d"] / 2, min(r["d"] / 2, nz))
        self._set_norm(f, nx, Y0, nz)
        self._press_hit = (hit[0], self._press_hit[1], hit[2])
        self.update()

    def mouseReleaseEvent(self, e) -> None:  # noqa: N802
        was_pos = self._drag is not None or self._drag_axis is not None
        was_aim = bool(self._drag_aim)
        self._orbit = False
        self._pan = False
        self._drag = None
        self._drag_axis = None
        self._axis_drag = None
        self._drag_aim = False
        self.setCursor(Qt.ArrowCursor)
        if was_pos:
            try:
                self.showctl.save_positions()
            except Exception:  # noqa: BLE001
                pass
            try:
                self.fixtures_moved.emit()
            except Exception:  # noqa: BLE001
                pass
        elif was_aim:
            try:
                self.fixture_aimed.emit()
            except Exception:  # noqa: BLE001
                pass

    def wheelEvent(self, e) -> None:  # noqa: N802
        self._dist_auto = False
        step = 0.9 if e.angleDelta().y() > 0 else 1.1
        self.dist = max(4.0, min(80.0, self.dist * step))
        self.update()

    def mouseDoubleClickEvent(self, e) -> None:  # noqa: N802
        if self._fixture_at(e.position()) is None:
            self.reset_camera()
