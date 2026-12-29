"""Анимированные индикаторы занятости (спиннер, прогресс, прошедшее время).

Используются в главном окне, окне Director и окнах Обзор/Модели/Коллекции,
чтобы любая долгая операция была видна и не выглядела как зависание.
"""
from __future__ import annotations

import time

from PySide6.QtCore import QRectF, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QPainter, QPen
from PySide6.QtWidgets import (
    QFrame, QHBoxLayout, QLabel, QProgressBar, QPushButton, QSizePolicy, QWidget,
)

from .theme import ACCENT, BORDER, DANGER, DIM, OK, PANEL_ALT, TEXT, WARN

_KEEP = object()


class Spinner(QWidget):
    """Вращающаяся дуга — видна, даже когда прогресс неизвестен."""

    def __init__(self, parent=None, size: int = 16, color: str = ACCENT):
        super().__init__(parent)
        self._size = int(size)
        self._color = QColor(color)
        self._angle = 0
        self.setFixedSize(self._size, self._size)
        self._timer = QTimer(self)
        self._timer.setInterval(70)
        self._timer.timeout.connect(self._tick)
        self.hide()

    def start(self) -> None:
        if not self._timer.isActive():
            self._timer.start()
        self.show()

    def stop(self) -> None:
        self._timer.stop()

    def set_color(self, color: str) -> None:
        self._color = QColor(color)
        self.update()

    def _tick(self) -> None:
        self._angle = (self._angle + 30) % 360
        self.update()

    def paintEvent(self, e):  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, True)
        pen = QPen(self._color, max(1.8, self._size * 0.14))
        pen.setCapStyle(Qt.RoundCap)
        p.setPen(pen)
        m = self._size * 0.16
        rect = QRectF(m, m, self._size - 2 * m, self._size - 2 * m)
        p.drawArc(rect, int(-self._angle * 16), int(-115 * 16))


class ActivityBar(QFrame):
    """Панель активной операции: спиннер + текст + полоса/проценты + время.

    Поддерживает несколько параллельных операций (ключи): показывается
    последняя начатая, после её завершения — предыдущая активная.
    """

    cancel_clicked = Signal()

    def __init__(self, parent=None, cancellable: bool = False):
        super().__init__(parent)
        self.setObjectName("ActivityBar")
        self.setAttribute(Qt.WA_StyledBackground, True)
        self.setStyleSheet(
            f"QFrame#ActivityBar {{ background: {PANEL_ALT}; "
            f"border: 1px solid {BORDER}; border-radius: 5px; }}")
        self._ops: dict[str, dict] = {}
        self._order: list[str] = []
        self._cancellable_default = bool(cancellable)
        self._last_ok = True

        lay = QHBoxLayout(self)
        lay.setContentsMargins(10, 5, 10, 5)
        lay.setSpacing(8)
        self.spinner = Spinner(self, 16)
        lay.addWidget(self.spinner)
        self.lbl_text = QLabel("")
        self.lbl_text.setStyleSheet(f"color: {TEXT};")
        self.lbl_text.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
        self.lbl_text.setMinimumWidth(80)
        lay.addWidget(self.lbl_text, 1)
        self.bar = QProgressBar()
        self.bar.setFixedHeight(8)
        self.bar.setTextVisible(False)
        self.bar.setFixedWidth(160)
        self.bar.setRange(0, 100)
        self.bar.setValue(0)
        lay.addWidget(self.bar)
        self.lbl_pct = QLabel("")
        self.lbl_pct.setStyleSheet(f"color: {ACCENT}; font-weight: 700;")
        self.lbl_pct.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        self.lbl_pct.setFixedWidth(52)
        lay.addWidget(self.lbl_pct)
        self.lbl_time = QLabel("")
        self.lbl_time.setStyleSheet(f"color: {DIM};")
        self.lbl_time.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        self.lbl_time.setFixedWidth(44)
        lay.addWidget(self.lbl_time)
        self.btn_cancel = QPushButton("Отмена")
        self.btn_cancel.setFixedHeight(22)
        self.btn_cancel.setVisible(bool(cancellable))
        self.btn_cancel.clicked.connect(self._on_cancel)
        lay.addWidget(self.btn_cancel)

        self._tick_timer = QTimer(self)
        self._tick_timer.setInterval(200)
        self._tick_timer.timeout.connect(self._on_tick)
        self._final_timer = QTimer(self)
        self._final_timer.setSingleShot(True)
        self._final_timer.timeout.connect(self._hide_if_idle)
        self.hide()

    # --- управление операциями -------------------------------------------
    @staticmethod
    def _norm_pct(pct):
        if pct is None:
            return None
        try:
            val = float(pct)
        except (TypeError, ValueError):
            return None
        if val < 0:
            return None
        return max(0.0, min(100.0, val))

    def begin(self, key: str, text: str = "", pct=None,
              cancellable: bool | None = None) -> None:
        key = str(key or "default")
        self._final_timer.stop()
        if key in self._ops:
            self._order = [k for k in self._order if k != key]
        self._ops[key] = {
            "text": str(text or "Выполняется…"),
            "pct": self._norm_pct(pct),
            "start": time.monotonic(),
            "cancellable": (self._cancellable_default if cancellable is None
                            else bool(cancellable)),
            "cancelling": False,
        }
        self._order.append(key)
        self._activate_current()
        self.show()

    def update(self, key: str, text: str | None = None, pct=_KEEP) -> None:
        key = str(key or "default")
        op = self._ops.get(key)
        if op is None:
            self.begin(key, text or "", None if pct is _KEEP else pct)
            return
        if text is not None:
            op["text"] = str(text)
        if pct is not _KEEP:
            op["pct"] = self._norm_pct(pct)
        if key == self._current_key():
            self._render_current()

    def end(self, key: str, ok: bool = True, text: str = "",
            hide_after_ms: int = 2800) -> None:
        key = str(key or "default")
        if key not in self._ops:
            return
        self._ops.pop(key, None)
        self._order = [k for k in self._order if k != key]
        if self._ops:
            self._activate_current()
            return
        self._spinner_stop()
        self._show_final(bool(ok), text, hide_after_ms)

    def discard(self, key: str) -> None:
        """Тихо убрать операцию без финального сообщения."""
        key = str(key or "default")
        self._ops.pop(key, None)
        self._order = [k for k in self._order if k != key]
        if self._ops:
            self._activate_current()
        else:
            self._spinner_stop()
            self.hide()

    def clear(self) -> None:
        self._ops.clear()
        self._order.clear()
        self._tick_timer.stop()
        self._final_timer.stop()
        self.spinner.stop()
        self.hide()

    def active(self) -> bool:
        return bool(self._ops)

    # совместимость с простым API
    def start(self, text: str = "", pct=None, cancellable: bool | None = None):
        self.begin("default", text, pct, cancellable)

    def set_progress(self, text: str | None = None, pct=None):
        self.update("default", text, pct)

    def finish(self, ok: bool = True, text: str = "", hide_after_ms: int = 2800):
        self.end("default", ok, text, hide_after_ms)

    # --- отрисовка -------------------------------------------------------
    def _current_key(self) -> str | None:
        return self._order[-1] if self._order else None

    def _activate_current(self) -> None:
        self._final_timer.stop()
        self.spinner.set_color(ACCENT)
        self.spinner.start()
        if not self._tick_timer.isActive():
            self._tick_timer.start()
        self._render_current()

    def _spinner_stop(self) -> None:
        self._tick_timer.stop()
        self.spinner.stop()

    def _render_current(self) -> None:
        key = self._current_key()
        if key is None:
            return
        op = self._ops[key]
        self.spinner.show()
        self.lbl_text.setText(op["text"])
        self.lbl_text.setToolTip(op["text"])
        pct = op.get("pct")
        if pct is None:
            self.bar.setRange(0, 0)
            self.lbl_pct.setText("…")
        else:
            self.bar.setRange(0, 100)
            self.bar.setValue(int(round(pct)))
            self.lbl_pct.setText(f"{int(round(pct))}%")
        self.lbl_pct.setStyleSheet(f"color: {ACCENT}; font-weight: 700;")
        try:
            el = time.monotonic() - float(op.get("start") or time.monotonic())
        except (TypeError, ValueError):
            el = 0.0
        self.lbl_time.setText(f"{el:.0f} с" if el >= 1.0 else "")
        show_cancel = bool(op.get("cancellable"))
        self.btn_cancel.setVisible(show_cancel)
        cancelling = bool(op.get("cancelling"))
        self.btn_cancel.setEnabled(not cancelling)
        self.btn_cancel.setText("Остановка…" if cancelling else "Отмена")

    def _show_final(self, ok: bool, text: str, hide_after_ms: int) -> None:
        self._last_ok = bool(ok)
        self.spinner.show()
        self.spinner.set_color(OK if ok else WARN)
        self.lbl_text.setText(str(text or ("Готово" if ok else "Ошибка")))
        self.lbl_text.setToolTip(self.lbl_text.text())
        self.bar.setRange(0, 100)
        self.bar.setValue(100 if ok else 0)
        self.bar.setFormat("")
        self.lbl_pct.setText("✓" if ok else "!")
        self.lbl_pct.setStyleSheet(
            f"color: {OK if ok else WARN}; font-weight: 700;")
        self.lbl_time.setText("")
        self.btn_cancel.setVisible(False)
        self.show()
        ms = int(hide_after_ms) if hide_after_ms else 0
        if not ms:
            ms = 2800 if ok else 7000
        self._final_timer.start(max(500, ms))

    def _on_tick(self) -> None:
        if not self._ops:
            self._tick_timer.stop()
            return
        self._render_current()

    def _on_cancel(self) -> None:
        if not self.btn_cancel.isEnabled():
            return
        key = self._current_key()
        if key is None:
            return
        op = self._ops.get(key)
        if op is not None:
            op["cancelling"] = True
            if str(key) == "task":
                # сигнал уходит в TaskRunner; текст обновится при завершении
                pass
        self.btn_cancel.setEnabled(False)
        self.btn_cancel.setText("Остановка…")
        self.cancel_clicked.emit()

    def _hide_if_idle(self) -> None:
        if not self._ops:
            self.hide()
