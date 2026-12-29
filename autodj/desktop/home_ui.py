"""Новый удобный интерфейс autodj: Обзор, Музыка, Коллекции, Модели.

Страницы самодостаточны и общаются с MainWindow через небольшой набор
методов-контроллера (`_ui_*`) и объект `tasks` (TaskRunner). Тяжёлые задачи
(скан, обогащение, коллекции, скачивание моделей) всегда идут в фоне.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

from PySide6.QtCore import QObject, Qt, QTimer, QUrl, Signal
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (
    QButtonGroup, QCheckBox, QComboBox, QFileDialog, QFrame, QGridLayout,
    QHBoxLayout, QLabel, QLineEdit, QMessageBox, QPlainTextEdit,
    QProgressBar, QPushButton, QRadioButton, QScrollArea, QSizePolicy,
    QSpinBox, QVBoxLayout, QWidget,
)

from .activity import ActivityBar, Spinner

ROOT = Path(__file__).resolve().parents[2]


# ---------------------------------------------------------------------------
# Фоновые задачи + панель прогресса
# ---------------------------------------------------------------------------


class TaskRunner(QObject):
    progress = Signal(str, str, float)
    finished = Signal(str, bool, str, object)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._lock = threading.Lock()
        self._active: str | None = None
        self._cancel: threading.Event | None = None
        self._title = ""

    @property
    def active(self) -> str | None:
        with self._lock:
            return self._active

    def run(self, task_id: str, title: str, fn, cancellable: bool = True
            ) -> bool:
        with self._lock:
            if self._active is not None:
                return False
            ev = threading.Event()
            self._active = task_id
            self._cancel = ev
            self._title = title

        def _cb(detail: str = "", pct: float = -1.0):
            self.progress.emit(task_id, str(detail), float(pct))

        def _finish(ok: bool, msg: str, res):
            with self._lock:
                if self._active == task_id:
                    self._active = None
                    self._cancel = None
            self.finished.emit(task_id, bool(ok), str(msg), res)

        def _work():
            try:
                res = fn(_cb, ev)
                _finish(True, "", res)
            except Exception as e:  # noqa: BLE001
                msg = str(e) or type(e).__name__
                if type(e).__name__ == "TaskCancelled" or "отмен" in msg.lower():
                    _finish(False, "Отменено", None)
                else:
                    _finish(False, msg, None)

        threading.Thread(target=_work, name=f"task-{task_id}",
                         daemon=True).start()
        return True

    def cancel(self) -> None:
        with self._lock:
            ev = self._cancel
        if ev is not None:
            ev.set()


class TaskStrip(QFrame):
    cancel_clicked = Signal()
    dismiss_clicked = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("TaskStrip")
        self.setAttribute(Qt.WA_StyledBackground, True)
        lay = QHBoxLayout(self)
        lay.setContentsMargins(12, 8, 12, 8)
        lay.setSpacing(10)
        self.spinner = Spinner(self, 16)
        lay.addWidget(self.spinner)
        self.lbl_title = QLabel("")
        self.lbl_title.setObjectName("TaskTitle")
        self.lbl_title.setMinimumWidth(150)
        lay.addWidget(self.lbl_title)
        self.bar = QProgressBar()
        self.bar.setFixedHeight(10)
        self.bar.setTextVisible(False)
        self.bar.setRange(0, 100)
        self.bar.setValue(0)
        lay.addWidget(self.bar, 2)
        self.lbl_pct = QLabel("")
        self.lbl_pct.setMinimumWidth(44)
        self.lbl_pct.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        lay.addWidget(self.lbl_pct)
        self.lbl_detail = QLabel("")
        self.lbl_detail.setObjectName("Muted")
        self.lbl_detail.setSizePolicy(QSizePolicy.Expanding,
                                      QSizePolicy.Preferred)
        lay.addWidget(self.lbl_detail, 3)
        self.lbl_time = QLabel("")
        self.lbl_time.setObjectName("Muted")
        self.lbl_time.setMinimumWidth(38)
        self.lbl_time.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        lay.addWidget(self.lbl_time)
        self.btn_cancel = QPushButton("Отмена")
        self.btn_cancel.setObjectName("SecondaryBtn")
        self.btn_cancel.clicked.connect(self.cancel_clicked.emit)
        self.btn_close = QPushButton("×")
        self.btn_close.setObjectName("GhostBtn")
        self.btn_close.setFixedWidth(30)
        self.btn_close.clicked.connect(self.dismiss_clicked.emit)
        lay.addWidget(self.btn_cancel)
        lay.addWidget(self.btn_close)
        self._hide_timer = QTimer(self)
        self._hide_timer.setSingleShot(True)
        self._hide_timer.timeout.connect(self._auto_hide)
        self._tick_timer = QTimer(self)
        self._tick_timer.setInterval(250)
        self._tick_timer.timeout.connect(self._on_tick)
        self._started = 0.0
        self._auto_hide_ok = False
        self.hide()

    def start(self, title: str, detail: str = "", cancellable: bool = True):
        self._hide_timer.stop()
        self._auto_hide_ok = False
        self._started = time.monotonic()
        self.lbl_title.setText(str(title or "Задача"))
        self.lbl_detail.setText(str(detail or "Подготовка…"))
        self.lbl_detail.setToolTip(self.lbl_detail.text())
        self.bar.setRange(0, 0)  # бегущая полоса
        self.lbl_pct.setText("…")
        self.lbl_pct.setStyleSheet("color:#3B82F6; font-weight:700;")
        self.lbl_time.setText("")
        self.spinner.set_color("#3B82F6")
        self.spinner.start()
        self._tick_timer.start()
        self.lbl_title.setStyleSheet("")
        self.btn_cancel.setVisible(bool(cancellable))
        self.btn_cancel.setEnabled(True)
        self.btn_cancel.setText("Отмена")
        self.btn_close.setVisible(False)
        self.show()

    def update_progress(self, detail: str, pct: float = -1.0):
        if detail:
            self.lbl_detail.setText(detail)
            self.lbl_detail.setToolTip(str(detail))
        if pct is None or pct < 0:
            self.bar.setRange(0, 0)
            if self.spinner.isHidden():
                self.spinner.start()
            self.lbl_pct.setText("…")
        else:
            self.bar.setRange(0, 100)
            val = max(0, min(100, int(round(pct))))
            self.bar.setValue(val)
            self.lbl_pct.setText(f"{val}%")

    def _on_tick(self):
        try:
            el = time.monotonic() - self._started
        except Exception:  # noqa: BLE001
            el = 0.0
        self.lbl_time.setText(f"{el:.0f} с" if el >= 1.0 else "")

    def finish(self, ok: bool, msg: str = "", title: str = ""):
        self._hide_timer.stop()
        self._tick_timer.stop()
        self.spinner.stop()
        self.spinner.set_color("#22C55E" if ok else "#F59E0B")
        self.spinner.show()
        if ok:
            self.lbl_title.setText(title or "Готово")
            self.bar.setRange(0, 100)
            self.bar.setValue(100)
            self.lbl_pct.setText("✓")
            self.lbl_pct.setStyleSheet("color:#22C55E; font-weight:700;")
            self.lbl_detail.setText(str(msg or ""))
            self.lbl_detail.setToolTip(str(msg or ""))
            self._auto_hide_ok = True
            self.btn_cancel.hide()
            self.btn_close.show()
            self.show()
            self._hide_timer.start(9000)
        else:
            cancelled = "отмен" in str(msg).lower()
            self.lbl_title.setText(title or ("Отменено" if cancelled else "Ошибка"))
            self.lbl_detail.setText(str(msg or ""))
            self.lbl_detail.setToolTip(str(msg or ""))
            self.bar.setRange(0, 100)
            self.bar.setValue(0 if not cancelled else self.bar.value())
            self.lbl_pct.setText("—" if cancelled else "!")
            self.lbl_pct.setStyleSheet("color:#F59E0B; font-weight:700;")
            self.lbl_time.setText("")
            self.btn_cancel.hide()
            self.btn_close.show()
            self._auto_hide_ok = False
            self.show()

    def _auto_hide(self):
        if self._auto_hide_ok:
            self.hide()

    def dismiss(self):
        self._hide_timer.stop()
        self._tick_timer.stop()
        self.spinner.stop()
        self.hide()

    def cancel_button_clicked(self):
        self.btn_cancel.setEnabled(False)
        self.btn_cancel.setText("Отмена…")
        self.lbl_detail.setText("Останавливаю…")


# ---------------------------------------------------------------------------
# Мелкие UI-хелперы
# ---------------------------------------------------------------------------


def _muted(text: str = "", wrap: bool = False) -> QLabel:
    lab = QLabel(text)
    lab.setObjectName("Muted")
    if wrap:
        lab.setWordWrap(True)
    return lab


def make_card(title: str = "", subtitle: str = "") -> tuple[QFrame, QVBoxLayout]:
    card = QFrame()
    card.setObjectName("Card")
    card.setAttribute(Qt.WA_StyledBackground, True)
    lay = QVBoxLayout(card)
    lay.setContentsMargins(16, 14, 16, 14)
    lay.setSpacing(9)
    if title:
        t = QLabel(title)
        t.setObjectName("CardTitle")
        lay.addWidget(t)
    if subtitle:
        s = QLabel(subtitle)
        s.setObjectName("Muted")
        s.setWordWrap(True)
        lay.addWidget(s)
    return card, lay


def _btn(text: str, kind: str = "SecondaryBtn") -> QPushButton:
    b = QPushButton(text)
    b.setObjectName(kind)
    b.setCursor(Qt.PointingHandCursor)
    return b


def _stat(value: str, label: str) -> tuple[QWidget, QLabel]:
    w = QWidget()
    v = QVBoxLayout(w)
    v.setContentsMargins(0, 0, 0, 0)
    v.setSpacing(0)
    val = QLabel(str(value))
    val.setObjectName("BigValue")
    cap = QLabel(label)
    cap.setObjectName("Muted")
    v.addWidget(val)
    v.addWidget(cap)
    return w, val


def _hardware_text() -> str:
    """Короткая строка о железе (кэшируется)."""
    global _HW_CACHE
    try:
        if _HW_CACHE is not None:
            return _HW_CACHE
    except NameError:
        _HW_CACHE = None
    parts: list[str] = []
    try:
        flags = (getattr(subprocess, "CREATE_NO_WINDOW", 0)
                 if os.name == "nt" else 0)
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=3, creationflags=flags)
        line = (out.stdout or "").strip().splitlines()[0]
        vals = [x.strip() for x in line.split(",")]
        if len(vals) >= 2 and vals[1].replace(".", "").isdigit():
            mb = float(vals[1])
            parts.append(f"GPU: {vals[0]} · {mb / 1024:.0f} ГБ VRAM")
        elif vals:
            parts.append(f"GPU: {vals[0]}")
    except Exception:  # noqa: BLE001
        pass
    try:
        if os.name == "nt":
            import ctypes

            class MS(ctypes.Structure):
                _fields_ = [("dwLength", ctypes.c_ulong),
                            ("dwMemoryLoad", ctypes.c_ulong),
                            ("ullTotalPhys", ctypes.c_ulonglong),
                            ("ullAvailPhys", ctypes.c_ulonglong),
                            ("ullTotalPageFile", ctypes.c_ulonglong),
                            ("ullAvailPageFile", ctypes.c_ulonglong),
                            ("ullTotalVirtual", ctypes.c_ulonglong),
                            ("ullAvailVirtual", ctypes.c_ulonglong),
                            ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
            ms = MS()
            ms.dwLength = ctypes.sizeof(MS)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(ms))
            parts.append(f"RAM: {ms.ullTotalPhys / 1e9:.0f} ГБ")
    except Exception:  # noqa: BLE001
        pass
    _HW_CACHE = " · ".join(parts) if parts else "Железо не определилось"
    return _HW_CACHE


def _open_folder(path: str | Path) -> None:
    try:
        p = Path(path)
        p.mkdir(parents=True, exist_ok=True)
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(p)))
    except Exception:  # noqa: BLE001
        pass


def _elide(text: str, n: int = 72) -> str:
    s = str(text or "")
    return s if len(s) <= n else "…" + s[-(n - 1):]


# ---------------------------------------------------------------------------
# Обзор (Home)
# ---------------------------------------------------------------------------


class ToolWindow(QWidget):
    """Отдельное окно-инструмент (Обзор / Модели / Коллекции), не страница."""

    def __init__(self, page_cls, controller, title: str,
                 size: tuple[int, int] = (1120, 760), parent=None):
        super().__init__(parent, Qt.Window)
        self.c = controller
        self.setWindowTitle(title)
        self.resize(int(size[0]), int(size[1]))
        self.setMinimumSize(900, 580)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)
        self.activity = ActivityBar(self, cancellable=True)
        try:
            self.activity.cancel_clicked.connect(controller._on_task_cancel)
        except Exception:  # noqa: BLE001
            pass
        wrap = QWidget()
        wl = QVBoxLayout(wrap)
        wl.setContentsMargins(18, 10, 18, 0)
        wl.setSpacing(0)
        wl.addWidget(self.activity)
        lay.addWidget(wrap)
        self.page = page_cls(controller)
        lay.addWidget(self.page, 1)

    def refresh(self):
        fn = getattr(self.page, "refresh", None)
        if callable(fn):
            fn()

    def set_busy(self, busy: bool):
        fn = getattr(self.page, "set_busy", None)
        if callable(fn):
            try:
                fn(bool(busy))
            except Exception:  # noqa: BLE001
                pass

    def begin_activity(self, title: str, detail: str = "",
                       pct=None, cancellable: bool = True):
        text = str(title or "Задача")
        if detail:
            text = f"{text}: {detail}"
        self.activity.begin("task", text, pct, cancellable=cancellable)
        self.set_busy(True)

    def update_activity(self, detail: str = "", pct=-1.0):
        pct_val = None if (pct is None or float(pct) < 0) else float(pct)
        self.activity.update("task", str(detail) if detail else None, pct_val)

    def finish_activity(self, ok: bool, text: str = ""):
        self.activity.end("task", ok, text)
        self.set_busy(False)

    def showEvent(self, e):  # noqa: N802
        super().showEvent(e)
        try:
            self.refresh()
        except Exception:  # noqa: BLE001
            pass


class HomePage(QWidget):
    def __init__(self, controller, parent=None):
        super().__init__(parent)
        self.c = controller
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)
        self.scroll = QScrollArea()
        self.scroll.setObjectName("PageScroll")
        self.scroll.setWidgetResizable(True)
        self.scroll.setFrameShape(QFrame.NoFrame)
        root.addWidget(self.scroll)

        self.body = QWidget()
        self.body.setObjectName("PageBody")
        self.body.setMinimumWidth(0)
        outer = QVBoxLayout(self.body)
        outer.setContentsMargins(22, 18, 22, 22)
        outer.setSpacing(14)
        self.scroll.setWidget(self.body)

        # --- приветственный баннер ---
        self.hero = QFrame()
        self.hero.setObjectName("Hero")
        self.hero.setAttribute(Qt.WA_StyledBackground, True)
        hl = QVBoxLayout(self.hero)
        hl.setContentsMargins(18, 16, 18, 16)
        hl.setSpacing(6)
        self.hero_title = QLabel("Добро пожаловать в autodj")
        self.hero_title.setObjectName("HeroTitle")
        self.hero_sub = QLabel("")
        self.hero_sub.setObjectName("HeroSub")
        self.hero_sub.setWordWrap(True)
        hl.addWidget(self.hero_title)
        hl.addWidget(self.hero_sub)
        row = QHBoxLayout()
        row.setSpacing(8)
        self.btn_hero_pick = _btn("Выбрать папку с музыкой", "PrimaryBtn")
        self.btn_hero_pick.clicked.connect(self.c._ui_choose_music_folder)
        self.btn_hero_dir = _btn("Открыть Директора", "SecondaryBtn")
        self.btn_hero_dir.clicked.connect(self.c._open_director_window)
        self.btn_hero_models = _btn("Модели", "GhostBtn")
        self.btn_hero_models.clicked.connect(lambda: self.c._ui_open_page("models"))
        row.addWidget(self.btn_hero_pick)
        row.addWidget(self.btn_hero_dir)
        row.addWidget(self.btn_hero_models)
        row.addStretch(1)
        hl.addLayout(row)
        outer.addWidget(self.hero)

        # --- сетка карточек ---
        self.grid_host = QWidget()
        self.grid = QGridLayout(self.grid_host)
        self.grid.setContentsMargins(0, 0, 0, 0)
        self.grid.setHorizontalSpacing(14)
        self.grid.setVerticalSpacing(14)
        outer.addWidget(self.grid_host)
        outer.addStretch(1)

        # карточка "Музыка"
        self.card_music, ml = make_card("Музыка")
        self.lbl_folder = QLabel("")
        self.lbl_folder.setObjectName("PathLabel")
        self.lbl_folder.setWordWrap(True)
        self.lbl_folder.setSizePolicy(QSizePolicy.Ignored,
                                      QSizePolicy.Preferred)
        ml.addWidget(self.lbl_folder)
        st_row = QHBoxLayout()
        st_row.setSpacing(20)
        w1, self.val_tracks = _stat("0", "треков")
        w2, self.val_vibes = _stat("0", "с вайбами")
        w3, self.val_hours = _stat("0 ч", "звучит")
        w4, self.val_folders = _stat("0", "папок")
        for w in (w1, w2, w3, w4):
            st_row.addWidget(w)
        st_row.addStretch(1)
        ml.addLayout(st_row)
        b = QGridLayout()
        b.setHorizontalSpacing(8)
        b.setVerticalSpacing(8)
        self.btn_pick = _btn("Выбрать папку…", "PrimaryBtn")
        self.btn_pick.clicked.connect(self.c._ui_choose_music_folder)
        self.btn_rescan = _btn("Пересканировать")
        self.btn_rescan.clicked.connect(self.c._ui_scan_current)
        self.btn_enrich = _btn("Дообогатить")
        self.btn_enrich.setToolTip("Посчитать звук/смысл/вайбы для новых треков")
        self.btn_enrich.clicked.connect(self.c._ui_enrich_library)
        self.btn_music_open = _btn("Открыть музыку →", "GhostBtn")
        self.btn_music_open.clicked.connect(lambda: self.c._ui_open_page("music"))
        b.addWidget(self.btn_pick, 0, 0)
        b.addWidget(self.btn_rescan, 0, 1)
        b.addWidget(self.btn_enrich, 1, 0)
        b.addWidget(self.btn_music_open, 1, 1)
        b.setColumnStretch(0, 1)
        b.setColumnStretch(1, 1)
        ml.addLayout(b)

        # карточка "Директор"
        self.card_dir, dl = make_card(
            "Директор вечера",
            "Опишите вечер — 9B соберёт фазы, учтёт время, энергию, смысл песен и вайбы.")
        self.lbl_dir_status = QLabel("Проверяю…")
        self.lbl_dir_status.setObjectName("StatusOk")
        dl.addWidget(self.lbl_dir_status)
        self.ed_desc = QLineEdit()
        self.ed_desc.setPlaceholderText(
            "Например: новогодний корпоратив в офисе, 22:00–02:00, хиты и диско")
        self.ed_desc.returnPressed.connect(self._start_quick)
        dl.addWidget(self.ed_desc)
        row2 = QHBoxLayout()
        row2.setSpacing(8)
        self.cb_template = QComboBox()
        self.cb_template.addItem("По описанию — 9B выберет", "")
        try:
            from ..set_templates import template_list

            for key, name, desc in template_list():
                self.cb_template.addItem(name, key)
                self.cb_template.setItemData(
                    self.cb_template.count() - 1, desc, Qt.ToolTipRole)
        except Exception:  # noqa: BLE001
            pass
        row2.addWidget(self.cb_template, 1)
        row2.addWidget(QLabel("Треков"))
        self.sp_n = QSpinBox()
        self.sp_n.setRange(2, 40)
        self.sp_n.setValue(14)
        row2.addWidget(self.sp_n)
        dl.addLayout(row2)
        row3 = QHBoxLayout()
        row3.setSpacing(8)
        self.btn_dir_start = _btn("▶ Запустить в Директоре", "PrimaryBtn")
        self.btn_dir_start.clicked.connect(self._start_quick)
        self.btn_dir_open = _btn("Открыть окно Директора")
        self.btn_dir_open.clicked.connect(self.c._open_director_window)
        row3.addWidget(self.btn_dir_start)
        row3.addWidget(self.btn_dir_open)
        row3.addStretch(1)
        dl.addLayout(row3)

        # карточка "Модели"
        self.card_models, mol = make_card("Модели и компоненты")
        self.lbl_models = QLabel("Проверяю…")
        self.lbl_models.setObjectName("Muted")
        self.lbl_models.setWordWrap(True)
        mol.addWidget(self.lbl_models)
        self.models_mini = QVBoxLayout()
        self.models_mini.setSpacing(4)
        mol.addLayout(self.models_mini)
        mb = QHBoxLayout()
        mb.setSpacing(8)
        self.btn_models_open = _btn("Открыть модели →", "GhostBtn")
        self.btn_models_open.clicked.connect(lambda: self.c._ui_open_page("models"))
        self.btn_models_dl = _btn("Скачать недостающие", "PrimaryBtn")
        self.btn_models_dl.clicked.connect(self.c._ui_download_missing_models)
        mb.addWidget(self.btn_models_dl)
        mb.addStretch(1)
        mb.addWidget(self.btn_models_open)
        mol.addLayout(mb)

        # карточка "Вайбы библиотеки"
        self.card_vibes, vl = make_card(
            "Вайбы библиотеки",
            "Как приложение понимает настроение и стиль вашей музыки.")
        self.vibes_grid = QGridLayout()
        self.vibes_grid.setHorizontalSpacing(18)
        self.vibes_grid.setVerticalSpacing(6)
        self.vibes_grid.setColumnStretch(0, 1)
        self.vibes_grid.setColumnStretch(1, 1)
        vl.addLayout(self.vibes_grid)

        # карточка "Быстрые действия"
        self.card_quick, ql = make_card("Быстрые действия")
        qg = QGridLayout()
        qg.setHorizontalSpacing(8)
        qg.setVerticalSpacing(8)
        acts = [
            ("🎛 Директор", self.c._open_director_window),
            ("▶ Плеер / деки", lambda: self.c._ui_open_page("player")),
            ("🗂 Авто-коллекции", lambda: self.c._ui_open_page("collections")),
            ("⬇ Авто-библиотека", self.c._open_autolib_dialog),
            ("⚙ Настройки звука", self.c._settings),
            ("🎚 Собрать сет", lambda: self.c._plan(8)),
        ]
        for i, (txt, fn) in enumerate(acts):
            bt = _btn(txt, "SecondaryBtn")
            bt.clicked.connect(fn)
            qg.addWidget(bt, i // 2, i % 2)
        ql.addLayout(qg)

        self.cards = [self.card_music, self.card_dir, self.card_models,
                      self.card_vibes, self.card_quick]
        for w in self.cards:
            w.setMinimumWidth(0)
            w.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
        self.grid_host.setMinimumWidth(0)
        self.grid_host.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
        self._cols = 0
        self._reflow(1400)

    # --- адаптивная раскладка ---
    def resizeEvent(self, e):  # noqa: N802
        super().resizeEvent(e)
        self._reflow(max(0, self.width()))

    def _reflow(self, width: int):
        cols = 2 if width >= 1180 else 1
        if cols == self._cols:
            return
        self._cols = cols
        while self.grid.count():
            it = self.grid.takeAt(0)
            if it.widget():
                it.widget().setParent(None)
        order = [self.card_music, self.card_dir, self.card_models,
                 self.card_vibes, self.card_quick]
        for i, w in enumerate(order):
            w.setParent(self.grid_host)
            self.grid.addWidget(w, i // cols, i % cols)
        for c in range(2):
            self.grid.setColumnStretch(c, 1 if c < cols else 0)

    def _start_quick(self):
        desc = self.ed_desc.text().strip()
        key = str(self.cb_template.currentData() or "")
        if not desc and not key:
            self.ed_desc.setFocus()
            self.ed_desc.setPlaceholderText(
                "Опишите вечер или выберите шаблон — затем нажмите «Запустить»")
            return
        n = int(self.sp_n.value())
        self.c._ui_open_director_quick(key, desc, n)

    def refresh(self):
        from .. import models_manager, workspace
        from ..roles import ROLE_LABELS  # noqa: F401

        cfg = getattr(self.c, "cfg", {}) or {}
        try:
            st = workspace.library_stats(getattr(self.c, "db_path", None)
                                         or self.c.APP_DB_REF(), cfg)
        except Exception:  # noqa: BLE001
            st = {"total": 0, "with_vibes": 0, "hours": 0.0, "folders": 0,
                  "music_dir": "", "music_dir_exists": False,
                  "vibes": [], "roles": []}
        has_tracks = int(st.get("total") or 0) > 0
        self.val_tracks.setText(str(st.get("total", 0)))
        self.val_vibes.setText(str(st.get("with_vibes", 0)))
        h = float(st.get("hours") or 0.0)
        self.val_hours.setText(f"{h:.1f} ч")
        self.val_folders.setText(str(st.get("folders", 0)))
        mdir = str(st.get("music_dir") or "")
        self.lbl_folder.setText(_elide(mdir, 86) if mdir else "папка не выбрана")
        self.lbl_folder.setToolTip(mdir)

        # герой-баннер
        if has_tracks:
            self.hero_title.setText("Вечер готов к запуску")
            self.hero_sub.setText(
                f"В библиотеке {st.get('total', 0)} треков · "
                f"{st.get('with_vibes', 0)} с вайбами · "
                f"{h:.1f} ч музыки. Опишите вечер ниже — Директор соберёт план.")
            self.btn_hero_pick.setText("Сменить папку…")
        else:
            self.hero_title.setText("Начнём: выберите папку с музыкой")
            self.hero_sub.setText(
                "autodj сам просканирует папку, посчитает BPM/сетку/ключ, "
                "звук и вайбы. Модели можно скачать прямо из раздела «Модели».")
            self.btn_hero_pick.setText("Выбрать папку с музыкой")
        self.btn_rescan.setEnabled(bool(mdir))
        self.btn_enrich.setEnabled(has_tracks)

        # директор / модели
        try:
            comps = models_manager.component_status()
        except Exception:  # noqa: BLE001
            comps = []
        by_id = {x["id"]: x for x in comps}
        runtime_ok = bool((by_id.get("llama_runtime") or {}).get("installed"))
        model_ok = bool((by_id.get("director_9b") or {}).get("installed"))
        bge_ok = bool((by_id.get("bge_m3") or {}).get("installed"))
        warm_ok = bool(getattr(self.c, "_director_warm_done", False)
                       and getattr(self.c, "_director_warm_ok", False))
        if runtime_ok and model_ok:
            if warm_ok:
                self.lbl_dir_status.setText("● 9B загружена и готова к работе")
            else:
                self.lbl_dir_status.setText("● 9B готова к запуску (загрузится при открытии)")
            self.lbl_dir_status.setObjectName("StatusOk")
        else:
            self.lbl_dir_status.setText(
                "● 9B не установлена — откройте «Модели» и скачайте")
            self.lbl_dir_status.setObjectName("StatusWarn")
        self.lbl_dir_status.style().unpolish(self.lbl_dir_status)
        self.lbl_dir_status.style().polish(self.lbl_dir_status)

        req = [c for c in comps if c.get("required")]
        ok_n = sum(1 for c in req if c.get("installed"))
        missing = [c for c in req if not c.get("installed")]
        missing_dl = [c for c in missing if c.get("downloadable")]
        if not missing:
            self.lbl_models.setText(
                f"Обязательные компоненты готовы ({ok_n}/{len(req)}). "
                "Локальный 9B, смысловой поиск и вайбы работают без интернета.")
        else:
            names = ", ".join(c["title"].split(" — ")[0] for c in missing)
            self.lbl_models.setText(
                f"Не хватает ({len(missing)}): {names}. "
                f"Можно скачать прямо сейчас (~{sum(c.get('size_mb', 0) for c in missing_dl) / 1024:.1f} ГБ).")
        self.btn_models_dl.setVisible(bool(missing_dl))
        # мини-список обязательных
        while self.models_mini.count():
            it = self.models_mini.takeAt(0)
            if it.widget():
                it.widget().deleteLater()
        for c in req:
            row = QLabel(
                ("✓ " if c.get("installed") else "○ ") + c["title"] +
                ("" if c.get("installed") else "  — не установлено"))
            row.setObjectName("Muted" if c.get("installed") else "StatusWarn")
            self.models_mini.addWidget(row)

        # вайбы
        while self.vibes_grid.count():
            it = self.vibes_grid.takeAt(0)
            if it.widget():
                it.widget().deleteLater()
        vibes = st.get("vibes") or []
        if not vibes:
            self.vibes_grid.addWidget(_muted(
                "Пока нет вайб-оценок — выберите папку и запустите скан."), 0, 0)
        for i, (name, cnt) in enumerate(vibes[:8]):
            nm = name if len(name) <= 22 else name[:21] + "…"
            lab = QLabel(f"{nm}  ·  {cnt}")
            lab.setObjectName("Chip")
            lab.setWordWrap(True)
            lab.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
            self.vibes_grid.addWidget(lab, i // 2, i % 2)

        self._reflow(max(0, self.width()))
        if getattr(self, "_busy", False):
            for b in (self.btn_hero_pick, self.btn_hero_dir,
                      self.btn_hero_models, self.btn_pick, self.btn_rescan,
                      self.btn_enrich, self.btn_music_open, self.btn_dir_start,
                      self.btn_dir_open, self.btn_models_open,
                      self.btn_models_dl):
                try:
                    b.setEnabled(False)
                except Exception:  # noqa: BLE001
                    pass

    def set_busy(self, busy: bool) -> None:
        self._busy = bool(busy)
        for b in (self.btn_hero_pick, self.btn_hero_dir, self.btn_hero_models,
                  self.btn_pick, self.btn_rescan, self.btn_enrich,
                  self.btn_music_open, self.btn_dir_start, self.btn_dir_open,
                  self.btn_models_open, self.btn_models_dl):
            try:
                b.setEnabled(not self._busy)
            except Exception:  # noqa: BLE001
                pass
        if not self._busy:
            try:
                self.refresh()
            except Exception:  # noqa: BLE001
                pass


# ---------------------------------------------------------------------------
# Музыка
# ---------------------------------------------------------------------------


class MusicPage(QWidget):
    def __init__(self, controller, libpanel: QWidget, parent=None):
        super().__init__(parent)
        self.c = controller
        self.libpanel = libpanel
        lay = QVBoxLayout(self)
        lay.setContentsMargins(22, 14, 22, 16)
        lay.setSpacing(10)
        card, cl = make_card()
        top = QHBoxLayout()
        top.setSpacing(10)
        self.lbl_folder = QLabel("")
        self.lbl_folder.setObjectName("PathLabel")
        self.lbl_folder.setWordWrap(True)
        self.lbl_folder.setSizePolicy(QSizePolicy.Ignored,
                                      QSizePolicy.Preferred)
        top.addWidget(self.lbl_folder, 1)
        self.btn_pick = _btn("Выбрать папку…", "PrimaryBtn")
        self.btn_pick.clicked.connect(self.c._ui_choose_music_folder)
        top.addWidget(self.btn_pick)
        cl.addLayout(top)
        act = QHBoxLayout()
        act.setSpacing(8)
        self.btn_rescan = _btn("Пересканировать")
        self.btn_rescan.clicked.connect(self.c._ui_scan_current)
        self.btn_enrich = _btn("Дообогатить вайбы")
        self.btn_enrich.clicked.connect(self.c._ui_enrich_library)
        self.btn_coll = _btn("Авто-коллекции →", "GhostBtn")
        self.btn_coll.clicked.connect(lambda: self.c._ui_open_page("collections"))
        for b in (self.btn_rescan, self.btn_enrich, self.btn_coll):
            act.addWidget(b)
        act.addStretch(1)
        cl.addLayout(act)
        self.lbl_stats = QLabel("")
        self.lbl_stats.setObjectName("Muted")
        self.lbl_stats.setWordWrap(True)
        cl.addWidget(self.lbl_stats)
        lay.addWidget(card)
        lay.addWidget(self.libpanel, 1)
        if self.libpanel.layout() is not None:
            self.libpanel.layout().setContentsMargins(12, 8, 12, 8)

    def refresh(self):
        from .. import workspace

        cfg = getattr(self.c, "cfg", {}) or {}
        try:
            st = workspace.library_stats(getattr(self.c, "db_path", None)
                                         or self.c.APP_DB_REF(), cfg)
        except Exception:  # noqa: BLE001
            st = {}
        mdir = str(st.get("music_dir") or "")
        self.lbl_folder.setText("Папка: " + (mdir or "не выбрана"))
        self.lbl_folder.setToolTip(mdir)
        self.lbl_stats.setText(
            f"Треков: {st.get('total', 0)} · с аудио-картой: {st.get('with_sound', 0)} · "
            f"с вайбами: {st.get('with_vibes', 0)} · с текстами/смыслом: "
            f"{st.get('with_summary', 0)} · ошибок: {st.get('errors', 0)}")
        self.btn_rescan.setEnabled(bool(mdir) and not getattr(self, "_busy", False))
        self.btn_enrich.setEnabled(bool(st.get("total")) and not getattr(self, "_busy", False))
        if getattr(self, "_busy", False):
            for b in (self.btn_pick, self.btn_coll):
                try:
                    b.setEnabled(False)
                except Exception:  # noqa: BLE001
                    pass

    def set_busy(self, busy: bool) -> None:
        self._busy = bool(busy)
        for b in (self.btn_pick, self.btn_rescan, self.btn_enrich,
                  self.btn_coll):
            try:
                b.setEnabled(not self._busy)
            except Exception:  # noqa: BLE001
                pass
        if not self._busy:
            try:
                self.refresh()
            except Exception:  # noqa: BLE001
                pass


# ---------------------------------------------------------------------------
# Коллекции
# ---------------------------------------------------------------------------


class CollectionsPage(QWidget):
    def __init__(self, controller, parent=None):
        super().__init__(parent)
        self.c = controller
        lay = QVBoxLayout(self)
        lay.setContentsMargins(22, 16, 22, 22)
        lay.setSpacing(12)
        card, cl = make_card(
            "Авто-коллекции",
            "Приложение само разложит музыку по папкам-коллекциям: роли, вайбы, "
            "звуковые архетипы. Исходные файлы не изменяются и не удаляются.")
        row = QHBoxLayout()
        row.setSpacing(8)
        self.lbl_src = QLabel("")
        self.lbl_src.setObjectName("Muted")
        self.lbl_src.setWordWrap(True)
        self.lbl_src.setSizePolicy(QSizePolicy.Ignored,
                                   QSizePolicy.Preferred)
        self.lbl_src.setMinimumWidth(80)
        row.addWidget(self.lbl_src, 1)
        row.addWidget(QLabel("Куда:"))
        self.ed_out = QLineEdit("")
        self.ed_out.setMinimumWidth(120)
        self.ed_out.setSizePolicy(QSizePolicy.Expanding,
                                  QSizePolicy.Fixed)
        row.addWidget(self.ed_out, 1)
        self.btn_out = _btn("Выбрать…")
        self.btn_out.clicked.connect(self._choose_out)
        row.addWidget(self.btn_out)
        cl.addLayout(row)
        grp = QLabel("Что разложить")
        grp.setObjectName("SectionLabel")
        cl.addWidget(grp)
        self.ck_roles = QCheckBox(
            "01_Роли — Танцпол, Препати, Постпати, Фанфары, НГ")
        self.ck_vibes = QCheckBox(
            "02_Вайбы — Романтика, Клуб, Ретро, Лето, Грусть…")
        self.ck_arch = QCheckBox("03_Звуковые архетипы — типаж и BPM")
        self.ck_pl = QCheckBox("04_Плейлисты из библиотеки")
        self.ck_all = QCheckBox("Общий плейлист «Вся библиотека» (по BPM)")
        for ck, d in ((self.ck_roles, True), (self.ck_vibes, True),
                      (self.ck_arch, False), (self.ck_pl, False),
                      (self.ck_all, True)):
            ck.setChecked(d)
            ck.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Fixed)
        g = QVBoxLayout()
        g.setSpacing(6)
        for ck in (self.ck_roles, self.ck_vibes, self.ck_arch,
                   self.ck_pl, self.ck_all):
            g.addWidget(ck)
        cl.addLayout(g)
        grp2 = QLabel("Как")
        grp2.setObjectName("SectionLabel")
        cl.addWidget(grp2)
        self.rb_playlist = QRadioButton(
            "Плейлисты M3U8 — папки с .m3u8, без копирования")
        self.rb_link = QRadioButton(
            "Жёсткие ссылки — 0 доп. места на том же диске")
        self.rb_copy = QRadioButton(
            "Копировать файлы — занимает место")
        self.rb_playlist.setChecked(True)
        self._mode_group = QButtonGroup(self)
        for rb in (self.rb_playlist, self.rb_link, self.rb_copy):
            self._mode_group.addButton(rb)
            cl.addWidget(rb)
        self.lbl_hint = QLabel(
            "Совет: для переносимого каталога выбирайте папку коллекций рядом "
            "с приложением. Повторный запуск обновляет только созданные "
            "приложением файлы.")
        self.lbl_hint.setObjectName("Muted")
        self.lbl_hint.setWordWrap(True)
        self.lbl_hint.setSizePolicy(QSizePolicy.Ignored,
                                    QSizePolicy.Preferred)
        cl.addWidget(self.lbl_hint)
        br = QHBoxLayout()
        br.setSpacing(8)
        self.btn_build = _btn("Собрать коллекции", "PrimaryBtn")
        self.btn_build.clicked.connect(self._build)
        self.btn_open = _btn("Открыть папку")
        self.btn_open.clicked.connect(lambda: _open_folder(self.ed_out.text().strip()))
        self.lbl_result = _muted("")
        self.lbl_result.setWordWrap(True)
        br.addWidget(self.btn_build)
        br.addWidget(self.btn_open)
        br.addStretch(1)
        cl.addLayout(br)
        cl.addWidget(self.lbl_result)
        lay.addWidget(card)
        lay.addStretch(1)

    def _choose_out(self):
        start = self.ed_out.text().strip() or str(Path.home())
        p = QFileDialog.getExistingDirectory(self, "Куда собрать коллекции", start)
        if p:
            self.ed_out.setText(p)

    def refresh(self):
        from .. import organizer, workspace

        cfg = getattr(self.c, "cfg", {}) or {}
        try:
            st = workspace.library_stats(getattr(self.c, "db_path", None)
                                         or self.c.APP_DB_REF(), cfg)
        except Exception:  # noqa: BLE001
            st = {}
        mdir = str(st.get("music_dir") or "")
        self.lbl_src.setText(
            f"Источник: {_elide(mdir, 60)} · треков: {st.get('total', 0)}")
        if not self.ed_out.text().strip():
            self.ed_out.setText(str(organizer.default_output_dir(cfg)))
        self.lbl_hint.setToolTip(
            "Плейлисты M3U8 можно открыть в любом плеере (foobar2000, AIMP, VLC).")

    def _build(self):
        from .. import organizer

        out = self.ed_out.text().strip()
        if not out:
            out = str(organizer.default_output_dir(getattr(self.c, "cfg", {}) or {}))
            self.ed_out.setText(out)
        kinds = []
        if self.ck_roles.isChecked():
            kinds.append("roles")
        if self.ck_vibes.isChecked():
            kinds.append("vibes")
        if self.ck_arch.isChecked():
            kinds.append("archetypes")
        if self.ck_pl.isChecked():
            kinds.append("playlists")
        if not kinds and not self.ck_all.isChecked():
            self.lbl_result.setText("Отметьте хотя бы один раздел.")
            return
        mode = ("m3u8" if self.rb_playlist.isChecked()
                else ("hardlink" if self.rb_link.isChecked() else "copy"))
        self.lbl_result.setText("")
        self.c._ui_build_collections(out, kinds, mode,
                                     bool(self.ck_all.isChecked()))

    def set_result(self, text: str):
        self.lbl_result.setText(str(text or ""))

    def set_busy(self, busy: bool) -> None:
        self._busy = bool(busy)
        controls = [self.btn_build, self.btn_out, self.ed_out]
        controls += list(self.findChildren(QCheckBox))
        controls += list(self.findChildren(QRadioButton))
        for w in controls:
            try:
                w.setEnabled(not self._busy)
            except Exception:  # noqa: BLE001
                pass
        if self._busy:
            self.lbl_result.setText("Идёт сборка — прогресс в индикаторе сверху…")


# ---------------------------------------------------------------------------
# Модели
# ---------------------------------------------------------------------------


class ModelsPage(QWidget):
    def __init__(self, controller, parent=None):
        super().__init__(parent)
        self.c = controller
        lay = QVBoxLayout(self)
        lay.setContentsMargins(22, 16, 22, 22)
        lay.setSpacing(12)
        top_card, tl = make_card(
            "Модели и компоненты",
            "Тяжёлые модели скачиваются в папку models/ рядом с приложением "
            "(или в D:/AutoDJModels, если она уже есть). Докачка поддерживается.")
        self.lbl_hw = _muted("")
        tl.addWidget(self.lbl_hw)
        row = QHBoxLayout()
        row.setSpacing(8)
        self.lbl_summary = QLabel("")
        self.lbl_summary.setWordWrap(True)
        row.addWidget(self.lbl_summary, 1)
        self.btn_check = _btn("Проверить")
        self.btn_check.clicked.connect(self.refresh)
        self.btn_dl = _btn("Скачать недостающие", "PrimaryBtn")
        self.btn_dl.clicked.connect(self.c._ui_download_missing_models)
        row.addWidget(self.btn_check)
        row.addWidget(self.btn_dl)
        tl.addLayout(row)
        lay.addWidget(top_card)

        self.rows_host = QWidget()
        self.rows_lay = QVBoxLayout(self.rows_host)
        self.rows_lay.setContentsMargins(0, 0, 0, 0)
        self.rows_lay.setSpacing(8)
        lay.addWidget(self.rows_host)
        lay.addStretch(1)
        self._action_btns: list[QPushButton] = []

    def refresh(self):
        from .. import models_manager

        self.lbl_hw.setText(_hardware_text())
        try:
            comps = models_manager.component_status()
        except Exception as e:  # noqa: BLE001
            self.lbl_summary.setText(f"Не удалось проверить модели: {e}")
            return
        req = [c for c in comps if c.get("required")]
        ok_req = sum(1 for c in req if c.get("installed"))
        missing_req = [c for c in req if not c.get("installed")]
        missing_opt = [c for c in comps
                       if c.get("downloadable") and not c.get("installed")
                       and not c.get("required")]
        if missing_req:
            self.lbl_summary.setText(
                f"Обязательные: {ok_req}/{len(req)}. Не хватает: " +
                ", ".join(x["title"].split(" — ")[0] for x in missing_req))
            self.lbl_summary.setObjectName("StatusWarn")
        else:
            self.lbl_summary.setText(
                f"Обязательные компоненты готовы: {ok_req}/{len(req)}. "
                "Приложение может работать полностью офлайн.")
            self.lbl_summary.setObjectName("StatusOk")
        self.lbl_summary.style().unpolish(self.lbl_summary)
        self.lbl_summary.style().polish(self.lbl_summary)
        self.btn_dl.setVisible(bool(missing_req or missing_opt))
        self.btn_dl.setText("Скачать недостающие" if missing_req
                            else "Скачать рекомендуемые")
        self.btn_dl.setEnabled(not getattr(self, "_busy", False))
        self.btn_check.setEnabled(not getattr(self, "_busy", False))
        self._action_btns = []

        while self.rows_lay.count():
            it = self.rows_lay.takeAt(0)
            if it.widget():
                it.widget().deleteLater()
        for c in comps:
            row = QFrame()
            row.setObjectName("ModelRow")
            row.setAttribute(Qt.WA_StyledBackground, True)
            rl = QHBoxLayout(row)
            rl.setContentsMargins(14, 10, 14, 10)
            rl.setSpacing(12)
            st = str(c.get("status") or "")
            icon = QLabel("✓" if st == "ok" else
                          ("◔" if st == "training" else
                           ("•" if st == "optional" else "!")))
            icon.setObjectName("StatusOk" if st == "ok" else
                               ("StatusWarn" if st in ("training", "missing") else "Muted"))
            icon.setFixedWidth(22)
            rl.addWidget(icon)
            txt = QVBoxLayout()
            txt.setSpacing(2)
            t = QLabel(str(c.get("title") or c.get("id")))
            t.setObjectName("ModelTitle")
            d = QLabel(str(c.get("desc") or ""))
            d.setObjectName("Muted")
            d.setWordWrap(True)
            txt.addWidget(t)
            txt.addWidget(d)
            extra = []
            if c.get("actual_mb"):
                extra.append(f"{c['actual_mb']:.0f} МБ")
            elif c.get("size_mb"):
                extra.append(f"~{c['size_mb'] / 1024:.1f} ГБ" if c["size_mb"] >= 1024
                             else f"~{c['size_mb']} МБ")
            if c.get("path"):
                extra.append(str(c["path"]))
            if c.get("note"):
                extra.append(str(c["note"]))
            if extra:
                pth = QLabel(" · ".join(extra))
                pth.setObjectName("Muted")
                pth.setWordWrap(True)
                txt.addWidget(pth)
            rl.addLayout(txt, 1)
            right = QVBoxLayout()
            right.setSpacing(4)
            status_lbl = QLabel(
                "Установлено" if st == "ok" else
                ("Обучается" if st == "training" else
                 ("Скачивается" if getattr(self.c, "_models_downloading", None) == c.get("id") else
                  ("Необязательно" if st == "optional" else "Нет"))))
            status_lbl.setObjectName("StatusOk" if st == "ok" else
                                     ("StatusWarn" if st == "missing" else "Muted"))
            status_lbl.setAlignment(Qt.AlignRight)
            right.addWidget(status_lbl)
            if not c.get("installed") and c.get("downloadable"):
                b = _btn(f"Скачать ~{c.get('size_mb', 0) / 1024:.1f} ГБ"
                         if c.get("size_mb", 0) >= 1024
                         else f"Скачать ~{c.get('size_mb', 0)} МБ", "PrimaryBtn")
                b.clicked.connect(lambda *_, cid=c["id"]:
                                  self.c._ui_download_models([cid]))
                b.setEnabled(not getattr(self, "_busy", False))
                self._action_btns.append(b)
                right.addWidget(b)
            elif c.get("id") == "llama_runtime" and not c.get("installed"):
                b = _btn("Как установить?", "SecondaryBtn")
                b.clicked.connect(lambda *_: QMessageBox.information(
                    self, "llama-server",
                    "Скопируйте папку runtime/llama (llama-server.exe + DLL) "
                    "рядом с приложением или в D:/AutoDJModels/runtime/llama. "
                    "Она входит в портативную поставку."))
                right.addWidget(b)
            rl.addLayout(right)
            self.rows_lay.addWidget(row)

    def set_busy(self, busy: bool) -> None:
        self._busy = bool(busy)
        for b in [self.btn_check, self.btn_dl] + list(
                getattr(self, "_action_btns", []) or []):
            try:
                b.setEnabled(not self._busy)
            except Exception:  # noqa: BLE001
                pass
