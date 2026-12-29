"""Flat Dark Theme (Serato/Traktor style) для autodj.

Все цвета — плоские, без градиентов и теней. Акцент — синий.
Использование: from .theme import QSS; app.setStyleSheet(QSS)
"""
from __future__ import annotations

BG = "#121212"
PANEL = "#1E1E1E"
PANEL_ALT = "#232323"
BORDER = "#333333"
BORDER_SOFT = "#262626"
TEXT = "#FFFFFF"
DIM = "#A0A0A0"
ACCENT = "#3B82F6"
ACCENT_HOVER = "#60A5FA"
ACCENT_DIM = "#1E3A5F"
TRACK = "#2A2A2A"
TRACK_HOVER = "#2E2E2E"
DANGER = "#EF4444"
WARN = "#F59E0B"
OK = "#22C55E"


def _rgba(hex_color: str, alpha: float) -> str:
    h = hex_color.lstrip("#")
    r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    return f"rgba({r},{g},{b},{alpha:.2f})"


QSS = f"""
* {{
    font-family: "Segoe UI";
    font-size: 12px;
    color: {TEXT};
}}
QMainWindow, QWidget#Root {{
    background: {BG};
}}
QWidget#Header {{
    background: {BG};
    border-bottom: 1px solid {BORDER_SOFT};
}}
QWidget#Header QPushButton {{
    padding: 6px 9px;
}}
QWidget#Info {{
    background: {PANEL};
    border: 1px solid {BORDER_SOFT};
    border-radius: 4px;
}}
#panel {{
    background: {PANEL};
    border: 1px solid {BORDER};
    border-radius: 6px;
}}
#panel[active="true"] {{
    border: 1px solid {ACCENT};
}}
#tag {{
    color: {ACCENT};
    font-weight: 700;
    font-size: 16px;
    letter-spacing: 0.5px;
}}
#name {{
    font-size: 13px;
    font-weight: 600;
    color: {TEXT};
}}
#deckname {{
    font-size: 15px;
    font-weight: 700;
    color: {TEXT};
}}
#bpmChip {{
    background: #171B22;
    border: 1px solid {BORDER};
    border-radius: 4px;
    padding: 2px 8px;
    color: {ACCENT};
    font-size: 14px;
    font-weight: 700;
}}
#remain {{
    font-family: "Consolas", "Segoe UI";
    font-size: 24px;
    font-weight: 700;
    color: #E5E7EB;
    letter-spacing: 1px;
}}
#nextName {{
    font-size: 14px;
    font-weight: 600;
    color: {TEXT};
}}
#nextCard {{
    background: #171B22;
    border: 1px solid {BORDER_SOFT};
    border-radius: 5px;
}}
#rateGood {{
    color: {OK};
    font-weight: 700;
}}
#rateBad {{
    color: {DANGER};
    font-weight: 700;
}}
#dim, QLabel#dim {{
    color: {DIM};
}}
#knob {{
    color: {DIM};
    font-size: 10px;
    font-weight: 600;
    letter-spacing: 0.4px;
}}
#section {{
    color: {DIM};
    font-size: 10px;
    font-weight: 700;
    letter-spacing: 1px;
}}

QPushButton {{
    background: {TRACK};
    border: 1px solid {BORDER};
    border-radius: 4px;
    padding: 6px 12px;
    color: {TEXT};
}}
QPushButton:hover {{
    background: {TRACK_HOVER};
    border-color: {ACCENT_DIM};
}}
QPushButton:pressed {{
    background: #1F1F1F;
}}
QPushButton:checked {{
    background: {ACCENT};
    border-color: {ACCENT};
    color: #0B0B0B;
    font-weight: 600;
}}
QPushButton:disabled {{
    background: #1A1A1A;
    border-color: {BORDER_SOFT};
    color: #5A5A5A;
}}
QPushButton[hot="true"] {{
    border-color: {OK};
    color: {OK};
}}
QPushButton[hot="true"]:hover {{
    background: rgba(34, 197, 94, 0.1);
}}

#play {{
    background: {ACCENT};
    color: #0B0B0B;
    border: none;
    border-radius: 4px;
    min-width: 40px;
    min-height: 40px;
    font-size: 15px;
    font-weight: 700;
}}
#play:hover {{
    background: {ACCENT_HOVER};
}}
#play:checked {{
    background: {ACCENT_HOVER};
}}

#mixbig {{
    background: {ACCENT};
    color: #0B0B0B;
    border: none;
    border-radius: 4px;
    padding: 12px 10px;
    font-size: 14px;
    font-weight: 700;
}}
#mixbig:hover {{
    background: {ACCENT_HOVER};
}}
#mixbig:disabled {{
    background: {ACCENT_DIM};
    color: #7A8CA3;
}}

QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox, QPlainTextEdit, QTextEdit, QTextBrowser {{
    background: #1A1A1A;
    color: {TEXT};
    border: 1px solid {BORDER};
    border-radius: 4px;
    padding: 6px 8px;
    selection-background-color: {ACCENT};
    selection-color: #0B0B0B;
}}
QPlainTextEdit, QTextEdit, QTextBrowser {{
    background: {PANEL_ALT};
}}
QLineEdit:focus, QComboBox:focus, QSpinBox:focus, QDoubleSpinBox:focus,
QPlainTextEdit:focus, QTextEdit:focus, QTextBrowser:focus {{
    border-color: {ACCENT};
}}
QLineEdit:disabled, QPlainTextEdit:disabled, QTextEdit:disabled {{
    background: #151515;
    color: {DIM};
}}
QComboBox::drop-down {{
    border: none;
    width: 20px;
}}
QComboBox QAbstractItemView {{
    background: {PANEL};
    border: 1px solid {BORDER};
    selection-background-color: {ACCENT_DIM};
    selection-color: {TEXT};
    outline: none;
}}

QSlider::groove:horizontal {{
    height: 4px;
    background: {TRACK};
    border-radius: 2px;
}}
QSlider::sub-page:horizontal {{
    background: {ACCENT};
    border-radius: 2px;
}}
QSlider::handle:horizontal {{
    width: 12px;
    height: 12px;
    margin: -4px 0;
    background: {TEXT};
    border-radius: 6px;
}}
QSlider::groove:vertical {{
    width: 4px;
    background: {TRACK};
    border-radius: 2px;
}}
QSlider::add-page:vertical {{
    background: {ACCENT};
    border-radius: 2px;
}}
QSlider::handle:vertical {{
    width: 12px;
    height: 12px;
    margin: 0 -4px;
    background: {TEXT};
    border-radius: 6px;
}}

QScrollBar:vertical {{
    background: transparent;
    width: 6px;
    margin: 0;
}}
QScrollBar:horizontal {{
    background: transparent;
    height: 6px;
    margin: 0;
}}
QScrollBar::handle:vertical, QScrollBar::handle:horizontal {{
    background: {BORDER};
    border-radius: 3px;
    min-height: 24px;
    min-width: 24px;
}}
QScrollBar::handle:hover {{
    background: #4A4A4A;
}}
QScrollBar::add-line, QScrollBar::sub-line {{
    width: 0;
    height: 0;
    background: transparent;
}}
QScrollBar::add-page, QScrollBar::sub-page {{
    background: transparent;
}}

QTableWidget {{
    background: {PANEL};
    alternate-background-color: {PANEL_ALT};
    border: 1px solid {BORDER};
    border-radius: 6px;
    gridline-color: transparent;
    selection-background-color: {ACCENT_DIM};
    selection-color: {TEXT};
    outline: none;
}}
QTableWidget::item {{
    padding: 6px 8px;
    border: none;
}}
QTableWidget::item:hover {{
    background: rgba(59, 130, 246, 0.08);
}}
QTableWidget::item:selected {{
    background: {ACCENT_DIM};
    color: {TEXT};
    border-left: 2px solid {ACCENT};
}}
QHeaderView::section {{
    background: #1A1A1A;
    color: {DIM};
    border: none;
    border-bottom: 1px solid {BORDER};
    padding: 6px 8px;
    font-weight: 600;
}}
QTableCornerButton::section {{
    background: #1A1A1A;
    border: none;
}}

QListWidget, QTreeWidget {{
    background: {PANEL};
    border: 1px solid {BORDER};
    border-radius: 6px;
    outline: none;
}}
QListWidget::item, QTreeWidget::item {{
    padding: 6px 8px;
    border-bottom: 1px solid {BORDER_SOFT};
    border-left: 2px solid transparent;
}}
QListWidget::item:hover, QTreeWidget::item:hover {{
    background: rgba(59, 130, 246, 0.08);
}}
QListWidget::item:selected, QTreeWidget::item:selected {{
    background: {ACCENT_DIM};
    color: {TEXT};
    border-left: 2px solid {ACCENT};
}}
QTreeWidget::branch {{
    background: transparent;
}}

QTabWidget::pane {{
    border: 1px solid {BORDER};
    background: {PANEL};
    border-radius: 0px;
    top: 0px;
}}
QTabBar::tab {{
    background: {PANEL_ALT};
    color: {DIM};
    padding: 7px 10px;
    border: 1px solid {BORDER_SOFT};
    border-bottom: none;
    border-top-left-radius: 6px;
    border-top-right-radius: 6px;
    margin-right: 2px;
    min-width: 40px;
    font-weight: 600;
    font-size: 11px;
}}
QTabBar::tab:selected {{
    background: {PANEL};
    color: {TEXT};
    border-color: {BORDER};
    border-bottom: 2px solid {ACCENT};
}}
QTabBar::tab:hover {{
    color: {TEXT};
    background: {TRACK_HOVER};
}}

QSplitter::handle {{
    background: #1A1A1A;
}}
QSplitter::handle:horizontal {{
    width: 6px;
}}
QSplitter::handle:vertical {{
    height: 6px;
}}

/* Окно света — особое оформление */
QDialog {{
    background: #0A0C10;
}}
QDialog QLabel {{
    background: transparent;
}}

QToolTip {{
    background: {PANEL};
    color: {TEXT};
    border: 1px solid {BORDER};
    padding: 6px;
}}
QMenu {{
    background: {PANEL};
    border: 1px solid {BORDER};
}}
QMenu::item {{
    padding: 6px 18px;
}}
QMenu::item:selected {{
    background: {TRACK};
}}
QStatusBar {{
    background: {BG};
    color: {DIM};
    border-top: 1px solid {BORDER_SOFT};
}}
QCheckBox {{
    spacing: 6px;
}}
QCheckBox::indicator {{
    width: 14px;
    height: 14px;
    border: 1px solid #444444;
    border-radius: 3px;
    background: #1A1A1A;
}}
QCheckBox::indicator:checked {{
    background: {ACCENT};
    border-color: {ACCENT};
}}

/* ---- окно света: единый тёмный фон и читаемые подписи ---- */
QWidget#LightRoot {{
    background: #0B0E14;
}}
QWidget#LightRoot QLabel {{
    background: transparent;
}}
QWidget#LightRoot QWidget#LightPage {{
    background: transparent;
}}
QWidget#LightRoot QScrollArea {{
    background: transparent;
    border: none;
}}
QWidget#LightRoot QScrollArea > QWidget > QWidget {{
    background: transparent;
}}
QWidget#LightRoot QScrollBar:vertical {{
    width: 10px;
}}
QWidget#LightRoot QScrollBar:horizontal {{
    height: 10px;
}}
QPushButton[compact="true"] {{
    padding: 0px;
}}
QWidget#StageBar QPushButton {{
    background: rgba(15, 19, 27, 0.86);
    border: 1px solid #2B3648;
    color: #D7E2F0;
    border-radius: 4px;
    padding: 3px 7px;
    font-size: 11px;
}}
QWidget#StageBar QPushButton:hover {{
    border-color: {ACCENT};
    color: {TEXT};
}}
QWidget#StageBar QPushButton:checked {{
    background: {ACCENT};
    border-color: {ACCENT};
    color: #0B0E14;
    font-weight: 600;
}}
QTableWidget#patchTable::item {{
    padding: 2px 4px;
}}
QTableWidget#patchTable QHeaderView::section {{
    padding: 3px 4px;
    font-size: 10px;
}}
QTableWidget#patchTable QComboBox {{
    padding: 1px 4px;
    font-size: 11px;
}}
QTableWidget#patchTable QComboBox::drop-down {{
    width: 14px;
}}
QSlider::sub-page:horizontal:disabled {{
    background: #4A4F57;
}}
QSlider::handle:horizontal:disabled {{
    background: #7A8088;
}}
QSlider::groove:horizontal:disabled {{
    background: #22262C;
}}
"""

# --- Новый каркас интерфейса: сайдбар, страницы, карточки, задачи ---
QSS += """
QWidget#Sidebar {
    background: #0C0F15;
    border-right: 1px solid #222834;
}
QLabel#NavBrand {
    color: #FFFFFF;
    font-size: 18px;
    font-weight: 800;
    letter-spacing: 1px;
    padding: 4px 2px;
}
QLabel#NavBrandSub {
    color: #6F7B8F;
    font-size: 10px;
    font-weight: 600;
}
QPushButton#NavBtn {
    background: transparent;
    border: none;
    border-radius: 8px;
    color: #A9B4C6;
    text-align: left;
    padding: 9px 12px;
    font-size: 13px;
    font-weight: 600;
}
QPushButton#NavBtn:hover {
    background: #161C27;
    color: #FFFFFF;
}
QPushButton#NavBtn:checked {
    background: #1B3152;
    color: #FFFFFF;
    border-left: 3px solid #3B82F6;
    padding-left: 9px;
}
QPushButton#NavDirBtn {
    background: #3B82F6;
    border: none;
    border-radius: 8px;
    color: #FFFFFF;
    font-weight: 700;
    padding: 10px 12px;
    text-align: left;
}
QPushButton#NavDirBtn:hover { background: #60A5FA; }
QPushButton#NavSmallBtn {
    background: transparent;
    border: 1px solid #263041;
    border-radius: 6px;
    color: #9AA7BA;
    padding: 7px 8px;
    font-size: 11px;
}
QPushButton#NavSmallBtn:hover {
    border-color: #3B82F6;
    color: #FFFFFF;
}
QWidget#TopBar {
    background: #0F1219;
    border-bottom: 1px solid #222834;
}
QLabel#PageTitle {
    font-size: 20px;
    font-weight: 700;
    color: #FFFFFF;
}
QLabel#PageSubtitle {
    color: #8A96A8;
    font-size: 12px;
}
QLabel#TopChip {
    background: #161C27;
    border: 1px solid #263041;
    border-radius: 10px;
    padding: 4px 10px;
    color: #B7C2D2;
    font-size: 11px;
}
QScrollArea#PageScroll {
    background: transparent;
    border: none;
}
QWidget#PageBody, QWidget#PagePlain {
    background: #10131A;
}
QFrame#Hero {
    background: qlineargradient(x1:0, y1:0, x2:1, y2:1,
        stop:0 #172B49, stop:1 #111A28);
    border: 1px solid #26426B;
    border-radius: 14px;
}
QLabel#HeroTitle {
    font-size: 21px;
    font-weight: 800;
    color: #FFFFFF;
}
QLabel#HeroSub {
    color: #B6C4D8;
    font-size: 13px;
}
QFrame#Card {
    background: #151A22;
    border: 1px solid #242C3A;
    border-radius: 12px;
}
QLabel#CardTitle {
    font-size: 15px;
    font-weight: 700;
    color: #FFFFFF;
}
QLabel#BigValue {
    font-size: 23px;
    font-weight: 800;
    color: #FFFFFF;
}
QLabel#Muted {
    color: #8E9AAD;
}
QLabel#PathLabel {
    color: #C7D2E2;
    font-family: "Consolas", "Segoe UI";
    font-size: 11px;
}
QLabel#SectionLabel {
    color: #748196;
    font-size: 10px;
    font-weight: 700;
    letter-spacing: 1px;
    margin-top: 4px;
}
QLabel#Chip {
    background: #1B2230;
    border: 1px solid #2A3547;
    border-radius: 11px;
    padding: 4px 9px;
    color: #C7D3E4;
    font-size: 11px;
}
QLabel#StatusOk { color: #4ADE80; font-weight: 600; }
QLabel#StatusWarn { color: #FBBF24; font-weight: 600; }
QLabel#StatusBad { color: #F87171; font-weight: 600; }
QLabel#ModelTitle { font-size: 13px; font-weight: 650; color: #FFFFFF; }
QFrame#ModelRow {
    background: #141922;
    border: 1px solid #232B39;
    border-radius: 10px;
}
QFrame#ModelRow:hover { border-color: #31435F; }
QPushButton#PrimaryBtn {
    background: #2F6FE4;
    border: 1px solid #4B86EE;
    border-radius: 7px;
    color: #FFFFFF;
    font-weight: 650;
    padding: 7px 13px;
}
QPushButton#PrimaryBtn:hover { background: #3D7EF2; }
QPushButton#PrimaryBtn:pressed { background: #285FCC; }
QPushButton#PrimaryBtn:disabled {
    background: #1F2D45;
    border-color: #23334D;
    color: #6B7A92;
}
QPushButton#SecondaryBtn {
    background: #1A2029;
    border: 1px solid #2E3746;
    border-radius: 7px;
    color: #D6DFEC;
    padding: 7px 11px;
}
QPushButton#SecondaryBtn:hover {
    background: #222A36;
    border-color: #46628C;
    color: #FFFFFF;
}
QPushButton#SecondaryBtn:disabled { color: #5F6B7C; border-color: #222A35; }
QPushButton#GhostBtn {
    background: transparent;
    border: 1px solid transparent;
    border-radius: 7px;
    color: #7FB0F5;
    padding: 7px 9px;
    font-weight: 600;
}
QPushButton#GhostBtn:hover {
    background: #172235;
    border-color: #263B59;
    color: #FFFFFF;
}
QPushButton#DangerBtn {
    background: #3B1E22;
    border: 1px solid #7F2D36;
    border-radius: 7px;
    color: #FCA5A5;
    padding: 7px 11px;
}
QFrame#TaskStrip {
    background: #141C2B;
    border: 1px solid #2A4064;
    border-radius: 9px;
}
QLabel#TaskTitle { color: #E7EEFA; font-weight: 700; }
QProgressBar {
    background: #0E131C;
    border: 1px solid #273246;
    border-radius: 5px;
    height: 10px;
    text-align: center;
    color: transparent;
}
QProgressBar::chunk {
    background: #3B82F6;
    border-radius: 4px;
}
QLineEdit, QComboBox, QSpinBox, QPlainTextEdit {
    background: #0F141C;
    border: 1px solid #2A3342;
    border-radius: 6px;
    padding: 6px 8px;
    color: #EDF2FA;
    selection-background-color: #2F6FE4;
}
QLineEdit:focus, QComboBox:focus, QSpinBox:focus, QPlainTextEdit:focus {
    border-color: #3B82F6;
}
QComboBox::drop-down { border: none; width: 20px; }
QComboBox QAbstractItemView {
    background: #141A24;
    border: 1px solid #2A3342;
    selection-background-color: #1E3A5F;
}
QTabWidget::pane {
    background: #12161E;
    border: 1px solid #242C3A;
    border-radius: 8px;
}
QTabBar::tab {
    background: transparent;
    color: #8E9AAD;
    padding: 7px 14px;
    border-radius: 6px;
    margin-right: 4px;
}
QTabBar::tab:selected {
    background: #1B2432;
    color: #FFFFFF;
    font-weight: 600;
}
QTabBar::tab:hover { color: #FFFFFF; }
"""
