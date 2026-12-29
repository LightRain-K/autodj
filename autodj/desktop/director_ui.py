"""Отдельное окно Director: таймлайн фаз, очередь, карточки, контролы, чат."""
from __future__ import annotations

import html
import json
import time
from datetime import datetime
from pathlib import Path

from PySide6.QtCore import QRectF, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QFont, QPainter, QPen
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QDialog, QDialogButtonBox, QDoubleSpinBox,
    QFormLayout, QFrame, QHBoxLayout, QLabel, QLineEdit, QListWidget,
    QListWidgetItem, QMessageBox, QPlainTextEdit, QPushButton, QSizePolicy,
    QSpinBox, QTabWidget, QTextBrowser, QVBoxLayout, QWidget,
)

from ..set_templates import template_list
from .activity import ActivityBar, Spinner
from .theme import (ACCENT, ACCENT_DIM, BG, BORDER, DANGER, DIM, OK, PANEL,
                    PANEL_ALT, TEXT, WARN)

_ACTION_LABELS = {
    "more_energy": "энергичнее",
    "calmer": "спокойнее",
    "diversify": "разбавить подборку",
    "next_phase": "следующая фаза",
    "set_phase": "сменить фазу",
    "phase_planned": "изменить размер фазы",
    "extend_time": "продлить вечер",
    "delay_start": "сдвинуть старт",
    "pause": "держать план",
    "resume": "продолжить план",
    "set_query": "усилить запрос",
    "avoid": "избегать",
    "block": "убрать трек",
    "reject": "заменить (не в тему)",
    "plan_now": "пересобрать",
    "none": "—",
}

_MODE_LABELS = {"advisor": "Советник", "auto": "Авто", "manual": "Вручную"}

_REACTION_LABELS = {
    "like": "👍 принят",
    "accept": "👍 принят",
    "принять": "👍 принят",
    "reject": "↪ не в тему",
    "reject_track": "↪ не в тему",
    "заменить": "↪ не в тему",
    "not_this": "🙅 убран",
    "block": "🙅 убран",
    "skip": "⏭ пропущен раньше",
    "manual_skip": "⏭ пропущен раньше",
    "dislike": "👎 не нравится",
    "transition_like": "👍 переход",
    "transition_dislike": "👎 переход",
    "phase_planned": "📐 размер фазы",
    "set_phase": "🎚 фаза",
    "move_phase": "↪ фаза трека",
    "diversify": "✨ разнообразие",
    "more_energy": "⚡ энергичнее",
    "calmer": "🌙 спокойнее",
    "extend_time": "⏱ продление",
    "delay_start": "⏱ сдвиг старта",
    "pause": "⏸ пауза",
    "resume": "▶ продолжение",
    "set_query": "🔎 запрос",
    "avoid": "🚫 избегать",
    "next_phase": "→ след. фаза",
}


def _esc(v) -> str:
    return html.escape(str(v if v is not None else ""))


def _reaction_text(rec: dict) -> str:
    kind = str(rec.get("kind") or "").lower()
    label = _REACTION_LABELS.get(kind, kind or "реакция")
    name = str(rec.get("name") or "")
    note = str(rec.get("note") or "")
    phase = str(rec.get("phase_label") or "")
    parts = [label]
    if name:
        parts.append("«" + name + "»")
    if phase and kind not in ("like", "accept", "принять", "dislike"):
        parts.append("фаза «" + phase + "»")
    if note and kind not in ("like", "accept", "принять", "reject",
                             "reject_track", "not_this", "block"):
        parts.append(note)
    return " ".join(parts)


class DirectorInsightDialog(QDialog):
    """Наглядный снимок: что Director видит, почему выбрал и как реагирует."""

    refresh_requested = Signal()

    def __init__(self, data: dict, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Director — что видит и как выбирает")
        self.resize(1020, 780)
        self.setModal(False)
        self._data: dict = {}
        root = QVBoxLayout(self)
        root.setContentsMargins(10, 10, 10, 10)
        root.setSpacing(8)
        top = QHBoxLayout()
        self.lbl_head = QLabel("")
        self.lbl_head.setObjectName("name")
        self.lbl_head.setWordWrap(True)
        top.addWidget(self.lbl_head, 1)
        self.btn_refresh = QPushButton("↻ Обновить")
        self.btn_refresh.clicked.connect(self.refresh_requested.emit)
        top.addWidget(self.btn_refresh)
        root.addLayout(top)
        self.tabs = QTabWidget()
        self.txt_now = QTextBrowser()
        self.txt_queue = QTextBrowser()
        self.txt_context = QPlainTextEdit()
        self.txt_context.setReadOnly(True)
        self.txt_context.setStyleSheet(
            "QPlainTextEdit { font-family: Consolas, 'Courier New', monospace; "
            "font-size: 11px; }")
        self.txt_reactions = QTextBrowser()
        for w in (self.txt_now, self.txt_queue, self.txt_reactions):
            w.setOpenExternalLinks(False)
        self.tabs.addTab(self.txt_now, "Сейчас и проверка")
        self.tabs.addTab(self.txt_queue, "Очередь и стыки")
        self.tabs.addTab(self.txt_context, "Что видит 9B")
        self.tabs.addTab(self.txt_reactions, "Реакция и память")
        root.addWidget(self.tabs, 1)
        bb = QDialogButtonBox(QDialogButtonBox.Close)
        bb.button(QDialogButtonBox.Close).setText("Закрыть")
        bb.rejected.connect(self.close)
        root.addWidget(bb)
        self.set_data(data or {})

    def set_data(self, data: dict) -> None:
        self._data = dict(data or {})
        self._render_now()
        self._render_queue()
        self._render_context()
        self._render_reactions()

    def _render_now(self) -> None:
        d = self._data
        gen = str(d.get("generated_iso") or "")
        tmpl = d.get("template") or {}
        mode = _MODE_LABELS.get(str(tmpl.get("mode") or ""),
                                str(tmpl.get("mode") or ""))
        self.lbl_head.setText(
            f"Снимок {gen or '—'} · шаблон «{tmpl.get('name') or '—'}» · "
            f"режим: {mode}")
        st = d.get("settings") or {}
        ph = d.get("phase") or {}
        pool = d.get("pool") or {}
        llm = d.get("llm") or {}
        warnings = list(d.get("warnings") or [])
        parts = []
        parts.append("<h3 style='margin:4px 0;'>Цель фазы</h3>")
        parts.append(f"<p>{_esc(d.get('goal') or '')}</p>")
        desc = str(tmpl.get("description") or "")
        if desc:
            parts.append(f"<p style='color:{DIM};'>Описание вечера: {_esc(desc[:300])}</p>")
        parts.append("<h3 style='margin:10px 0 4px 0;'>Настройки и видение</h3>")
        parts.append("<table cellpadding='3'>")
        rows = [
            ("Адаптация на отклик", "вкл" if st.get("adaptive") else "выкл"),
            ("Учиться у диджея", "вкл" if st.get("learn_from_user") else "выкл"),
            ("Глубина очереди", f"{st.get('auto_horizon', '—')} трек(ов)"),
            ("Сдвиг энергии", f"{float(st.get('energy_shift') or 0):+.2f}"),
            ("Разнообразие", f"{float(st.get('diversify') or 0):.2f}"),
            ("Целевой BPM", st.get("target_bpm") or "авто"),
            ("Текстовый запрос", st.get("text_query") or "—"),
            ("Доп. запрос", st.get("extra_query") or "—"),
            ("Избегать", st.get("avoid_query") or "—"),
            ("План на паузе", "да" if st.get("paused") else "нет"),
            ("Не в тему в фазе", st.get("context_skips_in_phase", 0)),
        ]
        for k, v in rows:
            parts.append(
                f"<tr><td style='color:{DIM}; padding-right:12px;'>{_esc(k)}</td>"
                f"<td><b>{_esc(v)}</b></td></tr>")
        parts.append("</table>")
        if llm:
            ok = llm.get("ok")
            txt = str(llm.get("text") or "")
            color = OK if ok else (WARN if ok is False else DIM)
            parts.append(
                f"<p style='margin-top:8px;'>9B-модель: "
                f"<span style='color:{color}; font-weight:700;'>{_esc(txt or ('готова' if ok else 'статус неизвестен'))}</span></p>")
        parts.append("<h3 style='margin:10px 0 4px 0;'>Запас треков для фазы</h3>")
        pool_rows = [
            ("Готовы и не исключены", pool.get("ready", 0)),
            ("Подходят по роли", pool.get("role_ok", 0)),
            ("В BPM-коридоре фазы", pool.get("bpm_ok", 0)),
            ("Доступно всего", pool.get("available", 0)),
            ("Всего в библиотеке", pool.get("total", 0)),
            ("Контекстно пропущено в фазе", pool.get("context_skipped", 0)),
        ]
        parts.append("<table cellpadding='3'>")
        for k, v in pool_rows:
            parts.append(
                f"<tr><td style='color:{DIM}; padding-right:12px;'>{_esc(k)}</td>"
                f"<td><b>{_esc(v)}</b></td></tr>")
        parts.append("</table>")
        parts.append("<h3 style='margin:10px 0 4px 0;'>Проверка и предупреждения</h3>")
        if warnings:
            parts.append("<ul>")
            for w in warnings:
                parts.append(f"<li style='color:{WARN};'>{_esc(w)}</li>")
            parts.append("</ul>")
        else:
            parts.append(f"<p style='color:{OK};'>Явных проблем не видно: "
                         "очередь и пул в норме.</p>")
        la = d.get("last_action") or {}
        if la:
            crit = la.get("critic") or {}
            bits = [f"действие: {la.get('action') or '—'}"]
            if la.get("label"):
                bits.append(f"фаза «{la.get('label')}»")
            if la.get("horizon"):
                bits.append(f"горизонт {la.get('horizon')}")
            if crit.get("levels"):
                lv = crit.get("levels") or {}
                bits.append(
                    f"стыки: ок {lv.get('good', 0)}, внимание "
                    f"{lv.get('warn', 0)}, риск {lv.get('avoid', 0)}")
            parts.append(f"<p style='color:{DIM};'>Последнее планирование: "
                         + _esc(" · ".join(bits)) + "</p>")
        self.txt_now.setHtml("".join(parts))

    def _render_queue(self) -> None:
        d = self._data
        q = list(d.get("queue") or [])
        levels = d.get("queue_levels") or {}
        parts = [
            f"<p style='color:{DIM};'>В очереди впереди: <b>{len(q)}</b> · "
            f"стыки: <span style='color:{OK};'>ок {levels.get('good', 0)}</span>, "
            f"<span style='color:{WARN};'>внимание {levels.get('warn', 0)}</span>, "
            f"<span style='color:#EF4444;'>риск {levels.get('avoid', 0)}</span>"
            + (f" · без оценки {levels.get('unknown', 0)}"
               if levels.get("unknown") else "") + "</p>"]
        if not q:
            parts.append(f"<p style='color:{DIM};'>Очередь пуста — нажмите "
                         "«Ещё треков» или дождитесь добора.</p>")
        for it in q:
            lv = str(it.get("critic_level") or "")
            lv_color = {"good": OK, "warn": WARN, "avoid": DANGER}.get(lv, DIM)
            lv_txt = {"good": "стык ок", "warn": "стык внимание",
                      "avoid": "стык риск"}.get(lv, "стык —")
            score = it.get("critic_score")
            if score is not None:
                lv_txt += f" ({float(score):.2f})"
            e = it.get("energy_mean")
            e_s = f"{float(e):.2f}" if e is not None else "—"
            parts.append(
                f"<div style='margin:6px 0; padding:6px; border:1px solid {BORDER};'>"
                f"<b>{int(it.get('n') or 0)}. {_esc(it.get('name') or '')}</b> "
                f"<span style='color:{DIM};'>[{_esc(it.get('phase') or '—')}"
                + (f" · {_esc(it.get('phase_role'))}" if it.get("phase_role") else "")
                + f"]</span><br>"
                f"<span style='color:{DIM};'>BPM {_esc(it.get('bpm') or '—')} · "
                f"ключ {_esc(it.get('camelot') or '—')} · энергия {e_s} · "
                f"<span style='color:{lv_color};'>{_esc(lv_txt)}</span></span>")
            if it.get("summary"):
                parts.append(f"<br><span style='color:{DIM};'>О чём: "
                             + _esc(str(it["summary"])[:220]) + "</span>")
            if it.get("why"):
                parts.append(f"<br><span>Почему: {_esc(it['why'])}</span>")
            parts.append("</div>")
        self.txt_queue.setHtml("".join(parts))

    def _render_context(self) -> None:
        ctx = self._data.get("context") or {}
        try:
            txt = json.dumps(ctx, ensure_ascii=False, indent=1)
        except Exception:  # noqa: BLE001
            txt = str(ctx)
        self.txt_context.setPlainText(
            "Это контекст, который получает локальная 9B вместе с сообщением "
            "и историей диалога:\n\n" + txt)

    def _render_reactions(self) -> None:
        d = self._data
        mem = d.get("memory") or {}
        parts = []
        parts.append("<h3 style='margin:4px 0;'>Память и контекст</h3>")
        parts.append(
            f"<p>👍 лайков: <b>{mem.get('liked', 0)}</b> · "
            f"👎 явных нелюбимых: <b>{mem.get('disliked', 0)}</b> · "
            f"🙅 убрано в вечере: <b>{mem.get('blocked', 0)}</b> · "
            f"несочетаемых пар: <b>{mem.get('pair_mismatch_count', 0)}</b></p>")
        sk = list(mem.get("context_skips_phase") or [])
        if sk:
            parts.append(
                f"<p><b>Не в тему в текущей фазе:</b> "
                + _esc(", ".join(sk)) + "</p>")
        top = list(mem.get("pair_mismatch_top") or [])
        if top:
            parts.append("<p><b>Несочетаемые пары (после → не ставить):</b></p><ul>")
            for x in top:
                parts.append(f"<li>{_esc(x)}</li>")
            parts.append("</ul>")
        rules = list(mem.get("rules") or [])
        if rules:
            parts.append("<p><b>Правила от диджея:</b></p><ul>")
            for r in rules:
                parts.append(f"<li>{_esc(r)}</li>")
            parts.append("</ul>")
        reactions = list(d.get("reactions") or [])
        parts.append("<h3 style='margin:10px 0 4px 0;'>Лента реакций вечера</h3>")
        if not reactions:
            parts.append(f"<p style='color:{DIM};'>Пока нет реакций: оценивайте "
                         "треки кнопками 👍/↪/🙅, пропускайте и оценивайте "
                         "переходы — здесь появится история.</p>")
        else:
            parts.append("<ul>")
            for r in reversed(reactions):
                ts = r.get("ts")
                t_s = ""
                try:
                    t_s = datetime.fromtimestamp(float(ts)).strftime("%H:%M:%S")
                except Exception:  # noqa: BLE001
                    t_s = ""
                parts.append(
                    f"<li><span style='color:{DIM};'>{_esc(t_s)}</span> "
                    f"{_esc(_reaction_text(r))}"
                    + (f" — <span style='color:{DIM};'>{_esc(r.get('note'))}</span>"
                       if r.get("note") and r.get("note") not in _reaction_text(r)
                       else "")
                    + "</li>")
            parts.append("</ul>")
        past = list(d.get("past_experience") or [])
        if past:
            parts.append("<p><b>Опыт прошлых вечеров:</b></p><ul>")
            for x in past:
                parts.append(f"<li>{_esc(x)}</li>")
            parts.append("</ul>")
        ev = list(d.get("recent_events") or [])
        if ev:
            parts.append("<p><b>Последние события:</b></p><ul>")
            for e in ev:
                line = f"{e.get('iso', '')} · {e.get('kind', '')}"
                if e.get("say"):
                    line += " — " + str(e.get("say"))
                parts.append(f"<li style='color:{DIM};'>{_esc(line[:240])}</li>")
            parts.append("</ul>")
        self.txt_reactions.setHtml("".join(parts))


class DirectorSettingsDialog(QDialog):
    """Настройки текущего вечера Director (адаптация, энергия, пул, BPM)."""

    def __init__(self, state: dict, parent=None):
        super().__init__(parent)
        st = dict(state or {})
        self.setWindowTitle("Director — настройки вечера")
        self.resize(560, 430)
        root = QVBoxLayout(self)
        root.setContentsMargins(12, 12, 12, 12)
        root.setSpacing(8)
        note = QLabel(
            "Меняют поведение Director на ходу. Шаблон, число треков и режим "
            "меняются в панели запуска сверху.")
        note.setWordWrap(True)
        note.setObjectName("dim")
        root.addWidget(note)
        form = QFormLayout()
        form.setSpacing(8)
        self.ck_adaptive = QCheckBox(
            "Адаптироваться к отклику (пропуски, оценки переходов, «не в тему»)")
        self.ck_adaptive.setChecked(bool(st.get("adaptive", True)))
        form.addRow(self.ck_adaptive)
        self.ck_learn = QCheckBox(
            "Учиться у диджея и запоминать вкус/правила между вечерами")
        self.ck_learn.setChecked(bool(st.get("learn_from_user", True)))
        form.addRow(self.ck_learn)
        self.sp_energy = QDoubleSpinBox()
        self.sp_energy.setRange(-0.6, 0.6)
        self.sp_energy.setSingleStep(0.05)
        self.sp_energy.setDecimals(2)
        self.sp_energy.setValue(float(st.get("energy_shift") or 0.0))
        self.sp_energy.setToolTip(
            "Сдвиг энергии/темпа: отрицательный — спокойнее, положительный — бодрее")
        form.addRow("Сдвиг энергии:", self.sp_energy)
        self.sp_div = QDoubleSpinBox()
        self.sp_div.setRange(0.0, 1.0)
        self.sp_div.setSingleStep(0.05)
        self.sp_div.setDecimals(2)
        self.sp_div.setValue(float(st.get("diversify") or 0.0))
        self.sp_div.setToolTip(
            "0 — строгая тема вечера, 0.5–0.8 — заметно разбавить подборку")
        form.addRow("Разнообразие подбора:", self.sp_div)
        self.ed_bpm = QLineEdit()
        self.ed_bpm.setPlaceholderText("авто (от первого трека)")
        tb = st.get("target_bpm")
        if tb:
            self.ed_bpm.setText(f"{float(tb):.1f}")
        self.ed_bpm.setToolTip(
            "Целевой BPM для подбора; пусто — автоматически")
        form.addRow("Целевой BPM:", self.ed_bpm)
        self.sp_horizon = QSpinBox()
        self.sp_horizon.setRange(2, 12)
        self.sp_horizon.setValue(int(st.get("auto_horizon") or 4))
        self.sp_horizon.setToolTip(
            "Сколько треков Director держит в очереди впереди")
        form.addRow("Глубина очереди:", self.sp_horizon)
        self.ck_clear_skips = QCheckBox(
            "Сбросить контекстные пропуски «не в тему» этого вечера")
        form.addRow(self.ck_clear_skips)
        root.addLayout(form)
        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        bb.button(QDialogButtonBox.Ok).setText("Применить")
        bb.button(QDialogButtonBox.Cancel).setText("Отмена")
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        root.addWidget(bb)

    def result_settings(self) -> dict:
        return {
            "adaptive": bool(self.ck_adaptive.isChecked()),
            "learn_from_user": bool(self.ck_learn.isChecked()),
            "energy_shift": float(self.sp_energy.value()),
            "diversify": float(self.sp_div.value()),
            "target_bpm": self.ed_bpm.text().strip(),
            "auto_horizon": int(self.sp_horizon.value()),
            "reset_context_skips": bool(self.ck_clear_skips.isChecked()),
        }


def _ekey(t) -> str:
    if isinstance(t, dict):
        return str(t.get("key") or t.get("path") or "").replace("\\", "/").lower()
    return str(t or "").replace("\\", "/").lower()


class PhaseTimeline(QWidget):
    """Горизонтальный таймлайн фаз: доли, прогресс, маркер реального времени."""

    phase_clicked = Signal(int)

    def __init__(self):
        super().__init__()
        self.setMinimumHeight(104)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.setMouseTracking(True)
        self.setCursor(Qt.PointingHandCursor)
        self.setToolTip("Кликните по фазе, чтобы выбрать её и изменить число треков")
        self.phases: list[dict] = []
        self.time_progress: float | None = None
        self.energy_target: float = 0.0
        self.energy_shift: float = 0.0
        self.world_summary: str = ""
        self.active_idx: int = 0
        self.selected_idx: int = -1
        self._rects: list[tuple[float, float]] = []

    def set_data(self, progress: dict) -> None:
        self.phases = list(progress.get("phases") or [])
        self.time_progress = progress.get("time_progress")
        self.energy_target = float(progress.get("energy_target") or 0.0)
        self.energy_shift = float(progress.get("energy_shift") or 0.0)
        self.world_summary = str(progress.get("world_summary") or "")
        self.active_idx = int(progress.get("phase_idx") or 0)
        if self.selected_idx >= len(self.phases):
            self.selected_idx = -1
        self.update()

    def set_selected(self, idx: int) -> None:
        self.selected_idx = int(idx) if idx is not None else -1
        self.update()

    def _phase_at(self, x: float) -> int:
        for i, (left, width) in enumerate(self._rects):
            if left <= x <= left + width:
                return i
        return -1

    def mousePressEvent(self, e):  # noqa: N802
        if e.button() == Qt.LeftButton:
            idx = self._phase_at(float(e.position().x()))
            if idx >= 0:
                self.selected_idx = idx
                self.update()
                self.phase_clicked.emit(idx)
        super().mousePressEvent(e)

    def paintEvent(self, e):  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, True)
        w, h = self.width(), self.height()
        p.fillRect(self.rect(), QColor(PANEL))
        p.setPen(QPen(QColor(BORDER), 1))
        p.drawRoundedRect(QRectF(0.5, 0.5, w - 1, h - 1), 6, 6)
        phases = self.phases
        self._rects = []
        if not phases:
            p.setPen(QColor(DIM))
            p.drawText(self.rect(), Qt.AlignCenter,
                       "Опиши вечер или выбери шаблон — Director построит фазы")
            return
        pad = 10
        gap = 6
        top = 8
        blocks_h = h - 40
        avail = max(100, w - pad * 2 - gap * (len(phases) - 1))
        shares = [max(0.0, float(ph.get("share") or 0.0)) for ph in phases]
        tot = sum(shares) or 1.0
        x = float(pad)
        font_b = QFont(self.font())
        font_b.setBold(True)
        font_s = QFont(self.font())
        font_s.setPointSizeF(max(7.0, font_s.pointSizeF() - 1.0))
        for i, ph in enumerate(phases):
            bw = avail * (shares[i] / tot)
            self._rects.append((x, bw))
            rect = QRectF(x, top, bw, blocks_h)
            active = i == self.active_idx
            selected = i == self.selected_idx
            done = str(ph.get("status") or "") == "done"
            base = QColor(PANEL_ALT)
            if active:
                base = QColor(30, 58, 95)
            elif selected:
                base = QColor(48, 42, 28)
            p.setPen(Qt.NoPen)
            p.setBrush(base)
            p.drawRoundedRect(rect, 5, 5)
            planned = max(1, int(ph.get("planned") or 1))
            consumed = int(ph.get("consumed") or 0)
            frac = min(1.0, consumed / planned)
            if frac > 0:
                fill = QRectF(rect.left(), rect.bottom() - rect.height() * frac,
                              rect.width(), rect.height() * frac)
                fc = QColor(OK if done else ACCENT)
                fc.setAlpha(70)
                p.setBrush(fc)
                p.drawRoundedRect(fill, 5, 5)
            p.setBrush(Qt.NoBrush)
            pen_color = WARN if selected else (OK if done else (ACCENT if active else BORDER))
            p.setPen(QPen(QColor(pen_color), 2 if (active or selected) else 1))
            p.drawRoundedRect(rect, 5, 5)
            p.setPen(QColor(TEXT if (active or selected) else DIM))
            p.setFont(font_b)
            label = str(ph.get("label") or "")
            fm = p.fontMetrics()
            el = fm.elidedText(label, Qt.ElideRight, int(max(20, bw - 12)))
            p.drawText(QRectF(x + 6, top + 4, bw - 12, 18),
                       Qt.AlignLeft | Qt.AlignVCenter, el)
            p.setFont(font_s)
            p.setPen(QColor(DIM))
            line2 = f"{consumed}/{int(ph.get('planned') or 0)}"
            if ph.get("start_local"):
                line2 += f" · {ph['start_local']}–{ph.get('end_local', '')}"
            el2 = fm.elidedText(line2, Qt.ElideRight, int(max(20, bw - 12)))
            p.drawText(QRectF(x + 6, top + 22, bw - 12, 16),
                       Qt.AlignLeft | Qt.AlignVCenter, el2)
            x += bw + gap
        if self.time_progress is not None:
            tx = pad + (w - pad * 2) * max(0.0, min(1.0, float(self.time_progress)))
            p.setPen(QPen(QColor(WARN), 2, Qt.DashLine))
            p.drawLine(int(tx), top - 2, int(tx), top + blocks_h + 2)
        # нижняя строка: энергия/время
        p.setFont(font_s)
        p.setPen(QColor(DIM))
        bar_y = h - 20
        p.drawText(QRectF(pad, bar_y - 2, 190, 18), Qt.AlignLeft | Qt.AlignVCenter,
                   "цель энергии")
        bar = QRectF(pad + 92, bar_y + 2, max(60, w - pad * 2 - 280), 10)
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(PANEL_ALT))
        p.drawRoundedRect(bar, 4, 4)
        p.setBrush(QColor(ACCENT))
        fw = bar.width() * max(0.0, min(1.0, self.energy_target))
        p.drawRoundedRect(QRectF(bar.left(), bar.top(), fw, bar.height()), 4, 4)
        txt = (f"{self.energy_target:.2f} · сдвиг {self.energy_shift:+.2f}")
        p.setPen(QColor(TEXT))
        p.drawText(QRectF(bar.right() + 8, bar_y - 2, 150, 18),
                   Qt.AlignLeft | Qt.AlignVCenter, txt)


class DirectorWindow(QWidget):
    start_requested = Signal(dict)
    command_requested = Signal(str, object)
    retry_llm_requested = Signal()

    def __init__(self):
        super().__init__(None)
        self.setWindowTitle("autodj — Director")
        self.setObjectName("Root")
        self.setAttribute(Qt.WA_StyledBackground, True)
        self.resize(1240, 860)
        self.setMinimumSize(1000, 700)
        self.session_active = False
        self._busy = False
        self._chat_busy = False
        self._setup_lock = False
        self._pending_actions: list = []
        self._last_progress: dict = {}
        self._current: dict = {}
        self._upcoming: list[dict] = []
        self._quick_buttons: list[QPushButton] = []
        self._transport_buttons: list[QPushButton] = []
        self._queue_buttons: list[QPushButton] = []
        self._playing = False
        self._auto = False
        self._mode = "advisor"
        self._selected_phase = -1
        self._can_rate = False
        self._insight_dialog = None
        self._llm_loading = False
        self._llm_text = ""
        self._llm_started = 0.0
        self._llm_timer = QTimer(self)
        self._llm_timer.setInterval(400)
        self._llm_timer.timeout.connect(self._tick_llm_status)

        root = QVBoxLayout(self)
        root.setContentsMargins(10, 10, 10, 10)
        root.setSpacing(8)

        # --- шапка ---
        head = QHBoxLayout()
        title = QLabel("🎛 Director")
        title.setObjectName("tag")
        self.llm_spin = Spinner(self, 14)
        self.lbl_llm = QLabel("9B: не запущена")
        self.lbl_llm.setObjectName("dim")
        self.btn_llm_retry = QPushButton("↻ 9B")
        self.btn_llm_retry.setToolTip("Повторить запуск локальной 9B-модели")
        self.btn_llm_retry.setVisible(False)
        self.btn_llm_retry.clicked.connect(
            lambda *_: self.retry_llm_requested.emit())
        self.lbl_world = QLabel("")
        self.lbl_world.setObjectName("dim")
        self.lbl_status = QLabel("вечер не запущен")
        self.lbl_status.setObjectName("dim")
        self.lbl_status.setWordWrap(True)
        head.addWidget(title)
        head.addSpacing(8)
        head.addWidget(self.llm_spin)
        head.addWidget(self.lbl_llm)
        head.addWidget(self.btn_llm_retry)
        head.addSpacing(8)
        head.addWidget(self.lbl_world, 1)
        head.addWidget(self.lbl_status, 1)
        root.addLayout(head)

        # --- индикатор активной операции (думает / строит / загружает) ---
        self.activity = ActivityBar(self)
        root.addWidget(self.activity)

        # --- панель запуска ---
        setup = QFrame()
        setup.setObjectName("panel")
        setup.setAttribute(Qt.WA_StyledBackground, True)
        sv = QVBoxLayout(setup)
        sv.setContentsMargins(10, 8, 10, 8)
        sv.setSpacing(6)
        self.ed_desc = QPlainTextEdit()
        self.ed_desc.setPlaceholderText(
            "Опиши вечер своими словами: «корпоратив 40+, 22:00–02:00, начать "
            "спокойно, к 23:30 танцпол, побольше русской попсы и диско, без "
            "тяжёлого рэпа»")
        self.ed_desc.setFixedHeight(58)
        self.ed_desc.setStyleSheet(
            f"QPlainTextEdit {{ background: {PANEL_ALT}; color: {TEXT}; "
            f"border: 1px solid {BORDER}; border-radius: 4px; padding: 6px; "
            f"selection-background-color: {ACCENT}; selection-color: #0B0B0B; }}"
            f"QPlainTextEdit:focus {{ border-color: {ACCENT}; }}")
        sv.addWidget(self.ed_desc)
        row = QHBoxLayout()
        row.setSpacing(6)
        row.addWidget(QLabel("шаблон"))
        self.ed_template = QComboBox()
        self.ed_template.addItem("По описанию — 9B выберет шаблон", "")
        for key, name, desc in template_list():
            self.ed_template.addItem(name, key)
            self.ed_template.setItemData(
                self.ed_template.count() - 1, desc, Qt.ToolTipRole)
        row.addWidget(self.ed_template, 1)
        row.addWidget(QLabel("треков"))
        self.ed_n = QSpinBox()
        self.ed_n.setRange(0, 40)
        self.ed_n.setValue(0)
        self.ed_n.setSpecialValueText("авто")
        self.ed_n.setToolTip(
            "Количество треков вечера. «авто» = по времени вечера/описанию "
            "(рекомендуется для длинных вечеров).")
        row.addWidget(self.ed_n)
        row.addWidget(QLabel("BPM"))
        self.ed_bpm = QLineEdit()
        self.ed_bpm.setPlaceholderText("авто")
        self.ed_bpm.setFixedWidth(56)
        row.addWidget(self.ed_bpm)
        row.addWidget(QLabel("режим"))
        self.ed_mode = QComboBox()
        for key, label in (("advisor", "Советник"), ("auto", "Авто"),
                           ("manual", "Вручную")):
            self.ed_mode.addItem(label, key)
        self.ed_mode.setToolTip(
            "Авто — Director сам применяет действия и продлевает очередь\n"
            "Советник — предлагает действия, применяешь кнопкой\n"
            "Вручную — только отвечает и анализирует")
        row.addWidget(self.ed_mode)
        self.ed_learn = QCheckBox("учиться у тебя")
        self.ed_learn.setChecked(True)
        self.ed_learn.setToolTip(
            "Оценки, запросы и правила из чата попадают в память Director "
            "и учитываются в следующих выборах/вечерах (можно менять на ходу)")
        self.ed_mode.currentIndexChanged.connect(self._on_mode_changed)
        self.ed_learn.toggled.connect(self._on_learn_toggled)
        row.addWidget(self.ed_learn)
        row.addStretch(1)
        self.btn_start = QPushButton("▶ Начать вечер")
        self.btn_start.setObjectName("PrimaryBtn")
        self.btn_start.setCursor(Qt.PointingHandCursor)
        self.btn_start.clicked.connect(self._on_start)
        row.addWidget(self.btn_start)
        sv.addLayout(row)
        root.addWidget(setup)

        # --- транспорт: управление музыкой прямо из окна Director ---
        tbar = QHBoxLayout()
        tbar.setSpacing(6)
        tlab = QLabel("музыка")
        tlab.setObjectName("knob")
        tbar.addWidget(tlab)
        self.btn_play = QPushButton("▶ Играть")
        self.btn_play.setObjectName("PrimaryBtn")
        self.btn_play.setToolTip("Пауза / продолжить воспроизведение (пробел в главном окне)")
        self.btn_play.clicked.connect(lambda: self._transport("transport_play_pause"))
        self.btn_next = QPushButton("⏭ Дальше")
        self.btn_next.setToolTip("Перейти к следующему треку очереди (плавный переход)")
        self.btn_next.clicked.connect(lambda: self._transport("transport_next"))
        self.btn_auto = QPushButton("AUTO: выкл")
        self.btn_auto.setCheckable(True)
        self.btn_auto.setToolTip(
            "Автоматически играть и сводить очередь дальше; включён по умолчанию "
            "для вечера Director")
        self.btn_auto.clicked.connect(
            lambda *_: self._transport("set_auto", bool(self.btn_auto.isChecked())))
        self.btn_play_sel = QPushButton("▶ выбранный")
        self.btn_play_sel.setToolTip("Запустить выбранный трек из очереди (или двойной клик)")
        self.btn_play_sel.clicked.connect(self._play_selected)
        self.btn_preview = QPushButton("🎧 Слушать")
        self.btn_preview.setToolTip(
            "Прослушать выбранный трек очереди (или текущий) 10 секунд — "
            "не меняя очередь и деку")
        self.btn_preview.clicked.connect(self._preview_selected)
        self.btn_stop_preview = QPushButton("⏹")
        self.btn_stop_preview.setToolTip("Остановить прослушивание")
        self.btn_stop_preview.clicked.connect(
            lambda *_: self.command_requested.emit("stop_preview", None))
        self.btn_rate_good = QPushButton("👍 Переход")
        self.btn_rate_good.setToolTip(
            "Оценить последний/запланированный переход как удачный — "
            "Director запомнит пару")
        self.btn_rate_good.clicked.connect(
            lambda *_: self.command_requested.emit("rate_transition", 1))
        self.btn_rate_bad = QPushButton("👎 Переход")
        self.btn_rate_bad.setToolTip(
            "Оценить переход как неудачный — Director запомнит несочетаемость "
            "пары и подберёт иначе")
        self.btn_rate_bad.clicked.connect(
            lambda *_: self.command_requested.emit("rate_transition", -1))
        self.btn_insight = QPushButton("🧠 Что видит")
        self.btn_insight.setToolTip(
            "Показать, что Director видит и почему выбирает: цель фазы, запас "
            "треков, очередь и стыки, контекст 9B, реакции и память")
        self.btn_insight.clicked.connect(self._request_insight)
        self.btn_settings = QPushButton("⚙ Настройки")
        self.btn_settings.setToolTip(
            "Настройки вечера: адаптация к отклику, разнообразие, энергия, "
            "целевой BPM, глубина очереди")
        self.btn_settings.clicked.connect(self._open_settings)
        for b in (self.btn_play, self.btn_next, self.btn_auto,
                  self.btn_play_sel, self.btn_preview,
                  self.btn_stop_preview, self.btn_rate_good,
                  self.btn_rate_bad, self.btn_insight, self.btn_settings):
            self._transport_buttons.append(b)
            tbar.addWidget(b)
        tbar.addStretch(1)
        root.addLayout(tbar)

        # --- тело: слева вечер, справа чат ---
        body = QHBoxLayout()
        body.setSpacing(8)
        root.addLayout(body, 1)

        left = QVBoxLayout()
        left.setSpacing(8)
        body.addLayout(left, 3)

        self.timeline = PhaseTimeline()
        self.timeline.phase_clicked.connect(self._on_phase_selected)
        left.addWidget(self.timeline)

        self.lbl_phase = QLabel("")
        self.lbl_phase.setObjectName("name")
        self.lbl_meta = QLabel("")
        self.lbl_meta.setObjectName("dim")
        self.lbl_meta.setWordWrap(True)
        left.addWidget(self.lbl_phase)
        left.addWidget(self.lbl_meta)

        # --- выбор и изменение размера фазы (число треков) ---
        phrow = QHBoxLayout()
        phrow.setSpacing(5)
        plab = QLabel("фаза")
        plab.setObjectName("knob")
        phrow.addWidget(plab)
        self.cb_phase = QComboBox()
        self.cb_phase.setToolTip(
            "Выберите фазу (или кликните по ней на таймлайне). "
            "«−1 трек» / «+1 трек» меняют число песен в фазе — лишние "
            "переходят соседней фазе.")
        self.cb_phase.currentIndexChanged.connect(self._on_phase_combo_changed)
        phrow.addWidget(self.cb_phase, 1)
        self.btn_phase_minus = QPushButton("−1 трек")
        self.btn_phase_minus.setToolTip("Уменьшить выбранную фазу на 1 песню")
        self.btn_phase_minus.clicked.connect(lambda: self._phase_adjust(-1))
        self.btn_phase_plus = QPushButton("+1 трек")
        self.btn_phase_plus.setToolTip("Увеличить выбранную фазу на 1 песню")
        self.btn_phase_plus.clicked.connect(lambda: self._phase_adjust(1))
        self.btn_phase_current = QPushButton("▶ Сделать текущей")
        self.btn_phase_current.setToolTip(
            "Перейти к выбранной фазе прямо сейчас и пересобрать очередь")
        self.btn_phase_current.clicked.connect(self._phase_make_current)
        for b in (self.btn_phase_minus, self.btn_phase_plus,
                  self.btn_phase_current):
            self._queue_buttons.append(b)
            phrow.addWidget(b)
        left.addLayout(phrow)
        self.lbl_phase_sel = QLabel("")
        self.lbl_phase_sel.setObjectName("dim")
        left.addWidget(self.lbl_phase_sel)
        self.lbl_see = QLabel("")
        self.lbl_see.setObjectName("dim")
        self.lbl_see.setWordWrap(True)
        left.addWidget(self.lbl_see)
        self.lbl_reaction = QLabel("")
        self.lbl_reaction.setObjectName("dim")
        self.lbl_reaction.setWordWrap(True)
        left.addWidget(self.lbl_reaction)

        crow = QHBoxLayout()
        crow.setSpacing(5)
        self.btn_more = QPushButton("⚡ Энергичнее")
        self.btn_more.clicked.connect(lambda: self._quick("more_energy"))
        self.btn_calm = QPushButton("🌙 Спокойнее")
        self.btn_calm.clicked.connect(lambda: self._quick("calmer"))
        self.btn_not = QPushButton("🙅 Не то")
        self.btn_not.setToolTip("Убрать выбранный трек из очереди и больше не ставить")
        self.btn_not.clicked.connect(lambda: self._quick("not_this"))
        self.btn_next_phase = QPushButton("→ Следующая фаза")
        self.btn_next_phase.clicked.connect(lambda: self._quick("next_phase"))
        self.btn_extend = QPushButton("+30 мин")
        self.btn_extend.clicked.connect(lambda: self._quick("extend_time", 30))
        self.btn_pause = QPushButton("⏸ Держать")
        self.btn_pause.setCheckable(True)
        self.btn_pause.setToolTip("Приостановить/продолжить автоматическое продление очереди")
        self.btn_pause.clicked.connect(self._on_pause_clicked)
        self.btn_like = QPushButton("👍")
        self.btn_like.setToolTip("Нравится текущий/выбранный трек — запомнить вкус")
        self.btn_like.clicked.connect(lambda: self._quick("like"))
        self.btn_dislike = QPushButton("👎")
        self.btn_dislike.setToolTip("Не нравится — запомнить и реже ставить")
        self.btn_dislike.clicked.connect(lambda: self._quick("dislike"))
        self.btn_fill = QPushButton("↻ Ещё треков")
        self.btn_fill.setToolTip("Добрать следующие треки текущей фазы в очередь")
        self.btn_fill.clicked.connect(lambda: self._quick("fill", 4))
        for b in (self.btn_more, self.btn_calm, self.btn_not, self.btn_next_phase,
                  self.btn_extend, self.btn_pause, self.btn_like, self.btn_dislike,
                  self.btn_fill):
            self._quick_buttons.append(b)
            crow.addWidget(b)
        left.addLayout(crow)

        qhead = QHBoxLayout()
        ql = QLabel("Очередь Director")
        ql.setObjectName("knob")
        self.lbl_count = QLabel("")
        self.lbl_count.setObjectName("dim")
        qhead.addWidget(ql)
        qhead.addStretch(1)
        qhead.addWidget(self.lbl_count)
        left.addLayout(qhead)

        self.lbl_now = QLabel("сейчас ничего не играет")
        self.lbl_now.setObjectName("dim")
        self.lbl_now.setWordWrap(True)
        left.addWidget(self.lbl_now)

        self.upcoming_list = QListWidget()
        self.upcoming_list.setMinimumHeight(120)
        self.upcoming_list.currentItemChanged.connect(self._on_queue_selected)
        self.upcoming_list.itemDoubleClicked.connect(self._on_queue_double_click)
        left.addWidget(self.upcoming_list, 1)

        # --- действия с выбранным треком очереди ---
        qact = QHBoxLayout()
        qact.setSpacing(5)
        self.btn_accept = QPushButton("👍 Принять")
        self.btn_accept.setToolTip(
            "Согласиться с выбранным треком: оставить в очереди и запомнить вкус")
        self.btn_accept.clicked.connect(lambda: self._queue_action("accept"))
        self.btn_reject = QPushButton("↪ Заменить")
        self.btn_reject.setToolTip(
            "Не в тему / не сочетается с текущим моментом или фазой: убрать "
            "из очереди и подобрать замену. Это НЕ «нелюбимый трек» — "
            "глобальный вкус не портится, в другой фазе трек доступен")
        self.btn_reject.clicked.connect(lambda: self._queue_action("reject"))
        self.btn_remove = QPushButton("🙅 Убрать")
        self.btn_remove.setToolTip(
            "Убрать выбранный трек из очереди и не ставить его в этом вечере")
        self.btn_remove.clicked.connect(lambda: self._queue_action("remove"))
        for b in (self.btn_accept, self.btn_reject, self.btn_remove):
            self._queue_buttons.append(b)
            qact.addWidget(b)
        left.addLayout(qact)

        mvrow = QHBoxLayout()
        mvrow.setSpacing(5)
        mlab = QLabel("выбранный трек →")
        mlab.setObjectName("knob")
        mvrow.addWidget(mlab)
        self.cb_track_phase = QComboBox()
        self.cb_track_phase.setToolTip(
            "В какую фазу перенести выбранный трек (число песен фаз изменится)")
        mvrow.addWidget(self.cb_track_phase, 1)
        self.btn_move_phase = QPushButton("Перенести в фазу")
        self.btn_move_phase.setToolTip("Перенести выбранный трек в выбранную фазу")
        self.btn_move_phase.clicked.connect(self._move_selected_phase)
        self._queue_buttons.append(self.btn_move_phase)
        mvrow.addWidget(self.btn_move_phase)
        left.addLayout(mvrow)

        card = QFrame()
        card.setObjectName("panel")
        card.setAttribute(Qt.WA_StyledBackground, True)
        cl = QVBoxLayout(card)
        cl.setContentsMargins(10, 8, 10, 8)
        self.lbl_card = QLabel("Выбери трек в очереди — здесь будет карточка и "
                               "объяснение, почему он здесь.")
        self.lbl_card.setObjectName("dim")
        self.lbl_card.setWordWrap(True)
        cl.addWidget(self.lbl_card)
        left.addWidget(card)

        # --- чат ---
        chat_panel = QFrame()
        chat_panel.setObjectName("panel")
        chat_panel.setAttribute(Qt.WA_StyledBackground, True)
        cv = QVBoxLayout(chat_panel)
        cv.setContentsMargins(10, 8, 10, 10)
        cv.setSpacing(6)
        ctitle = QLabel("Чат с Director")
        ctitle.setObjectName("knob")
        cv.addWidget(ctitle)
        self.chat = QTextBrowser()
        self.chat.setOpenExternalLinks(False)
        self.chat.setStyleSheet(
            f"QTextBrowser {{ background: {PANEL_ALT}; color: {TEXT}; "
            f"border: 1px solid {BORDER}; border-radius: 4px; padding: 6px; "
            f"font-size: 12px; selection-background-color: {ACCENT}; "
            f"selection-color: #0B0B0B; }}")
        cv.addWidget(self.chat, 1)
        chips = QHBoxLayout()
        chips.setSpacing(4)
        for text in ("Что дальше?", "О чём следующий?", "Почему этот трек?",
                     "Сколько осталось?"):
            b = QPushButton(text)
            b.clicked.connect(lambda *_, t=text: self._send_chat(t))
            chips.addWidget(b)
        cv.addLayout(chips)
        self.proposal_bar = QFrame()
        self.proposal_bar.setStyleSheet(
            f"QFrame {{ background: #1B2A20; border: 1px solid {OK}; "
            "border-radius: 4px; }}")
        pl = QHBoxLayout(self.proposal_bar)
        pl.setContentsMargins(8, 4, 8, 4)
        self.lbl_proposal = QLabel("")
        self.lbl_proposal.setWordWrap(True)
        pl.addWidget(self.lbl_proposal, 1)
        self.btn_apply = QPushButton("Применить")
        self.btn_apply.clicked.connect(self._apply_proposal)
        self.btn_reject = QPushButton("Отклонить")
        self.btn_reject.clicked.connect(self._reject_proposal)
        pl.addWidget(self.btn_apply)
        pl.addWidget(self.btn_reject)
        self.proposal_bar.setVisible(False)
        cv.addWidget(self.proposal_bar)
        irow = QHBoxLayout()
        self.chat_input = QLineEdit()
        self.chat_input.setPlaceholderText(
            "Напиши Director: «к 23:30 сделай танцпол», «спокойнее», «убери этот трек»…")
        self.chat_input.setStyleSheet(
            f"QLineEdit {{ background: {PANEL_ALT}; color: {TEXT}; "
            f"border: 1px solid {BORDER}; border-radius: 4px; padding: 6px 8px; "
            f"selection-background-color: {ACCENT}; selection-color: #0B0B0B; }}"
            f"QLineEdit:focus {{ border-color: {ACCENT}; }}")
        self.chat_input.returnPressed.connect(self._on_send)
        self.btn_send = QPushButton("Отправить")
        self.btn_send.setObjectName("PrimaryBtn")
        self.btn_send.clicked.connect(self._on_send)
        irow.addWidget(self.chat_input, 1)
        irow.addWidget(self.btn_send)
        cv.addLayout(irow)
        body.addWidget(chat_panel, 2)

        self._sync_controls_enabled()
        self._append_chat("system",
                          "Director готов. Опиши вечер или выбери шаблон и нажми "
                          "«Начать вечер». Дальше можно управлять словами или кнопками.")

    # --- настройка/управление ---------------------------------------------

    def sync_setup(self, state: dict) -> None:
        self._setup_lock = True
        try:
            self.ed_desc.setPlainText(str(state.get("description") or ""))
            key = str(state.get("template_key") or "")
            if state.get("template_auto") and str(state.get("description") or "").strip():
                # шаблон выбрала 9B по описанию — оставляем «по описанию»
                self.ed_template.setCurrentIndex(0)
            else:
                idx = self.ed_template.findData(key)
                self.ed_template.setCurrentIndex(idx if idx >= 0 else 0)
            try:
                self.ed_n.setValue(int(state.get("n_tracks") or 14))
            except (TypeError, ValueError):
                pass
            mode = str(state.get("mode") or "advisor")
            mi = self.ed_mode.findData(mode)
            if mi >= 0:
                self.ed_mode.setCurrentIndex(mi)
            self.ed_learn.setChecked(bool(state.get("learn_from_user", True)))
            tbm = state.get("target_bpm")
            self.ed_bpm.setText(f"{float(tbm):.1f}" if tbm else "")
        finally:
            self._setup_lock = False

    def _on_mode_changed(self, _idx: int = 0) -> None:
        if self._setup_lock or not self.session_active:
            return
        mode = str(self.ed_mode.currentData() or "advisor")
        self.command_requested.emit("set_mode", mode)

    def _on_learn_toggled(self, on: bool) -> None:
        if self._setup_lock or not self.session_active:
            return
        self.command_requested.emit("set_learn", bool(on))

    def _sync_controls_enabled(self) -> None:
        on = bool(self.session_active and not self._busy and not self._chat_busy)
        manual = str(getattr(self, "_mode", "advisor")) == "manual"
        for b in self._quick_buttons:
            # в режиме «Вручную» Director только отвечает и анализирует
            b.setEnabled(bool(on and not manual))
        for b in self._transport_buttons:
            b.setEnabled(bool(self.session_active))
        self._sync_rate_buttons()
        self.btn_start.setEnabled(not self._busy and not self._chat_busy)
        chat_on = bool(self.session_active and not self._chat_busy and not self._busy)
        self.chat_input.setEnabled(chat_on)
        self.btn_send.setEnabled(chat_on)
        if not self._chat_busy:
            self.btn_send.setText("Отправить")
        self._sync_queue_action_state()

    def _sync_queue_action_state(self) -> None:
        base = bool(self.session_active and not self._busy and not self._chat_busy)
        has_sel = self._selected_upcoming() is not None
        for b in (self.btn_accept, self.btn_reject, self.btn_remove,
                  self.btn_move_phase):
            try:
                b.setEnabled(bool(base and has_sel))
            except Exception:  # noqa: BLE001
                pass
        phases = list(self._last_progress.get("phases") or [])
        ps = int(self._selected_phase)
        has_phase = bool(base and 0 <= ps < len(phases))
        for b in (self.btn_phase_minus, self.btn_phase_plus):
            try:
                b.setEnabled(has_phase)
            except Exception:  # noqa: BLE001
                pass
        active = int(self._last_progress.get("phase_idx") or 0)
        try:
            self.btn_phase_current.setEnabled(bool(has_phase and ps != active))
            self.cb_phase.setEnabled(bool(self.session_active))
            self.cb_track_phase.setEnabled(bool(base and has_sel))
        except Exception:  # noqa: BLE001
            pass

    def _sync_rate_buttons(self) -> None:
        can = bool(self.session_active and self._can_rate
                   and not self._busy and not self._chat_busy)
        for b in (getattr(self, "btn_rate_good", None),
                  getattr(self, "btn_rate_bad", None)):
            if b is None:
                continue
            try:
                b.setEnabled(can)
            except Exception:  # noqa: BLE001
                pass

    def _update_insight_lines(self, pr: dict) -> None:
        pr = pr or {}
        if not pr:
            self.lbl_see.setText("")
            self.lbl_reaction.setText("")
            return
        roles = ", ".join(str(r) for r in (pr.get("phase_roles") or []))
        lo = pr.get("phase_bpm_min") or 0
        hi = pr.get("phase_bpm_max") or 0
        rem = max(0, int(pr.get("phase_planned") or 0)
                  - int(pr.get("phase_consumed") or 0))
        bits = [
            f"Видит: фаза «{pr.get('phase_label') or '—'}»",
            f"роли: {roles or '—'}",
            f"BPM {lo}–{hi}",
            f"цель энергии {float(pr.get('energy_target') or 0):.2f}",
            f"осталось в фазе: {rem}",
            "адаптация: " + ("вкл" if pr.get("adaptive", True) else "выкл"),
        ]
        try:
            div = float(pr.get("diversify") or 0.0)
            if div > 0.01:
                bits.append(f"разнообразие {div:.2f}")
        except (TypeError, ValueError):
            pass
        cs = int(pr.get("context_skips_count") or 0)
        if cs:
            bits.append(f"не в тему в фазе: {cs}")
        self.lbl_see.setText(" · ".join(bits))
        recent = [r for r in (pr.get("reactions") or [])
                  if isinstance(r, dict)][-2:]
        if recent:
            self.lbl_reaction.setText(
                "Реакция: " + " · ".join(_reaction_text(r) for r in recent))
        else:
            self.lbl_reaction.setText(
                "Реакция: пока пусто — 👍/↪/🙅, пропуск трека и оценки "
                "перехода появятся здесь")

    def _selected_upcoming(self) -> dict | None:
        it = self.upcoming_list.currentItem()
        if it is None:
            return None
        k = str(it.data(Qt.UserRole) or "")
        for t in self._upcoming:
            if _ekey(t) == k:
                return t
        return None

    def _selected_upcoming_key(self) -> str | None:
        t = self._selected_upcoming()
        return _ekey(t) if t else None

    def begin_activity(self, key: str, text: str = "", pct=None) -> None:
        try:
            self.activity.begin(str(key), str(text or "Выполняется…"), pct,
                               cancellable=False)
        except Exception:  # noqa: BLE001
            pass

    def update_activity(self, key: str, text: str | None = None,
                        pct=None) -> None:
        try:
            pct_val = None if pct is None else float(pct)
            if pct_val is not None and pct_val < 0:
                pct_val = None
            self.activity.update(str(key), text, pct_val)
        except Exception:  # noqa: BLE001
            pass

    def end_activity(self, key: str, ok: bool = True, text: str = "") -> None:
        try:
            self.activity.end(str(key), bool(ok), str(text or ""))
        except Exception:  # noqa: BLE001
            pass

    def set_busy(self, busy: bool, msg: str = "", pct=None) -> None:
        self._busy = bool(busy)
        if busy:
            if msg:
                self.lbl_status.setText(str(msg))
            self.begin_activity("busy", msg or "Director работает…", pct)
        else:
            self.end_activity("busy", True, "Готово")
        self._sync_controls_enabled()

    def set_session_active(self, active: bool) -> None:
        self.session_active = bool(active)
        self.btn_start.setText("▶ Начать заново" if active else "▶ Начать вечер")
        self._sync_controls_enabled()

    def set_status(self, msg: str) -> None:
        self.lbl_status.setText(str(msg))

    def _tick_llm_status(self) -> None:
        if not self._llm_loading:
            self._llm_timer.stop()
            return
        base = str(self._llm_text or "9B: загружаю…").rstrip("… .")
        try:
            el = max(0.0, time.monotonic() - self._llm_started)
        except Exception:  # noqa: BLE001
            el = 0.0
        dots = "." * (1 + int(el * 2.5) % 3)
        txt = f"{base}{dots}"
        if el >= 1.0:
            txt += f" {el:.0f} с"
        self.lbl_llm.setText(txt)

    def set_llm_status(self, ok: bool | None, text: str = "") -> None:
        if ok is True:
            self._llm_loading = False
            self._llm_timer.stop()
            self.llm_spin.stop()
            self.llm_spin.hide()
            self.lbl_llm.setText("9B: готова")
            self.lbl_llm.setStyleSheet(f"color: {OK};")
            try:
                self.btn_llm_retry.setVisible(False)
            except Exception:  # noqa: BLE001
                pass
        elif ok is False:
            self._llm_loading = False
            self._llm_timer.stop()
            self.llm_spin.stop()
            self.llm_spin.hide()
            self.lbl_llm.setText(text or "9B: недоступна")
            self.lbl_llm.setStyleSheet(f"color: {WARN};")
            try:
                self.btn_llm_retry.setVisible(True)
            except Exception:  # noqa: BLE001
                pass
        else:
            self._llm_loading = True
            self._llm_text = text or "9B: загружаю…"
            self._llm_started = time.monotonic()
            self.lbl_llm.setText(self._llm_text)
            self.lbl_llm.setStyleSheet(f"color: {DIM};")
            self.llm_spin.start()
            self._llm_timer.start()
            try:
                self.btn_llm_retry.setVisible(False)
            except Exception:  # noqa: BLE001
                pass

    def set_chat_busy(self, busy: bool, ok: bool = True, text: str = "") -> None:
        self._chat_busy = bool(busy)
        if busy:
            self.begin_activity("chat", "Director думает…", None)
            self.chat_input.setPlaceholderText(
                "Director думает… ответ появится в чате")
        else:
            self.end_activity(
                "chat", bool(ok),
                text or ("Ответ получен" if ok else "Ошибка Director"))
            self.chat_input.setPlaceholderText(
                "Напиши Director: «к 23:30 сделай танцпол», «спокойнее», "
                "«убери этот трек»…")
            self.btn_send.setText("Отправить")
        self._sync_controls_enabled()

    def _refresh_phase_controls(self, pr: dict, rebuild: bool = True) -> None:
        phases = list(pr.get("phases") or [])
        active = int(pr.get("phase_idx") or 0)
        if not phases:
            self._selected_phase = -1
        elif self._selected_phase < 0 or self._selected_phase >= len(phases):
            self._selected_phase = max(0, min(active, len(phases) - 1))
        if rebuild or self.cb_phase.count() != len(phases):
            self.cb_phase.blockSignals(True)
            self.cb_phase.clear()
            for i, p in enumerate(phases):
                self.cb_phase.addItem(str(p.get("label") or f"Фаза {i + 1}"), i)
            self.cb_phase.blockSignals(False)
            self.cb_track_phase.blockSignals(True)
            cur = self.cb_track_phase.currentData()
            self.cb_track_phase.clear()
            for i, p in enumerate(phases):
                self.cb_track_phase.addItem(
                    str(p.get("label") or f"Фаза {i + 1}"), i)
            if cur is not None:
                ci = self.cb_track_phase.findData(cur)
                if ci >= 0:
                    self.cb_track_phase.setCurrentIndex(ci)
            self.cb_track_phase.blockSignals(False)
        for i, p in enumerate(phases):
            if i >= self.cb_phase.count():
                break
            txt = (f"{p.get('label') or f'Фаза {i + 1}'} · "
                   f"{p.get('consumed', 0)}/{p.get('planned', 0)}")
            if p.get("start_local"):
                txt += f" · {p['start_local']}–{p.get('end_local', '')}"
            if self.cb_phase.itemText(i) != txt:
                self.cb_phase.setItemText(i, txt)
        self.cb_phase.blockSignals(True)
        if 0 <= self._selected_phase < self.cb_phase.count():
            self.cb_phase.setCurrentIndex(self._selected_phase)
        elif self.cb_phase.count():
            self.cb_phase.setCurrentIndex(0)
        self.cb_phase.blockSignals(False)
        self.timeline.set_selected(self._selected_phase)
        if 0 <= self._selected_phase < len(phases):
            p = phases[self._selected_phase]
            note = " · текущая" if self._selected_phase == active else ""
            self.lbl_phase_sel.setText(
                f"Выбрана «{p.get('label')}»{note}: "
                f"{p.get('consumed', 0)}/{p.get('planned', 0)} треков · "
                "«−1/+1 трек» меняет размер фазы, «Сделать текущей» переключает")
        else:
            self.lbl_phase_sel.setText("")

    def refresh(self, payload: dict) -> None:
        pr = dict(payload.get("progress") or {})
        self._last_progress = pr
        upcoming = list(payload.get("upcoming") or [])
        self._upcoming = upcoming
        self._current = dict(pr.get("current") or {})
        self._playing = bool(payload.get("playing", False))
        self._auto = bool(payload.get("auto", False))
        self._can_rate = bool(payload.get("can_rate", self._can_rate))
        self._mode = str(pr.get("mode") or getattr(self, "_mode", "advisor"))
        if self._mode == "manual":
            self._pending_actions = []
            self.proposal_bar.setVisible(False)
        self._sync_controls_enabled()
        self.btn_play.setText("❚❚ Пауза" if self._playing else "▶ Играть")
        self.btn_auto.blockSignals(True)
        self.btn_auto.setChecked(self._auto)
        self.btn_auto.setText("AUTO: вкл" if self._auto else "AUTO: выкл")
        self.btn_auto.blockSignals(False)
        self.timeline.set_data(pr)
        self._refresh_phase_controls(pr, rebuild=True)
        self._update_insight_lines(pr)
        if pr:
            self.lbl_world.setText(str(pr.get("world_summary") or ""))
            mode = _MODE_LABELS.get(str(pr.get("mode") or ""), pr.get("mode") or "")
            tlabel = str(pr.get("template_name") or "")
            phase = str(pr.get("phase_label") or "")
            self.lbl_phase.setText(
                f"Фаза «{phase}» · {pr.get('phase_consumed', 0)}/"
                f"{pr.get('phase_planned', 0)} треков · {tlabel} · режим: {mode}")
            bits = []
            st = pr.get("time_start") or ""
            en = pr.get("time_end") or ""
            if st or en:
                bits.append(f"вечер {st or '—'}–{en or '—'}")
            rem = pr.get("remaining_min")
            if rem is not None:
                if rem < 0:
                    bits.append(f"опоздание {abs(rem):.0f} мин")
                else:
                    bits.append(f"осталось {rem:.0f} мин")
            bits.append(f"энергия {float(pr.get('energy_target') or 0):.2f} "
                        f"(сдвиг {float(pr.get('energy_shift') or 0):+.2f})")
            bits.append(f"сыграно {pr.get('played_count', 0)}")
            if pr.get("paused"):
                bits.append("⏸ план удерживается")
            self.lbl_meta.setText(" · ".join(bits))
            self.btn_pause.blockSignals(True)
            self.btn_pause.setChecked(bool(pr.get("paused")))
            self.btn_pause.setText("▶ Продолжить" if pr.get("paused") else "⏸ Держать")
            self.btn_pause.blockSignals(False)

        cur = self._current
        if cur.get("name"):
            ph = f"[{cur.get('phase')}] " if cur.get("phase") else ""
            now_line = (f"▶ {ph}{cur.get('name')} · BPM {cur.get('bpm') or '—'} · "
                        f"{cur.get('camelot') or '—'} · энергия "
                        f"{float(cur.get('energy_mean') or 0):.2f}")
            if cur.get("summary"):
                now_line += f"\nО чём: {cur.get('summary')}"
            if cur.get("why"):
                now_line += f"\n{cur.get('why')}"
            self.lbl_now.setText(now_line)
        else:
            self.lbl_now.setText("сейчас ничего не играет")

        # список очереди (сохраняем выбранный ключ)
        sel_key = None
        it = self.upcoming_list.currentItem()
        if it is not None:
            sel_key = it.data(Qt.UserRole)
        liked_set = {str(k) for k in (payload.get("liked") or [])}
        self._liked_keys = liked_set
        self.upcoming_list.blockSignals(True)
        self.upcoming_list.clear()
        sel_row = -1
        for i, t in enumerate(upcoming):
            ph = str(t.get("phase") or "")
            name = str(t.get("name") or Path(str(t.get("path") or "")).stem)
            bpm = t.get("bpm")
            bpm_s = f"{float(bpm):.1f}" if bpm else "—"
            energy = t.get("energy_mean")
            e_s = f"{float(energy):.2f}" if energy is not None else "—"
            prefix = f"[{ph}] " if ph else ""
            liked = bool(t.get("liked")) or _ekey(t) in liked_set
            mark = "✓ " if liked else ""
            item = QListWidgetItem(
                f"{i + 1}. {mark}{prefix}{name}\n    {bpm_s} BPM · "
                f"{t.get('camelot') or '—'} · энергия {e_s}")
            item.setData(Qt.UserRole, _ekey(t))
            if liked:
                item.setForeground(QColor(OK))
            tip = str(t.get("why") or "")
            if t.get("summary"):
                tip = "О чём: " + str(t["summary"]) + ("\n" + tip if tip else "")
            if liked:
                tip = "✓ Принят — остаётся в очереди" + ("\n" + tip if tip else "")
            if tip:
                item.setToolTip(tip)
            self.upcoming_list.addItem(item)
            if sel_key and _ekey(t) == sel_key:
                sel_row = i
        if sel_row >= 0:
            self.upcoming_list.setCurrentRow(sel_row)
        self.upcoming_list.blockSignals(False)
        self.lbl_count.setText(
            f"в очереди впереди: {len(upcoming)}"
            + (f" · до конца фазы: {max(0, int(pr.get('phase_planned') or 0) - int(pr.get('phase_consumed') or 0))}"
               if pr else ""))
        if sel_row >= 0:
            self._on_queue_selected(self.upcoming_list.currentItem(), None)
        else:
            self._show_card(self._current, is_current=True)
        self._sync_queue_action_state()

    def refresh_live(self, payload: dict) -> None:
        """Лёгкое обновление раз в секунду: время/фаза/прогресс без пересборки очереди."""
        pr = dict(payload.get("progress") or {})
        if not pr:
            return
        self._last_progress = pr
        self._playing = bool(payload.get("playing", self._playing))
        self._auto = bool(payload.get("auto", self._auto))
        self._can_rate = bool(payload.get("can_rate", self._can_rate))
        self._mode = str(pr.get("mode") or getattr(self, "_mode", "advisor"))
        self.btn_play.setText("❚❚ Пауза" if self._playing else "▶ Играть")
        self.timeline.set_data(pr)
        self._refresh_phase_controls(pr, rebuild=False)
        self._update_insight_lines(pr)
        self._sync_rate_buttons()
        self.lbl_world.setText(str(pr.get("world_summary") or ""))
        mode = _MODE_LABELS.get(str(pr.get("mode") or ""), pr.get("mode") or "")
        tlabel = str(pr.get("template_name") or "")
        phase = str(pr.get("phase_label") or "")
        self.lbl_phase.setText(
            f"Фаза «{phase}» · {pr.get('phase_consumed', 0)}/"
            f"{pr.get('phase_planned', 0)} треков · {tlabel} · режим: {mode}")
        bits = []
        st = pr.get("time_start") or ""
        en = pr.get("time_end") or ""
        if st or en:
            bits.append(f"вечер {st or '—'}–{en or '—'}")
        rem = pr.get("remaining_min")
        if rem is not None:
            if rem < 0:
                bits.append(f"опоздание {abs(rem):.0f} мин")
            else:
                bits.append(f"осталось {rem:.0f} мин")
        bits.append(f"энергия {float(pr.get('energy_target') or 0):.2f} "
                    f"(сдвиг {float(pr.get('energy_shift') or 0):+.2f})")
        bits.append(f"сыграно {pr.get('played_count', 0)}")
        if pr.get("paused"):
            bits.append("⏸ план удерживается")
        self.lbl_meta.setText(" · ".join(bits))
        self.btn_pause.blockSignals(True)
        self.btn_pause.setChecked(bool(pr.get("paused")))
        self.btn_pause.setText("▶ Продолжить" if pr.get("paused") else "⏸ Держать")
        self.btn_pause.blockSignals(False)
        self._sync_queue_action_state()

    def selected_track_key(self, allow_current: bool = True) -> str | None:
        it = self.upcoming_list.currentItem()
        if it is not None:
            k = it.data(Qt.UserRole)
            if k:
                return str(k)
        if allow_current and self._current.get("path"):
            return _ekey(self._current)
        return None

    def _sync_track_phase_combo(self, t: dict | None) -> None:
        if not t:
            return
        idx = t.get("phase_index")
        try:
            pi = int(idx) if idx is not None else -1
        except (TypeError, ValueError):
            pi = -1
        if pi < 0 and t.get("phase"):
            pi = self.cb_track_phase.findText(str(t.get("phase")))
        if 0 <= pi < self.cb_track_phase.count():
            self.cb_track_phase.blockSignals(True)
            self.cb_track_phase.setCurrentIndex(pi)
            self.cb_track_phase.blockSignals(False)

    def _on_queue_selected(self, cur_item, prev_item=None) -> None:
        if cur_item is None:
            self._show_card(self._current, is_current=True)
            self._sync_queue_action_state()
            return
        k = str(cur_item.data(Qt.UserRole) or "")
        for t in self._upcoming:
            if _ekey(t) == k:
                self._show_card(t, is_current=False)
                self._sync_track_phase_combo(t)
                self._sync_queue_action_state()
                return
        self._show_card(self._current, is_current=True)
        self._sync_queue_action_state()

    def _show_card(self, t: dict, is_current: bool = False) -> None:
        if not t:
            self.lbl_card.setText(
                "Выбери трек в очереди — здесь будет карточка и объяснение.")
            return
        name = str(t.get("name") or Path(str(t.get("path") or "")).stem)
        lines = [
            ("▶ сейчас: " if is_current else "") + name,
            f"фаза: {t.get('phase') or '—'}"
            + (f" · роль: {t.get('phase_role')}" if t.get("phase_role") else ""),
            f"BPM: {t.get('bpm') or '—'} · ключ: {t.get('camelot') or '—'} · "
            f"энергия: {float(t.get('energy_mean') or 0):.2f}",
        ]
        if t.get("summary"):
            lines.append("о чём: " + str(t.get("summary")))
        if t.get("themes"):
            try:
                lines.append("темы: " + ", ".join(str(x) for x in t["themes"]))
            except TypeError:
                pass
        if t.get("archetype"):
            lines.append("звук: " + str(t.get("archetype")))
        if t.get("vibes"):
            try:
                lines.append("вайб: " + ", ".join(str(x) for x in t["vibes"]))
            except TypeError:
                pass
        if t.get("sound_desc"):
            lines.append("паспорт: " + str(t.get("sound_desc")).replace(" · ", ", "))
        if t.get("why"):
            lines.append("почему: " + str(t.get("why")))
        if t.get("liked") or _ekey(t) in getattr(self, "_liked_keys", set()):
            lines.append("✓ трек принят (👍 в памяти вкуса)")
        self.lbl_card.setText("\n".join(lines))

    # --- действия окна -----------------------------------------------------

    def _on_start(self) -> None:
        if self._busy:
            return
        desc = self.ed_desc.toPlainText().strip()
        key = str(self.ed_template.currentData() or "")
        if not desc and not key:
            self.set_status("Опиши вечер или выбери шаблон.")
            return
        if self.session_active:
            ans = QMessageBox.question(
                self, "Начать вечер заново",
                "Начать новый вечер? Текущая музыка и очередь будут заменены.",
                QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
            if ans != QMessageBox.Yes:
                return
        try:
            bpm_txt = self.ed_bpm.text().strip().replace(",", ".")
            target_bpm = float(bpm_txt) if bpm_txt else None
        except ValueError:
            target_bpm = None
        self.start_requested.emit({
            "description": desc,
            "template_key": key,
            "n_tracks": int(self.ed_n.value()),
            "mode": str(self.ed_mode.currentData() or "advisor"),
            "learn": bool(self.ed_learn.isChecked()),
            "target_bpm": target_bpm,
        })

    def _quick(self, kind: str, value=None) -> None:
        if not self.session_active or self._busy:
            self.set_status("Сначала начни вечер.")
            return
        if kind in ("not_this", "like", "dislike"):
            value = self.selected_track_key(allow_current=(kind != "not_this"))
            if kind == "not_this" and not value:
                self.set_status(
                    "Выберите трек в очереди, чтобы убрать его. "
                    "Чтобы пропустить текущий — напишите в чат «убери этот трек».")
                return
        self.command_requested.emit(str(kind), value)

    def _on_phase_selected(self, idx) -> None:
        try:
            i = int(idx)
        except (TypeError, ValueError):
            return
        phases = list(self._last_progress.get("phases") or [])
        if i < 0 or (phases and i >= len(phases)):
            return
        self._selected_phase = i
        self.cb_phase.blockSignals(True)
        if 0 <= i < self.cb_phase.count():
            self.cb_phase.setCurrentIndex(i)
        self.cb_phase.blockSignals(False)
        self.timeline.set_selected(i)
        self._refresh_phase_controls(self._last_progress, rebuild=False)
        self._sync_queue_action_state()

    def _on_phase_combo_changed(self, idx: int) -> None:
        if idx >= 0:
            self._on_phase_selected(idx)

    def _phase_adjust(self, delta: int) -> None:
        if not self.session_active:
            self.set_status("Сначала начни вечер.")
            return
        if self._busy or self._chat_busy:
            self.set_status("Director занят — дождитесь завершения операции.")
            return
        phases = list(self._last_progress.get("phases") or [])
        idx = int(self._selected_phase)
        if not (0 <= idx < len(phases)):
            self.set_status("Выберите фазу на таймлайне или в списке.")
            return
        self.command_requested.emit(
            "phase_planned", {"phase": idx, "delta": int(delta)})

    def _phase_make_current(self) -> None:
        if not self.session_active:
            self.set_status("Сначала начни вечер.")
            return
        if self._busy or self._chat_busy:
            return
        phases = list(self._last_progress.get("phases") or [])
        idx = int(self._selected_phase)
        if not (0 <= idx < len(phases)):
            self.set_status("Выберите фазу на таймлайне или в списке.")
            return
        self.command_requested.emit("set_phase", idx)

    def _queue_action(self, kind: str) -> None:
        if not self.session_active:
            self.set_status("Сначала начни вечер.")
            return
        if self._busy or self._chat_busy:
            return
        k = self._selected_upcoming_key()
        if not k:
            self.set_status(
                "Выберите трек в очереди (клик по строке), затем 👍/↪/🙅.")
            return
        if kind == "accept":
            self.command_requested.emit("like", k)
        elif kind == "reject":
            self.command_requested.emit("reject", k)
        else:
            self.command_requested.emit("not_this", k)

    def _move_selected_phase(self) -> None:
        if not self.session_active:
            self.set_status("Сначала начни вечер.")
            return
        if self._busy or self._chat_busy:
            return
        k = self._selected_upcoming_key()
        if not k:
            self.set_status(
                "Выберите трек в очереди, чтобы перенести его в другую фазу.")
            return
        data = self.cb_track_phase.currentData()
        if data is None:
            data = self.cb_track_phase.currentIndex()
        try:
            tgt = int(data)
        except (TypeError, ValueError):
            return
        self.command_requested.emit("move_phase", {"key": k, "phase": tgt})

    def _transport(self, kind: str, value=None) -> None:
        if not self.session_active:
            self.set_status("Сначала начни вечер.")
            return
        self.command_requested.emit(str(kind), value)

    def _play_selected(self) -> None:
        k = self.selected_track_key()
        if k:
            self.command_requested.emit("play_track", k)

    def _preview_selected(self) -> None:
        if not self.session_active:
            self.set_status("Сначала начни вечер.")
            return
        k = self.selected_track_key(allow_current=True)
        if not k:
            self.set_status(
                "Выберите трек в очереди (или дождитесь текущего), чтобы "
                "прослушать 10 секунд.")
            return
        self.command_requested.emit("preview_selected", k)

    def _request_insight(self) -> None:
        if not self.session_active:
            self.set_status("Сначала начни вечер.")
            return
        self.command_requested.emit("show_insight", None)

    def _open_settings(self) -> None:
        if not self.session_active:
            self.set_status("Сначала начни вечер.")
            return
        if self._busy or self._chat_busy:
            self.set_status("Director занят — дождитесь завершения операции.")
            return
        pr = dict(self._last_progress or {})
        if not pr:
            self.set_status("Данные вечера ещё не получены.")
            return
        dlg = DirectorSettingsDialog(pr, self)
        if dlg.exec() == QDialog.Accepted:
            self.command_requested.emit("apply_settings", dlg.result_settings())

    def show_insight(self, data: dict) -> None:
        try:
            if self._insight_dialog is None:
                self._insight_dialog = DirectorInsightDialog(data, self)
                self._insight_dialog.refresh_requested.connect(
                    self._request_insight)
            else:
                self._insight_dialog.set_data(data)
            self._insight_dialog.show()
            self._insight_dialog.raise_()
            self._insight_dialog.activateWindow()
        except Exception as e:  # noqa: BLE001
            self._append_chat("system", f"Не удалось открыть диагностику: {e}")

    def _on_queue_double_click(self, item) -> None:
        if item is None:
            return
        k = item.data(Qt.UserRole)
        if k:
            self.command_requested.emit("play_track", str(k))

    def _on_pause_clicked(self) -> None:
        if not self.session_active or self._busy:
            return
        kind = "pause" if self.btn_pause.isChecked() else "resume"
        self.command_requested.emit(kind, None)

    def _on_send(self) -> None:
        self._send_chat(self.chat_input.text())

    def _send_chat(self, text: str) -> None:
        msg = str(text or "").strip()
        if not msg:
            return
        if not self.session_active:
            self.set_status("Сначала начни вечер — Director ещё не ведёт сет.")
            self._append_chat(
                "system",
                "Director ещё не ведёт вечер: опиши мероприятие или выбери "
                "шаблон сверху и нажми «Начать вечер», тогда чат и управление "
                "музыкой станут активны.")
            return
        if self._chat_busy or self._busy:
            return
        self.chat_input.clear()
        self._pending_actions = []
        self.proposal_bar.setVisible(False)
        self._append_chat("user", msg)
        self.set_chat_busy(True)
        self.command_requested.emit("chat", msg)

    def _append_chat(self, role: str, text: str,
                     actions: list | None = None,
                     applied: list | None = None,
                     source: str | None = None) -> None:
        t = html.escape(str(text or "")).replace("\n", "<br>")
        if role == "user":
            block = (f'<div style="margin:5px 0;"><span style="color:{ACCENT};'
                     f'font-weight:700;">Вы:</span> {t}</div>')
        elif role == "director":
            tag = "Director"
            extra = ""
            if actions:
                labels = ", ".join(_ACTION_LABELS.get(
                    str(a.get("type") if isinstance(a, dict) else a), str(a))
                    for a in actions)
                extra += f'<br><span style="color:{DIM};">действия: {html.escape(labels)}</span>'
            if applied:
                extra += ('<br><span style="color:' + OK + ';">применено: '
                          + html.escape("; ".join(str(x) for x in applied))
                          + '</span>')
            if source == "fallback":
                extra += f'<br><span style="color:{DIM};">(ответ без LLM)</span>'
            block = (f'<div style="margin:5px 0;"><span style="color:{OK};'
                     f'font-weight:700;">{tag}:</span> {t}{extra}</div>')
        else:
            block = (f'<div style="margin:4px 0; color:{DIM};">{t}</div>')
        self.chat.append(block)
        sb = self.chat.verticalScrollBar()
        if sb is not None:
            sb.setValue(sb.maximum())

    def on_chat_result(self, res: dict) -> None:
        if not isinstance(res, dict):
            self.set_chat_busy(False, ok=False, text="Director не ответил")
            self._append_chat("system", "Director не ответил.")
            return
        if res.get("error"):
            err = str(res["error"])
            self.set_chat_busy(False, ok=False,
                               text="Ошибка Director: " + err[:70])
            self._append_chat("system", "Ошибка Director: " + err)
            return
        self.set_chat_busy(False, ok=True, text="Ответ готов")
        actions = list(res.get("actions") or [])
        applied = list(res.get("applied") or [])
        self._append_chat("director", res.get("say") or "…",
                          actions=actions if not applied else None,
                          applied=applied or None,
                          source=res.get("source"))
        if actions and not applied:
            if str(getattr(self, "_mode", "advisor")) == "manual":
                self._pending_actions = []
                self.proposal_bar.setVisible(False)
            else:
                self.show_proposal(actions)
        else:
            self._pending_actions = []
            self.proposal_bar.setVisible(False)

    def restore_chat(self, history: list, session_id: str | None = None) -> None:
        """Восстановить последние реплики чата из состояния Director."""
        if session_id and getattr(self, "_restored_chat_sid", None) == session_id:
            return
        hist = [h for h in (history or []) if isinstance(h, dict)
                and str(h.get("text") or "").strip()][-12:]
        if not hist:
            return
        try:
            self.chat.clear()
        except Exception:  # noqa: BLE001
            pass
        for h in hist:
            role = "user" if str(h.get("role") or "") == "user" else "director"
            self._append_chat(role, str(h.get("text") or ""))
        self._restored_chat_sid = session_id

    def show_proposal(self, actions: list) -> None:
        if not actions or str(getattr(self, "_mode", "advisor")) == "manual":
            self._pending_actions = []
            self.proposal_bar.setVisible(False)
            return
        self._pending_actions = list(actions)
        labels = []
        for a in actions:
            if isinstance(a, dict):
                typ = str(a.get("type") or "")
                lbl = _ACTION_LABELS.get(typ, typ)
                if a.get("value") is not None:
                    lbl += f" ({a['value']})"
                labels.append(lbl)
        self.lbl_proposal.setText("Director предлагает: " + ", ".join(labels))
        self.proposal_bar.setVisible(True)

    def _apply_proposal(self) -> None:
        actions = list(self._pending_actions or [])
        self._pending_actions = []
        self.proposal_bar.setVisible(False)
        if actions:
            self.command_requested.emit("apply_actions", actions)

    def _reject_proposal(self) -> None:
        self._pending_actions = []
        self.proposal_bar.setVisible(False)
        self._append_chat("system", "Предложение отклонено.")

    def on_actions_applied(self, applied: list, warnings: list | None = None) -> None:
        if applied:
            self._append_chat("system", "Применено: " + "; ".join(
                str(x) for x in applied))
        if warnings:
            self._append_chat("system", "Не применено: " + "; ".join(
                str(x) for x in warnings))
        self._sync_controls_enabled()
