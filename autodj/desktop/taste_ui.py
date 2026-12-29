"""Окно сбора пар «какой трек лучше после A» для обучения AUTODJ-1.

Быстрый формат: показываем якорь A и 3–4 кандидата; один клик (или клавиши
1–4) сохраняет listwise-предпочтение в JSONL. Слушать треки необязательно.
"""
from __future__ import annotations

import threading
import time
from pathlib import Path

from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QFrame, QGridLayout, QHBoxLayout, QLabel,
    QPushButton, QSizePolicy, QVBoxLayout, QWidget,
)

from ..paths import app_dir
from ..taste_data import (
    TasteSampler, TasteStore, entropy_uncertainty, query_hash as td_hash,
)
from .theme import ACCENT, BORDER, DIM, OK, PANEL, PANEL_ALT, TEXT, WARN


def _elide(text: str, n: int = 68) -> str:
    s = str(text or "")
    return s if len(s) <= n else s[: n - 1] + "…"


def _meta_line(t: dict) -> str:
    bpm = t.get("bpm")
    bpm_s = f"{float(bpm):.0f} BPM" if bpm else "BPM —"
    camelot = t.get("camelot") or "—"
    en = t.get("energy_mean")
    en_s = f"энергия {float(en):.2f}" if en is not None else "энергия —"
    role = t.get("role_label") or t.get("role") or ""
    folder = str(t.get("folder") or "")
    tail = role or folder
    return " · ".join(x for x in (bpm_s, str(camelot), en_s, tail) if x)


class TasteTrainerWindow(QWidget):
    preview_requested = Signal(dict)
    model_loaded = Signal(object)

    def __init__(self, db_path: str = "library.db",
                 store_path: str | Path | None = None,
                 model_path: str | Path | None = None,
                 data_dir: str | Path | None = None, parent=None):
        super().__init__(parent, Qt.Window)
        self.setWindowTitle("autodj — Вкус DJ: какой трек после A?")
        self.resize(1080, 780)
        self.setMinimumSize(860, 640)
        self.setObjectName("Root")
        self.setAttribute(Qt.WA_StyledBackground, True)
        self.db_path = str(db_path)
        self.store = TasteStore(store_path)
        self.sampler = TasteSampler(self.db_path)
        self.model_path = Path(model_path) if model_path else None
        self.data_dir = Path(data_dir) if data_dir else None
        self._model_bundle: dict | None = None
        self._model_status = "нет модели — добор по покрытию"
        self._query_seq = 0
        self._active_pool = 8
        self._current: dict | None = None
        self._shown_at: float = time.monotonic()
        self._last_n = 4
        self.model_loaded.connect(self._on_model_loaded)

        root = QVBoxLayout(self)
        root.setContentsMargins(14, 12, 14, 12)
        root.setSpacing(8)

        head = QHBoxLayout()
        title = QLabel("🎓 Вкус DJ")
        title.setObjectName("tag")
        sub = QLabel("Какой трек лучше поставить следующим после A?")
        sub.setObjectName("dim")
        head.addWidget(title)
        head.addSpacing(10)
        head.addWidget(sub)
        head.addStretch(1)
        self.ck_active = QCheckBox("🎯 активный подбор")
        self.ck_active.setChecked(False)
        self.ck_active.setEnabled(False)
        self.ck_active.setToolTip(
            "После загрузки AUTODJ-1 v0: чаще показывать пары, где модель "
            "наименее уверена (максимум пользы от каждого клика). Каждый "
            "5-й запрос остаётся слепым — для честной оценки.")
        self.ck_active.toggled.connect(self._on_active_toggled)
        head.addWidget(self.ck_active)
        head.addWidget(QLabel("кандидатов:"))
        self.cb_n = QComboBox()
        self.cb_n.addItem("4", 4)
        self.cb_n.addItem("3", 3)
        self.cb_n.setToolTip(
            "Сколько кандидатов показывать: один выбор из 3–4 даёт "
            "listwise-предпочтение (выбранный лучше остальных после A)")
        self.cb_n.currentIndexChanged.connect(self._on_n_changed)
        head.addWidget(self.cb_n)
        self.btn_reload = QPushButton("↻ Обновить библиотеку")
        self.btn_reload.setToolTip("Перечитать треки из библиотеки и выдать новый запрос")
        self.btn_reload.clicked.connect(self._reload_library)
        head.addWidget(self.btn_reload)
        root.addLayout(head)

        self.lbl_stats = QLabel("")
        self.lbl_stats.setObjectName("dim")
        self.lbl_stats.setWordWrap(True)
        root.addWidget(self.lbl_stats)

        # --- якорь A ---
        anchor_card = QFrame()
        anchor_card.setObjectName("panel")
        anchor_card.setAttribute(Qt.WA_StyledBackground, True)
        al = QHBoxLayout(anchor_card)
        al.setContentsMargins(14, 10, 14, 10)
        al.setSpacing(10)
        av = QVBoxLayout()
        av.setSpacing(3)
        self.lbl_anchor_kind = QLabel("ЭТАП 1 · ПОСЛЕ ЭТОГО ТРЕКА")
        self.lbl_anchor_kind.setObjectName("knob")
        av.addWidget(self.lbl_anchor_kind)
        self.lbl_anchor_name = QLabel("…")
        self.lbl_anchor_name.setObjectName("name")
        self.lbl_anchor_name.setWordWrap(True)
        self.lbl_anchor_name.setStyleSheet(
            f"font-size: 18px; font-weight: 700; color: {TEXT};")
        av.addWidget(self.lbl_anchor_name)
        self.lbl_anchor_meta = QLabel("")
        self.lbl_anchor_meta.setObjectName("dim")
        self.lbl_anchor_meta.setWordWrap(True)
        av.addWidget(self.lbl_anchor_meta)
        al.addLayout(av, 1)
        self.btn_preview_anchor = QPushButton("🎧 10 с")
        self.btn_preview_anchor.setToolTip("Прослушать 10 секунд якорного трека (необязательно)")
        self.btn_preview_anchor.clicked.connect(self._preview_anchor)
        al.addWidget(self.btn_preview_anchor, 0, Qt.AlignTop)
        root.addWidget(anchor_card)

        self.lbl_prompt = QLabel(
            "Кто лучше всего прозвучит СЛЕДУЮЩИМ? Выберите одного — "
            "это и есть правильный ответ для обучения.")
        self.lbl_prompt.setWordWrap(True)
        self.lbl_prompt.setStyleSheet(f"color: {TEXT}; font-weight: 600;")
        root.addWidget(self.lbl_prompt)

        # --- кандидаты ---
        self.cand_host = QWidget()
        self.cand_grid = QGridLayout(self.cand_host)
        self.cand_grid.setContentsMargins(0, 0, 0, 0)
        self.cand_grid.setHorizontalSpacing(8)
        self.cand_grid.setVerticalSpacing(8)
        root.addWidget(self.cand_host, 1)

        # --- нижняя панель ---
        self.lbl_status = QLabel("")
        self.lbl_status.setObjectName("dim")
        self.lbl_status.setWordWrap(True)
        root.addWidget(self.lbl_status)

        bottom = QHBoxLayout()
        bottom.setSpacing(6)
        self.btn_none = QPushButton("Никто из них не подходит (N)")
        self.btn_none.setToolTip(
            "Все кандидаты не подходят после A — сохранить как отрицательный пример")
        self.btn_none.clicked.connect(self._choose_none)
        self.btn_skip = QPushButton("Пропустить (S)")
        self.btn_skip.setToolTip("Показать другой запрос, ничего не записывая")
        self.btn_skip.clicked.connect(self._skip)
        self.btn_undo = QPushButton("↶ Отменить последний (Ctrl+Z)")
        self.btn_undo.setToolTip("Удалить последнюю запись и вернуть тот же запрос")
        self.btn_undo.clicked.connect(self._undo)
        bottom.addWidget(self.btn_none)
        bottom.addWidget(self.btn_skip)
        bottom.addWidget(self.btn_undo)
        bottom.addStretch(1)
        root.addLayout(bottom)

        hint = QLabel(
            "Клавиши: 1–4 — выбрать кандидата · N — никто · S — пропустить · "
            "Ctrl+Z — отменить. Умный добор приоритетит редкие треки для "
            f"покрытия библиотеки. Записи сохраняются сразу в {self.store.path}")
        hint.setObjectName("dim")
        hint.setWordWrap(True)
        root.addWidget(hint)

        self._shortcuts: list[QShortcut] = []
        for i in range(4):
            sc = QShortcut(QKeySequence(str(i + 1)), self)
            sc.activated.connect(lambda idx=i: self._choose(idx))
            self._shortcuts.append(sc)
        for seq, fn in (("N", self._choose_none), ("Т", self._choose_none),
                        ("S", self._skip), ("Ы", self._skip)):
            sc = QShortcut(QKeySequence(seq), self)
            sc.activated.connect(fn)
            self._shortcuts.append(sc)
        sc = QShortcut(QKeySequence("Ctrl+Z"), self)
        sc.activated.connect(self._undo)
        self._shortcuts.append(sc)

        self.refresh()
        if self.model_path is not None and self.model_path.exists():
            self._start_model_load()

    # --- активный подбор / модель -----------------------------------------
    def _start_model_load(self) -> None:
        self._model_status = "AUTODJ-1: загружаю для активного подбора…"
        self._update_stats()
        mp = str(self.model_path)
        dd = str(self.data_dir or (app_dir() / "data"))

        def work():
            try:
                from ..torch_env import ensure_torch
                torch = ensure_torch()
                from ..autodj1 import AudioFeatureBank, load_checkpoint

                bank = AudioFeatureBank.load(dd)
                model, extra = load_checkpoint(mp, map_location="cpu")
                model.eval()
                self.model_loaded.emit({
                    "ok": True, "torch": torch, "model": model,
                    "bank": bank, "extra": extra,
                })
            except Exception as e:  # noqa: BLE001
                self.model_loaded.emit({"ok": False, "error": str(e)})

        threading.Thread(target=work, name="taste-model-load",
                         daemon=True).start()

    def _on_model_loaded(self, payload) -> None:
        payload = payload or {}
        if payload.get("ok"):
            self._model_bundle = {
                "torch": payload["torch"], "model": payload["model"],
                "bank": payload["bank"],
            }
            self._model_status = (
                "AUTODJ-1 v0 готова · активный подбор доступен")
            self.ck_active.setEnabled(True)
            self.ck_active.blockSignals(True)
            self.ck_active.setChecked(True)
            self.ck_active.blockSignals(False)
        else:
            self._model_bundle = None
            err = str(payload.get("error") or "ошибка")[:90]
            self._model_status = f"модель недоступна ({err}) — только покрытие"
            self.ck_active.setChecked(False)
            self.ck_active.setEnabled(False)
        self._update_stats()

    def _on_active_toggled(self, on: bool) -> None:
        if self._model_bundle is None:
            return
        if on:
            self._set_status(
                "🎯 Активный подбор включён: следующие запросы — там, где "
                "модель наименее уверена (каждый 5-й — слепой).", ACCENT)
        else:
            self._set_status(
                "Активный подбор выключен — добор по покрытию библиотеки.",
                DIM)

    def _torch_tensors(self, anchor: dict, cands: list[dict]):
        bundle = self._model_bundle or {}
        torch = bundle["torch"]
        bank = bundle["bank"]
        from ..autodj1 import track_meta_vector
        import numpy as np

        af = bank.get(anchor.get("path"))
        c_m, c_c, c_t, c_meta = [], [], [], []
        for c in cands:
            cf = bank.get(c.get("path"))
            c_m.append(cf["mert_win"])
            c_c.append(cf["clap"])
            c_t.append(cf["text"])
            c_meta.append(track_meta_vector(c))
        return {
            "a_mert": torch.from_numpy(np.asarray(af["mert_win"],
                                                  np.float32))[None],
            "a_clap": torch.from_numpy(np.asarray(af["clap"],
                                                  np.float32))[None],
            "a_text": torch.from_numpy(np.asarray(af["text"],
                                                  np.float32))[None],
            "a_meta": torch.from_numpy(np.asarray(
                track_meta_vector(anchor), np.float32))[None],
            "c_mert": torch.from_numpy(np.stack(c_m, axis=0))[None],
            "c_clap": torch.from_numpy(np.stack(c_c, axis=0))[None],
            "c_text": torch.from_numpy(np.stack(c_t, axis=0))[None],
            "c_meta": torch.from_numpy(np.stack(c_meta, axis=0))[None],
        }

    def _score_query(self, anchor: dict, cands: list[dict]) -> list[float]:
        bundle = self._model_bundle
        if bundle is None:
            return []
        torch = bundle["torch"]
        model = bundle["model"]
        with torch.no_grad():
            t = self._torch_tensors(anchor, cands)
            logits = model(t["a_mert"], t["a_clap"], t["a_text"],
                           t["a_meta"], t["c_mert"], t["c_clap"],
                           t["c_text"], t["c_meta"])
            probs = torch.softmax(logits[0], dim=0).tolist()
        return [float(p) for p in probs]

    def _sample_next(self, n: int) -> tuple[dict, list[dict], str]:
        """Выбрать запрос: активный (неуверенность модели) или по покрытию."""
        active = bool(self._model_bundle is not None
                      and self.ck_active.isChecked())
        if not active:
            a, c = self.sampler.sample_query(n_options=n, store=self.store)
            self._query_seq += 1
            return a, c, "coverage"
        self._query_seq += 1
        # каждый 5-й запрос — слепой (обычный добор по покрытию)
        if self._query_seq % 5 == 0:
            a, c = self.sampler.sample_query(n_options=n, store=self.store)
            return a, c, "active_blind"
        pool: list[tuple[dict, list[dict]]] = []
        seen_local: set[str] = set()
        for _ in range(max(4, int(self._active_pool))):
            try:
                a, c = self.sampler.sample_query(n_options=n,
                                                 store=self.store)
            except Exception:  # noqa: BLE001
                break
            h = td_hash(a, c)
            if h in seen_local:
                continue
            seen_local.add(h)
            pool.append((a, c))
            if len(pool) >= int(self._active_pool):
                break
        if not pool:
            a, c = self.sampler.sample_query(n_options=n, store=self.store)
            return a, c, "coverage"
        if len(pool) == 1:
            return pool[0][0], pool[0][1], "active"
        exp = self.store.exposure_counts()["anchors"]
        best = None
        for a, c in pool:
            try:
                probs = self._score_query(a, c)
                unc = entropy_uncertainty(probs)
            except Exception:  # noqa: BLE001
                unc = 0.0
            rare_bonus = 1.0 / (1.0 + float(exp.get(a.get("path"), 0)))
            score = unc + 0.05 * rare_bonus
            if best is None or score > best[0]:
                best = (score, a, c)
        if best is None:
            return pool[0][0], pool[0][1], "coverage"
        return best[1], best[2], "active"

    # --- данные/отображение ------------------------------------------------
    def refresh(self, new_query: bool = True) -> None:
        self._update_stats()
        if new_query or self._current is None:
            self._next_query()

    def _update_stats(self) -> None:
        st = self.store.stats()
        cov = self.store.coverage([t["path"] for t in self.sampler.tracks])
        self.lbl_stats.setText(
            f"Собрано выборов: {st.get('chosen', 0)} · «никто»: "
            f"{st.get('none', 0)} · всего записей: {st.get('total', 0)} · "
            f"уникальных A: {st.get('anchors', 0)} · сессий: "
            f"{st.get('sessions', 0)} · треков: {len(self.sampler.tracks)}\n"
            f"Покрытие: A {cov['anchor_seen']}/{cov['tracks']} "
            f"({cov['anchor_pct']}%) · цель {cov['target_anchor']}×: "
            f"{cov['anchor_target']}/{cov['tracks']} "
            f"({cov['anchor_target_pct']}%) · кандидаты "
            f"{cov['candidate_seen']}/{cov['tracks']} "
            f"({cov['candidate_pct']}%) · цель {cov['target_candidate']}×: "
            f"{cov['candidate_target']}/{cov['tracks']} "
            f"({cov['candidate_target_pct']}%)\n"
            f"Модель: {self._model_status}")
        self.lbl_stats.setToolTip(
            "Умный добор сам чаще показывает треки, которые реже были якорями "
            "A и реже попадались кандидатами, чтобы покрыть всю библиотеку.")
        self.btn_undo.setEnabled(int(st.get("total") or 0) > 0)

    def _set_status(self, text: str, color: str = DIM) -> None:
        self.lbl_status.setStyleSheet(f"color: {color};")
        self.lbl_status.setText(str(text or ""))

    def _on_n_changed(self, _idx: int = 0) -> None:
        try:
            n = int(self.cb_n.currentData() or 4)
        except (TypeError, ValueError):
            n = 4
        if n != self._last_n:
            self._last_n = n
            self._next_query()

    def _reload_library(self) -> None:
        try:
            cnt = self.sampler.reload()
        except Exception as e:  # noqa: BLE001
            self._set_status(f"Не удалось обновить библиотеку: {e}", WARN)
            return
        self._set_status(f"Библиотека перечитана: {cnt} треков.", DIM)
        self._update_stats()
        self._next_query()

    def _next_query(self) -> None:
        n = 4
        try:
            n = int(self.cb_n.currentData() or 4)
        except (TypeError, ValueError):
            n = 4
        self._last_n = n
        try:
            anchor, cands, selection = self._sample_next(n)
        except Exception as e:  # noqa: BLE001
            self._current = None
            self._clear_candidates()
            self.lbl_anchor_name.setText("Нет данных для пар")
            self.lbl_anchor_meta.setText(str(e))
            self._set_status(
                "Нужно больше треков в библиотеке (минимум 5 корректных "
                "треков) или обновите библиотеку.", WARN)
            return
        self._current = {"anchor": anchor, "candidates": cands,
                         "selection": selection}
        self._shown_at = time.monotonic()
        self._render_query()

    def _clear_candidates(self) -> None:
        while self.cand_grid.count():
            it = self.cand_grid.takeAt(0)
            w = it.widget()
            if w is not None:
                w.deleteLater()

    def _render_query(self) -> None:
        cur = self._current or {}
        anchor = cur.get("anchor") or {}
        cands = list(cur.get("candidates") or [])
        if not anchor:
            return
        self.lbl_anchor_name.setText(str(anchor.get("name") or ""))
        dur = anchor.get("duration")
        dur_s = ""
        if dur:
            try:
                sec = int(float(dur))
                dur_s = f"{sec // 60}:{sec % 60:02d}"
            except (TypeError, ValueError):
                dur_s = ""
        meta = _meta_line(anchor)
        if dur_s:
            meta += f" · {dur_s}"
        self.lbl_anchor_meta.setText(meta)
        self.lbl_anchor_name.setToolTip(str(anchor.get("path") or ""))
        self.btn_preview_anchor.setEnabled(bool(anchor.get("path")))
        self._clear_candidates()
        for i, c in enumerate(cands):
            card = QFrame()
            card.setAttribute(Qt.WA_StyledBackground, True)
            card.setStyleSheet(
                f"QFrame {{ background: {PANEL_ALT}; border: 1px solid {BORDER}; "
                f"border-radius: 6px; }}")
            cl = QHBoxLayout(card)
            cl.setContentsMargins(8, 8, 8, 8)
            cl.setSpacing(6)
            btn = QPushButton()
            btn.setCursor(Qt.PointingHandCursor)
            btn.setText(f"{i + 1}. {_elide(str(c.get('name') or ''), 56)}\n"
                        f"{_meta_line(c)}")
            btn.setToolTip(
                f"{c.get('name') or ''}\n{c.get('path') or ''}\n\n"
                f"Выбрать этот трек следующим после «{anchor.get('name') or ''}» "
                f"(клавиша {i + 1})")
            btn.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
            btn.setMinimumHeight(82)
            btn.setStyleSheet(
                f"QPushButton {{ text-align: left; padding: 10px 12px; "
                f"background: {PANEL}; color: {TEXT}; border: 1px solid {BORDER}; "
                f"border-radius: 5px; font-size: 13px; }}"
                f"QPushButton:hover {{ border-color: {ACCENT}; "
                f"background: #263447; }}"
                f"QPushButton:pressed {{ background: #1E3A5F; }}")
            btn.clicked.connect(lambda *_, idx=i: self._choose(idx))
            cl.addWidget(btn, 1)
            bp = QPushButton("🎧")
            bp.setFixedWidth(38)
            bp.setMinimumHeight(82)
            bp.setToolTip(f"Прослушать 10 секунд: {c.get('name') or ''}")
            bp.clicked.connect(
                lambda *_, track=c: self._preview_track(track))
            cl.addWidget(bp)
            self.cand_grid.addWidget(card, i // 2, i % 2)
        for col in range(2):
            self.cand_grid.setColumnStretch(col, 1)
        self.btn_none.setEnabled(bool(cands))
        self.btn_skip.setEnabled(bool(cands))

    # --- действия ----------------------------------------------------------
    def _elapsed_ms(self) -> int:
        try:
            return int(max(0.0, time.monotonic() - self._shown_at) * 1000)
        except Exception:  # noqa: BLE001
            return 0

    def _choose(self, idx: int) -> None:
        cur = self._current or {}
        anchor = cur.get("anchor")
        cands = list(cur.get("candidates") or [])
        if not anchor or not (0 <= int(idx) < len(cands)):
            return
        try:
            rec = self.store.record_choice(
                anchor, cands, int(idx), elapsed_ms=self._elapsed_ms(),
                extra={"ui": "taste",
                       "selection": str(cur.get("selection") or "")})
        except Exception as e:  # noqa: BLE001
            self._set_status(f"Не удалось сохранить выбор: {e}", WARN)
            return
        chosen = cands[int(idx)]
        st = self.store.stats()
        self._set_status(
            f"✓ Записано: «{chosen.get('name')}» после «{anchor.get('name')}» "
            f"(выборов: {st.get('chosen', 0)})", OK)
        self._update_stats()
        self._next_query()

    def _choose_none(self) -> None:
        cur = self._current or {}
        anchor = cur.get("anchor")
        cands = list(cur.get("candidates") or [])
        if not anchor or not cands:
            return
        try:
            self.store.record_choice(
                anchor, cands, -1, elapsed_ms=self._elapsed_ms(),
                extra={"ui": "taste",
                       "selection": str(cur.get("selection") or "")})
        except Exception as e:  # noqa: BLE001
            self._set_status(f"Не удалось сохранить: {e}", WARN)
            return
        st = self.store.stats()
        self._set_status(
            f"Записано: «никто из них» после «{anchor.get('name')}» "
            f"(«никто»: {st.get('none', 0)})", OK)
        self._update_stats()
        self._next_query()

    def _skip(self) -> None:
        self._set_status("Пропущено (не записано).", DIM)
        self._next_query()

    def _undo(self) -> None:
        try:
            rec = self.store.undo_last()
        except Exception as e:  # noqa: BLE001
            self._set_status(f"Не удалось отменить: {e}", WARN)
            return
        if not rec:
            self._set_status("Нечего отменять.", DIM)
            self._update_stats()
            return
        anchor = rec.get("anchor") or {}
        cands = list(rec.get("candidates") or [])
        if anchor and cands:
            self._current = {
                "anchor": anchor, "candidates": cands,
                "selection": str(rec.get("selection") or "undo"),
            }
            self._shown_at = time.monotonic()
            try:
                n = len(cands)
                idx = self.cb_n.findData(n)
                if idx >= 0:
                    self.cb_n.blockSignals(True)
                    self.cb_n.setCurrentIndex(idx)
                    self.cb_n.blockSignals(False)
                    self._last_n = n
            except Exception:  # noqa: BLE001
                pass
            self._render_query()
        else:
            self._next_query()
        self._update_stats()
        self._set_status("↶ Последний выбор отменён — можно выбрать заново.",
                         WARN)

    def _preview_anchor(self) -> None:
        cur = self._current or {}
        anchor = cur.get("anchor")
        if anchor:
            self._preview_track(anchor)

    def _preview_track(self, track: dict) -> None:
        if not isinstance(track, dict) or not track.get("path"):
            return
        self.preview_requested.emit(dict(track))
        self._set_status(
            f"🎧 Прослушивание: {track.get('name') or ''} (10 с)…", ACCENT)
        QTimer.singleShot(
            10500, lambda nm=str(track.get("name") or ""):
            self._set_status(f"Прослушивание завершено: {nm}", DIM))

    def showEvent(self, e):  # noqa: N802
        super().showEvent(e)
        if self._current is None:
            self.refresh()
