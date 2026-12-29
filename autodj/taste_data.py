"""Данные для обучения AUTODJ-1: пары «какой трек лучше после A».

Формат сбора: якорь A и 3–4 кандидата, диджей выбирает один (или «никто»).
Каждый выбор — listwise-предпочтение: выбранный кандидат положительный,
остальные в этом контексте — отрицательные. Файл — JSONL, дописывается сразу.
"""
from __future__ import annotations

import hashlib
import json
import os
import random
import re
import threading
import time
import uuid
from collections import Counter
from pathlib import Path

from . import paths
from .atomic_io import atomic_write_text

_TASTE_LOCK = threading.Lock()
_NUM_PREFIX = re.compile(r"^\d{1,3}[\.\-\)]\s*")
_BRACKET_PREFIX = re.compile(r"^\s*\[[^\]]*\]\s*")
_SITE_PREFIX = re.compile(
    r"(?i)^(?:muzlome|muzmo|muzder|ruapporangespace|zaycev|hitmo|muztron|"
    r"galamp3|mp3flamingo|pesnimp3|hotplayer)(?:[ _\-]*(?:ru|net|fm|vip|top))?[ _\-\.]+")
_SPACES = re.compile(r"\s+")


def default_taste_path() -> Path:
    env = os.environ.get("AUTODJ_TASTE_PATH")
    if env:
        return Path(env)
    data_env = os.environ.get("AUTODJ_DATA_DIR")
    base = Path(data_env) if data_env else paths.app_dir() / "data"
    return base / "taste_pairs.jsonl"


def clean_title(path_or_name: str) -> str:
    stem = Path(str(path_or_name or "")).stem
    s = _NUM_PREFIX.sub("", stem)
    s = _BRACKET_PREFIX.sub("", s)
    s = _SITE_PREFIX.sub("", s)
    s = s.replace("_", " ")
    s = _SPACES.sub(" ", s).strip(" -–—.")
    return s or stem or "—"


def entropy_uncertainty(probs: list[float] | tuple[float, ...]) -> float:
    """Неопределённость распределения модели по кандидатам (0..1).

    Используется active learning: чем ближе распределение к равномерному, тем
    более информативен будет выбор диджея для обучения.
    """
    import math

    ps = [max(0.0, float(p)) for p in (probs or []) if p is not None]
    s = sum(ps)
    if len(ps) < 2 or s <= 0:
        return 0.0
    ps = [p / s for p in ps]
    ent = -sum(p * math.log(p) for p in ps if p > 1e-12)
    denom = math.log(len(ps))
    norm_ent = ent / denom if denom > 0 else 0.0
    max_p = max(ps)
    # смесь энтропии и близости максимума к 1/n
    margin_unc = 1.0 - (max_p - 1.0 / len(ps)) / (1.0 - 1.0 / len(ps))
    return round(0.65 * norm_ent + 0.35 * max(0.0, min(1.0, margin_unc)), 4)


def _float_or_none(v, ndigits: int = 4):
    if v is None or v == "":
        return None
    try:
        return round(float(v), ndigits)
    except (TypeError, ValueError):
        return None


def _int_or_none(v):
    if v is None or v == "":
        return None
    try:
        return int(v)
    except (TypeError, ValueError):
        return None


def track_info(row: dict | None) -> dict:
    """Компактное описание трека для датасета (относительный путь и признаки)."""
    r = dict(row or {})
    path = str(r.get("path") or "").replace("\\", "/")
    parts = [p for p in path.split("/") if p]
    folder = parts[-2] if len(parts) >= 2 else ""
    role = None
    role_label = ""
    try:
        from .roles import ROLE_LABELS, folder_role

        role = folder_role(path)
        if role:
            role_label = str(ROLE_LABELS.get(role, role))
    except Exception:  # noqa: BLE001
        pass
    info = {
        "id": _int_or_none(r.get("id")),
        "path": path,
        "name": str(r.get("name") or clean_title(path)),
        "folder": folder,
        "role": role,
        "role_label": role_label,
        "bpm": _float_or_none(r.get("bpm"), 1),
        "camelot": r.get("camelot"),
        "energy_mean": _float_or_none(r.get("energy_mean"), 4),
        "duration": _float_or_none(r.get("duration"), 1),
        "mix_in": _float_or_none(r.get("mix_in"), 2),
        "mix_out": _float_or_none(r.get("mix_out"), 2),
    }
    return info


def query_hash(anchor_path: str, candidate_paths: list[str]) -> str:
    """Стабильный хеш запроса: якорь + множество кандидатов (без порядка)."""
    a = str(anchor_path or "").replace("\\", "/").lower().strip()
    cs = sorted(str(p or "").replace("\\", "/").lower().strip()
                for p in (candidate_paths or []))
    raw = a + "\n" + "\n".join(cs)
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:16]


def make_record(anchor: dict, candidates: list[dict], choice: int,
                elapsed_ms: int = 0, session: str = "",
                extra: dict | None = None) -> dict:
    """Собрать и провалидировать запись выбора.

    choice: индекс кандидата 0..N-1; -1 — «никто из них не подходит».
    """
    a = dict(anchor or {})
    if not a.get("path"):
        raise ValueError("anchor.path обязателен")
    cands = [dict(c) for c in (candidates or [])]
    if not (3 <= len(cands) <= 4):
        raise ValueError("нужно 3–4 кандидата")
    if any(not c.get("path") for c in cands):
        raise ValueError("у кандидата нет path")
    if len({c["path"] for c in cands}) != len(cands):
        raise ValueError("кандидаты должны быть уникальны")
    if a["path"] in {c["path"] for c in cands}:
        raise ValueError("якорь не должен быть среди кандидатов")
    try:
        ci = int(choice)
    except (TypeError, ValueError):
        raise ValueError("choice должен быть числом") from None
    if ci < -1 or ci >= len(cands):
        raise ValueError("choice вне диапазона кандидатов")
    now_ts = time.time()
    rec = {
        "v": 1,
        "ts": round(now_ts, 3),
        "iso": time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(now_ts)),
        "session": str(session or ""),
        "source": "taste_ui",
        "query_hash": query_hash(a["path"], [c["path"] for c in cands]),
        "anchor": a,
        "candidates": cands,
        "choice": ci,
        "chosen_path": (cands[ci]["path"] if ci >= 0 else None),
        "n_options": len(cands),
        "elapsed_ms": max(0, int(elapsed_ms or 0)),
    }
    for k, v in (extra or {}).items():
        if k not in rec:
            rec[k] = v
    return rec


class TasteStore:
    """JSONL-хранилище выборов диджея (дописывание, отмена, статистика)."""

    def __init__(self, path: str | Path | None = None,
                 session_id: str | None = None):
        self.path = Path(path) if path else default_taste_path()
        self.session_id = str(session_id or uuid.uuid4().hex[:10])

    def load(self) -> list[dict]:
        if not self.path.exists():
            return []
        out: list[dict] = []
        try:
            text = self.path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            return []
        for ln in text.splitlines():
            ln = ln.strip()
            if not ln:
                continue
            try:
                rec = json.loads(ln)
            except Exception:  # noqa: BLE001
                continue
            if isinstance(rec, dict) and rec.get("anchor"):
                out.append(rec)
        return out

    def append_record(self, rec: dict) -> dict:
        line = json.dumps(rec, ensure_ascii=False, separators=(",", ":"))
        with _TASTE_LOCK:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.path, "a", encoding="utf-8", newline="\n") as f:
                f.write(line + "\n")
                f.flush()
                try:
                    os.fsync(f.fileno())
                except OSError:
                    pass
        return rec

    def record_choice(self, anchor: dict, candidates: list[dict],
                      choice: int, elapsed_ms: int = 0,
                      extra: dict | None = None) -> dict:
        rec = make_record(anchor, candidates, choice, elapsed_ms=elapsed_ms,
                          session=self.session_id, extra=extra)
        return self.append_record(rec)

    def undo_last(self) -> dict | None:
        with _TASTE_LOCK:
            recs = self.load()
            if not recs:
                return None
            last = recs.pop()
            text = "".join(
                json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n"
                for r in recs)
            atomic_write_text(self.path, text)
            return last

    def seen_hashes(self) -> set[str]:
        return {str(r.get("query_hash") or "") for r in self.load()
                if r.get("query_hash")}

    def anchor_counts(self) -> Counter:
        c: Counter = Counter()
        for r in self.load():
            p = str((r.get("anchor") or {}).get("path") or "")
            if p:
                c[p] += 1
        return c

    def exposure_counts(self) -> dict[str, Counter]:
        """Сколько раз трек был якорем / кандидатом / выбранным."""
        anchors: Counter = Counter()
        cands: Counter = Counter()
        choices: Counter = Counter()
        for r in self.load():
            p = str((r.get("anchor") or {}).get("path") or "")
            if p:
                anchors[p] += 1
            for c in (r.get("candidates") or []):
                cp = str((c or {}).get("path") or "")
                if cp:
                    cands[cp] += 1
            ch = str(r.get("chosen_path") or "")
            if ch:
                choices[ch] += 1
        return {"anchors": anchors, "candidates": cands, "choices": choices}

    def coverage(self, track_paths: list[str] | None = None,
                 target_anchor: int = 8,
                 target_candidate: int = 25) -> dict:
        """Покрытие библиотеки: сколько треков уже размечено как A/кандидаты."""
        exp = self.exposure_counts()
        a_cnt = exp["anchors"]
        c_cnt = exp["candidates"]
        paths = {str(p) for p in (track_paths or []) if p}
        if not paths:
            paths = set(a_cnt) | set(c_cnt)
        n = len(paths)
        ta = max(1, int(target_anchor))
        tc = max(1, int(target_candidate))
        anchor_seen = sum(1 for p in paths if a_cnt.get(p, 0) >= 1)
        anchor_target = sum(1 for p in paths if a_cnt.get(p, 0) >= ta)
        cand_seen = sum(1 for p in paths if c_cnt.get(p, 0) >= 1)
        cand_target = sum(1 for p in paths if c_cnt.get(p, 0) >= tc)
        low_a = sorted(paths, key=lambda p: (a_cnt.get(p, 0), p))[:12]
        low_c = sorted(paths, key=lambda p: (c_cnt.get(p, 0), p))[:12]
        return {
            "tracks": n,
            "target_anchor": ta,
            "target_candidate": tc,
            "anchor_seen": anchor_seen,
            "anchor_target": anchor_target,
            "candidate_seen": cand_seen,
            "candidate_target": cand_target,
            "anchor_pct": round(100.0 * anchor_seen / max(1, n), 1),
            "candidate_pct": round(100.0 * cand_seen / max(1, n), 1),
            "anchor_target_pct": round(100.0 * anchor_target / max(1, n), 1),
            "candidate_target_pct": round(100.0 * cand_target / max(1, n), 1),
            "lowest_anchors": low_a,
            "lowest_candidates": low_c,
        }

    def stats(self) -> dict:
        recs = self.load()
        chosen = [r for r in recs if int(r.get("choice", -1)) >= 0]
        none = [r for r in recs if int(r.get("choice", -1)) < 0]
        anchors = {str((r.get("anchor") or {}).get("path") or "") for r in recs}
        anchors.discard("")
        sessions = {str(r.get("session") or "") for r in recs}
        sessions.discard("")
        by_n = Counter(int(r.get("n_options") or len(r.get("candidates") or []))
                       for r in recs)
        last_iso = str(recs[-1].get("iso") or "") if recs else ""
        return {
            "path": str(self.path),
            "total": len(recs),
            "chosen": len(chosen),
            "none": len(none),
            "anchors": len(anchors),
            "sessions": len(sessions),
            "by_n_options": {str(k): int(v) for k, v in sorted(by_n.items())},
            "last_iso": last_iso,
        }


class TasteSampler:
    """Генератор запросов: якорь A + 3–4 разнообразных кандидата."""

    def __init__(self, db_path: str | Path = "library.db",
                 rows: list[dict] | None = None,
                 seed: int | None = None):
        self.db_path = str(db_path)
        self._rng = random.Random(seed) if seed is not None else random.Random()
        self.rows: list[dict] = []
        self.tracks: list[dict] = []
        if rows is not None:
            self._set_rows(rows)
        else:
            self.reload()

    def _set_rows(self, rows: list[dict]) -> None:
        self.rows = [dict(r) for r in (rows or []) if r.get("path")]
        infos: list[dict] = []
        seen_paths: set[str] = set()
        for r in self.rows:
            t = track_info(r)
            if not t.get("path") or t["path"] in seen_paths:
                continue
            seen_paths.add(t["path"])
            infos.append(t)
        self.tracks = infos

    def reload(self) -> int:
        from . import db as dbmod

        conn = dbmod.connect(self.db_path)
        try:
            rows = conn.execute(
                "SELECT id, path, bpm, camelot, energy_mean, duration, "
                "mix_in, mix_out FROM tracks WHERE error IS NULL "
                "AND kind='track' AND path IS NOT NULL").fetchall()
        except Exception:  # noqa: BLE001
            rows = []
        finally:
            try:
                conn.close()
            except Exception:  # noqa: BLE001
                pass
        self._set_rows([dict(r) for r in rows])
        return len(self.tracks)

    @staticmethod
    def _name_key(t: dict) -> str:
        s = str(t.get("name") or "").lower()
        return re.sub(r"[^a-zа-яё0-9]+", " ", s).strip()

    def _nearest(self, anchor: dict, pool: list[dict], k: int = 8) -> list[dict]:
        ab = anchor.get("bpm") or 0.0
        ae = anchor.get("energy_mean")
        ae = float(ae) if ae is not None else 0.5
        scored = []
        for t in pool:
            tb = float(t.get("bpm") or 0.0)
            te = float(t.get("energy_mean")) if t.get("energy_mean") is not None else 0.5
            bpm_score = abs(tb - ab) / 12.0 if ab > 0 and tb > 0 else 1.0
            scored.append((bpm_score + abs(te - ae) / 0.2, t))
        scored.sort(key=lambda x: x[0])
        return [t for _, t in scored[:max(1, int(k))]]

    def _pick_candidates(self, anchor: dict, n_options: int,
                         rng: random.Random,
                         cand_exposure: Counter | None = None) -> list[dict]:
        ap = anchor["path"]
        akey = self._name_key(anchor)
        afolder = str(anchor.get("folder") or "").lower()
        arole = anchor.get("role")
        abpm = float(anchor.get("bpm") or 0.0)
        aen = (float(anchor["energy_mean"])
               if anchor.get("energy_mean") is not None else 0.5)
        pool = [t for t in self.tracks
                if t["path"] != ap
                and not (akey and self._name_key(t) == akey)]
        if len(pool) < n_options:
            return []
        cand_exposure = cand_exposure or Counter()
        chosen: list[dict] = []
        used: set[str] = {ap}

        def take_from(cands: list[dict]) -> dict | None:
            avail = [t for t in cands if t["path"] not in used]
            if not avail:
                return None
            # редкие кандидаты получают больший вес, но выбор остаётся случайным
            weights = [1.0 / (1.0 + 0.45 * float(
                cand_exposure.get(t["path"], 0))) for t in avail]
            t = rng.choices(avail, weights=weights, k=1)[0]
            chosen.append(t)
            used.add(t["path"])
            return t

        # 1) похожий по темпу/энергии (правдоподобная замена)
        take_from(self._nearest(anchor, pool, k=10))
        # 2) та же роль/папка (контекстная замена)
        if arole:
            take_from([t for t in pool if t.get("role") == arole])
        else:
            take_from([t for t in pool
                       if str(t.get("folder") or "").lower() == afolder])
        # 3) контрастный по энергии/темпу
        take_from([t for t in pool
                   if abs((float(t.get("energy_mean"))
                           if t.get("energy_mean") is not None else 0.5) - aen) >= 0.18
                   or (abpm > 0 and t.get("bpm") and abs(float(t["bpm"]) - abpm) >= 14.0)])
        # 4) остальное — случайно из ещё не выбранных
        while len(chosen) < n_options:
            t = take_from(pool)
            if t is None:
                break
        rng.shuffle(chosen)
        return chosen if len(chosen) == n_options else []

    def sample_query(self, n_options: int = 4,
                     store: TasteStore | None = None,
                     rng: random.Random | None = None) -> tuple[dict, list[dict]]:
        n_options = int(n_options)
        if n_options not in (3, 4):
            raise ValueError("n_options должно быть 3 или 4")
        if len(self.tracks) < n_options + 1:
            raise ValueError("в библиотеке слишком мало треков для пар")
        rng = rng or self._rng
        seen_hash = store.seen_hashes() if store is not None else set()
        if store is not None:
            exp = store.exposure_counts()
            anchor_counts = exp["anchors"]
            cand_exposure = exp["candidates"]
        else:
            anchor_counts = Counter()
            cand_exposure = Counter()
        # приоритет трекам, которые реже были якорями и реже попадались
        # кандидатами — так библиотека покрывается равномернее
        weights = [
            1.0 / (1.0 + 2.0 * float(anchor_counts.get(t["path"], 0))
                   + 0.15 * float(cand_exposure.get(t["path"], 0)))
            for t in self.tracks
        ]
        anchor = rng.choices(self.tracks, weights=weights, k=1)[0]
        cands: list[dict] = []
        for _ in range(30):
            anchor = rng.choices(self.tracks, weights=weights, k=1)[0]
            cands = self._pick_candidates(anchor, n_options, rng,
                                          cand_exposure=cand_exposure)
            if not cands:
                continue
            if not seen_hash or query_hash(
                    anchor["path"], [c["path"] for c in cands]) not in seen_hash:
                return anchor, cands
        # все варианты уже встречались — всё равно возвращаем валидный запрос
        if not cands:
            cands = self._pick_candidates(anchor, n_options, rng,
                                          cand_exposure=cand_exposure)
        if not cands:
            raise ValueError("не удалось подобрать кандидатов")
        return anchor, cands
