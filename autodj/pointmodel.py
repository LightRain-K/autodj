"""Модель точки/входа: «эта точка и вход B звучат уместно?»

Отдельно от парного ranker: учится только на тайминге (позиция точки,
вариант входа, фейд, секция), без похожести треков. Так «оба плохие»
с причиной «не та точка/вход» учит точку, а не портит парный сигнал.

Данные:
  +1 — победитель в сравнении (конкретная точка и вход понравились);
   0 — строки note='point_bad' (пользователь сказал «не та точка/вход»).
"""
from __future__ import annotations

import json
import math
import sqlite3
from pathlib import Path

import numpy as np

from .dataset import features as make_features

FEATURES = (
    "point_rel",
    "entry_plus4", "entry_plus8", "entry_plus16", "entry_drop",
    "entry_high", "entry_breakdown",
    "fade_bars",
    "sec_breakdown", "sec_outro", "sec_high",
    "start_drop",
    # тайминг по фразам (timing.py): вокал/низ/onset у ухода и входа
    "a_vocal_tail", "a_low_tail", "a_high_tail", "a_flux_tail",
    "b_vocal_start", "b_low_start", "b_high_start", "b_flux_start",
    "b_kick_rise", "b_entry_bars", "bass_overlap", "vocal_overlap_tail",
    "a_phrase16", "b_phrase16",
)


def _vector(feats: dict, names: tuple[str, ...] | list[str] | None = None
            ) -> np.ndarray:
    names = tuple(names or FEATURES)
    return np.array([float(feats.get(k) or 0.0) for k in names],
                    dtype=np.float64)


def _meta_map(conn: sqlite3.Connection) -> dict[str, dict]:
    return {str(r["path"]): dict(r) for r in conn.execute(
        "SELECT * FROM tracks WHERE error IS NULL")}


def _enrich(rec: dict, meta: dict[str, dict], timing) -> dict:
    from .timing import entry_start

    feats = make_features(rec, float(rec.get("a_duration") or 0.0))
    a_meta = meta.get(str(rec.get("track_a") or ""))
    b_meta = meta.get(str(rec.get("track_b") or ""))
    if a_meta and b_meta:
        try:
            context = json.loads(rec.get("context") or "{}")
        except Exception:
            context = {}
        recipe = context.get("recipe") or {}
        start_b = entry_start(b_meta, recipe)
        feats.update(timing.features(
            dict(a_meta), dict(b_meta),
            float(rec.get("point") or 0.0), start_b,
        ))
    return feats


def load_rows(conn: sqlite3.Connection, since: str | None = None
              ) -> tuple[np.ndarray, np.ndarray, list[str]]:
    from .timing import TimingIndex

    rows = conn.execute(
        "SELECT f.*, ta.duration AS a_duration, tb.duration AS b_duration "
        "FROM feedback f "
        "LEFT JOIN tracks ta ON ta.path = f.track_a "
        "LEFT JOIN tracks tb ON tb.path = f.track_b "
        "WHERE ((f.note IN ('compare', 'desktop') AND f.vote = 1) "
        "       OR f.note = 'point_bad') "
        "  AND f.point IS NOT NULL "
        "ORDER BY f.id"
    ).fetchall()
    meta = _meta_map(conn)
    timing = TimingIndex()
    X, y, groups = [], [], []
    for r in rows:
        rec = dict(r)
        ts = str(rec.get("ts") or "")
        if since and ts[:10] < since:
            continue
        X.append(_vector(_enrich(rec, meta, timing)))
        positive = rec.get("note") == "compare"
        y.append(1.0 if positive else 0.0)
        groups.append(f"{rec.get('track_a')}|{rec.get('track_b')}")
    return (np.stack(X) if X else np.zeros((0, len(FEATURES))),
            np.array(y, dtype=np.float64), groups)


def _fit(X: np.ndarray, y: np.ndarray, l2: float = 1.0,
         iters: int = 40) -> dict:
    mean = X.mean(axis=0)
    std = X.std(axis=0)
    std[std < 1e-6] = 1.0
    Z = np.hstack([np.ones((len(X), 1)), (X - mean) / std])
    w = np.zeros(Z.shape[1])
    # баланс классов: минусов мало
    pos = max(1.0, float((y > 0.5).sum()))
    neg = max(1.0, float((y <= 0.5).sum()))
    sample_w = np.where(y > 0.5, 0.5 / pos, 0.5 / neg) * len(y)
    for _ in range(iters):
        p = 1.0 / (1.0 + np.exp(-np.clip(Z @ w, -30, 30)))
        g = Z.T @ (sample_w * (p - y)) + l2 * np.r_[0.0, w[1:]]
        H = (Z * (sample_w * p * (1 - p))[:, None]).T @ Z
        H += np.eye(len(w)) * (l2 + 1e-6)
        try:
            step = np.linalg.solve(H, g)
        except np.linalg.LinAlgError:
            break
        w -= step
        if float(np.max(np.abs(step))) < 1e-8:
            break
    return {"features": list(FEATURES), "mean": mean.tolist(),
            "std": std.tolist(), "w": w.tolist()}


def _sigmoid(v: float) -> float:
    return 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, v))))


def score(model: dict, feats: dict) -> float:
    x = _vector(feats, model.get("features") or FEATURES)
    if model.get("kind") == "pairwise":
        return _sigmoid(float(np.dot(np.array(model["w"]), x)))
    mean = np.array(model["mean"])
    std = np.array(model["std"])
    z = np.r_[1.0, (x - mean) / std]
    return _sigmoid(float(np.dot(np.array(model["w"]), z)))


def load_pairs(conn: sqlite3.Connection, until: str | None = None,
               since: str | None = None) -> list[np.ndarray]:
    return load_pairs_with_groups(conn, until=until, since=since)[0]


def load_pairs_with_groups(conn: sqlite3.Connection, until: str | None = None,
                           since: str | None = None
                           ) -> tuple[list[np.ndarray], list[str]]:
    """Разницы «победитель − проигравший» и ключ группы для CV.

    Тайминг должен различаться, иначе пара ничего не говорит о точке.
    """
    rows = [dict(r) for r in conn.execute(
        "SELECT f.*, ta.duration AS a_duration, tb.duration AS b_duration "
        "FROM feedback f "
        "LEFT JOIN tracks ta ON ta.path = f.track_a "
        "LEFT JOIN tracks tb ON tb.path = f.track_b "
        "WHERE f.note = 'compare' ORDER BY f.id")]
    meta = _meta_map(conn)
    from .timing import TimingIndex

    timing = TimingIndex()
    groups: dict[tuple, list[dict]] = {}
    for rec in rows:
        ts = str(rec.get("ts") or "")[:10]
        if until and ts >= until:
            continue
        if since and ts < since:
            continue
        groups.setdefault((rec.get("ts"), rec.get("track_a"),
                           rec.get("track_b")), []).append(rec)
    pairs: list[np.ndarray] = []
    pair_groups: list[str] = []
    for items in groups.values():
        if len(items) < 2:
            continue
        wins = [x for x in items if int(x.get("vote") or 0) == 1]
        if len(wins) != 1:
            continue
        win = wins[0]
        xw = _vector(_enrich(win, meta, timing))
        for rec in items:
            if rec is win:
                continue
            xl = _vector(_enrich(rec, meta, timing))
            diff = xw - xl
            if float(np.abs(diff).sum()) > 1e-9:
                pairs.append(diff)
                pair_groups.append(f"{rec.get('ts')}|{rec.get('track_a')}|"
                                   f"{rec.get('track_b')}")
    return pairs, pair_groups


def fit_pairwise(pairs: list[np.ndarray], l2: float = 2.0,
                 iters: int = 800, lr: float = 0.5) -> list[float]:
    """Логистика на разницах: sigmoid(w·(x_win − x_lose)) → 1."""
    D = np.stack(pairs)
    w = np.zeros(D.shape[1])
    for _ in range(iters):
        z = D @ w
        p = 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))
        g = D.T @ (p - 1.0) / len(D) + l2 * w / len(D)
        w -= lr * g
    return w.tolist()


def _pair_acc(w: np.ndarray, pairs: list[np.ndarray]) -> float:
    if not pairs:
        return 0.0
    D = np.stack(pairs)
    return float((D @ w > 0).mean())


def cross_validate_pairs(pairs: list[np.ndarray], folds: int = 5,
                         groups: list[str] | None = None) -> dict:
    if len(pairs) < 10:
        return {"acc": 0.0, "n": len(pairs), "folds": 0}
    groups = list(groups or [str(i) for i in range(len(pairs))])
    uniq = sorted(set(groups))
    rng = np.random.RandomState(7)
    rng.shuffle(uniq)
    fold_of = {g: i % folds for i, g in enumerate(uniq)}
    accs = []
    for k in range(folds):
        va = [i for i, g in enumerate(groups) if fold_of[g] == k]
        tr = [i for i, g in enumerate(groups) if fold_of[g] != k]
        if not len(tr) or not len(va):
            continue
        w = np.array(fit_pairwise([pairs[i] for i in tr]))
        accs.append(_pair_acc(w, [pairs[i] for i in va]))
    return {"acc": round(float(np.mean(accs)), 3) if accs else 0.0,
            "n": len(pairs), "folds": folds}


def train_pairwise(conn: sqlite3.Connection, out: str | Path = "pointmodel.json",
                   until: str | None = None) -> dict:
    pairs, groups = load_pairs_with_groups(conn, until=until)
    if len(pairs) < 10:
        raise ValueError("мало сравнений с разным таймингом")
    cv = cross_validate_pairs(pairs, groups=groups)
    w = fit_pairwise(pairs)
    model = {"kind": "pairwise", "features": list(FEATURES),
             "w": w, "cv": cv, "n": len(pairs)}
    p = Path(out)
    p.write_text(json.dumps(model, ensure_ascii=False, indent=1),
                 encoding="utf-8")
    return {"path": str(p), "acc": cv["acc"], "n": len(pairs),
            "folds": cv["folds"]}



def _auc(y: np.ndarray, p: np.ndarray) -> float:
    pos = p[y > 0.5]
    neg = p[y <= 0.5]
    if not len(pos) or not len(neg):
        return 0.0
    wins = sum(1.0 if a > b else 0.5 if a == b else 0.0
               for a in pos for b in neg)
    return wins / (len(pos) * len(neg))


def cross_validate(X: np.ndarray, y: np.ndarray, groups: list[str],
                   folds: int = 5) -> dict:
    uniq = sorted(set(groups))
    rng = np.random.RandomState(7)
    rng.shuffle(uniq)
    fold_of = {g: i % folds for i, g in enumerate(uniq)}
    pred = np.zeros(len(y))
    for k in range(folds):
        va = np.array([fold_of[g] == k for g in groups])
        tr = ~va
        if not va.any() or not tr.any():
            continue
        model = _fit(X[tr], y[tr])
        for i in np.where(va)[0]:
            pred[i] = score(model, dict(zip(FEATURES, X[i])))
    return {"auc": round(_auc(y, pred), 3),
            "pos": int((y > 0.5).sum()), "neg": int((y <= 0.5).sum()),
            "folds": folds}


def train(conn: sqlite3.Connection, out: str | Path = "pointmodel.json",
          since: str | None = None) -> dict:
    X, y, groups = load_rows(conn, since=since)
    if len(X) < 20 or (y > 0.5).sum() == 0 or (y <= 0.5).sum() == 0:
        raise ValueError("мало данных: нужны и плюсы, и point_bad")
    cv = cross_validate(X, y, groups)
    if since:
        model = _fit(X, y)
    else:
        model = _fit(X, y)
    model["cv"] = cv
    model["n"] = int(len(y))
    model["kind"] = "point_bad"
    p = Path(out)
    p.write_text(json.dumps(model, ensure_ascii=False, indent=1),
                 encoding="utf-8")
    return {"path": str(p), **cv, "n": int(len(y))}


class PointScorer:
    def __init__(self, path: str | Path = "pointmodel.json"):
        self.model = json.loads(Path(path).read_text(encoding="utf-8"))

    def score(self, feats: dict) -> float:
        return score(self.model, feats)
