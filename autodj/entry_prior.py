"""Prior входа B (и выхода A) из imitation-модели реальных диджеев.

Модель обучена в `tools/train_imitation.py` на реальных переходах Raveform
(266 чистых клипов) предсказывать точку входа B / выхода A по огибающим
полного трека (`autodj/imitation_features.py`). Здесь — инференс на
библиотечных треках (`data/library_env.npz`).

Score(t) линеен по признакам кандидата; зависящая от t часть — только
позиционный блок и локальные окна. Поэтому z-нормировка по сетке кандидатов
трека не зависит от второго трека пары и кэшируется по треку.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from .imitation_features import (
    global_feats, globals, local_feats, pos_feats)

ROOT = Path(__file__).resolve().parents[1]
ENV_PATH = ROOT / "data" / "library_env.npz"

_ENV = None
_BY_ID: dict[str, int] = {}
_BY_NAME: dict[str, int] = {}
_BY_PATH: dict[str, int] = {}
_FEATS = None
_OFFS = None
_HOP = 0.2554
_MODELS: dict[str, dict | None] = {}
_GRID_CACHE: dict[tuple, tuple | None] = {}
_Z_CACHE: dict[tuple, float | None] = {}


def reset_cache() -> None:
    global _ENV, _FEATS, _OFFS, _HOP
    _ENV = None
    _BY_ID.clear()
    _BY_NAME.clear()
    _BY_PATH.clear()
    _MODELS.clear()
    _GRID_CACHE.clear()
    _Z_CACHE.clear()


def _norm(p) -> str:
    return str(p or "").replace("\\", "/").lower()


def load_env(path: str | Path | None = None):
    global _ENV, _FEATS, _OFFS, _HOP
    if _ENV is not None and path is None:
        return True
    p = Path(path) if path else ENV_PATH
    if not p.exists():
        return False
    try:
        z = np.load(str(p), allow_pickle=False)
        ids = [str(x) for x in z["ids"]]
        paths = [str(x) for x in z.get("paths", np.array([""] * len(ids)))]
        offs = np.asarray(z["offsets"], np.int32)
        _FEATS = np.asarray(z["feats"], np.float32)
        _OFFS = offs
        _HOP = float(np.asarray(z["hop"]).reshape(-1)[0])
        _BY_ID.clear()
        _BY_NAME.clear()
        _BY_PATH.clear()
        for i, tid in enumerate(ids):
            _BY_ID[tid] = i
            if i < len(paths) and paths[i]:
                nm = _norm(paths[i])
                _BY_PATH[nm] = i
                _BY_NAME[nm.split("/")[-1]] = i
        _ENV = True
        return True
    except Exception:  # noqa: BLE001
        return False


def _env_for(meta: dict | None):
    if not meta or not load_env():
        return None
    tid = meta.get("id")
    if tid is not None and str(tid) in _BY_ID:
        i = _BY_ID[str(tid)]
        return _FEATS[_OFFS[i]:_OFFS[i + 1]]
    p = _norm(meta.get("path"))
    i = _BY_PATH.get(p)
    if i is None and p:
        i = _BY_NAME.get(p.split("/")[-1])
    if i is None:
        return None
    return _FEATS[_OFFS[i]:_OFFS[i + 1]]


def load_model(task: str) -> dict | None:
    if task in _MODELS:
        return _MODELS[task]
    import os

    base = Path(os.environ.get("AUTODJ_IMITATION_MODELS",
                               str(ROOT / "data")))
    p = base / f"imitation_{task}.json"
    if not p.exists():
        _MODELS[task] = None
        return None
    try:
        d = json.loads(p.read_text(encoding="utf-8"))
        coef = np.asarray(d["coef"], np.float32)
        scale = np.asarray(d["scale"], np.float32)
        pos_cols = int(d.get("pos_cols") or 18)
        n_feat = int(d.get("n_features") or len(coef))
        local_cols = int(d.get("local_cols") or 60)
        _MODELS[task] = {
            "w": coef / (scale + 1e-9),  # веса для нестандартизованных x
            "mean": np.asarray(d["mean"], np.float32),
            "coef": coef,
            "scale": scale,
            "bias": float(d.get("bias") or 0.0),
            "pos_cols": pos_cols,
            "n_features": n_feat,
            "local_cols": local_cols,
            # layout: pos + global_self(27) + other(5) + pair(2) + local
            "loc_start": n_feat - local_cols,
        }
    except Exception:  # noqa: BLE001
        _MODELS[task] = None
    return _MODELS[task]


def _varying_score(model: dict, arr: np.ndarray, env_meta: dict, t: float):
    """Часть score, зависящая от t (позиция + локальные окна)."""
    dur = float(env_meta.get("duration") or 240.0)
    bpm = float(env_meta.get("bpm") or 120.0)
    bar = 4.0 * 60.0 / max(1.0, bpm)
    w = model["w"]
    pos_dim = model["pos_cols"]
    mu, sd = globals(arr)
    fpos = np.asarray(pos_feats(t, dur, bpm, bar), np.float32)
    extended = bool(model.get("local_cols", 60) > 60)
    floc = np.asarray(local_feats(arr, t, _HOP, mu, sd,
                                  extended=extended), np.float32)
    n_tot = len(w)
    loc_start = int(model.get("loc_start") or (n_tot - len(floc)))
    s = 0.0
    if loc_start >= pos_dim:
        s += float(np.dot(w[:pos_dim], fpos))
        s += float(np.dot(w[loc_start:], floc))
    return s


def _grid_times(task: str, dur: float, bpm: float,
                off: float = 0.0) -> np.ndarray:
    bar = 4.0 * 60.0 / max(1.0, bpm)
    off = float(off or 0.0)
    if task == "entry":
        hi = min(0.55 * dur, 150.0)
        step = bar
        j0 = 0
        if off < hi:
            j0 = 0
            j1 = int(math.floor((hi - off) / step))
            return (off + np.arange(j0, j1 + 1, dtype=np.float32) * step)
        return np.zeros(0, np.float32)
    step = 2.0 * bar
    lo = 0.25 * dur
    hi = min(0.95 * dur, max(lo + step, dur - 2.0))
    j0 = int(math.ceil((lo - off) / step))
    j1 = int(math.floor((hi - off) / step))
    if j1 < j0:
        return np.zeros(0, np.float32)
    return (off + np.arange(j0, j1 + 1, dtype=np.float32) * step)


def _grid_stats(task: str, meta: dict | None):
    if not meta:
        return None
    arr = _env_for(meta)
    model = load_model(task)
    if arr is None or model is None or len(arr) < 8:
        return None
    key = (task, str(meta.get("id") or _norm(meta.get("path"))))
    if key in _GRID_CACHE:
        return _GRID_CACHE[key]
    dur = float(meta.get("duration") or 240.0)
    bpm = float(meta.get("bpm") or 120.0)
    off = float(meta.get("grid_offset") or 0.0)
    times = _grid_times(task, dur, bpm, off)
    if len(times) < 3:
        _GRID_CACHE[key] = None
        return None
    vals = np.asarray([_varying_score(model, arr, meta, float(t))
                       for t in times], np.float64)
    mu, sd = float(vals.mean()), float(vals.std()) + 1e-6
    _GRID_CACHE[key] = (arr, model, mu, sd, times, vals)
    return _GRID_CACHE[key]


def grid_prior(task: str, meta: dict | None):
    """(times, z) prior'а на сетке кандидатов трека или None."""
    st = _grid_stats(task, meta)
    if st is None:
        return None
    _, _, mu, sd, times, vals = st
    if len(times) == 0:
        return None
    z = (np.asarray(vals, np.float64) - mu) / sd
    return np.asarray(times, np.float64), z


def prior_z(task: str, self_meta: dict | None, t: float) -> float | None:
    """z-скор кандидата t (entry — для B, exit — для A) или None."""
    if not self_meta:
        return None
    key = (task, str(self_meta.get("id") or _norm(self_meta.get("path"))),
           round(float(t), 2))
    if key in _Z_CACHE:
        return _Z_CACHE[key]
    st = _grid_stats(task, self_meta)
    if st is None:
        if len(_Z_CACHE) > 8192:
            _Z_CACHE.clear()
        _Z_CACHE[key] = None
        return None
    arr, model, mu, sd, _, _ = st
    v = _varying_score(model, arr, self_meta, float(t))
    z = float((v - mu) / sd)
    if len(_Z_CACHE) > 8192:
        _Z_CACHE.clear()
    _Z_CACHE[key] = z
    return z


def entry_prior(meta_a: dict | None, meta_b: dict | None,
                start_b: float) -> float | None:
    """z-скор входа B в точке start_b (None — нет модели/огибающих)."""
    return prior_z("entry", meta_b, float(start_b))


def exit_prior(meta_a: dict | None, meta_b: dict | None,
               point: float) -> float | None:
    """z-скор выхода A в точке point (None — нет модели/огибающих)."""
    return prior_z("exit", meta_a, float(point))


def prior_summary(meta_a: dict | None, meta_b: dict | None,
                  start_b: float, point: float | None = None) -> dict | None:
    e = entry_prior(meta_a, meta_b, start_b)
    x = exit_prior(meta_a, meta_b, point) if point is not None else None
    if e is None and x is None:
        return None
    return {"entry_z": e, "exit_z": x}
