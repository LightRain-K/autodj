"""Планировщик перехода: параметрическая кривая + actions + рендер.

Использует выученную на реальных миксах глобальную кривую
(`data/global_param_curve.json`): A уходит, B приходит, bass swap.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

CURVE_PATH = Path("data/global_param_curve.json")
DEFAULT_PARAMS = [0.358, -0.7927, -3.3361, -0.0247, 1.93,
                  -1.6811, -2.4937, -2.1148, -0.2563, -0.122]


def load_params(path: str | Path = CURVE_PATH) -> list[float]:
    p = Path(path)
    if not p.exists():
        return list(DEFAULT_PARAMS)
    try:
        return [float(x) for x in json.loads(p.read_text(
            encoding="utf-8"))["params"]]
    except Exception:
        return list(DEFAULT_PARAMS)


def curves(params: list[float], n: int) -> tuple[np.ndarray, ...]:
    """Кривые (ga, gb, eq_a(3,n), eq_b(3,n)) в dB для n кадров."""
    p = np.asarray(params, np.float64)
    sig = lambda x: 1.0 / (1.0 + np.exp(-x))  # noqa: E731
    a0 = 1.5 * sig(p[0])
    ra = sig(p[1])
    b0 = 1.5 * sig(p[2])
    rb = 1.5 * sig(p[3])
    k = np.log1p(np.exp(p[4])) + 1.0
    m = sig(p[5])
    da = 24.0 * sig(p[6])
    db = 24.0 * sig(p[7])
    ema = 6.0 * np.tanh(p[8])
    emb = 6.0 * np.tanh(p[9])
    t = np.linspace(0.0, 1.0, max(1, n))
    s = sig(k * (t - m))
    ga = a0 * (1.0 - (1.0 - ra) * s)
    gb = b0 + rb * s
    ea = np.stack([-da * s, ema * np.ones_like(s), np.zeros_like(s)])
    eb = np.stack([-db * (1.0 - s), emb * np.ones_like(s),
                   np.zeros_like(s)])
    return ga.astype(np.float32), gb.astype(np.float32), ea, eb


def actions_for(bpm: float, overlap: float,
                params: list[float] | None = None,
                n_frames: int = 0) -> list[dict]:
    """Actions (mixer.channel + eq.*) по барам для перехода."""
    params = params or load_params()
    bpm = max(1.0, float(bpm))
    bar = 4.0 * 60.0 / bpm
    n_bars = max(1, int(round(float(overlap) / bar)))
    n = int(n_frames or max(16, n_bars * 8))
    ga, gb, ea, eb = curves(params, n)
    out: list[dict] = []
    for j in range(n_bars):
        i0 = int(j / max(1, n_bars) * n)
        i1 = max(i0 + 1, int((j + 1) / max(1, n_bars) * n))
        va = float(ga[i0:i1].mean())
        vb = float(gb[i0:i1].mean())
        out.append({"at_bar": j, "tool": "mixer.channel", "target": "A",
                    "params": {"value": round(va, 4)}})
        out.append({"at_bar": j, "tool": "mixer.channel", "target": "B",
                    "params": {"value": round(vb, 4)}})
        for bi, band in enumerate(("low", "mid", "high")):
            for side, arr, ch in (("A", ea, va), ("B", eb, vb)):
                if ch <= 1e-4:
                    continue
                # arr[bi] уже в dB относительно канала
                db = float(np.clip(arr[bi, i0:i1].mean(), -24.0, 12.0))
                out.append({"at_bar": j, "tool": f"eq.{band}",
                            "target": side, "params": {"db": round(db, 2)}})
    return out


def plan(bpm: float, overlap: float,
         params: list[float] | None = None) -> dict:
    """План перехода: длительность, число баров, кривые и actions."""
    bpm = max(1.0, float(bpm))
    bar = 4.0 * 60.0 / bpm
    n_bars = max(1, int(round(float(overlap) / bar)))
    return {
        "bpm": bpm,
        "overlap": float(overlap),
        "bars": n_bars,
        "seconds": n_bars * bar,
        "params": params or load_params(),
        "actions": actions_for(bpm, overlap, params),
    }
