"""Признаки кандидата для imitation-модели (выход A / вход B).

Один и тот же код используется при обучении (`tools/train_imitation.py`) и
при инференсе prior'а входа B (`autodj/entry_prior.py`), чтобы вектор
признаков совпадал.

Вход: компактные огибающие полного трека (8 каналов, шаг hop ≈0.255 с):
  e_all, e_low, e_mid, e_high, flux, vocal, v_local, has_vocal.
"""

from __future__ import annotations

import math

import numpy as np

CH_NAMES = ["e_all", "e_low", "e_mid", "e_high", "flux", "vocal", "v_loc",
            "has_vocal"]
POS_DIM = 18


def segment(arr: np.ndarray, t0: float, t1: float, hop: float):
    a = max(0, int(round(t0 / hop)))
    b = min(len(arr), int(round(t1 / hop)) + 1)
    if b <= a:
        b = min(len(arr), a + 1)
    if b <= a:
        return None
    return arr[a:b]


def globals(arr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mu = arr.mean(axis=0)
    sd = arr.std(axis=0) + 1e-4
    return mu, sd


def pos_feats(t: float, dur: float, bpm: float, bar: float) -> list[float]:
    frac = t / max(1.0, dur)
    rem = max(0.0, dur - t)
    bar = max(1e-6, bar)
    return [
        frac, frac * frac, frac ** 3, math.sqrt(max(0.0, frac)),
        math.exp(-frac / 0.08), math.exp(-frac / 0.2),
        math.exp(-frac / 0.5),
        rem / 60.0, t / 60.0,
        math.log1p(max(0.0, dur - t)), math.log1p(max(0.0, t)),
        t / bar, rem / bar,
        1.0 if dur > 0 else 0.0,
        math.log(max(1.0, dur)),
        bpm / 120.0,
        bpm / 200.0,
        dur / 240.0,
    ]


def local_feats(arr: np.ndarray, t: float, hop: float, mu, sd,
                extended: bool = False) -> list[float]:
    w_near = segment(arr, t - 0.6, t + 0.6, hop)
    w_prev = segment(arr, t - 4.0, t, hop)
    w_next = segment(arr, t, t + 4.0, hop)
    w_far = segment(arr, t + 4.0, t + 12.0, hop)
    w_early = segment(arr, t - 8.0, t - 4.0, hop)
    out = []
    for c in range(arr.shape[1]):
        near = float(w_near[:, c].mean()) if w_near is not None else 0.0
        prev = float(w_prev[:, c].mean()) if w_prev is not None else 0.0
        nxt = float(w_next[:, c].mean()) if w_next is not None else 0.0
        far = float(w_far[:, c].mean()) if w_far is not None else 0.0
        early = float(w_early[:, c].mean()) if w_early is not None else 0.0
        out += [
            (near - mu[c]) / sd[c],
            (prev - mu[c]) / sd[c],
            (nxt - mu[c]) / sd[c],
            (far - mu[c]) / sd[c],
            (nxt - prev),
            (far - nxt),
            (prev - early),
        ]
    if w_near is not None:
        m = w_near.mean(axis=0)
        s = float(m[0]) + 1e-4
        out += [float(m[1] / s), float(m[2] / s), float(m[3] / s),
                float(m[4])]
    else:
        out += [0.0, 0.0, 0.0, 0.0]
    if extended:
        # мультимасштабный контекст: долгие окна ±12–32 с и пики впереди/позади
        for c in (0, 1, 3, 5):  # e_all, low, high, vocal
            wb = segment(arr, t - 32.0, t - 12.0, hop)
            wa = segment(arr, t + 12.0, t + 32.0, hop)
            b_ = (float(wb[:, c].mean()) - mu[c]) / sd[c] \
                if wb is not None else 0.0
            a_ = (float(wa[:, c].mean()) - mu[c]) / sd[c] \
                if wa is not None else 0.0
            out += [a_, b_, a_ - b_]
        for c in (0, 5):
            wf = segment(arr, t + 2.0, t + 40.0, hop)
            wp = segment(arr, t - 40.0, t - 2.0, hop)
            cur = float(w_near[:, c].mean()) if w_near is not None else 0.0
            out.append((float(wf[:, c].max()) - cur) / sd[c]
                       if wf is not None else 0.0)
            out.append((float(wp[:, c].max()) - cur) / sd[c]
                       if wp is not None else 0.0)
    return out


def global_feats(arr: np.ndarray, dur: float, bpm: float) -> list[float]:
    mu, sd = globals(arr)
    n = len(arr)
    q = max(1, n // 5)
    head = arr[:q].mean(axis=0)
    tail = arr[-q:].mean(axis=0)
    mid = arr[n // 4: 3 * n // 4].mean(axis=0) if n > 8 else mu
    out = [float(dur), float(bpm), float(mu[0]), float(sd[0]),
           float(mu[5]), float(sd[5]), float(mu[7])]
    out += [float(v) for v in head[:6]]
    out += [float(v) for v in tail[:6]]
    out += [float(v) for v in mid[:6]]
    out += [float(tail[0] - head[0]), float(tail[5] - head[5])]
    return out


def build_candidate_matrix(arr_self: np.ndarray, arr_other: np.ndarray,
                           times, dur_self: float, dur_other: float,
                           bpm_self: float, bpm_other: float, bar: float,
                           hop: float, extended: bool = False
                           ) -> tuple[np.ndarray, int]:
    """Матрица признаков (K, F) для кандидатов `times` и размер pos-блока."""
    mu, sd = globals(arr_self)
    g_self = global_feats(arr_self, dur_self, bpm_self)
    g_other_mu = globals(arr_other)[0]
    g_other = [float(dur_other), float(bpm_other),
               float(g_other_mu[0]), float(g_other_mu[5]),
               float(g_other_mu[7])]
    pair = [abs(math.log2(max(1.0, bpm_self) / max(1.0, bpm_other))),
            dur_other / max(1.0, dur_self)]
    rows = []
    for t in times:
        fpos = pos_feats(float(t), dur_self, bpm_self, bar)
        floc = local_feats(arr_self, float(t), hop, mu, sd,
                           extended=extended)
        rows.append(fpos + g_self + g_other + pair + floc)
    F = np.array(rows, np.float32)
    F = np.nan_to_num(F, nan=0.0, posinf=0.0, neginf=0.0)
    pos_cols = len(pos_feats(0.0, dur_self, bpm_self, bar))
    return F, pos_cols


def candidate_vector(arr_self: np.ndarray, arr_other: np.ndarray, t: float,
                     dur_self: float, dur_other: float, bpm_self: float,
                     bpm_other: float, bar: float, hop: float) -> np.ndarray:
    F, _ = build_candidate_matrix(arr_self, arr_other, [t], dur_self,
                                  dur_other, bpm_self, bpm_other, bar, hop)
    return F[0]
