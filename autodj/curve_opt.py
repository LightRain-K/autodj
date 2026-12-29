"""Оптимизация EQ-кривых перехода под конкретную пару A/B.

Гейны остаются equal-power (кроссфейдер), а эквалайзер подбирается так, чтобы:

  * не было одновременного вокала у A и B;
  * не сталкивались низы;
  * суммарная энергия не проваливалась;
  * кривые не уезжали далеко от арохетипа (регуляризация).

Данные — `vocals.npz` / `bands.npz` (504 трека, шаг 0.5 с), поэтому
оптимизация не требует обучения и работает на любой паре библиотеки.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from .bands import BandIndex
from .torch_env import ensure_torch
from .vocals import VocalIndex

P = 12
HOP = 0.5

_VI: VocalIndex | None = None
_BI: BandIndex | None = None


def _indexes() -> tuple[VocalIndex, BandIndex]:
    global _VI, _BI
    if _VI is None:
        for p in (Path("vocals.npz"),
                  Path(__file__).resolve().parents[1] / "vocals.npz"):
            if p.exists():
                _VI = VocalIndex(p)
                break
    if _BI is None:
        for p in (Path("bands.npz"),
                  Path(__file__).resolve().parents[1] / "bands.npz"):
            if p.exists():
                _BI = BandIndex(p)
                break
    if _VI is None or _BI is None:
        raise RuntimeError("нет vocals.npz / bands.npz")
    return _VI, _BI


def _slice(arr: np.ndarray | None, t0: float, dur: float, n: int) -> np.ndarray:
    out = np.zeros(n, np.float32)
    if arr is None or arr.size == 0:
        return out
    a = max(0, int(round(t0 / HOP)))
    b = min(arr.size, a + int(math.ceil(dur / HOP)))
    if b > a:
        seg = np.asarray(arr[a:b], np.float32)
        x = np.linspace(0.0, 1.0, seg.size)
        xi = np.linspace(0.0, 1.0, n)
        out[:] = np.interp(xi, x, seg)
    return out


def _interp(points, n: int):
    x = np.linspace(0.0, 1.0, n)
    src = np.linspace(0.0, 1.0, points.shape[-1])
    out = np.stack([np.interp(x, src, points[i])
                    for i in range(points.shape[0])])
    return out


def _interp_t(points, n: int):
    torch = ensure_torch()

    c, p = points.shape
    x = torch.linspace(0.0, float(p - 1), n)
    i0 = torch.floor(x).long().clamp(0, p - 2)
    f = (x - i0.float()).unsqueeze(0)
    return points[:, i0] * (1.0 - f) + points[:, i0 + 1] * f


def _vocal_curve(path: str, t0: float, dur: float, n: int) -> np.ndarray:
    """Вокальная огибающая: сначала покадровые фичи стемов (0.25 с, 518
    треков), иначе vocals.npz (DSP-прокси, 504 трека)."""
    try:
        from .stemfeat import get_index

        idx = get_index()
        if idx is not None:
            w = idx.window(path, t0, t0 + dur, n)
            if w is not None:
                return np.asarray(w[0], np.float32)
    except Exception:  # noqa: BLE001
        pass
    vi, _ = _indexes()
    return _slice(vi.get(path), t0, dur, n)


def optimize_pair(a_meta: dict, b_meta: dict, joint: dict,
                  prior_eq: tuple[np.ndarray, np.ndarray] | None = None,
                  iters: int = 700, seed: int = 0) -> dict:
    """Возвращает оптимальные EQ-кривые (dB) в P точках и стоимости."""
    torch = ensure_torch()

    torch.manual_seed(seed)
    vi, bi = _indexes()
    pa = str(a_meta.get("path") or "")
    pb = str(b_meta.get("path") or "")
    bpm_a = float(a_meta.get("bpm") or 120.0)
    bpm_b = float(b_meta.get("bpm") or 120.0)
    bar = 4.0 * 60.0 / max(1.0, bpm_a)
    bars = max(2, int(joint.get("bars") or 8))
    fade = bars * bar
    point = float(joint.get("point") or 0.0)
    start_b = float(joint.get("start_b") or 0.0)
    rate_b = bpm_a / max(1.0, bpm_b)
    rate_b = rate_b if abs(rate_b - 1.0) <= 0.08 else 1.0

    n = max(24, int(round(fade / HOP)))
    va = torch.tensor(_vocal_curve(pa, point, fade, n))
    vb = torch.tensor(_vocal_curve(pb, start_b, fade * rate_b, n))
    la = torch.tensor(_slice(bi._get(pa, bi.low), point, fade, n))
    lb = torch.tensor(_slice(bi._get(pb, bi.low), start_b, fade * rate_b, n))
    ma = torch.tensor(_slice(bi._get(pa, bi.mid), point, fade, n))
    mb = torch.tensor(_slice(bi._get(pb, bi.mid), start_b, fade * rate_b, n))
    ha = torch.tensor(_slice(bi._get(pa, bi.high), point, fade, n))
    hb = torch.tensor(_slice(bi._get(pb, bi.high), start_b, fade * rate_b, n))

    s = torch.linspace(0.0, 1.0, n)
    sm = s * s * (3.0 - 2.0 * s)
    ga = torch.cos(sm * math.pi / 2)
    gb = torch.sin(sm * math.pi / 2)

    if prior_eq is None:
        z = torch.zeros(3, P)
        prior_a, prior_b = z, z
    else:
        prior_a = torch.tensor(np.asarray(prior_eq[0], np.float32))
        prior_b = torch.tensor(np.asarray(prior_eq[1], np.float32))

    raw_a = torch.nn.Parameter(prior_a.clone())
    raw_b = torch.nn.Parameter(prior_b.clone())
    opt = torch.optim.Adam([raw_a, raw_b], lr=0.08)
    eps = 1e-6
    target = None

    for _ in range(iters):
        opt.zero_grad()
        # только срезы: бусты в переходе перегружают лимитер и хрипят
        ea = torch.clamp(torch.tanh(raw_a) * 24.0, max=0.0)
        eb = torch.clamp(torch.tanh(raw_b) * 24.0, max=0.0)
        ea_f = _interp_t(ea, n)
        eb_f = _interp_t(eb, n)
        pa_l = 10 ** (ea_f[0] / 10)
        pb_l = 10 ** (eb_f[0] / 10)
        pa_m = 10 ** (ea_f[1] / 10)
        pb_m = 10 ** (eb_f[1] / 10)
        pa_h = 10 ** (ea_f[2] / 10)
        pb_h = 10 ** (eb_f[2] / 10)
        a2 = ga ** 2
        b2 = gb ** 2
        a_low = a2 * la * pa_l
        b_low = b2 * lb * pb_l
        low = a_low + b_low
        mid = a2 * ma * pa_m + b2 * mb * pb_m
        high = a2 * ha * pa_h + b2 * hb * pb_h
        # перекрытие, а не произведение: минимизируем одновременный вокал/низ
        va_eff = a2 * va * pa_m
        vb_eff = b2 * vb * pb_m
        vocal = torch.minimum(va_eff, vb_eff).sum() / (
            0.5 * (va_eff + vb_eff).sum() + eps)
        clash = torch.minimum(a_low, b_low).sum() / (
            0.5 * (a_low + b_low).sum() + eps)
        # провал считаем по mid+high: срез низа — это бас-своп, а не дыра
        body = mid + high
        tgt_body = max(1e-3, float((ma + ha).mean()),
                       float((mb + hb).mean()))
        dip = ((torch.log(body + eps) - math.log(tgt_body)) ** 2).mean()
        tv = ((ea[:, 1:] - ea[:, :-1]) ** 2).mean() + \
             ((eb[:, 1:] - eb[:, :-1]) ** 2).mean()
        reg = ((ea - prior_a) ** 2).mean() + ((eb - prior_b) ** 2).mean()
        loss = (1.0 * vocal + 1.0 * clash + 1.0 * dip
                + 0.05 * tv + 0.15 * reg)
        loss.backward()
        opt.step()

    with torch.no_grad():
        ea = torch.clamp(torch.tanh(raw_a) * 24.0, max=0.0).numpy()
        eb = torch.clamp(torch.tanh(raw_b) * 24.0, max=0.0).numpy()
    return {"eq_a": ea, "eq_b": eb, "fade": fade, "n": n,
            "target": float(target) if target is not None else 0.0}


def costs(a_meta: dict, b_meta: dict, joint: dict,
          eq_a: np.ndarray | None = None,
          eq_b: np.ndarray | None = None) -> dict:
    """Объективные стоимости для готовых кривых (для сравнения)."""
    vi, bi = _indexes()
    bpm_a = float(a_meta.get("bpm") or 120.0)
    bpm_b = float(b_meta.get("bpm") or 120.0)
    bar = 4.0 * 60.0 / max(1.0, bpm_a)
    fade = max(2, int(joint.get("bars") or 8)) * bar
    point = float(joint.get("point") or 0.0)
    start_b = float(joint.get("start_b") or 0.0)
    n = max(24, int(round(fade / HOP)))
    va = _vocal_curve(str(a_meta.get("path") or ""), point, fade, n)
    vb = _vocal_curve(str(b_meta.get("path") or ""), start_b, fade, n)
    la = _slice(bi._get(str(a_meta.get("path") or ""), bi.low), point, fade, n)
    lb = _slice(bi._get(str(b_meta.get("path") or ""), bi.low),
                start_b, fade, n)
    ma = _slice(bi._get(str(a_meta.get("path") or ""), bi.mid), point, fade, n)
    mb = _slice(bi._get(str(b_meta.get("path") or ""), bi.mid),
                start_b, fade, n)
    ha = _slice(bi._get(str(a_meta.get("path") or ""), bi.high), point, fade, n)
    hb = _slice(bi._get(str(b_meta.get("path") or ""), bi.high),
                start_b, fade, n)
    s = np.linspace(0.0, 1.0, n)
    sm = s * s * (3.0 - 2.0 * s)
    ga = np.cos(sm * np.pi / 2)
    gb = np.sin(sm * np.pi / 2)
    if eq_a is None:
        ea = np.zeros((3, n), np.float32)
    else:
        ea = _interp(np.asarray(eq_a, np.float32), n)
    if eq_b is None:
        eb = np.zeros((3, n), np.float32)
    else:
        eb = _interp(np.asarray(eq_b, np.float32), n)
    a2, b2 = ga ** 2, gb ** 2
    a_low = a2 * la * 10 ** (ea[0] / 10)
    b_low = b2 * lb * 10 ** (eb[0] / 10)
    low = a_low + b_low
    mid = a2 * ma * 10 ** (ea[1] / 10) + b2 * mb * 10 ** (eb[1] / 10)
    high = a2 * ha * 10 ** (ea[2] / 10) + b2 * hb * 10 ** (eb[2] / 10)
    va_eff = a2 * va * 10 ** (ea[1] / 10)
    vb_eff = b2 * vb * 10 ** (eb[1] / 10)
    vocal = float(np.minimum(va_eff, vb_eff).sum() /
                  (0.5 * float((va_eff + vb_eff).sum()) + 1e-6))
    clash = float(np.minimum(a_low, b_low).sum() /
                  (0.5 * float(low.sum()) + 1e-6))
    tgt = max(1e-3, float((ma + ha).mean()), float((mb + hb).mean()))
    dip = float(np.mean((np.log(mid + high + 1e-6) - math.log(tgt)) ** 2))
    return {"vocal": round(vocal, 4), "clash": round(clash, 4),
            "dip": round(dip, 4)}


def curves_from_joint(a_meta: dict, b_meta: dict, joint: dict,
                      arch: str = "smooth_bass_swap") -> tuple[np.ndarray, np.ndarray]:
    """EQ архетипа в P точках (как в archetypes.curve)."""
    from .archetypes import curve

    _, _, ea, eb = curve(arch, P)
    return ea, eb


def attach_opt(cands: list[dict], a_meta: dict, b_meta: dict,
               top: int = 2, iters: int = 400) -> int:
    """Добавляет `opt_eq` первым anchor-кандидатам (для фонового планирования)."""
    done = 0
    for c in cands:
        if done >= top:
            break
        j = c.get("anchor")
        if not isinstance(j, dict) or j.get("opt_eq"):
            continue
        try:
            ea, eb = curves_from_joint(
                a_meta, b_meta, j,
                str(j.get("archetype") or "smooth_bass_swap"))
            o = optimize_pair(a_meta, b_meta, j, prior_eq=(ea, eb),
                              iters=iters)
            j["opt_eq"] = {"a": o["eq_a"], "b": o["eq_b"]}
            done += 1
        except Exception:  # noqa: BLE001
            continue
    return done
