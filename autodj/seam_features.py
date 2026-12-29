"""Признаки «шва» перехода для обучаемого Seam Scorer.

Извлекаются из покадровых огибающих (стемы `_feat.npz`, 0.25 с; полосы
`bands.npz`, 0.5 с) и метаданных трека, без нейросетей и без рендера:

  * вокал: перекрытие под кривыми гейнов, пики на выходе A / входе B;
  * энергия: провал (dip), наклоны A/B, отношение энергий;
  * бас/верх: конфликт низа, суммарная плотность;
  * ритм: ошибка фазы бита A↔B, смещение от такта/8-тактовой фразы;
  * структура: попадание конца бленда в дроп B, секции выхода/входа;
  * гармония/темп: Camelot-совместимость, |log2(bpm_b/bpm_a)|.

Один и тот же экстрактор используется для синтетических пар
(`tools/train_seam_scorer.py`) и для валидации на реальных 👍/👎.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from .transition_plan import curves, load_params

FEATURES = [
    # вокал
    "vocal", "vocal_overlap", "vocal_a", "vocal_b", "vocal_gap",
    "vocal_a_peak", "vocal_b_peak",
    # энергия
    "energy_a", "energy_b", "energy_ratio", "dip", "energy_min_rel",
    "slope_a", "slope_b", "slope_pen",
    # полосы
    "bass_clash", "bass_a", "bass_b", "high_clash", "band_missing",
    # ритм/фраза
    "phase_err", "bar_off_a", "phrase8_off", "bars_rel",
    "blend_over_rem_a", "blend_over_b", "exit_frac", "entry_frac",
    # структура
    "drop_err", "has_drop", "exit_outro", "exit_breakdown",
    "exit_high", "entry_intro", "entry_breakdown",
    # гармония/темп
    "key_dist", "key_compat", "bpm_rel",
]

_SF = None
_BI = None
_INIT = False


def _indices():
    global _SF, _BI, _INIT
    if _INIT:
        return _SF, _BI
    _INIT = True
    try:
        from .stemfeat import get_index

        _SF = get_index()
    except Exception:  # noqa: BLE001
        _SF = None
    try:
        from .bands import BandIndex

        for p in (Path("bands.npz"),
                  Path(__file__).resolve().parents[1] / "bands.npz"):
            if p.exists():
                _BI = BandIndex(p)
                break
    except Exception:  # noqa: BLE001
        _BI = None
    return _SF, _BI


def reset_cache() -> None:
    global _SF, _BI, _INIT
    _SF = _BI = None
    _INIT = False


def _f(x, default: float = 0.0) -> float:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return default
    return v if math.isfinite(v) else default


def _sections(meta: dict) -> list[dict]:
    s = meta.get("sections_json")
    if isinstance(s, str):
        try:
            s = json.loads(s or "[]")
        except Exception:  # noqa: BLE001
            return []
    return s if isinstance(s, list) else []


def _section_label(meta: dict, t: float) -> str:
    for s in _sections(meta):
        try:
            if _f(s.get("start"), -1.0) <= t < _f(s.get("end"), -1.0):
                return str(s.get("label") or "").lower()
        except Exception:  # noqa: BLE001
            continue
    return ""


def _camelot_dist(a, b) -> float:
    try:
        na, la = int(str(a)[:-1]), str(a)[-1].upper()
        nb, lb = int(str(b)[:-1]), str(b)[-1].upper()
        if la == lb:
            d = abs(na - nb)
            return float(min(d, 12 - d))
        if na == nb:
            return 1.0
        d = abs(na - nb)
        return float(min(d, 12 - d) + 1)
    except Exception:  # noqa: BLE001
        return 3.5


def _interp_curve(arr: np.ndarray | None, t0: float, dur: float,
                  hop: float, n: int) -> np.ndarray:
    out = np.zeros(n, np.float32)
    if arr is None or len(arr) == 0 or dur <= 0:
        return out
    a = max(0.0, float(t0) / hop)
    b = min(float(len(arr) - 1), (float(t0) + float(dur)) / hop)
    if b <= a:
        return out
    x = np.linspace(a, b, n)
    return np.interp(x, np.arange(len(arr), dtype=np.float32),
                     arr.astype(np.float32)).astype(np.float32)


def seam_features(a: dict, b: dict, point: float, start_b: float,
                  bars: int, arch: str | None = None) -> dict:
    """Полный вектор признаков шва для пары треков и точки/входа/длины."""
    sf, bi = _indices()
    bpm_a = max(1.0, _f(a.get("bpm"), 120.0))
    bpm_b = max(1.0, _f(b.get("bpm"), 120.0))
    bar_a = 4.0 * 60.0 / bpm_a
    bar_b = 4.0 * 60.0 / bpm_b
    bars = max(1, int(bars or 8))
    dur = bars * bar_a
    n = max(16, int(round(dur / 0.25)))
    point = max(0.0, float(point))
    start_b = max(0.0, float(start_b))
    dur_a = max(1.0, _f(a.get("duration"), 240.0))
    dur_b = max(1.0, _f(b.get("duration"), 240.0))

    if arch:
        try:
            from .archetypes import curve as arch_curve

            ga, gb, _, _ = arch_curve(arch, n)
            ga = np.asarray(ga, np.float32)
            gb = np.asarray(gb, np.float32)
        except Exception:  # noqa: BLE001
            ga, gb, _, _ = curves(load_params(), n)
    else:
        ga, gb, _, _ = curves(load_params(), n)
    ga = np.asarray(ga, np.float32)
    gb = np.asarray(gb, np.float32)

    # --- стемы: вокал/инструментал
    pa = str(a.get("path") or "")
    pb = str(b.get("path") or "")
    wa = sf.window(pa, point, point + dur, n) if sf is not None else None
    wb = sf.window(pb, start_b, start_b + dur, n) if sf is not None else None
    if wa is not None and wb is not None:
        va, ia = wa
        vb, ib = wb
        ae = va * ga
        be = vb * gb
        vocal = float(np.mean(np.minimum(ae, be)) /
                      (np.mean(np.maximum(ae, be)) + 1e-6))
        vocal_overlap = float(np.mean(np.minimum(ae, be)))
        vocal_a, vocal_b = float(np.mean(ae)), float(np.mean(be))
        vocal_gap = abs(vocal_a - vocal_b)
        ea_env = (va + ia) * ga
        eb_env = (vb + ib) * gb
        energy_a, energy_b = float(np.mean(ea_env)), float(np.mean(eb_env))
        mxa, mxb = max(1e-6, energy_a), max(1e-6, energy_b)
        blend = ea_env + eb_env
        dip = max(0.0, 0.8 * min(mxa, mxb) - float(np.mean(blend))) / max(
            1e-6, max(mxa, mxb))
        energy_min_rel = float(np.min(blend)) / max(1e-6, max(mxa, mxb))
        tt = np.linspace(0.0, 1.0, n)
        try:
            slope_a = float(np.polyfit(tt, np.log(ea_env + 1e-3), 1)[0])
            slope_b = float(np.polyfit(tt, np.log(eb_env + 1e-3), 1)[0])
        except Exception:  # noqa: BLE001
            slope_a = slope_b = 0.0
        slope_pen = min(1.0, max(0.0, slope_a) + max(0.0, -slope_b))
        # пики вокала в окнах выхода A и входа B
        pve = sf.window(pa, max(0.0, point - 8.0), point + 0.25, 24)
        pvb = sf.window(pb, start_b, start_b + 10.0, 24)
        vocal_a_peak = float(np.percentile(pve[0], 90)) if pve else vocal_a
        vocal_b_peak = float(np.percentile(pvb[0], 90)) if pvb else vocal_b
    else:
        vocal = vocal_overlap = vocal_a = vocal_b = vocal_gap = 0.0
        vocal_a_peak = vocal_b_peak = 0.0
        energy_a = energy_b = 0.0
        dip = energy_min_rel = slope_a = slope_b = slope_pen = 0.0

    # --- полосы (доли энергии): бас/верх
    la = lb = ha = hb = None
    if bi is not None:
        la_arr = bi._get(pa, bi.low)
        lb_arr = bi._get(pb, bi.low)
        ha_arr = bi._get(pa, bi.high)
        hb_arr = bi._get(pb, bi.high)
        la = _interp_curve(la_arr, point, dur, bi.hop, n)
        lb = _interp_curve(lb_arr, start_b, dur, bi.hop, n)
        ha = _interp_curve(ha_arr, point, dur, bi.hop, n)
        hb = _interp_curve(hb_arr, start_b, dur, bi.hop, n)
        band_missing = 0.0 if (la_arr is not None and lb_arr is not None) \
            else 1.0
    else:
        band_missing = 1.0
    if la is not None and lb is not None:
        lae, lbe = la * ga, lb * gb
        bass_clash = float(np.mean(la * lb * ga * gb) /
                           (np.mean(lae) + np.mean(lbe) + 1e-6))
        bass_a, bass_b = float(np.mean(lae)), float(np.mean(lbe))
        hae, hbe = ha * ga, hb * gb
        high_clash = float(np.mean(ha * hb * ga * gb) /
                           (np.mean(hae) + np.mean(hbe) + 1e-6))
    else:
        bass_clash = bass_a = bass_b = high_clash = 0.0

    # --- ритм/фраза
    beat_a = 60.0 / bpm_a
    beat_b = 60.0 / bpm_b
    off_a = _f(a.get("grid_offset"), 0.0)
    off_b = _f(b.get("grid_offset"), 0.0)
    ph_a = ((point - off_a) % beat_a) / beat_a
    ph_b = ((start_b - off_b) % beat_b) / beat_b
    phase_err = abs(((ph_a - ph_b + 0.5) % 1.0) - 0.5)
    bar_a_pos = (point - off_a) / bar_a
    bar_off_a = abs(bar_a_pos - round(bar_a_pos))
    phrase8_off = abs(((point - off_a) / (8.0 * bar_a) -
                       round((point - off_a) / (8.0 * bar_a))) * 8.0)
    bars_rel = bars / 16.0
    blend_over_rem_a = dur / max(1.0, dur_a - point)
    blend_over_b = dur / dur_b
    exit_frac = point / dur_a
    entry_frac = start_b / dur_b

    # --- структура
    drop_b = _f(b.get("drop_at"), 0.0)
    has_drop = 1.0 if drop_b > 0.0 else 0.0
    if has_drop:
        drop_err = abs((start_b + bars * bar_b) - drop_b) / bar_b
    else:
        drop_err = 0.0
    label_a = _section_label(a, point)
    label_b = _section_label(b, start_b)
    exit_outro = 1.0 if label_a == "outro" else 0.0
    exit_breakdown = 1.0 if label_a == "breakdown" else 0.0
    exit_high = 1.0 if label_a == "high" else 0.0
    entry_intro = 1.0 if label_b == "intro" else 0.0
    entry_breakdown = 1.0 if label_b == "breakdown" else 0.0

    # --- гармония/темп
    key_dist = _camelot_dist(a.get("camelot"), b.get("camelot")) / 7.0
    try:
        from .planner import key_score

        key_compat = float(key_score(a.get("camelot"), b.get("camelot")))
    except Exception:  # noqa: BLE001
        key_compat = 1.0 - key_dist
    bpm_rel = abs(math.log2(bpm_b / bpm_a))

    d = {
        "vocal": vocal, "vocal_overlap": vocal_overlap,
        "vocal_a": vocal_a, "vocal_b": vocal_b, "vocal_gap": vocal_gap,
        "vocal_a_peak": vocal_a_peak, "vocal_b_peak": vocal_b_peak,
        "energy_a": energy_a, "energy_b": energy_b,
        "energy_ratio": math.log((energy_a + 1e-3) / (energy_b + 1e-3)),
        "dip": dip, "energy_min_rel": energy_min_rel,
        "slope_a": slope_a, "slope_b": slope_b, "slope_pen": slope_pen,
        "bass_clash": bass_clash, "bass_a": bass_a, "bass_b": bass_b,
        "high_clash": high_clash, "band_missing": band_missing,
        "phase_err": phase_err, "bar_off_a": bar_off_a,
        "phrase8_off": phrase8_off, "bars_rel": bars_rel,
        "blend_over_rem_a": blend_over_rem_a, "blend_over_b": blend_over_b,
        "exit_frac": exit_frac, "entry_frac": entry_frac,
        "drop_err": drop_err, "has_drop": has_drop,
        "exit_outro": exit_outro, "exit_breakdown": exit_breakdown,
        "exit_high": exit_high, "entry_intro": entry_intro,
        "entry_breakdown": entry_breakdown,
        "key_dist": key_dist, "key_compat": key_compat, "bpm_rel": bpm_rel,
    }
    return {k: float(d.get(k, 0.0)) for k in FEATURES}


def vector(feats: dict) -> np.ndarray:
    return np.array([_f(feats.get(k), 0.0) for k in FEATURES], np.float32)
