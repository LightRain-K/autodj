"""Anchor Alignment: совместный выбор точки A, входа B и длины перехода.

Идея: B стартует за N тактов до своей ударной точки T_B (drop/mix_in),
ровно в T_A приходит в неё, а A в этот момент уходит. Стоимость считается
по реальным огибающим вокала/полос, без нейросети:

  vocal clash, bass clash, energy dip, key/BPM, phrase bonus.

Результат — ранжированные стыки (point, start_b, bars, cost).
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from autodj.set_planner import _camelot_dist
from autodj.transition_plan import curves, load_params

HOP = 0.5


def _sections(meta: dict) -> list[dict]:
    try:
        return list(json.loads(meta.get("sections_json") or "[]"))
    except Exception:
        return []


def _bar(meta: dict) -> float:
    return 4.0 * 60.0 / max(1.0, float(meta.get("bpm") or 120.0))


def _on_grid(t: float, off: float, step: float) -> bool:
    if step <= 0:
        return False
    d = abs(((float(t) - off + step / 2) % step) - step / 2)
    return d < 0.2 * step


def a_anchors(meta: dict, limit_frac: float = 0.45) -> list[tuple[float, bool]]:
    """Точки ухода A: концы/начала секций + 8-тактовая сетка."""
    dur = float(meta.get("duration") or 0.0)
    bar = _bar(meta)
    off = float(meta.get("grid_offset") or 0.0)
    out: dict[float, bool] = {}
    lo = dur * limit_frac
    for s in _sections(meta):
        for key in ("start", "end"):
            try:
                t = float(s.get(key) or 0.0)
            except (TypeError, ValueError):
                continue
            if lo <= t <= dur - 2.0:
                out[round(t, 3)] = True
    step = 8.0 * bar
    if step > 0.2:
        k0 = math.ceil((lo - off) / step)
        k1 = math.floor((dur - 2.0 - off) / step)
        for k in range(k0, k1 + 1):
            t = off + k * step
            out.setdefault(round(t, 3), False)
    return sorted(out.items())


def b_targets(meta: dict) -> list[tuple[float, str]]:
    """Ударные точки B: drop, mix_in, intro_end, старты секций."""
    dur = float(meta.get("duration") or 0.0)
    out: dict[float, str] = {}
    for key, name in (("drop_at", "drop"), ("mix_in", "mix_in"),
                      ("intro_end", "intro_end")):
        try:
            v = float(meta.get(key) or 0.0)
        except (TypeError, ValueError):
            v = 0.0
        if 0.0 <= v < dur - 2.0:
            out[round(v, 3)] = name
    for s in _sections(meta):
        label = str(s.get("label") or "")
        if label in ("drop", "high", "chorus", "verse", "intro"):
            try:
                t = float(s.get("start") or 0.0)
            except (TypeError, ValueError):
                continue
            if 0.0 <= t < dur - 2.0:
                out.setdefault(round(t, 3), label)
    return sorted(out.items())


def _curve_at(idx, path: str, name: str, t0: float, t1: float,
              n: int) -> np.ndarray | None:
    if idx is None:
        return None
    try:
        if name == "vocal":
            c = idx.get(path)
        else:
            c = idx._get(path, getattr(idx, name))  # noqa: SLF001
    except Exception:
        c = None
    if c is None or len(c) == 0:
        return None
    a = max(0, int(t0 / HOP))
    b = max(a + 1, int(t1 / HOP) + 1)
    seg = c[a:b]
    if seg.size == 0:
        return None
    x = np.linspace(0, seg.size - 1, n)
    return np.interp(x, np.arange(seg.size), seg)


def _stem_cost(a: dict, b: dict, point: float, start_b: float, dur: float,
               n: int, ga, gb):
    """Вокал/энергия по стемам с шагом 0.25 с (если есть _feat.npz)."""
    try:
        from .stemfeat import get_index

        idx = get_index()
        if idx is None:
            return None
        wa = idx.window(str(a.get("path") or ""), point, point + dur, n)
        wb = idx.window(str(b.get("path") or ""), start_b, start_b + dur, n)
        if wa is None or wb is None:
            return None
        va, ia = wa
        vb, ib = wb
        ea = va + ia
        eb = vb + ib
        mxa = float(np.mean(ea * ga))
        mxb = float(np.mean(eb * gb))
        blend = ga * ea + gb * eb
        dip = max(0.0, 0.8 * min(mxa, mxb) - float(np.mean(blend))) / max(
            1e-6, max(mxa, mxb))
        ae = va * ga
        be = vb * gb
        vocal = float(np.mean(np.minimum(ae, be)) /
                      (np.mean(np.maximum(ae, be)) + 1e-6))
        # энергетический наклон: A должен уходить на спаде, B входить на подъёме
        tt = np.linspace(0.0, 1.0, n)
        try:
            sa = float(np.polyfit(tt, np.log(ea * ga + 1e-3), 1)[0])
            sb = float(np.polyfit(tt, np.log(eb * gb + 1e-3), 1)[0])
            slope = min(1.0, max(0.0, sa) + max(0.0, -sb))
        except Exception:  # noqa: BLE001
            slope = 0.0
        return float(vocal), float(dip + 0.15 * slope)
    except Exception:  # noqa: BLE001
        return None


def cost_of(a: dict, b: dict, point: float, start_b: float, bars: int,
            vocals=None, bands=None, params=None) -> dict:
    bar_a = _bar(a)
    bar_b = _bar(b)
    dur = max(1.0, bars * bar_a)
    n = max(8, int(dur / HOP))
    ga, gb, ea, eb = curves(params or load_params(), n)
    t_a0, t_a1 = point, point + dur
    t_b0, t_b1 = start_b, start_b + dur
    va = _curve_at(vocals, str(a.get("path") or ""), "vocal", t_a0, t_a1, n)
    vb = _curve_at(vocals, str(b.get("path") or ""), "vocal", t_b0, t_b1, n)
    la = _curve_at(bands, str(a.get("path") or ""), "low", t_a0, t_a1, n)
    lb = _curve_at(bands, str(b.get("path") or ""), "low", t_b0, t_b1, n)
    ma = _curve_at(bands, str(a.get("path") or ""), "mid", t_a0, t_a1, n)
    mb = _curve_at(bands, str(b.get("path") or ""), "mid", t_b0, t_b1, n)
    ha = _curve_at(bands, str(a.get("path") or ""), "high", t_a0, t_a1, n)
    hb = _curve_at(bands, str(b.get("path") or ""), "high", t_b0, t_b1, n)
    vocal = 0.0
    if va is not None and vb is not None:
        num = float(np.mean(va * vb * ga * gb))
        den = float(np.mean(va * ga) + np.mean(vb * gb)) + 1e-6
        vocal = num / den
    bass = 0.0
    if la is not None and lb is not None:
        num = float(np.mean(la * lb * ga * gb))
        den = float(np.mean(la * ga) + np.mean(lb * gb)) + 1e-6
        bass = num / den
    energy_a = ((la if la is not None else 0.0)
                + (ma if ma is not None else 0.0)
                + (ha if ha is not None else 0.0))
    energy_b = ((lb if lb is not None else 0.0)
                + (mb if mb is not None else 0.0)
                + (hb if hb is not None else 0.0))
    mix = ga * energy_a + gb * energy_b
    dip = max(0.0, 0.8 * min(float(np.mean(energy_a)),
                             float(np.mean(energy_b))) - float(np.mean(mix)))
    if va is None or vb is None:
        vocal = 0.45  # нет данных — штрафуем умеренно
    sc = _stem_cost(a, b, point, start_b, dur, n, ga, gb)
    if sc is not None:
        vocal, dip = sc
    key_pen = _camelot_dist(str(a.get("camelot") or ""),
                            str(b.get("camelot") or "")) / 7.0
    bpm_pen = min(abs(np.log2((float(b.get("bpm") or 120) * f)
                              / max(1.0, float(a.get("bpm") or 120))))
                  for f in (1.0, 2.0, 0.5))
    bpm_pen = max(0.0, bpm_pen - 0.02)
    phrase = 0.0
    off_a = float(a.get("grid_offset") or 0.0)
    if _on_grid(point, off_a, 8.0 * bar_a):
        phrase += 0.5
    drop = float(b.get("drop_at") or -1.0)
    if drop >= 0 and abs((start_b + bars * bar_b) - drop) < 0.25:
        phrase += 1.0
    bar_pen = 0.10 if (bars == 2 and vocal < 0.15) else 0.0
    # мягкий prior входа B из imitation-модели (обучена на реальных переходах
    # Raveform; z-скор относительно сетки тактов трека B). None — модели нет.
    entry_z = None
    try:
        from .entry_prior import entry_prior

        entry_z = entry_prior(a, b, start_b)
    except Exception:  # noqa: BLE001
        entry_z = None
    entry_bonus = 0.0
    if entry_z is not None:
        entry_bonus = 0.05 * max(-2.5, min(2.5, float(entry_z)))
    cost = (2.2 * vocal + 1.0 * bass + 2.0 * dip
            + 0.5 * key_pen + 0.8 * bpm_pen - 0.4 * phrase + bar_pen
            - entry_bonus)
    return {"cost": round(float(cost), 4), "vocal": round(vocal, 3),
            "bass": round(bass, 3), "dip": round(float(dip), 4),
            "key": round(float(key_pen), 3), "bpm": round(float(bpm_pen), 4),
            "phrase": round(float(phrase), 2),
            "bar_pen": round(float(bar_pen), 3),
            "entry_prior": (round(float(entry_z), 3)
                            if entry_z is not None else None),
            "entry_bonus": round(float(entry_bonus), 4)}


def align(a: dict, b: dict, bars_options=None,
          vocals=None, bands=None, top: int = 5) -> list[dict]:
    if bars_options is None:
        bar_b = _bar(b)
        try:
            intro = float(b.get("intro_end") or b.get("drop_at") or 0.0)
        except (TypeError, ValueError):
            intro = 0.0
        mix_in = float(b.get("mix_in") or 0.0)
        avail = max(0.0, intro - mix_in)
        max_bars = max(2, int(avail / max(0.1, bar_b))) if avail > 0 else 8
        # реальные переходы длиннее наших прежних 16 тактов: в drum&bass
        # медиана ~38 тактов, в house ~13. 32 такта добавляем, но только
        # если интро B хватает (max_bars считается по intro/mix_in).
        opts = {4, 8}
        try:
            from autodj.prior import bars_hint

            hint = bars_hint(float(a.get("bpm") or b.get("bpm") or 120.0),
                             a.get("genre") or b.get("genre"))
            if hint:
                opts.add(max(2, int(hint)))
        except Exception:  # noqa: BLE001
            pass
        bars_options = [n for n in sorted(opts) if n <= max_bars] or [2]
    if vocals is None:
        try:
            from autodj.vocals import VocalIndex

            for p in (Path("vocals.npz"),
                      Path(__file__).resolve().parents[1] / "vocals.npz"):
                if p.exists():
                    vocals = VocalIndex(p)
                    break
        except Exception:
            vocals = None
    if bands is None:
        try:
            from autodj.bands import BandIndex

            for p in (Path("bands.npz"),
                      Path(__file__).resolve().parents[1] / "bands.npz"):
                if p.exists():
                    bands = BandIndex(p)
                    break
        except Exception:
            bands = None
    bar_a, bar_b = _bar(a), _bar(b)
    da, db = float(a.get("duration") or 0), float(b.get("duration") or 0)
    out = []
    for point, section in a_anchors(a):
        for target, label in b_targets(b):
            for bars in bars_options:
                start_b = target - bars * bar_b
                if start_b < 0.0 or point + bars * bar_a > da - 0.5:
                    continue
                if start_b + bars * bar_b > db - 0.5:
                    continue
                c = cost_of(a, b, point, start_b, bars, vocals, bands)
                out.append({"point": round(point, 3),
                            "start_b": round(start_b, 3),
                            "target_b": round(target, 3),
                            "bars": int(bars),
                            "a_section": section, "b_target": label,
                            **c})
    out.sort(key=lambda x: x["cost"])
    return out[:top]


def best(a: dict, b: dict, **kw) -> dict | None:
    res = align(a, b, **kw)
    return res[0] if res else None


def _energy_fx(pick: dict, a: dict, b: dict) -> None:
    try:
        de = float(b.get("energy_mean") or 0.0) - float(
            a.get("energy_mean") or 0.0)
    except (TypeError, ValueError):
        de = 0.0
    arch = str(pick.get("archetype") or "")
    if de >= 0.30 and int(pick.get("bars") or 8) <= 4:
        pick["archetype"] = "echo_drop_cut"
        pick["fx"] = "echo_a"
    elif de >= 0.12 and arch == "smooth_bass_swap":
        pick["archetype"] = "filter_blend"
        pick["fx"] = "filter_a"


def _recipe_archetype(recipe: dict, joint: dict) -> str:
    if recipe.get("cut") or recipe.get("echo"):
        return "echo_drop_cut"
    if recipe.get("filter_a") or recipe.get("filter_b"):
        return "filter_blend"
    if int(joint.get("bars") or 8) <= 2 or float(
            joint.get("vocal") or 0.0) >= 0.30:
        return "vocal_safe_short"
    return "smooth_bass_swap"


def best_near(a: dict, b: dict, around: float, tol: float = 24.0,
              scorer=None, avoid: str | None = None, **kw) -> dict | None:
    """Лучший стык в окне ±tol секунд от желаемого времени."""
    res = align(a, b, top=24, **kw)
    if not res:
        return None
    near = [r for r in res if abs(float(r["point"]) - float(around)) <= tol]
    pick = (near or res)[0]
    if avoid:
        from autodj.archetypes import choose_archetype

        for cand in (near or res)[:6]:
            arch = cand.get("archetype") or choose_archetype(
                int(cand["bars"]), float(cand.get("vocal") or 0.0), 0,
                float(cand.get("bpm") or 0.0))
            if (arch != avoid
                    and float(cand["cost"]) <= float(pick["cost"]) + 0.08):
                pick = cand
                break
    if scorer is not None:
        try:
            from .candidates import choose_variant

            recipe = choose_variant(a, b, float(pick["point"]), scorer)
            if recipe:
                pick["recipe"] = recipe
                pick["archetype"] = _recipe_archetype(recipe, pick)
                _energy_fx(pick, a, b)
                return pick
        except Exception:
            pass
    from autodj.archetypes import choose_archetype

    try:
        from autodj.set_planner import _camelot_dist

        kd = _camelot_dist(str(a.get("camelot") or ""),
                           str(b.get("camelot") or ""))
    except Exception:
        kd = 0
    pick["archetype"] = choose_archetype(
        int(pick["bars"]), float(pick.get("vocal") or 0.0), kd,
        float(pick.get("bpm") or 0.0))
    _energy_fx(pick, a, b)
    return pick
