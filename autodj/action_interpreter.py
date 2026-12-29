"""Action interpreter: план → рецепт для реального DSP.

Проверяет actions по схеме `dj_tools.TOOLS` и сводит кривые к рецепту,
который понимает `live.schedule_transition`. Полное покадровое управление
фейдерами в движке пока не поддерживается, поэтому A/B-гейны
аппроксимируются кроссфейдером, а EQ/фильтр — ramp'ами.
"""

from __future__ import annotations

from autodj.dj_tools import TOOLS


def validate(actions: list[dict]) -> list[str]:
    errs: list[str] = []
    for i, a in enumerate(actions):
        tool = str(a.get("tool") or "")
        spec = TOOLS.get(tool)
        if spec is None:
            errs.append(f"{i}: неизвестный инструмент {tool}")
            continue
        target = str(a.get("target") or "A")
        if target not in spec.get("targets", ()) and spec.get("targets"):
            errs.append(f"{i}: {tool} не поддерживает target={target}")
        at = float(a.get("at_bar") or 0.0)
        if at < 0:
            errs.append(f"{i}: at_bar < 0")
        params = a.get("params") or {}
        for name, val in params.items():
            ps = (spec.get("params") or {}).get(name)
            if ps is None:
                errs.append(f"{i}: {tool} не знает параметр {name}")
                continue
            lo = ps.get("min") if isinstance(ps, dict) else None
            hi = ps.get("max") if isinstance(ps, dict) else None
            try:
                v = float(val)
            except (TypeError, ValueError):
                errs.append(f"{i}: {name}={val} не число")
                continue
            if lo is not None and v < float(lo):
                errs.append(f"{i}: {name}={v} < {lo}")
            if hi is not None and v > float(hi):
                errs.append(f"{i}: {name}={v} > {hi}")
    return errs


def _band_curve(actions: list[dict], bpm: float, n_bars: int,
                target: str, band: str) -> list[float]:
    vals = []
    for b in range(n_bars):
        v = 0.0
        for a in actions:
            if (str(a.get("target")) == target
                    and str(a.get("tool")) == f"eq.{band}"
                    and abs(float(a.get("at_bar") or 0) - b) < 0.5):
                v = float((a.get("params") or {}).get("db", 0.0))
        vals.append(v)
    return vals


def to_recipe(actions: list[dict], bpm: float, overlap: float) -> dict:
    """Сводка actions в рецепт для live.schedule_transition."""
    bpm = max(1.0, float(bpm))
    bar = 4 * 60.0 / bpm
    n_bars = max(1, int(round(float(overlap) / bar)))
    ga = [1.0] * n_bars
    gb = [1.0] * n_bars
    for a in actions:
        tool = str(a.get("tool") or "")
        if tool not in ("mixer.channel", "mixer.crossfader"):
            continue
        b = int(round(float(a.get("at_bar") or 0)))
        if not (0 <= b < n_bars):
            continue
        p = a.get("params") or {}
        if tool == "mixer.crossfader":
            v = float(p.get("value", 0.5))
            ga[b], gb[b] = 1.0 - v, v
        elif str(a.get("target")) == "A":
            ga[b] = float(p.get("value", 1.0))
        else:
            gb[b] = float(p.get("value", 1.0))
    low_a = _band_curve(actions, bpm, n_bars, "A", "low")
    low_b = _band_curve(actions, bpm, n_bars, "B", "low")
    cut = (gb and gb[0] > 0.6 and ga and ga[0] < 0.4)
    filter_in = bool(low_b and low_b[0] < -4.0
                     and gb[0] < 0.5 and (gb[-1] > gb[0] + 0.2))
    low_cut_a = bool(low_a and min(low_a) < -6.0)
    recipe = {
        "cut": bool(cut),
        "fade_bars": n_bars,
        "low_cut_a": low_cut_a,
        "filter_in": filter_in,
        "entry": "mix_in",
        "bars": n_bars,
        "estimate": {"gain_a_start": ga[0], "gain_a_end": ga[-1],
                     "gain_b_start": gb[0], "gain_b_end": gb[-1]},
    }
    return recipe


def apply(mixer, a_meta: dict, b_meta: dict, actions: list[dict],
          point: float, overlap: float,
          at_seconds: float | None = None,
          which: str = "A") -> dict:
    """Проверяет actions и ставит переход в реальный микшер."""
    errs = validate(actions)
    if errs:
        raise ValueError("невалидные actions: " + "; ".join(errs[:5]))
    bpm = float(a_meta.get("bpm") or 120.0)
    recipe = to_recipe(actions, bpm, float(overlap))
    from autodj.live import schedule_transition

    return schedule_transition(
        mixer, a_meta, b_meta, point, at_seconds=at_seconds,
        xfade_bars=int(recipe["fade_bars"]), which=which,
        entry=recipe["entry"])
