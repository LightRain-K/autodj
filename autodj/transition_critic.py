"""Transition Critic — объективные «уши» перехода без прослушивания.

Оценивает пару (A → B) и выбранное окно перехода по стемам и огибающим:
- пересечение вокалов (с учётом vocal-swap, если у обоих есть стемы);
- провал/скачок энергии в кроссфейде (равномощная смесь огибающих);
- спектральный конфликт (low/mid/high) и столкновение басов;
- темп/ключ (compat) и риск питч-синка;
- попадание точки выхода/входа в такт/фразу/секцию B;
- флаги качества исходников (клиппинг/перекомпрессия).

Это детерминированный критик (self-supervised по смыслу: эталон — физика
микса). Он не заменяет живой слух, но ловит измеримые дефекты заранее и даёт
Дирижёру/планировщику причину избегать пары.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from . import compat
from .sound_cards import get_card

ROOT = Path(__file__).resolve().parents[1]
ENV_PATH = ROOT / "data" / "library_env.npz"

_ENV_CACHE: dict = {"mtime": None, "index": None}


def _norm(x) -> str:
    p = x.get("path") if isinstance(x, dict) else x
    return str(p or "").replace("\\", "/").lower()


class _EnvIndex:
    def __init__(self):
        z = np.load(str(ENV_PATH), allow_pickle=False)
        self.ids = [str(x) for x in z["ids"]]
        self.paths = [str(x).replace("\\", "/").lower() for x in z["paths"]]
        self.offsets = np.asarray(z["offsets"], np.int64)
        self.feats = np.asarray(z["feats"], np.float32)
        self.hop = float(np.asarray(z["hop"]).reshape(-1)[0])
        self.by_id = {k: i for i, k in enumerate(self.ids)}
        self.by_path = {k: i for i, k in enumerate(self.paths)}

    def curve(self, item) -> np.ndarray | None:
        if isinstance(item, dict):
            i = None
            tid = item.get("id")
            if tid is not None:
                i = self.by_id.get(str(tid))
            if i is None:
                i = self.by_path.get(_norm(item.get("path")))
        else:
            i = self.by_id.get(str(item)) or self.by_path.get(_norm(item))
        if i is None:
            return None
        a, b = int(self.offsets[i]), int(self.offsets[i + 1])
        return self.feats[a:b] if b > a else None


def _env_index() -> _EnvIndex | None:
    try:
        mt = ENV_PATH.stat().st_mtime if ENV_PATH.exists() else None
    except OSError:
        mt = None
    if mt is None:
        return None
    if _ENV_CACHE.get("index") is not None and _ENV_CACHE.get("mtime") == mt:
        return _ENV_CACHE["index"]
    try:
        idx = _EnvIndex()
    except Exception:  # noqa: BLE001
        idx = None
    _ENV_CACHE["index"] = idx
    _ENV_CACHE["mtime"] = mt
    return idx


def _clip(v: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, float(v)))


def _sample_times(curve: np.ndarray, t0: float, dur: float, n: int,
                  hop: float) -> np.ndarray:
    m = curve.shape[0]
    t = np.linspace(t0, t0 + dur, n)
    idx = np.clip(np.round(t / max(1e-6, hop)).astype(int), 0, max(0, m - 1))
    return curve[idx]


def _meta_for_compat(card: dict, row: dict | None) -> dict:
    src = dict(row or {})
    src.setdefault("bpm", card.get("bpm"))
    src.setdefault("camelot", card.get("camelot"))
    e = card.get("energy_index")
    if e is None:
        e = src.get("energy_mean")
    src["energy_mean"] = e
    return src


def _band_profile(curve: np.ndarray | None, card: dict) -> np.ndarray:
    if curve is not None and curve.shape[0] > 4:
        e = float(np.mean(curve[:, 0])) + 1e-9
        return np.array([np.mean(curve[:, 1]) / e, np.mean(curve[:, 2]) / e,
                         np.mean(curve[:, 3]) / e], np.float32)
    low = float(card.get("low") or 0.0)
    mid = float(card.get("mid") or 0.0)
    high = float(card.get("high") or 0.0)
    s = low + mid + high + 1e-9
    return np.array([low / s, mid / s, high / s], np.float32)


def _section_label_at(card: dict, t: float) -> str:
    try:
        secs = json.loads(card.get("sections_json") or "[]")
    except Exception:  # noqa: BLE001
        return ""
    for s in secs:
        try:
            a, b = float(s.get("start") or 0.0), float(s.get("end") or 0.0)
        except (TypeError, ValueError):
            continue
        if a <= t < b:
            return str(s.get("label") or "")
    return ""


def _section_boundary_dist(card: dict, t: float) -> float | None:
    try:
        secs = json.loads(card.get("sections_json") or "[]")
    except Exception:  # noqa: BLE001
        return None
    best = None
    for s in secs:
        for key in ("start", "end"):
            try:
                x = float(s.get(key) or 0.0)
            except (TypeError, ValueError):
                continue
            d = abs(x - t)
            best = d if best is None else min(best, d)
    return best


def default_point(card: dict) -> float:
    try:
        from .planner import transition_point

        meta = {
            "duration": card.get("duration"),
            "bpm": card.get("bpm"),
            "sections_json": card.get("sections_json"),
            "grid_offset": card.get("grid_offset"),
            "mix_out": card.get("mix_out"),
            "outro_start": card.get("outro_start"),
        }
        return float(transition_point(meta, 0))
    except Exception:  # noqa: BLE001
        dur = float(card.get("duration") or 180.0)
        return max(0.0, dur * 0.72)


def critique(a, b, point_a: float | None = None, entry_b: float | None = None,
             fade_bars: int = 8, vocal_swap: bool | None = None,
             row_a: dict | None = None, row_b: dict | None = None) -> dict:
    """Оценить переход A→B. Возвращает risk 0..1, score=1-risk, level, причины."""
    ca = get_card(a) or {}
    cb = get_card(b) or {}
    ra = row_a or (a if isinstance(a, dict) else {})
    rb = row_b or (b if isinstance(b, dict) else {})
    ca = {**ra, **ca} if ca else dict(ra)
    cb = {**rb, **cb} if cb else dict(rb)
    if not ca.get("bpm") or not cb.get("bpm"):
        return {"score": 0.5, "risk": 0.5, "level": "warn",
                "reasons": ["нет данных о темпе/карточке звука"],
                "components": {}, "pair": [_norm(a), _norm(b)]}

    bpm_a = float(ca.get("bpm") or 120.0)
    bpm_b = float(cb.get("bpm") or 120.0)
    dur_a = float(ca.get("duration") or 180.0)
    dur_b = float(cb.get("duration") or 180.0)
    point = float(point_a) if point_a is not None else default_point(ca)
    point = max(0.0, min(point, max(0.5, dur_a - 1.0)))
    entry = float(entry_b) if entry_b is not None else float(
        cb.get("mix_in") or 0.0)
    entry = max(0.0, min(entry, max(0.5, dur_b - 1.0)))
    bar_a = 4.0 * 60.0 / max(1.0, bpm_a)
    bar_b = 4.0 * 60.0 / max(1.0, bpm_b)
    fade_s = max(1.0, min(40.0, float(max(2, int(fade_bars))) * bar_a))

    env = _env_index()
    cur_a = env.curve(ca) if env is not None else None
    cur_b = env.curve(cb) if env is not None else None
    stem_a = bool(ca.get("has_stems"))
    stem_b = bool(cb.get("has_stems"))
    swap_possible = bool(stem_a and stem_b)
    if vocal_swap is None:
        vocal_swap_used = swap_possible
    else:
        vocal_swap_used = bool(vocal_swap and swap_possible)

    n = 48
    t = np.linspace(0.0, 1.0, n)
    gA = np.cos(t * math.pi / 2.0)
    gB = np.sin(t * math.pi / 2.0)
    comps: dict[str, dict] = {}
    reasons: list[str] = []

    # 1) темп/ключ/энергия совместимость (compat)
    mc_a, mc_b = _meta_for_compat(ca, ra), _meta_for_compat(cb, rb)
    try:
        cc = compat.transition_compat(mc_a, mc_b)
        bp = cc.get("bpm") or {}
        ky = cc.get("key") or {}
        en = cc.get("energy") or {}
        bdiff = bp.get("diff")
        r_bpm = 0.0
        if bdiff is not None:
            r_bpm = _clip((float(bdiff) - 0.025) / 0.030) * 0.65
            if float(bdiff) > 0.05:
                r_bpm = max(r_bpm, 0.85)
        raw = float(ky.get("raw") or 0.0)
        r_key = 0.60 if raw < 1.0 else (0.24 if raw < 1.5 else 0.0)
        r_tk = max(r_bpm, r_key, 0.35 if en.get("level") == "red" else 0.0)
        comps["tempo_key"] = {
            "risk": round(r_tk, 3), "bpm_diff": bdiff, "key_raw": raw,
            "detail": f"BPM Δ{float(bdiff or 0)*100:.1f}%, ключ {ky.get('label', '')}"
        }
        if r_tk >= 0.35:
            reasons.append(comps["tempo_key"]["detail"])
    except Exception:  # noqa: BLE001
        comps["tempo_key"] = {"risk": 0.2, "detail": "compat недоступен"}

    # 2) вокал
    vocal_swap_ok = False
    raw_overlap = eff_overlap = 0.0
    if cur_a is not None and cur_b is not None:
        fa = _sample_times(cur_a, point, fade_s, n, env.hop)
        fb = _sample_times(cur_b, entry, fade_s, n, env.hop)
        has_va = float(np.max(cur_a[:, 7])) > 0.5
        has_vb = float(np.max(cur_b[:, 7])) > 0.5
        if has_va and has_vb:
            va = np.clip(fa[:, 5] / 1.2, 0.0, 1.0)
            vb = np.clip(fb[:, 5] / 1.2, 0.0, 1.0)
            raw_overlap = float(np.mean(np.minimum(va, vb)))
            if vocal_swap_used:
                # A-вокал уходит в первой половине, B-вокал входит во второй
                va_eff = va * np.clip(1.0 - 1.8 * t, 0.0, 1.0)
                vb_eff = vb * np.clip(1.8 * t - 0.8, 0.0, 1.0)
                eff_overlap = float(np.mean(np.minimum(va_eff, vb_eff)))
                vocal_swap_ok = True
            else:
                eff_overlap = raw_overlap
        r_voc = _clip((eff_overlap - 0.10) / 0.30)
        if r_voc > 0.0:
            reasons.append(
                f"вокал пересекается ~{eff_overlap*100:.0f}%"
                + (" (vocal-swap)" if vocal_swap_ok else ""))
        comps["vocal"] = {
            "risk": round(r_voc, 3),
            "raw_overlap": round(raw_overlap, 3),
            "eff_overlap": round(eff_overlap, 3),
            "vocal_swap": bool(vocal_swap_used),
            "detail": "вокал: стемы/vocal-swap" if stem_a and stem_b
            else "вокал: стемов нет (overlap не учтён в движке)",
        }
    else:
        # без огибающих — только грубый штраф за оба вокала без стемов
        v_a = float(ca.get("vocal_frac") or ca.get("vocal_index") or 0.0)
        v_b = float(cb.get("vocal_frac") or cb.get("vocal_index") or 0.0)
        r_voc = 0.45 if (v_a > 0.45 and v_b > 0.45 and not swap_possible) else 0.0
        if r_voc:
            reasons.append("оба трека с вокалом, стемов/огибающих нет")
        comps["vocal"] = {"risk": round(r_voc, 3), "estimated": True,
                          "detail": "нет env/stems"}

    # 3) энергия: провал в смеси + перепад тел треков
    r_dip = r_jump = 0.0
    min_mix = None
    if cur_a is not None and cur_b is not None:
        ea = _sample_times(cur_a, point, fade_s, n, env.hop)[:, 0]
        eb = _sample_times(cur_b, entry, fade_s, n, env.hop)[:, 0]
        body_a = float(np.percentile(cur_a[:, 0], 55)) + 1e-6
        body_b = float(np.percentile(cur_b[:, 0], 55)) + 1e-6
        ea_n = np.clip(ea / body_a, 0.0, 1.5)
        eb_n = np.clip(eb / body_b, 0.0, 1.5)
        # движок (anchor) подравнивает окно перехода: gain B = clip(ra/rb)
        ra_win = float(np.mean(ea_n)) + 1e-6
        rb_win = float(np.mean(eb_n)) + 1e-6
        gain_b = max(0.85, min(1.20, ra_win / rb_win))
        mix = np.sqrt((gA * ea_n) ** 2 + (gB * eb_n * gain_b) ** 2)
        expect = np.sqrt(gA ** 2 + (gB * gain_b) ** 2) + 1e-6
        shape = mix / expect
        core = shape[int(n * 0.12): int(n * 0.88)]
        min_shape = float(np.min(core)) if core.size else float(np.min(shape))
        min_mix = min_shape
        r_dip = _clip((0.82 - min_shape) / 0.45)
        if r_dip > 0.1:
            reasons.append(
                f"провал энергии в переходе (мин. {min_shape:.2f} от ровного уровня)")
    ea_i = ca.get("energy_index")
    eb_i = cb.get("energy_index")
    if ea_i is not None and eb_i is not None:
        jd = abs(float(ea_i) - float(eb_i))
        r_jump = _clip((jd - 0.22) / 0.40) * 0.8
        if r_jump > 0.12:
            reasons.append(f"перепад энергии тел треков Δ{jd:.2f}")
    comps["energy"] = {"risk": round(max(r_dip, r_jump), 3),
                       "dip_risk": round(r_dip, 3),
                       "jump_risk": round(r_jump, 3),
                       "min_mix": (round(min_mix, 3) if min_mix is not None else None),
                       "detail": "энергия в окне перехода"}

    # 4) спектр / бас
    pa = _band_profile(cur_a, ca)
    pb = _band_profile(cur_b, cb)
    na, nb = float(np.linalg.norm(pa)), float(np.linalg.norm(pb))
    cos = float(np.dot(pa, pb) / max(1e-9, na * nb)) if na > 0 and nb > 0 else 0.0
    r_spec = _clip((0.995 - cos) / 0.18) * 0.6
    low_a, low_b = float(pa[0]), float(pb[0])
    r_bass = _clip((min(low_a, low_b) - 0.62) / 0.25)
    if stem_a and stem_b:
        # bass-swap в anchor-переходе прибирает низ A и вводит низ B
        r_bass *= 0.35
    r_bs = max(r_spec, r_bass * 0.65)
    if r_spec > 0.2:
        reasons.append(f"спектры (low/mid/high) далеки: сходство {cos:.2f}")
    if r_bass > 0.35:
        reasons.append("оба трека бас-тяжёлые — риск каши в низе")
    comps["spectral"] = {"risk": round(r_bs, 3),
                         "spectral_cos": round(cos, 3),
                         "low_a": round(low_a, 3), "low_b": round(low_b, 3),
                         "detail": "спектр/бас"}

    # 5) сетка/фраза/секция входа B
    off_a = float(ca.get("grid_offset") or 0.0)
    off_b = float(cb.get("grid_offset") or 0.0)
    rel_a = ((point - off_a) % bar_a) / bar_a
    rel_b = ((entry - off_b) % bar_b) / bar_b
    da = min(rel_a, 1.0 - rel_a)
    db = min(rel_b, 1.0 - rel_b)
    r_bar = 0.5 * (_clip((da - 0.06) / 0.30) + _clip((db - 0.06) / 0.30))
    bsec = _section_label_at(cb, entry)
    r_sec = 0.45 if bsec == "breakdown" else (0.15 if bsec == "intro" else 0.0)
    if r_sec >= 0.4:
        reasons.append("вход B приходится на breakdown")
    comps["grid_section"] = {
        "risk": round(max(r_bar, r_sec * 0.7), 3),
        "bar_risk": round(r_bar, 3), "section_risk": round(r_sec, 3),
        "b_section": bsec or "—", "detail": "сетка/секция входа B",
    }

    # 6) качество исходников
    flags_a = set((ca.get("quality") or {}).get("flags") or [])
    flags_b = set((cb.get("quality") or {}).get("flags") or [])
    both_bad = flags_a & flags_b & {"clipped", "overcompressed", "hot_peak"}
    r_qual = min(0.25, 0.08 * len(both_bad))
    if r_qual > 0:
        reasons.append("у обоих треков проблемы качества: " + ", ".join(sorted(both_bad)))
    comps["quality"] = {"risk": round(r_qual, 3),
                        "flags_a": sorted(flags_a), "flags_b": sorted(flags_b),
                        "detail": "качество исходников"}

    weights = {"vocal": 0.32, "energy": 0.20, "spectral": 0.14,
               "tempo_key": 0.20, "grid_section": 0.10, "quality": 0.04}
    weighted = sum(weights[k] * float(comps[k]["risk"]) for k in weights)
    max_comp = max(float(comps[k]["risk"]) for k in weights)
    # серьёзный дефект (вокал/красный темп/провал) не должен «размываться»
    # средним весом: берём max(среднее, 0.75 * худший компонент)
    risk = _clip(max(weighted, 0.75 * max_comp))
    if risk < 0.30:
        level = "good"
    elif risk < 0.52:
        level = "warn"
    else:
        level = "avoid"
    return {
        "score": round(1.0 - risk, 3), "risk": round(risk, 3),
        "level": level,
        "pair": [_norm(a), _norm(b)],
        "point_a": round(point, 2), "entry_b": round(entry, 2),
        "fade_s": round(fade_s, 2),
        "bpm_a": round(bpm_a, 1), "bpm_b": round(bpm_b, 1),
        "vocal_swap": bool(vocal_swap_used),
        "components": comps,
        "reasons": reasons[:8],
    }


def audit_sequence(rows: list[dict], **kwargs) -> dict:
    """Оценить все стыки подряд в последовательности треков."""
    reports = []
    for a, b in zip(rows or [], (rows or [])[1:]):
        reports.append(critique(a, b, **kwargs))
    levels = {"good": 0, "warn": 0, "avoid": 0}
    for r in reports:
        levels[r["level"]] = levels.get(r["level"], 0) + 1
    total = len(reports) or 1
    return {
        "n": len(reports), "levels": levels,
        "good_pct": round(100.0 * levels.get("good", 0) / total, 1),
        "avoid_pct": round(100.0 * levels.get("avoid", 0) / total, 1),
        "mean_score": round(float(np.mean([r["score"] for r in reports])), 3)
        if reports else None,
        "worst": sorted(reports, key=lambda r: r["risk"],
                        reverse=True)[:5],
        "reports": reports,
    }


def describe(report: dict) -> str:
    lvl = {"good": "OK", "warn": "внимание", "avoid": "избегать"}.get(
        str(report.get("level")), str(report.get("level")))
    rs = "; ".join(report.get("reasons") or []) or "критичных признаков нет"
    return f"{lvl} ({float(report.get('score') or 0):.2f}): {rs}"
