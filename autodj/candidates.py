"""РљР°РЅРґРёРґР°С‚С‹ РїРµСЂРµС…РѕРґР° РґР»СЏ РѕРґРЅРѕР№ РїР°СЂС‹: С‚РѕС‡РєРё Г— СЂРµС†РµРїС‚С‹, РѕС‚Р±РѕСЂ РјРѕРґРµР»СЊСЋ."""

from __future__ import annotations

import json
import math
import random
from pathlib import Path

import numpy as np

from .dataset import features as make_features
from .online import OnlineScorer, _logit
from .synth import _quality
from .transition import decide


def _embeddings(path: str | Path | None) -> dict[str, np.ndarray]:
    if not path:
        return {}
    p = Path(path)
    if not p.exists():
        return {}
    d = np.load(str(p), allow_pickle=False)
    return {str(k): v for k, v in zip(d["paths"], d["vectors"])}


def _cos(a, b) -> float:
    n = float(np.linalg.norm(a) * np.linalg.norm(b))
    return float(np.dot(a, b) / n) if n > 1e-9 else 0.0


_VOCAL_CACHE: dict = {}
_POINT_CACHE: dict = {}
_TIMING_CACHE: dict = {}
_RF_CACHE: dict = {}


def _rf_prior() -> dict | None:
    """РџСЂРёРѕСЂ С‚РѕС‡РєРё РёР· 31k СЂРµР°Р»СЊРЅС‹С… РїРµСЂРµС…РѕРґРѕРІ Raveform."""
    import os

    p = Path(os.environ.get("AUTODJ_RF_PRIOR", "raveform_prior.json"))
    if not p.exists():
        # СЂСЏРґРѕРј СЃ РїСЂРёР»РѕР¶РµРЅРёРµРј/Р±Р°Р·РѕР№
        alt = Path.cwd() / "raveform_prior.json"
        p = alt if alt.exists() else p
    if not p.exists():
        return None
    key = str(p.resolve())
    if key not in _RF_CACHE:
        try:
            _RF_CACHE[key] = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            _RF_CACHE[key] = None
    return _RF_CACHE[key]


def _rf_point_score(a: dict, point: float) -> float:
    """РџСЂР°РІРґРѕРїРѕРґРѕР±РЅРѕСЃС‚СЊ С‚РѕС‡РєРё РїРѕ СЂР°СЃРїСЂРµРґРµР»РµРЅРёСЋ Р¶РёРІС‹С… РґРёРґР¶РµРµРІ (0..1)."""
    model = _rf_prior()
    if not model:
        return 0.5
    try:
        dur = float(a.get("duration") or 0.0)
        if dur <= 0:
            return 0.5
        frac = max(0.0, min(0.999, float(point) / dur))
        cfg = model.get("point_frac") or {}
        bins = int(cfg.get("bins") or len(cfg.get("density") or []))
        dens = cfg.get("density") or []
        if not bins or not dens:
            return 0.5
        i = min(bins - 1, max(0, int(frac * bins)))
        mx = max(float(x) for x in dens) or 1.0
        return max(0.0, min(1.0, float(dens[i]) / mx))
    except (TypeError, ValueError, ZeroDivisionError):
        return 0.5


def _timing_index():
    key = "timing"
    if key not in _TIMING_CACHE:
        try:
            from .timing import TimingIndex

            _TIMING_CACHE[key] = TimingIndex()
        except Exception:
            _TIMING_CACHE[key] = None
    return _TIMING_CACHE[key]


def _timing_features(feats: dict, a: dict, b: dict, point: float,
                     start_b: float) -> None:
    index = _timing_index()
    if index is None:
        return
    try:
        feats.update(index.features(a, b, point, start_b))
    except Exception:
        pass


def _point_scorer(path: str | Path | None = None):
    """РњРѕРґРµР»СЊ С‚РѕС‡РєРё/РІС…РѕРґР° (pointmodel.json), РµСЃР»Рё РѕРЅР° РѕР±СѓС‡РµРЅР°."""
    import os

    p = Path(path or os.environ.get("AUTODJ_POINT_MODEL", "pointmodel.json"))
    if not p.exists():
        return None
    key = str(p.resolve())
    if key not in _POINT_CACHE:
        try:
            from .pointmodel import PointScorer

            _POINT_CACHE[key] = PointScorer(p)
        except Exception:
            _POINT_CACHE[key] = None
    return _POINT_CACHE[key]


def _vocals(path: str | Path = "vocals.npz"):
    p = Path(path)
    if not p.exists():
        return None
    key = str(p.resolve())
    if key not in _VOCAL_CACHE:
        try:
            from .vocals import VocalIndex

            _VOCAL_CACHE[key] = VocalIndex(p)
        except Exception:
            _VOCAL_CACHE[key] = None
    return _VOCAL_CACHE[key]


def _start_b(b: dict, recipe: dict) -> float:
    v = float(b.get("mix_in") or 0.0)
    entry = str(recipe.get("entry") or recipe.get("start") or "mix_in")
    bar = 4 * 60.0 / max(1.0, float(b.get("bpm") or 120.0))
    if entry == "mix_in+4":
        return v + 4.0 * bar
    if entry == "mix_in+8":
        return v + 8.0 * bar
    if entry == "mix_in+16":
        return v + 16.0 * bar
    if entry in ("drop", "high", "breakdown", "outro"):
        drop = float(b.get("drop_at") or 0.0)
        if entry == "drop" and drop > 0.0:
            return drop
        try:
            sections = json.loads(b.get("sections_json") or "[]")
        except Exception:
            sections = []
        for s in sections:
            if str(s.get("label") or "") == entry:
                return float(s.get("start") or 0.0)
        return drop if drop > 0.0 else v
    return v


def _entry_options(b: dict) -> list[str]:
    """Р’Р°СЂРёР°РЅС‚С‹ РІС…РѕРґР° B, РєРѕС‚РѕСЂС‹Рµ РёРјРµРµС‚ СЃРјС‹СЃР» СЃСЂР°РІРЅРёРІР°С‚СЊ."""
    mix_in = float(b.get("mix_in") or 0.0)
    drop = float(b.get("drop_at") or b.get("drop") or 0.0)
    bar = 4 * 60.0 / max(1.0, float(b.get("bpm") or 120.0))
    out = ["mix_in", "mix_in+4", "mix_in+8"]
    dur = float(b.get("duration") or 0.0)
    if mix_in + 16.0 * bar < dur - 2.0:
        out.append("mix_in+16")
    if drop > mix_in + 2.0 * bar:
        out.append("drop")
    return out


def _phrase_snap(meta: dict, t: float, bars: int = 8) -> float:
    """Р‘Р»РёР¶Р°Р№С€Р°СЏ 8-С‚Р°РєС‚РѕРІР°СЏ РіСЂР°РЅРёС†Р° РѕС‚ grid_offset вЂ” С‡С‚РѕР±С‹ СЌС„С„РµРєС‚ Р±С‹Р» РІ РґРѕР»СЋ."""
    bpm = float(meta.get("bpm") or 120.0)
    bar = 4 * 60.0 / max(1.0, bpm)
    step = max(0.1, bars * bar)
    off = float(meta.get("grid_offset") or meta.get("offset") or 0.0)
    n = round((float(t) - off) / step)
    return max(0.0, off + n * step)


def _preferred_entry(a: dict, b: dict, point: float) -> str:
    """Р’С…РѕРґ B РїРѕ РјСѓР·С‹РєРµ: РІРѕРєР°Р» A, РґР»РёРЅР° РёРЅС‚СЂРѕ B, high/drop."""
    try:
        bar = 4 * 60.0 / max(1.0, float(b.get("bpm") or 120.0))
    except (TypeError, ValueError):
        bar = 2.0
    mix_in = float(b.get("mix_in") or 0.0)
    drop = float(b.get("drop_at") or 0.0)
    try:
        sections = json.loads(b.get("sections_json") or "[]")
    except Exception:
        sections = []
    high = next((float(s.get("start") or 0.0) for s in sections
                 if str(s.get("label") or "") == "high"), 0.0)
    gap = (high if high > 0.0 else drop) - mix_in
    a_vocal = 0.0
    index = _vocals()
    if index is not None:
        try:
            a_vocal = index.mean(str(a.get("path") or ""),
                                 float(point) - 8.0, float(point))
        except Exception:
            a_vocal = 0.0
    if gap > 8.0 * bar or a_vocal > 0.50:
        return "mix_in+4"
    return "mix_in+8"


def _vocal_features(feats: dict, a: dict, b: dict, point: float,
                    recipe: dict, index=None) -> None:
    if index is None:
        index = _vocals()
    if index is None:
        return
    try:
        from .vocals import features as vocal_features

        feats.update(vocal_features(
            index, str(a.get("path") or ""), str(b.get("path") or ""),
            point, _start_b(b, recipe),
        ))
    except Exception:
        pass


def _pref_score(feats: dict, a: dict, b: dict, point: float,
                recipe: dict) -> float | None:
    """P(понравится) от preference-ранкера на 👍/👎 (None — модели нет)."""
    try:
        from .feedback_ranker import enrich, get_ranker

        ranker = get_ranker()
        if ranker is None:
            return None
        ef = enrich(feats, str(a.get("path") or ""), str(b.get("path") or ""),
                    float(point), _start_b(b, recipe),
                    b_bpm=float(b.get("bpm") or 120.0),
                    b_mix_in=float(b.get("mix_in") or 0.0),
                    b_drop=float(b.get("drop_at") or 0.0))
        return float(ranker.score(ef))
    except Exception:  # noqa: BLE001
        return None


def _pref_bonus(cand: dict, weight: float = 0.20) -> float:
    pref = cand.get("pref")
    if pref is None:
        return 0.0
    return weight * (float(pref) - 0.5)


def build_candidates(a: dict, b: dict, scorer: OnlineScorer,
                     n: int = 3, emb_path: str | Path | None = None,
                     variant_count: int = 12,
                     explore: bool = True,
                     point_min: float | None = None,
                     point_max: float | None = None) -> list[dict]:
    emb = _embeddings(emb_path)
    va, vb = emb.get(a["path"]), emb.get(b["path"])
    es = _cos(va, vb) if va is not None and vb is not None else None
    try:
        sections = json.loads(a.get("sections_json") or "[]")
    except Exception:
        sections = []
    dur = float(a.get("duration") or 0.0)

    pool = []
    seen = set()
    point_scorer = _point_scorer()
    bpm = float(a.get("bpm") or 120.0)
    bar = 4 * 60.0 / max(1.0, bpm)
    off = float(a.get("grid_offset") or a.get("offset") or 0.0)
    points: dict[float, float] = {}

    def add_point(q: float) -> None:
        q = max(0.0, min(dur - 2.0, float(q)))
        if q <= dur * 0.45:
            return
        if point_min is not None and q < float(point_min):
            return
        if point_max is not None and q > float(point_max):
            return
        points[round(q, 3)] = q

    # 8-С‚Р°РєС‚РѕРІР°СЏ СЃРµС‚РєР° РїРѕ РІСЃРµР№ РІС‚РѕСЂРѕР№ РїРѕР»РѕРІРёРЅРµ: РїСѓСЃС‚СЊ РјРѕРґРµР»СЊ РІС‹Р±РёСЂР°РµС‚ СЃР°РјР°,
    # Р° РЅРµ СЃРјРѕС‚СЂРёС‚ РЅР° В«СЃСЂРµРґРЅРёР№ СѓС…РѕРґ 84%В»
    step = 8 * bar
    if step > 0.2:
        k0 = math.ceil((dur * 0.45 - off) / step)
        k1 = math.floor((dur - 2.0 - off) / step)
        for k in range(k0, k1 + 1):
            add_point(off + k * step)
    # СЃС‚Р°СЂС‚С‹ СЃРµРєС†РёР№ вЂ” С‚РѕР¶Рµ РєР°РЅРґРёРґР°С‚С‹, РІС‹СЂРѕРІРЅРµРЅРЅС‹Рµ РЅР° 4 С‚Р°РєС‚Р°
    for s in sections:
        if str(s.get("label") or "") in ("high", "breakdown", "outro"):
            try:
                add_point(_phrase_snap(a, float(s.get("start") or 0.0), 4))
            except (TypeError, ValueError):
                continue

    entries_all = _entry_options(b)
    for point in sorted(points.values()):
        pref = _preferred_entry(a, b, point)
        entries = [pref] if pref in entries_all else list(entries_all)
        if "mix_in+16" in entries_all and "mix_in+16" not in entries:
            entries.append("mix_in+16")
        for variant in range(variant_count):
            base_recipe = decide(a, b, point, 8, variant)
            for entry in entries:
                recipe = dict(base_recipe)
                recipe["entry"] = entry
                key = (round(point, 3), recipe.get("style"), entry)
                if key in seen:
                    continue
                seen.add(key)
                rec = {
                    "track_a": a["path"], "track_b": b["path"],
                    "a_bpm": a.get("bpm"), "b_bpm": b.get("bpm"),
                    "a_key": a.get("camelot"), "b_key": b.get("camelot"),
                    "a_energy": a.get("energy_mean"),
                    "b_energy": b.get("energy_mean"),
                    "b_duration": b.get("duration"),
                    "point": point,
                    "fade": float(recipe.get("fade_bars", 8)) * 4 * 60.0
                    / max(1.0, float(a.get("bpm") or 120.0)),
                    "style": recipe.get("style"),
                    "context": json.dumps({
                        "recipe": {k: recipe.get(k) for k in
                                   ("style", "why", "start", "entry", "fade",
                                    "fade_bars", "filter_a", "filter_b",
                                    "low_cut_a", "echo", "roll", "chop", "cut")},
                        "a_sections": sections,
                        "b_mix_in": b.get("mix_in"),
                        "b_drop": b.get("drop_at"),
                    }, ensure_ascii=False),
                }
                feats = make_features(rec, dur)
                if es is not None:
                    feats["emb_sim"] = es
                feats["heuristic"] = _quality(a, b, point, recipe, es)
                _vocal_features(feats, a, b, point, recipe)
                _timing_features(feats, a, b, point, _start_b(b, recipe))
                pscore = _pref_score(feats, a, b, point, recipe)
                if hasattr(scorer, "scores"):
                    sc = scorer.scores(feats, a, b, point, recipe)
                else:
                    base = scorer.score(feats)
                    sc = {"linear": base, "ranker": None, "score": base,
                          "display": scorer.display(feats)}
                dis = (abs(_logit(sc["linear"]) - _logit(sc["ranker"]))
                       if sc.get("ranker") is not None else 0.0)
                pt_model = point_scorer.score(feats) if point_scorer else None
                rf = _rf_point_score(a, point)
                pt = pt_model
                effects = []
                if recipe.get("filter_a"):
                    effects.append("С„РёР»СЊС‚СЂ A")
                if recipe.get("filter_b"):
                    effects.append("С„РёР»СЊС‚СЂ B")
                if recipe.get("low_cut_a"):
                    effects.append("СЃРІРѕРї Р±Р°СЃР°")
                if recipe.get("echo"):
                    effects.append("СЌС…Рѕ")
                if recipe.get("roll"):
                    effects.append("СЂРѕР»Р»")
                if recipe.get("chop"):
                    effects.append("СЂСѓР±РєР°")
                if recipe.get("cut"):
                    effects.append("РѕР±СЂС‹РІ")
                pool.append({
                    "point": float(point),
                    "variant": variant,
                    "entry": entry,
                    "style": recipe.get("style"),
                    "effects": effects,
                    "why": recipe.get("why") or [],
                    "recipe": recipe,
                    "features": feats,
                    "linear": sc["linear"],
                    "ranker": sc["ranker"],
                    "disagreement": dis,
                    "point_score": pt,
                    "rf_prior": rf,
                    "score": sc["score"],
                    "display": sc["display"],
                    "rec": rec,
                    "pref": pscore,
                })
    # Anchor Alignment: СЃРѕРІРјРµСЃС‚РЅС‹Р№ СЃС‚С‹Рє С„СЂР°Р·Р° A в†’ СѓРґР°СЂРЅР°СЏ С‚РѕС‡РєР° B
    try:
        from .anchor_align import align as _align

        for j in _align(a, b, top=max(4, n * 3)):
            point = float(j["point"])
            from .archetypes import choose_archetype

            arch = j.get("archetype") or choose_archetype(
                int(j["bars"]), float(j.get("vocal") or 0.0), 0,
                float(j.get("bpm") or 0.0))
            j["archetype"] = arch
            recipe = {"style": f"anchor_{arch}",
                      "fade_bars": int(j["bars"]), "entry": "mix_in",
                      "why": ["anchor", j.get("b_target") or ""]}
            rec = {
                "track_a": a["path"], "track_b": b["path"],
                "a_bpm": a.get("bpm"), "b_bpm": b.get("bpm"),
                "a_key": a.get("camelot"), "b_key": b.get("camelot"),
                "a_energy": a.get("energy_mean"),
                "b_energy": b.get("energy_mean"),
                "b_duration": b.get("duration"),
                "point": point,
                "fade": float(j["bars"]) * 4 * 60.0
                / max(1.0, float(a.get("bpm") or 120.0)),
                "style": recipe["style"],
                "context": json.dumps({"recipe": recipe,
                                       "anchor": j,
                                       "a_sections": sections},
                                      ensure_ascii=False),
            }
            feats = make_features(rec, dur)
            if es is not None:
                feats["emb_sim"] = es
            feats["heuristic"] = 0.75
            feats["anchor_cost"] = float(j["cost"])
            pscore = _pref_score(feats, a, b, point, recipe)
            if hasattr(scorer, "scores"):
                sc = scorer.scores(feats, a, b, point, recipe)
            else:
                base = scorer.score(feats)
                sc = {"linear": base, "ranker": None, "score": base,
                      "display": scorer.display(feats)}
            pool.append({
                "point": point, "variant": -1, "entry": "anchor",
                "style": recipe["style"], "effects": ["anchor"],
                "why": ["anchor", j.get("b_target") or ""],
                "recipe": recipe, "features": feats,
                "linear": sc["linear"], "ranker": sc["ranker"],
                "disagreement": 0.0, "point_score": None,
                "rf_prior": _rf_point_score(a, point),
                "score": sc["score"], "display": sc["display"], "rec": rec,
                "anchor": j, "pref": pscore,
            })
    except Exception:
        pass
    if not pool:
        return []
    if any(c.get("ranker") is not None for c in pool) and len(pool) > 1:
        # СЃРјРµС€РёРІР°РµРј РЅРµ РїСЂРѕС†РµРЅС‚С‹, Р° СЂР°РЅРіРё: Р»РёРЅРµР№РєР° Рё ranker РІ СЂР°Р·РЅС‹С… С€РєР°Р»Р°С…
        lin = sorted(range(len(pool)), key=lambda i: -pool[i]["linear"])
        rk = sorted(range(len(pool)), key=lambda i: -(
            pool[i]["ranker"] if pool[i].get("ranker") is not None else 0.0))
        denom = len(pool) - 1
        pos_l = {idx: k for k, idx in enumerate(lin)}
        pos_r = {idx: k for k, idx in enumerate(rk)}
        rf = sorted(range(len(pool)), key=lambda i: -(
            pool[i].get("rf_prior") or 0.0))
        pos_f = {idx: k for k, idx in enumerate(rf)}
        if any(c.get("point_score") is not None for c in pool):
            pt = sorted(range(len(pool)), key=lambda i: -(
                pool[i].get("point_score") or 0.0))
            pos_p = {idx: k for k, idx in enumerate(pt)}
            for i, c in enumerate(pool):
                c["rank_score"] = (
                    0.50 * (1.0 - pos_l[i] / max(1, denom))
                    + 0.30 * (1.0 - pos_r[i] / max(1, denom))
                    + 0.15 * (1.0 - pos_p[i] / max(1, denom))
                    + 0.05 * (1.0 - pos_f[i] / max(1, denom))
                    + _pref_bonus(c)
                )
        else:
            for i, c in enumerate(pool):
                c["rank_score"] = (
                    0.55 * (1.0 - pos_l[i] / max(1, denom))
                    + 0.30 * (1.0 - pos_r[i] / max(1, denom))
                    + 0.05 * (1.0 - pos_f[i] / max(1, denom))
                    + _pref_bonus(c))
        pool.sort(key=lambda c: -c["rank_score"])
    else:
        pool.sort(key=lambda c: -(
            c["score"] + 0.05 * (float(c.get("rf_prior") or 0.5) - 0.5)
            + _pref_bonus(c)))

    # Anchor-РєР°РЅРґРёРґР°С‚ РІСЃРµРіРґР° РїРѕРїР°РґР°РµС‚ РІ РїРµСЂРІСѓСЋ С‚СЂРѕР№РєСѓ: Сѓ РЅРµРіРѕ СѓР¶Рµ
    # РїРѕСЃС‡РёС‚Р°РЅ СЏРІРЅС‹Р№ РјСѓР·С‹РєР°Р»СЊРЅС‹Р№ С€С‚СЂР°С„, Р° РЅРµ С‚РѕР»СЊРєРѕ РІРєСѓСЃ ranker'Р°.
    for c in pool:
        if c.get("anchor") and float(c["anchor"].get("cost") or 9) < 0.5:
            c["rank_score"] = float(c.get("rank_score") or 0.0) + 0.12
    pool.sort(key=lambda c: -float(c.get("rank_score") or c.get("score") or 0))

    # РџРµСЂРІС‹Р№ вЂ” Р»СѓС‡С€РёР№ РїРѕ РјРѕРґРµР»Рё, РІС‚РѕСЂРѕР№ вЂ” РґСЂСѓРіРѕРіРѕ С‚РёРїР° РёР»Рё РґСЂСѓРіРѕРіРѕ РІС…РѕРґР°,
    # РёРЅР°С‡Рµ СЃСЂР°РІРЅРµРЅРёРµ В«РѕРґРёРЅР°РєРѕРІС‹С…В» РІР°СЂРёР°РЅС‚РѕРІ Р±РµСЃРїРѕР»РµР·РЅРѕ.
    anchors = [c for c in pool if c.get("anchor")
               and float(c["anchor"].get("cost") or 9) < 0.5]
    out = [min(anchors, key=lambda c: float(c["anchor"]["cost"]))] \
        if anchors else [pool[0]]
    # Р РµС†РµРїС‚ РІ РЅР°Р№РґРµРЅРЅРѕР№ anchor-С‚РѕС‡РєРµ РІС‹Р±РёСЂР°РµС‚ ranker, Р° РЅРµ СЌРІСЂРёСЃС‚РёРєР°.
    if anchors and scorer is not None:
        try:
            from .anchor_align import _recipe_archetype

            rec = choose_variant(a, b, float(out[0]["point"]), scorer)
            if rec:
                arch = _recipe_archetype(rec, out[0]["anchor"])
                out[0]["anchor"]["archetype"] = arch
                out[0]["style"] = f"anchor_{arch}"
                out[0]["recipe"].update(rec)
                out[0]["recipe"]["style"] = out[0]["style"]
        except Exception:
            pass
    for c in pool[1:]:
        if (c["style"] != out[0]["style"]
                or c.get("entry") != out[0].get("entry")):
            out.append(c)
            break
    if len(out) < n:
        for c in pool[1:]:
            if any(c["point"] == x["point"] and c["style"] == x["style"]
                   and c.get("entry") == x.get("entry") for x in out):
                continue
            if abs(c["point"] - out[0]["point"]) >= 4 * bar:
                out.append(c)
                break
    for c in pool[1:]:
        if len(out) >= n:
            break
        if any(c["point"] == x["point"] and c["style"] == x["style"]
               and c.get("entry") == x.get("entry") for x in out):
            continue
        out.append(c)
    if explore and len(pool) > len(out):
        rng = random.Random()
        extra = rng.choice(pool)
        if all(abs(extra["point"] - c["point"]) > 0.2
               or extra["style"] != c["style"]
               or extra.get("entry") != c.get("entry") for c in out):
            out[-1] = extra
    return out[:max(1, n)]


def choose_variant(a: dict, b: dict, point: float, scorer,
                   variants: int = 16, emb_path: str | Path | None = None) -> dict | None:
    """Р›СѓС‡С€РёР№ СЂРµС†РµРїС‚ РІ РєРѕРЅРєСЂРµС‚РЅРѕР№ С‚РѕС‡РєРµ вЂ” РґР»СЏ AUTO РІ РїСЂРёР»РѕР¶РµРЅРёРё.

    Р’ РѕС‚Р»РёС‡РёРµ РѕС‚ `build_candidates` РЅРµ РїРµСЂРµР±РёСЂР°РµС‚ С‚РѕС‡РєРё: С‚РѕС‡РєР° СѓР¶Рµ РІС‹Р±СЂР°РЅР°
    СЃС‚СЂСѓРєС‚СѓСЂРѕР№ С‚СЂРµРєР°, РјРѕРґРµР»СЊ РІС‹Р±РёСЂР°РµС‚ С‚РѕР»СЊРєРѕ В«РєР°РєВ» СЃРІРµСЃС‚Рё.
    """
    emb = _embeddings(emb_path)
    va, vb = emb.get(a.get("path")), emb.get(b.get("path"))
    es = _cos(va, vb) if va is not None and vb is not None else None
    try:
        sections = json.loads(a.get("sections_json") or "[]")
    except Exception:
        sections = []
    dur = float(a.get("duration") or 0.0)
    cands: list[dict] = []
    point_scorer = _point_scorer()
    entries_all = _entry_options(b)
    pref = _preferred_entry(a, b, point)
    entries = [pref] if pref in entries_all else list(entries_all)
    if "mix_in+16" in entries_all and "mix_in+16" not in entries:
        entries.append("mix_in+16")
    for variant in range(max(1, variants)):
        base_recipe = decide(a, b, point, 8, variant)
        for entry in entries:
            recipe = dict(base_recipe)
            recipe["entry"] = entry
            rec = {
                "track_a": a.get("path"), "track_b": b.get("path"),
                "a_bpm": a.get("bpm"), "b_bpm": b.get("bpm"),
                "a_key": a.get("camelot"), "b_key": b.get("camelot"),
                "a_energy": a.get("energy_mean"),
                "b_energy": b.get("energy_mean"),
                "b_duration": b.get("duration"),
                "point": point,
                "fade": float(recipe.get("fade_bars", 8)) * 4 * 60.0
                / max(1.0, float(a.get("bpm") or 120.0)),
                "style": recipe.get("style"),
                "context": json.dumps({
                    "recipe": {k: recipe.get(k) for k in
                               ("style", "why", "start", "entry", "fade",
                                "fade_bars", "filter_a", "filter_b",
                                "low_cut_a", "echo", "roll", "chop", "cut")},
                    "a_sections": sections,
                    "b_mix_in": b.get("mix_in"),
                    "b_drop": b.get("drop_at"),
                }, ensure_ascii=False),
            }
            feats = make_features(rec, dur)
            if es is not None:
                feats["emb_sim"] = es
            feats["heuristic"] = _quality(a, b, point, recipe, es)
            _vocal_features(feats, a, b, point, recipe)
            _timing_features(feats, a, b, point, _start_b(b, recipe))
            pscore = _pref_score(feats, a, b, point, recipe)
            if hasattr(scorer, "scores"):
                sc = scorer.scores(feats, a, b, point, recipe)
                linear, ranker, score = sc["linear"], sc["ranker"], sc["score"]
            else:
                linear = scorer.score(feats)
                ranker, score = None, linear
            pt_model = (point_scorer.score(feats)
                        if point_scorer else None)
            rf = _rf_point_score(a, point)
            pt = pt_model
            cands.append({"variant": variant, "entry": entry,
                          "recipe": recipe, "features": feats,
                          "score": float(score), "linear": float(linear),
                          "ranker": ranker, "style": recipe.get("style"),
                          "point_score": pt, "rf_prior": rf,
                          "pref": pscore})
    if not cands:
        return None
    if any(c.get("ranker") is not None for c in cands) and len(cands) > 1:
        lin = sorted(range(len(cands)), key=lambda i: -cands[i]["linear"])
        rk = sorted(range(len(cands)), key=lambda i: -(
            cands[i]["ranker"] if cands[i].get("ranker") is not None else 0.0))
        n = len(cands) - 1
        pos_l = {idx: k for k, idx in enumerate(lin)}
        pos_r = {idx: k for k, idx in enumerate(rk)}
        rfo = sorted(range(len(cands)), key=lambda i: -(
            cands[i].get("rf_prior") or 0.0))
        pos_f = {idx: k for k, idx in enumerate(rfo)}
        if any(c.get("point_score") is not None for c in cands):
            pt = sorted(range(len(cands)), key=lambda i: -(
                cands[i].get("point_score") or 0.0))
            pos_p = {idx: k for k, idx in enumerate(pt)}
            for i, c in enumerate(cands):
                c["rank_score"] = (
                    0.50 * (1.0 - pos_l[i] / max(1, n))
                    + 0.30 * (1.0 - pos_r[i] / max(1, n))
                    + 0.15 * (1.0 - pos_p[i] / max(1, n))
                    + 0.05 * (1.0 - pos_f[i] / max(1, n))
                    + _pref_bonus(c))
        else:
            for i, c in enumerate(cands):
                c["rank_score"] = (
                    0.55 * (1.0 - pos_l[i] / max(1, n))
                    + 0.30 * (1.0 - pos_r[i] / max(1, n))
                    + 0.05 * (1.0 - pos_f[i] / max(1, n))
                    + _pref_bonus(c))
        return max(cands, key=lambda c: c["rank_score"])
    return max(cands, key=lambda c: (
        c["score"] + 0.05 * (float(c.get("rf_prior") or 0.5) - 0.5)
        + _pref_bonus(c)))

