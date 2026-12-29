"""Сборка датасета из оценок: пары, признаки, причины.

Оценки уже содержат контекст пары (BPM, ключи, энергия, точка, рецепт).
Здесь они превращаются в плоские записи для обучения модели.
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import numpy as np

from .planner import key_score

REASONS = ("vocal", "key", "tempo", "point", "harsh", "boring")


def _section_at(context: dict, point: float) -> str:
    for s in context.get("a_sections") or []:
        try:
            if float(s.get("start", 0)) <= point < float(s.get("end", 0)):
                return str(s.get("label") or "")
        except (TypeError, ValueError):
            continue
    return ""


def _nums(value, n: int = 3) -> list[float]:
    if isinstance(value, (list, tuple)):
        raw = list(value)
    elif isinstance(value, dict):
        raw = [value.get(k) for k in ("mix", "feedback", "lead", "lo", "hi")]
    else:
        return [0.0] * n
    out = []
    for x in raw[:n]:
        try:
            out.append(float(x))
        except (TypeError, ValueError):
            out.append(0.0)
    return (out + [0.0] * n)[:n]


def features(rec: dict, duration: float = 0.0) -> dict:
    try:
        context = json.loads(rec.get("context") or "{}")
    except Exception:
        context = {}
    recipe = context.get("recipe") or {}
    style = str(rec.get("style") or "").lower()
    a_bpm = float(rec.get("a_bpm") or 0.0)
    b_bpm = float(rec.get("b_bpm") or 0.0)
    try:
        reasons = json.loads(rec.get("reasons") or "[]")
    except Exception:
        reasons = []
    if not isinstance(reasons, list):
        reasons = []

    f = {
        "bpm_rel": abs(a_bpm - b_bpm) / max(1.0, a_bpm),
        "key_score": key_score(rec.get("a_key"), rec.get("b_key")),
        "energy_delta": float(rec.get("b_energy") or 0.0)
        - float(rec.get("a_energy") or 0.0),
        "fade": float(rec.get("fade") or 0.0),
        "point_rel": float(rec.get("point") or 0.0) / duration
        if duration > 0 else 0.0,
        "duration": duration,
        "a_bpm": a_bpm,
        "is_echo": 1.0 if recipe.get("echo") else 0.0,
        "is_filter": 1.0 if (recipe.get("filter_a") or recipe.get("filter_b")) else 0.0,
        "is_lowcut": 1.0 if recipe.get("low_cut_a") else 0.0,
        "is_roll": 1.0 if recipe.get("roll") else 0.0,
        "is_chop": 1.0 if recipe.get("chop") else 0.0,
        "is_cut": 1.0 if recipe.get("cut") else 0.0,
        "sec_breakdown": 1.0 if _section_at(context, float(rec.get("point") or 0.0)) == "breakdown" else 0.0,
        "sec_outro": 1.0 if _section_at(context, float(rec.get("point") or 0.0)) == "outro" else 0.0,
        "sec_high": 1.0 if _section_at(context, float(rec.get("point") or 0.0)) == "high" else 0.0,
    }
    b_dur = float(rec.get("b_duration") or 0.0)
    if b_dur > 0:
        start_b = float(context.get("b_mix_in") or 0.0)
        if recipe.get("start") == "drop":
            drop_b = float(context.get("b_drop") or 0.0)
            if drop_b > 0.0:
                start_b = drop_b
        f["next_in_rel"] = max(0.0, min(1.0, start_b / b_dur))
    else:
        f["next_in_rel"] = 0.0
    fa = _nums(recipe.get("filter_a"), 2)
    fb = _nums(recipe.get("filter_b"), 2)
    echo = _nums(recipe.get("echo"), 3)
    f.update({
        "filter_a_lo": fa[0], "filter_a_hi": fa[1],
        "filter_b_lo": fb[0], "filter_b_hi": fb[1],
        "echo_mix": echo[0], "echo_feedback": echo[1], "echo_lead": echo[2],
        "fade_bars": float(recipe.get("fade_bars") or 0.0),
        "start_drop": 1.0 if recipe.get("start") == "drop" else 0.0,
    })
    entry = str(recipe.get("entry") or "mix_in")
    f.update({
        "entry_plus4": 1.0 if entry == "mix_in+4" else 0.0,
        "entry_plus8": 1.0 if entry == "mix_in+8" else 0.0,
        "entry_plus16": 1.0 if entry == "mix_in+16" else 0.0,
        "entry_drop": 1.0 if entry == "drop" else 0.0,
        "entry_high": 1.0 if entry == "high" else 0.0,
        "entry_breakdown": 1.0 if entry == "breakdown" else 0.0,
    })
    for r in REASONS:
        f[f"reason_{r}"] = 1.0 if r in reasons else 0.0
    low = style
    f["st_echo"] = 1.0 if ("эхо" in low or "echo" in low) else 0.0
    f["st_filter"] = 1.0 if ("фильтр" in low or "filter" in low) else 0.0
    f["st_swap"] = 1.0 if ("своп" in low) else 0.0
    f["st_blend"] = 1.0 if ("бленд" in low or low == "blend") else 0.0
    f["st_slam"] = 1.0 if ("slam" in low or "обрыв" in low) else 0.0
    f["st_roll"] = 1.0 if ("ролл" in low or "roll" in low) else 0.0
    f["st_chop"] = 1.0 if ("рубка" in low or "chop" in low) else 0.0
    f["effect_count"] = float(sum(
        1.0 for key in ("is_echo", "is_filter", "is_lowcut", "is_roll",
                        "is_chop", "is_cut") if f.get(key)
    ))
    return f


def _cos(a: np.ndarray, b: np.ndarray) -> float:
    n = float(np.linalg.norm(a) * np.linalg.norm(b))
    return float(np.dot(a, b) / n) if n > 1e-9 else 0.0


def _emb_map(path: str | Path | None) -> dict[str, np.ndarray]:
    if not path:
        return {}
    p = Path(path)
    if not p.exists():
        return {}
    d = np.load(str(p), allow_pickle=False)
    return {str(k): v for k, v in zip(d["paths"], d["vectors"])}


def collect(conn: sqlite3.Connection,
            emb_path: str | Path | None = "embeddings.npz",
            vocals_path: str | Path | None = "vocals.npz") -> list[dict]:
    rows = conn.execute(
        "SELECT f.*, ta.duration AS a_duration, tb.duration AS b_duration "
        "FROM feedback f "
        "LEFT JOIN tracks ta ON ta.path = f.track_a "
        "LEFT JOIN tracks tb ON tb.path = f.track_b "
        "WHERE COALESCE(f.note, '') <> 'point_bad' "
        "ORDER BY f.id"
    ).fetchall()
    emb = _emb_map(emb_path)
    voc = None
    if vocals_path and Path(vocals_path).exists():
        try:
            from .vocals import VocalIndex

            voc = VocalIndex(vocals_path)
        except Exception:
            voc = None
    out = []
    for r in rows:
        rec = dict(r)
        dur = float(rec.get("a_duration") or 0.0)
        f = features(rec, dur)
        va = emb.get(str(rec.get("track_a") or ""))
        vb = emb.get(str(rec.get("track_b") or ""))
        if va is not None and vb is not None:
            f["emb_sim"] = _cos(va, vb)
        try:
            reasons = json.loads(rec.get("reasons") or "[]")
        except Exception:
            reasons = []
        try:
            context = json.loads(rec.get("context") or "{}")
        except Exception:
            context = {}
        recipe = (context or {}).get("recipe") or {}
        start_b = float((context or {}).get("b_mix_in") or 0.0)
        entry = str(recipe.get("entry") or "")
        try:
            bpm_b = float(rec.get("b_bpm") or 0.0)
        except (TypeError, ValueError):
            bpm_b = 0.0
        bar_b = 4 * 60.0 / max(1.0, bpm_b) if bpm_b > 0 else 0.0
        if entry == "mix_in+4" and bar_b > 0:
            start_b += 4.0 * bar_b
        elif entry == "mix_in+8" and bar_b > 0:
            start_b += 8.0 * bar_b
        elif entry == "mix_in+16" and bar_b > 0:
            start_b += 16.0 * bar_b
        elif entry == "drop" or recipe.get("start") == "drop":
            drop_b = float((context or {}).get("b_drop") or 0.0)
            if drop_b > 0.0:
                start_b = drop_b
        if voc is not None:
            try:
                from .vocals import features as vocal_features

                f.update(vocal_features(
                    voc, str(rec.get("track_a") or ""),
                    str(rec.get("track_b") or ""),
                    float(rec.get("point") or 0.0), start_b,
                ))
            except Exception:
                pass
        out.append({
            "pair_id": rec.get("pair_id"),
            "y": int(rec.get("vote") or 0),
            "style": rec.get("style") or "",
            "reasons": reasons if isinstance(reasons, list) else [],
            "a": Path(rec.get("track_a") or "").name,
            "b": Path(rec.get("track_b") or "").name,
            "a_path": rec.get("track_a") or "",
            "b_path": rec.get("track_b") or "",
            "point": float(rec.get("point") or 0.0),
            "start_b": start_b,
            "recipe": recipe if isinstance(recipe, dict) else {},
            "cmp_group": (f"{rec.get('ts')}|{rec.get('track_a')}|"
                          f"{rec.get('track_b')}")
            if rec.get("note") == "compare" else "",
            "ts": rec.get("ts"),
            "features": f,
        })
    return out


def write_jsonl(conn: sqlite3.Connection, path: str | Path) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    rows = collect(conn)
    with out.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return out


def summary(rows: list[dict]) -> dict:
    from collections import Counter

    good = sum(1 for r in rows if r["y"] == 1)
    styles = Counter(r["style"] for r in rows)
    reasons = Counter(x for r in rows for x in r["reasons"])
    return {
        "n": len(rows),
        "good": good,
        "bad": len(rows) - good,
        "styles": dict(styles.most_common()),
        "reasons": dict(reasons.most_common()),
    }
