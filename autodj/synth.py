"""Синтетический датасет переходов: тысячи пар без ручного прослушивания.

Для каждой пары генерируются варианты рецептов и точек; качество считается
по объективным признакам (ключ, темп, энергия, секция, дроп, совпадение
эмбеддингов). Это не замена ушам, а топливо для первой модели; человеческие
оценки остаются калибровкой.
"""

from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np

from .dataset import features
from .planner import key_score, transition_point
from .transition import decide, section_at


def _track_rows(conn) -> list[dict]:
    return [dict(r) for r in conn.execute(
        "SELECT * FROM tracks WHERE error IS NULL AND grid_ok=1 "
        "AND kind='track' AND bpm IS NOT NULL AND duration BETWEEN 90 AND 600"
    )]


def _embeddings(path: str | Path | None) -> dict[str, np.ndarray]:
    if not path:
        return {}
    p = Path(path)
    if not p.exists():
        return {}
    d = np.load(str(p), allow_pickle=False)
    return {str(k): v for k, v in zip(d["paths"], d["vectors"])}


def _cos(a: np.ndarray, b: np.ndarray) -> float:
    n = float(np.linalg.norm(a) * np.linalg.norm(b))
    return float(np.dot(a, b) / n) if n > 1e-9 else 0.0


def _quality(a: dict, b: dict, point: float, recipe: dict,
             emb_sim: float | None = None) -> float:
    ks = key_score(a.get("camelot"), b.get("camelot"))
    a_bpm = float(a.get("bpm") or 120.0)
    b_bpm = float(b.get("bpm") or 120.0)
    dev = abs(a_bpm - b_bpm) / max(1.0, a_bpm)
    tempo = max(0.0, 1.0 - min(1.0, dev / 0.08))
    e_a = float(a.get("energy_mean") or 0.3)
    e_b = float(b.get("energy_mean") or 0.3)
    energy = max(0.0, 1.0 - min(1.0, abs(e_b - e_a) / 0.28))
    sec = section_at(a, point) or {}
    label = str(sec.get("label") or "")
    drop = float(b.get("drop_at") or b.get("drop") or 0.0)

    s = 0.42 * ks + 0.30 * tempo + 0.18 * energy
    if emb_sim is not None:
        s += 0.10 * max(0.0, emb_sim)

    if recipe.get("start") == "drop":
        s += 0.06 if 0.0 < drop < 45.0 else -0.25
    if recipe.get("cut"):
        s += 0.06 if label in ("high", "outro") else -0.10
    if recipe.get("filter_b") or recipe.get("filter_a"):
        s += 0.05 if label in ("breakdown", "outro") else 0.0
    if recipe.get("echo"):
        s += 0.03 if label in ("breakdown", "outro") else -0.03
    if recipe.get("roll") or recipe.get("chop"):
        s += 0.08 if label in ("high", "outro") and drop < 45.0 else -0.15
    if recipe.get("low_cut_a"):
        s += 0.03
    n_eff = sum(1 for k in ("filter_a", "filter_b", "low_cut_a",
                            "echo", "roll", "chop", "cut")
                if recipe.get(k))
    if n_eff > 4:
        s -= 0.02 * (n_eff - 4)
    if not recipe.get("cut") and recipe.get("fade_bars", 8) >= 12 and dev > 0.08:
        s -= 0.15
    return float(max(0.0, min(1.0, s)))


def generate(conn, pairs: int = 2000, out: str | Path = "synth.jsonl",
             variants: int = 4, emb_path: str | Path | None = None,
             vocals_path: str | Path | None = "vocals.npz",
             seed: int = 7) -> dict:
    rows = _track_rows(conn)
    if len(rows) < 10:
        raise ValueError("мало треков для синтетики")
    emb = _embeddings(emb_path)
    voc = None
    if vocals_path and Path(vocals_path).exists():
        try:
            from .vocals import VocalIndex

            voc = VocalIndex(vocals_path)
        except Exception:
            voc = None
    rng = random.Random(seed)
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    n_rec = 0
    n_pairs = 0
    with out.open("w", encoding="utf-8") as f:
        for _ in range(pairs):
            a = rng.choice(rows)
            # половина пар — рядом по темпу, половина — свободные
            if rng.random() < 0.55:
                cand = [b for b in rows
                        if b["id"] != a["id"]
                        and abs(float(b["bpm"]) - float(a["bpm"]))
                        / max(1.0, float(a["bpm"])) <= 0.08]
            else:
                cand = [b for b in rows if b["id"] != a["id"]]
            if not cand:
                continue
            b = rng.choice(cand)
            va = emb.get(a["path"])
            vb = emb.get(b["path"])
            es = _cos(va, vb) if va is not None and vb is not None else None

            # две точки × варианты рецепта × варианты входа B
            batch: list[dict] = []
            bar_b = 4 * 60.0 / max(1.0, float(b.get("bpm") or 120.0))
            mix_in_b = float(b.get("mix_in") or 0.0)
            drop_b = float(b.get("drop_at") or 0.0)
            entries = ["mix_in", "mix_in+4", "mix_in+8"]
            if mix_in_b + 16.0 * bar_b < float(b.get("duration") or 0.0) - 2.0:
                entries.append("mix_in+16")
            if drop_b > mix_in_b + 2.0 * bar_b:
                entries.append("drop")
            entry_bonus = {"mix_in": 0.0, "mix_in+4": 0.03,
                           "mix_in+8": 0.03, "mix_in+16": 0.01,
                           "drop": 0.03}
            from .live import _entry_pos

            for pv in range(2):
                point = transition_point(a, pv)
                for variant in range(max(1, variants)):
                    base_recipe = decide(a, b, point, 8, variant)
                    for entry in entries:
                        recipe = dict(base_recipe)
                        recipe["entry"] = entry
                        score = min(1.0, _quality(a, b, point, recipe, es)
                                    + entry_bonus.get(entry, 0.0))
                        try:
                            secs = json.loads(a.get("sections_json") or "[]")
                        except Exception:
                            secs = []
                        rec = {
                            "track_a": a["path"], "track_b": b["path"],
                            "a_bpm": a["bpm"], "b_bpm": b["bpm"],
                            "a_key": a.get("camelot"), "b_key": b.get("camelot"),
                            "a_energy": a.get("energy_mean"),
                            "b_energy": b.get("energy_mean"),
                            "b_duration": b.get("duration"),
                            "point": point,
                            "fade": float(recipe.get("fade_bars", 8)) * 4 * 60.0
                            / max(1.0, float(a.get("bpm") or 120.0)),
                            "style": recipe["style"],
                            "context": json.dumps({
                                "recipe": {k: recipe.get(k) for k in
                                           ("style", "why", "start", "entry",
                                            "fade", "fade_bars", "filter_a",
                                            "filter_b", "low_cut_a", "echo",
                                            "roll", "chop", "cut")},
                                "a_sections": secs,
                                "b_mix_in": b.get("mix_in"),
                                "b_drop": b.get("drop_at"),
                            }, ensure_ascii=False),
                        }
                        feats = features(rec, float(a.get("duration") or 0.0))
                        if es is not None:
                            feats["emb_sim"] = es
                        start_b = _entry_pos(b, entry, bar_b)
                        if voc is not None:
                            from .vocals import features as vocal_features

                            feats.update(vocal_features(
                                voc, a["path"], b["path"], point, start_b))
                        batch.append({
                            "pair": n_pairs,
                            "pv": pv,
                            "y": 0,
                            "score": score,
                            "style": recipe["style"],
                            "reasons": [],
                            "a": Path(a["path"]).name,
                            "b": Path(b["path"]).name,
                            "a_path": a["path"],
                            "b_path": b["path"],
                            "point": float(point),
                            "start_b": start_b,
                            "features": feats,
                        })
            best: dict[int, float] = {}
            for row in batch:
                best[row["pv"]] = max(best.get(row["pv"], -1.0), row["score"])
            for row in batch:
                if row["score"] >= best.get(row["pv"], 2.0) - 1e-9:
                    row["y"] = 1
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
                n_rec += 1
            n_pairs += 1
    return {"pairs": n_pairs, "records": n_rec, "path": str(out),
            "embeddings": bool(emb)}
