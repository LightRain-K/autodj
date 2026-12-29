"""Символьный prior переходов из 31k Raveform-переходов (без аудио).

Считаем распределения:
  bars        — длина перекрытия в тактах
  entry_frac  — доля трека B, с которой входит B
  exit_frac   — доля трека A, на которой начинается уход A

Ключи: жанр + бакет BPM (8), с fallback на BPM и глобальные значения.
Пишет `data/symbolic_prior.json`.

    python tools/build_symbolic_prior.py
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np

SRC = Path("data/raveform_transitions.jsonl")
OUT = Path("data/symbolic_prior.json")
FIELDS = ("bars", "entry_frac", "exit_frac")
MIN_N = 40


def q(v: list[float]) -> dict:
    a = np.asarray(v, np.float64)
    a = a[np.isfinite(a)]
    if a.size == 0:
        return {}
    return {"p10": round(float(np.percentile(a, 10)), 3),
            "p50": round(float(np.percentile(a, 50)), 3),
            "p90": round(float(np.percentile(a, 90)), 3),
            "n": int(a.size)}


def main() -> int:
    by = {"bpm": defaultdict(lambda: defaultdict(list)),
          "genre": defaultdict(lambda: defaultdict(list))}
    glob = defaultdict(list)
    n = 0
    for line in SRC.open(encoding="utf-8"):
        if not line.strip():
            continue
        r = json.loads(line)
        n += 1
        bpm = float(r.get("bpm_mix") or r.get("bpm_a") or 0.0)
        da = float(r.get("duration_a") or 0.0)
        db = float(r.get("duration_b") or 0.0)
        if bpm <= 0 or da <= 0 or db <= 0:
            continue
        bars = float(r.get("bars") or 0.0)
        if bars <= 0:
            bars = float(r.get("overlap") or 0.0) / (4 * 60.0 / bpm)
        vals = {
            "bars": bars,
            "entry_frac": float(r.get("b_in_pos") or 0.0) / db,
            "exit_frac": float(r.get("a_pos_at_b") or 0.0) / da,
        }
        bucket = int(bpm // 8) * 8
        genre = str(r.get("genre") or "").split("(")[0].strip()
        bounds = {"bars": (0.25, 256.0), "entry_frac": (0.0, 1.5),
                  "exit_frac": (0.0, 1.5)}
        for f in FIELDS:
            v = float(vals[f])
            lo, hi = bounds[f]
            if not np.isfinite(v) or v < lo or v > hi:
                continue
            glob[f].append(v)
            by["bpm"][bucket][f].append(v)
            if genre:
                by["genre"][genre][f].append(v)
    out = {
        "n": n,
        "global": {f: q(glob[f]) for f in FIELDS},
        "bpm": {str(k): {f: q(v[f]) for f in FIELDS} for k, v in
                by["bpm"].items()},
        "genre": {},
    }
    for g, v in by["genre"].items():
        if sum(len(v[f]) for f in FIELDS) >= MIN_N:
            out["genre"][g] = {f: q(v[f]) for f in FIELDS}
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1),
                   encoding="utf-8")
    print(json.dumps({"n": n, "genres": len(out["genre"]),
                      "global": out["global"]}, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
