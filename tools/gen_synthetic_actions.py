"""Синтетические action-траектории из библиотеки — sim-to-real pretrain.

Берём совместимые пары A/B из library.db, выбираем макро из `dj_tools` и
разворачиваем в последовательность действий. Это не «вкус диджея», а
корректное покрытие инструментов: bass_swap, filter_out, loop_cut, echo_out,
vocal_over, build_up, breakdown_blend и т.д.

    python tools/gen_synthetic_actions.py --n 2000
"""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import autodj.db as db
from autodj.dj_tools import expand_macro

MACROS = [
    "bass_swap", "filter_out", "echo_out", "loop_cut", "drum_loop",
    "vocal_over", "start_at_drop", "double_drop", "filter_in",
    "build_up", "breakdown_blend", "backspin", "tape_stop",
]


def _key_ok(a: str | None, b: str | None) -> bool:
    try:
        na, la = int(str(a)[:-1]), str(a)[-1].upper()
        nb, lb = int(str(b)[:-1]), str(b)[-1].upper()
    except (TypeError, ValueError):
        return True
    if na == nb:
        return True
    d = min((na - nb) % 12, (nb - na) % 12)
    return d <= 1 and la == lb


def main(argv: list[str] | None = None) -> int:
    import argparse

    p = argparse.ArgumentParser("gen_synthetic_actions")
    p.add_argument("--db", default="library.db")
    p.add_argument("--out", default="data/synthetic_actions.jsonl")
    p.add_argument("--n", type=int, default=2000)
    p.add_argument("--bpm", type=float, default=0.06)
    p.add_argument("--seed", type=int, default=7)
    args = p.parse_args(argv)

    conn = db.connect(args.db)
    rows = [dict(r) for r in conn.execute(
        "SELECT id,path,bpm,camelot,duration,energy_mean,kind,grid_ok "
        "FROM tracks WHERE error IS NULL AND bpm IS NOT NULL "
        "AND duration BETWEEN 90 AND 600")]
    if len(rows) < 20:
        raise SystemExit("мало треков в библиотеке")
    rng = random.Random(args.seed)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    made = 0
    with out.open("w", encoding="utf-8") as f:
        tries = 0
        while made < args.n and tries < args.n * 50:
            tries += 1
            a, b = rng.sample(rows, 2)
            ba = float(a.get("bpm") or 0)
            bb = float(b.get("bpm") or 0)
            if not ba or not bb:
                continue
            if abs(bb / ba - 1.0) > args.bpm:
                continue
            if not _key_ok(a.get("camelot"), b.get("camelot")):
                continue
            macro = rng.choice(MACROS)
            dur = rng.choice([2, 4, 8, 12, 16, 24, 32])
            params = {"duration_bars": dur}
            if macro in ("loop_cut", "drum_loop"):
                params["loop_beats"] = rng.choice([0.5, 1, 2, 4])
            seq = expand_macro(macro, at_bar=0.0, duration_bars=dur,
                               params=params)
            rec = {
                "source": "synthetic",
                "mix_id": "synthetic",
                "track_a": a["path"], "track_b": b["path"],
                "id_a": a["id"], "id_b": b["id"],
                "bpm_a": ba, "bpm_b": bb,
                "camelot_a": a.get("camelot"), "camelot_b": b.get("camelot"),
                "duration_a": a.get("duration"),
                "duration_b": b.get("duration"),
                "point_frac_a": round(rng.uniform(0.45, 0.9), 3),
                "entry_frac_b": round(rng.uniform(0.0, 0.3), 3),
                "overlap": round(dur * 4 * 60.0 / max(1.0, ba), 2),
                "macro": macro,
                "confidence": 1.0,
                "actions": [x.to_dict() for x in seq.actions],
            }
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            made += 1
            if made % 200 == 0:
                print(f"{made}/{args.n}", flush=True)
    print(f"saved {made} synthetic trajectories → {out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
