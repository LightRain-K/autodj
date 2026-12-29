"""Валидация вайб-подбора на реальных запросах (LM Studio + CLAP + планировщик).

Запуск: .venv\\Scripts\\python.exe -X utf8 tools\\eval_vibe.py --n 14
Пишет data/vibe_eval.json и печатает сводку.
"""
from __future__ import annotations

import argparse
import json
import sqlite3
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import autodj.planner as pl  # noqa: E402
from autodj import compat, vibe  # noqa: E402

QUERIES = [
    "корпоратив 40+, 22:00–02:00, начать спокойно, к 23:30 танцпол, "
    "без тяжёлого рэпа, побольше русской попсы и диско",
    "хочется чего-то тёплого и душевного, как в старых добрых фильмах, "
    "чтобы под конец все обнялись и танцевали медляк",
    "дикая энергетика, тёмное техно для большого клуба, без вокала, "
    "чтобы басы пробивали грудь",
    "детский день рождения, весёлые быстрые песенки, которые знают все, "
    "без страшного и грустного",
]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default=str(ROOT / "library.db"))
    ap.add_argument("--n", type=int, default=14)
    ap.add_argument("--out", default=str(ROOT / "data" / "vibe_eval.json"))
    ap.add_argument("--no-live", action="store_true",
                    help="не звать LLM (использовать сохранённые интенты)")
    args = ap.parse_args()

    conn = sqlite3.connect(f"file:{args.db}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    rows = pl._rows(conn)
    er = pl._energy_ranks(rows)
    idx = vibe.get_index()
    if idx is None:
        print("нет vibe-индекса")
        return 1
    idx_vocal = idx._vocal
    lib_vocal_med = float(np.median(list(idx_vocal.values())))

    prev_path = Path(args.out)
    prev = {}
    if prev_path.exists():
        try:
            for item in json.loads(prev_path.read_text(encoding="utf-8")).get("queries", []):
                prev[item["query"]] = item["intent"]
        except Exception:
            prev = {}

    results = []
    for q in QUERIES:
        intent = None
        if args.no_live and q in prev:
            raw = dict(prev[q])
            raw.pop("model", None)
            intent = vibe._coerce_intent(raw, model=prev[q].get("model", ""),
                                         prompt_ru=q)
        t0 = time.time()
        if intent is None:
            intent = vibe.interpret_description(q)
        t_llm = time.time() - t0
        t0 = time.time()
        target, slots, info = vibe.build_vibe_plan(
            conn, q, n_tracks=args.n, intent=intent)
        t_plan = time.time() - t0
        lv = info["compat"]
        steps = [abs(float(b["bpm"]) / float(a["bpm"]) - 1.0)
                 for a, b in zip(slots, slots[1:])]
        errs = [abs(er[pl._track_key(r)] - pl._energy_arc(k / max(1, len(slots) - 1),
                                                           intent.arc))
                for k, r in enumerate(slots)]
        z, _ = idx.phase_z(intent.captions(), intent.avoid_en)
        pos = {pl._track_key(r): idx.position(r) for r in rows}
        vf = []
        for k, r in enumerate(slots):
            p = pos.get(pl._track_key(r))
            if p is None:
                continue
            w = idx.blend_weights(intent.arc, k / max(1, len(slots) - 1))
            vf.append(w[0] * z[0, p] + w[1] * z[1, p] + w[2] * z[2, p])
        sel_vocals = [idx_vocal.get(pl._track_key(r)) for r in slots]
        sel_vocals = [v for v in sel_vocals if v is not None]
        item = {
            "query": q,
            "intent": intent.to_dict(),
            "tracks": [{
                "id": r.get("id"), "bpm": r.get("bpm"),
                "camelot": r.get("camelot"),
                "energy_rank": round(float(er[pl._track_key(r)]), 3),
                "file": Path(str(r.get("path"))).name,
            } for r in slots],
            "metrics": {
                "compat": lv,
                "green_yellow_share": round((lv["green"] + lv["yellow"])
                                            / max(1, len(slots) - 1), 3),
                "red_share": round(lv["red"] / max(1, len(slots) - 1), 3),
                "bpm_step_median": round(float(np.median(steps)), 4) if steps else 0.0,
                "energy_arc_mae": round(float(np.mean(errs)), 3),
                "vibe_z_mean": round(float(np.mean(vf)), 2) if vf else 0.0,
                "vocal_mean": round(float(np.mean(sel_vocals)), 3) if sel_vocals else None,
                "llm_sec": round(t_llm, 1),
                "plan_sec": round(t_plan, 2),
                "seed_bpm": round(float(target), 1),
            },
            "phase_top": info["phase_top"],
        }
        results.append(item)
        m = item["metrics"]
        print(f"\nQ: {q[:70]}")
        print(f"  LLM {m['llm_sec']}s: {intent.summary_ru}")
        print(f"  arc={intent.arc} vocal={intent.vocal} bpm={intent.bpm_range} "
              f"hint={intent.tracks_hint} avoid={intent.avoid_en[:50]!r}")
        print(f"  plan {m['plan_sec']}s: compat={lv} G+Y={m['green_yellow_share']} "
              f"MAE={m['energy_arc_mae']} vibe_z={m['vibe_z_mean']} "
              f"vocal_mean={m['vocal_mean']} (lib median {lib_vocal_med:.2f})")
        print("  set:", [(round(float(r["bpm"]), 1), str(r["camelot"]))
                         for r in slots])
        print("  files:", [Path(str(r["path"])).name[:34] for r in slots[:6]])
    out = {
        "n": args.n,
        "model_hint": vibe.LM_MODEL_DEFAULT,
        "vibe_bonus_scale": vibe.VIBE_BONUS_SCALE,
        "arc_weight": vibe.ARC_WEIGHT,
        "lib_vocal_median": round(lib_vocal_med, 3),
        "queries": results,
    }
    prev_path.write_text(json.dumps(out, ensure_ascii=False, indent=1),
                         encoding="utf-8")
    print("\nсохранено:", prev_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
