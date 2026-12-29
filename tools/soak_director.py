"""Длинный соук Директора: несколько вечеров подряд (4–6+ ч эквивалент).

Проверяет:
- планирование фаз/очереди на большом числе треков (40+ за вечер);
- отсутствие дублей одной песни (dedupe.group_key);
- совместимость BPM/ключ/энергия (green/yellow/red);
- Transition Critic по всем стыкам, все avoid с причинами;
- отсутствие пустых/зависших очередей.

Запуск:
  .venv\\Scripts\\python.exe -X utf8 tools\\soak_director.py --out data\\soak_director.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

import eval_director as ev  # noqa: E402
from autodj import dedupe, planner, transition_critic as tc  # noqa: E402

SCENARIOS = [
    ("corporate_3",
     "корпоратив в офисе, 19:00–01:00, начать спокойно, к 22:00 танцпол, "
     "русская попса и диско, без тяжёлого рэпа", 40, 40),
    ("wedding_full",
     "свадьба с 16:00 до 23:30: встреча гостей, банкет, танцпол, финал и медляки",
     36, 20),
    ("club_night",
     "клубная ночь с 23:00 до 06:00: разогрев, пик электроники и afterparty",
     34, 30),
    ("russian_pop_disco",
     "русская попса и диско 90-х–2000-х, весёлые танцевальные хиты, 22:00–03:00",
     36, 24),
]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default=str(ROOT / "library.db"))
    ap.add_argument("--out", default=str(ROOT / "data" / "soak_director.json"))
    ap.add_argument("--max-scenarios", type=int, default=0)
    args = ap.parse_args()
    scens = SCENARIOS[:args.max_scenarios] if args.max_scenarios else SCENARIOS
    t_all = time.time()
    out = []
    total_tracks = total_hours = 0.0
    total_avoid = total_warn = total_good = 0
    problems: list[str] = []
    for tmpl, desc, n, extra in scens:
        t0 = time.time()
        r = ev.simulate_evening(args.db, tmpl, desc, n, extra_play=extra,
                                include_picked=True)
        picked = r.pop("picked", []) or []
        keys = [planner._track_key(x) for x in picked]
        groups = [dedupe.group_key(x) for x in picked]
        dup_keys = len(keys) - len(set(keys))
        dup_groups = len(groups) - len(set(groups))
        hours = sum(float(x.get("duration") or 0) for x in picked) / 3600.0
        reps = tc.audit_sequence(picked)["reports"] if len(picked) > 1 else []
        avoids = []
        for a, b, rep in zip(picked, picked[1:], reps):
            if rep.get("level") == "avoid":
                avoids.append({
                    "a": Path(str(a.get("path"))).stem[:48],
                    "b": Path(str(b.get("path"))).stem[:48],
                    "score": round(float(rep.get("score") or 0), 3),
                    "reasons": list(rep.get("reasons") or [])[:3],
                })
        crit = r.get("critic") or {}
        lv = crit.get("levels") or {}
        total_avoid += int(lv.get("avoid") or 0)
        total_warn += int(lv.get("warn") or 0)
        total_good += int(lv.get("good") or 0)
        total_tracks += len(picked)
        total_hours += hours
        if dup_keys or dup_groups:
            problems.append(f"{tmpl}: дублей ключей={dup_keys}, песен={dup_groups}")
        if float(r.get("red_pct") or 0) > 0:
            problems.append(f"{tmpl}: red compat {r.get('red_pct')}%")
        if len(picked) < max(1, n * 0.6):
            problems.append(f"{tmpl}: мало треков {len(picked)} при плане {n}+{extra}")
        r.update({
            "hours": round(hours, 2),
            "unique_keys": dup_keys == 0,
            "unique_songs": dup_groups == 0,
            "dup_keys": dup_keys, "dup_songs": dup_groups,
            "avoid_list": avoids,
            "wall_s": round(time.time() - t0, 1),
        })
        out.append(r)
        print(f"[{tmpl}] played={len(picked)} hours={hours:.1f} "
              f"uniq={dup_keys == 0}/{dup_groups == 0} "
              f"green+yellow={r.get('green_yellow_pct')}% "
              f"critic={lv} avoid={len(avoids)} ({r['wall_s']}s)", flush=True)
        for av in avoids[:2]:
            print(f"    avoid: {av['a'][:26]} -> {av['b'][:26]} | {av['reasons'][:2]}",
                  flush=True)
    summary = {
        "scenarios": out,
        "total_tracks": total_tracks,
        "total_hours": round(total_hours, 1),
        "critic_totals": {"good": total_good, "warn": total_warn,
                          "avoid": total_avoid},
        "avoid_pct": round(100.0 * total_avoid /
                           max(1, total_good + total_warn + total_avoid), 2),
        "problems": problems,
        "wall_s": round(time.time() - t_all, 1),
    }
    Path(args.out).write_text(json.dumps(summary, ensure_ascii=False, indent=1),
                              encoding="utf-8")
    print("SOAK:", json.dumps({k: v for k, v in summary.items()
                               if k not in ("scenarios",)},
                              ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
