"""Добавляет отфильтрованные clip-траектории в основной датасет без дублей."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> int:
    p = argparse.ArgumentParser("merge_clip_actions")
    p.add_argument("--main", default="data/action_trajectories.jsonl")
    p.add_argument("--filtered", default="data/clip_actions_filtered_all.jsonl")
    p.add_argument("--refined", default="data/refined_actions.jsonl")
    args = p.parse_args()
    main = Path(args.main)
    rows = [json.loads(l) for l in main.open(encoding="utf-8") if l.strip()]
    keys = {(str(r.get("mix_id")), str(r.get("track_a")),
             str(r.get("track_b"))) for r in rows}
    new = []
    p = Path(args.filtered)
    if p.exists():
        for line in p.open(encoding="utf-8"):
            if not line.strip():
                continue
            r = json.loads(line)
            k = (str(r.get("mix_id")), str(r.get("track_a")),
                 str(r.get("track_b")))
            if k in keys:
                continue
            keys.add(k)
            r = dict(r)
            r["source"] = "clip_rf"
            new.append(r)
    with main.open("a", encoding="utf-8") as f:
        for r in new:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    allrows = rows + new
    with open(args.refined, "w", encoding="utf-8") as f:
        for r in allrows:
            r = dict(r)
            r["calibrated"] = False
            r["note"] = "identity: refinement disabled"
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(json.dumps({"existing": len(rows), "added": len(new),
                      "total": len(allrows)}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
