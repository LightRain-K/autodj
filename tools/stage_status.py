"""Статус ночного pipeline по этапам.

Пишет `data/STAGE_STATUS.md` и печатает JSON. Можно вызывать вручную или
из automation каждые N минут.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LOG = ROOT / "data" / "overnight.log"
REPORT = ROOT / "data" / "OVERNIGHT_REPORT.md"
OUT = ROOT / "data" / "STAGE_STATUS.md"


def _count(pattern: str) -> int:
    return len(list(ROOT.glob(pattern)))


def _jsonl(path: str) -> int:
    p = ROOT / path
    if not p.exists():
        return 0
    with p.open(encoding="utf-8") as f:
        return sum(1 for line in f if line.strip())


def _pairs() -> int:
    p = ROOT / "data" / "pair_windows.npz"
    if not p.exists():
        return 0
    try:
        import numpy as np

        return len(np.load(p, allow_pickle=False)["meta"])
    except Exception:
        return 0


def stage() -> dict:
    out = {"stage": "not started", "completed": [], "last": None}
    if LOG.exists():
        for line in LOG.read_text(encoding="utf-8", errors="replace").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if rec.get("name"):
                out["completed"].append(str(rec["name"]))
                out["last"] = {"name": rec["name"],
                               "ok": bool(rec.get("ok")),
                               "seconds": int(rec.get("seconds") or 0),
                               "error": str(rec.get("error") or "")}
    order = ["stems", "pairs", "pair_model", "pair_mixes", "infer_actions",
             "refine_actions", "control_policy"]
    for name in order:
        if name not in out["completed"]:
            out["stage"] = name + " (running/pending)"
            break
    else:
        out["stage"] = "done" if REPORT.exists() else "report pending"
    return out


def main() -> int:
    st = stage()
    disk = shutil.disk_usage(ROOT)
    tracks = _count("data/tracks/*.mp3")
    stems = _count("data/stems/htdemucs/*/vocals.flac")
    if st["stage"] == "not started":
        if stems < tracks:
            st["stage"] = "stems (running)"
        else:
            st["stage"] = "pending next stage"
    data = {
        "time": time.strftime("%Y-%m-%d %H:%M:%S"),
        "stage": st["stage"],
        "last": st["last"],
        "tracks": tracks,
        "stems": stems,
        "stems_pct": round(100.0 * stems / max(1, tracks), 1),
        "pairs": _pairs(),
        "real_actions": _jsonl("data/action_trajectories.jsonl"),
        "refined": _jsonl("data/refined_actions.jsonl"),
        "synthetic": _jsonl("data/synthetic_actions.jsonl"),
        "report": REPORT.exists(),
        "disk_free_gb": round(disk.free / 1e9, 1),
    }
    lines = [
        "# Pipeline status",
        "",
        f"- time: {data['time']}",
        f"- stage: **{data['stage']}**",
        f"- last: {data['last']}",
        f"- tracks: {data['tracks']}",
        f"- stems: {data['stems']} ({data['stems_pct']}%)",
        f"- pairs: {data['pairs']}",
        f"- real actions: {data['real_actions']} / refined {data['refined']}",
        f"- synthetic: {data['synthetic']}",
        f"- overnight report: {data['report']}",
        f"- disk free: {data['disk_free_gb']} GB",
    ]
    if REPORT.exists():
        lines += ["", "## Report", "", REPORT.read_text(encoding="utf-8")]
    OUT.write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps(data, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
