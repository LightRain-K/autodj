"""Проверка стем-сведения через настоящий движок (Mixer).

Рендерит один переход двумя способами:
  * обычный anchor-переход;
  * vocal_swap со стемами (если они есть в data/stems/lib).

    python tools/stem_engine_demo.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from autodj import db  # noqa: E402
from autodj.align_fix import fix_timing  # noqa: E402
from autodj.desktop.engine import Mixer  # noqa: E402
from autodj.live import schedule_anchor_transition  # noqa: E402
from autodj.seamlessness import metrics  # noqa: E402
from autodj import stems_lib  # noqa: E402

SR = 44100
BLOCK = 2048


def render(a: dict, b: dict, joint: dict, swap: bool, out: Path) -> dict:
    m = Mixer(sr=SR, blocksize=BLOCK)
    m.load("A", a["path"], a)
    m.load("B", b["path"], b)
    if swap:
        sa = stems_lib.load(a)
        sb = stems_lib.load(b)
        if sa is None or sb is None:
            raise RuntimeError("нет стемов для пары")
        m.set_stems("A", *sa)
        m.set_stems("B", *sb)
    point = float(joint["point"])
    at = 3.0
    m.A.pos = max(0.0, point - at) * SR
    m.A.playing = True
    m.xfade = 0.0
    j = dict(joint)
    if swap:
        j["vocal_swap"] = True
    info = schedule_anchor_transition(m, a, b, j, which="A", at_seconds=at)
    fade = float(info["fade"])
    total = at + fade + 1.5
    chunks = []
    while m.samples / SR < total:
        buf = np.zeros((BLOCK, 2), np.float32)
        m.callback(buf, BLOCK, None, None)
        chunks.append(buf.copy())
    y = np.concatenate(chunks)
    sf.write(str(out), y, SR)
    seg = y[int((at - 0.5) * SR):int((at + fade + 0.5) * SR)]
    return {"metrics": metrics(seg.mean(axis=1)), "fade": round(fade, 2),
            "swap": bool(info.get("vocal_swap")), "xruns": m.xruns,
            "peak": round(float(np.max(np.abs(y))), 3),
            "file": str(out)}


def main() -> int:
    cfg = json.loads(Path("data/stem_demo_pair.json").read_text(
        encoding="utf-8"))
    conn = db.connect("library.db")
    a = dict(conn.execute("SELECT * FROM tracks WHERE path = ?",
                          (cfg["a"],)).fetchone())
    b = dict(conn.execute("SELECT * FROM tracks WHERE path = ?",
                          (cfg["b"],)).fetchone())
    bpm_a = float(a.get("bpm") or cfg["bpm"])
    bpm_b = float(b.get("bpm") or cfg["bpm"])
    bar = 4 * 60 / bpm_a
    point = float(cfg["point"])
    start_b = float(cfg["start_b"])
    fixed = fix_timing(a, b, point, start_b, None, bpm_a, bpm_b)
    joint = {"point": fixed["point"], "start_b": fixed["start_b"],
             "bars": int(cfg.get("bars") or 4),
             "archetype": "smooth_bass_swap"}
    out = []
    for name, swap in (("plain", False), ("swap", True)):
        r = render(a, b, joint, swap, Path("data") /
                   f"stem_engine_{name}.flac")
        out.append({"mode": name, **r})
        print(json.dumps(out[-1], ensure_ascii=False), flush=True)
    Path("data/stem_engine_metrics.json").write_text(
        json.dumps(out, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
