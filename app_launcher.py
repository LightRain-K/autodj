"""Точка входа для exe (PyInstaller)."""
from __future__ import annotations

import sys
import traceback
from pathlib import Path


def _arg(name: str, default: str | None = None):
    args = sys.argv[1:]
    if name in args:
        i = args.index(name)
        if i + 1 < len(args):
            return args[i + 1]
    return default


def _selftest() -> int:
    import os

    os.chdir(Path(sys.executable).parent)
    from autodj import db as dbmod
    from autodj.ranker import RankerScorer

    conn = dbmod.connect("library.db")
    rows = [dict(r) for r in conn.execute(
        "SELECT * FROM tracks WHERE error IS NULL AND bpm IS NOT NULL "
        "ORDER BY id LIMIT 2")]
    if len(rows) < 2:
        Path("selftest.txt").write_text("no tracks", encoding="utf-8")
        return 1
    scorer = RankerScorer("ranker.pt", "windows.npz")
    s = scorer.score(rows[0], rows[1], float(rows[0].get("mix_out") or 30.0),
                     {"entry": "mix_in+8"}, {})
    Path("selftest.txt").write_text(
        f"onnx={scorer.onnx is not None}\nscore={s}\n", encoding="utf-8")
    return 0


def _plan_selftest() -> int:
    import os

    os.chdir(Path(sys.executable).parent)
    from autodj import db as dbmod
    from autodj.candidates import build_candidates
    from autodj.online import OnlineScorer
    from autodj.ranker import RankerScorer

    conn = dbmod.connect("library.db")
    rows = [dict(r) for r in conn.execute(
        "SELECT * FROM tracks WHERE error IS NULL AND kind='track' "
        "AND grid_ok=1 AND duration BETWEEN 180 AND 300 ORDER BY id LIMIT 2")]
    if len(rows) < 2:
        Path("planselftest.txt").write_text("no tracks", encoding="utf-8")
        return 1
    scorer = OnlineScorer("library.online.json")
    scorer.attach_ranker(RankerScorer("ranker.pt", "windows.npz"))
    cs = build_candidates(rows[0], rows[1], scorer, n=5,
                          emb_path="embeddings.npz", explore=False)
    lines = [f"candidates={len(cs)}"]
    for c in cs[:5]:
        lines.append(f"{c['point']:.1f} {c.get('style')} {c.get('entry')}")
    Path("planselftest.txt").write_text("\n".join(lines), encoding="utf-8")
    return 0


def _run() -> int:
    if "--planselftest" in sys.argv:
        return _plan_selftest()
    if "--selftest" in sys.argv:
        return _selftest()
    from autodj.desktop.ui import main

    return main(
        db_path=_arg("--db", "library.db") or "library.db",
        screenshot=_arg("--screenshot"),
        tab=_arg("--tab", "queue") or "queue",
    )


if getattr(sys, "frozen", False):
    try:
        raise SystemExit(_run())
    except SystemExit:
        raise
    except BaseException:
        log = Path(sys.executable).parent / "autodj_error.log"
        log.write_text(traceback.format_exc(), encoding="utf-8")
        raise
else:
    raise SystemExit(_run())
