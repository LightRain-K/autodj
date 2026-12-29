"""Сверка базы с прошлым прогоном анализа.

    python tools/db_diff.py [library.db [library.db.before_reanalyze]]
"""

import os
import sqlite3
import sys
from collections import Counter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NEW_DB = os.path.join(ROOT, sys.argv[1] if len(sys.argv) > 1 else "library.db")
OLD_DB = os.path.join(
    ROOT, sys.argv[2] if len(sys.argv) > 2 else "library.db.before_reanalyze")


def load(db):
    c = sqlite3.connect(os.path.join(ROOT, db))
    c.row_factory = sqlite3.Row
    cols = {r["name"] for r in c.execute("PRAGMA table_info(tracks)")}
    extra = ", line_ratio" if "line_ratio" in cols else ""
    rows = {}
    for r in c.execute("SELECT path,bpm,camelot,grid_ok,grid_stability_ms,"
                       "fit,key_name,kind" + extra + " FROM tracks "
                       "WHERE error IS NULL"):
        rows[r["path"]] = dict(r)
    total = c.execute("SELECT COUNT(*) FROM tracks").fetchone()[0]
    ok = c.execute("SELECT COUNT(*) FROM tracks WHERE error IS NULL").fetchone()[0]
    errs = [dict(r) for r in c.execute(
        "SELECT path, error FROM tracks WHERE error IS NOT NULL")]
    c.close()
    return rows, total, ok, errs


new, total_new, ok_new, errs_new = load(NEW_DB)
old, total_old, ok_old, errs_old = load("library.db.before_reanalyze")
common = set(new) & set(old)

bpm_changed = bpm_octave = key_changed = key_lost = key_gained = 0
grid_bad_to_ok = grid_ok_to_bad = 0
big = []
for p in common:
    a, b = old[p], new[p]
    if a["bpm"] and b["bpm"] and abs(b["bpm"] - a["bpm"]) > 0.5:
        bpm_changed += 1
        r = b["bpm"] / a["bpm"]
        if 0.45 < r < 0.55 or 1.8 < r < 2.2:
            bpm_octave += 1
        if abs(b["bpm"] - a["bpm"]) > 8:
            big.append((os.path.basename(p)[:40], a["bpm"], b["bpm"]))
    ka = (a["camelot"] or "").strip()
    kb = (b["camelot"] or "").strip()
    if ka != kb:
        key_changed += 1
        key_lost += bool(ka and not kb)
        key_gained += bool(kb and not ka)
    ga, gb = bool(a["grid_ok"]), bool(b["grid_ok"])
    grid_ok_to_bad += bool(ga and not gb)
    grid_bad_to_ok += bool(gb and not ga)

g_ok = sum(1 for r in new.values() if r["grid_ok"])
print(f"треков в базе: {total_new}")
print(f"  проанализировано: было {ok_old}, стало {ok_new} "
      f"(ошибок {len(errs_old)} -> {len(errs_new)})")
print(f"  сетка признана годной: {g_ok} из {ok_new} "
      f"({100.0 * g_ok / max(1, ok_new):.0f}%)")
print(f"сравнено с прошлым анализом: {len(common)}")
print(f"  BPM изменился: {bpm_changed} (из них октава: {bpm_octave})")
print(f"  ключ изменился: {key_changed} (убрано: {key_lost}, появилось: {key_gained})")
print(f"  grid_ok: плохо->ок {grid_bad_to_ok}, ок->плохо {grid_ok_to_bad}")

if big:
    print("\nсамые большие сдвиги BPM:")
    for name, a, b in sorted(big, key=lambda t: -abs(t[2] - t[1]))[:8]:
        print(f"  {name:40} {a:7.1f} -> {b:7.1f}")

if errs_new:
    print(f"\nошибки ({len(errs_new)}):")
    for k, v in Counter((r["error"] or "")[:45] for r in errs_new).most_common(5):
        print(f"  {v:3}  {k}")
    for k, v in Counter(os.path.dirname(r["path"]) for r in errs_new).most_common(4):
        print(f"  папка {v:3}  {k}")

if "line_ratio" in next(iter(new.values()), {}):
    import numpy as np

    lr = [r["line_ratio"] for r in new.values() if r.get("line_ratio") is not None]
    st = [r["grid_stability_ms"] for r in new.values() if r["grid_stability_ms"] is not None]
    if lr:
        print("\nline_ratio: перцентили 5/50/95:",
              [round(float(v), 2) for v in np.percentile(lr, [5, 50, 95])])
    if st:
        print("дрожание, мс: перцентили 5/50/95:",
              [round(float(v), 1) for v in np.percentile(st, [5, 50, 95])])
