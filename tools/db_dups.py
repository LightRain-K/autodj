"""Проверка, что одинаковые файлы-дубли получили одинаковые метрики.

Ищет группы строк с одинаковыми размером, mtime и именем файла (то есть
один и тот же файл лежит в разных папках) и сообщает, где метрики разошлись.
Расхождение = признак гонки при записи базы (два скана одновременно).

    python tools/db_dups.py [library.db]
"""

import os
import sqlite3
import sys
from collections import defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DB = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "library.db")
c = sqlite3.connect(DB)
c.row_factory = sqlite3.Row
groups = defaultdict(list)
for r in c.execute(
        "SELECT path, size, mtime, bpm, grid_ok, fit, grid_stability_ms, "
        "line_ratio, grid_offset FROM tracks WHERE error IS NULL"):
    d = dict(r)
    groups[(d["size"], d["mtime"], os.path.basename(d["path"]))].append(d)

dups = {k: v for k, v in groups.items() if len(v) > 1}
bad = 0
for k, v in dups.items():
    first = v[0]
    for d in v[1:]:
        same = (d["grid_ok"] == first["grid_ok"]
                and abs((d["fit"] or 0) - (first["fit"] or 0)) < 1e-6
                and abs((d["grid_stability_ms"] or 0)
                        - (first["grid_stability_ms"] or 0)) < 1e-6
                and abs((d["grid_offset"] or 0)
                        - (first["grid_offset"] or 0)) < 1e-9)
        if not same:
            bad += 1
            print(f"  РАЗНОБОЙ {os.path.basename(d['path'])[:40]}")
            print(f"    {first['path']}: ok {first['grid_ok']} fit "
                  f"{first['fit']:.3f} стаб {first['grid_stability_ms']:.2f}")
            print(f"    {d['path']}: ok {d['grid_ok']} fit "
                  f"{d['fit']:.3f} стаб {d['grid_stability_ms']:.2f}")
print(f"групп одинаковых файлов: {len(dups)}, расхождений: {bad}")
