"""Поиск реально битых файлов: декодер не доходит до конца.

Сравниваем, сколько секунд реально декодируется, с длительностью по
контейнеру. По умолчанию только показывает список; с `--mark` файлы
помечаются `error` и пропадают из автосведения (и из списка треков).

    python tools/check_broken.py --db library.db
    python tools/check_broken.py --db library.db --folders "music/PATY"
    python tools/check_broken.py --db library.db --mark
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from autodj import db as dbmod  # noqa: E402
from autodj.audio import expected_duration, load_mono  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser("check_broken")
    p.add_argument("--db", default="library.db")
    p.add_argument("--folders", default="", help="подпапки через ;")
    p.add_argument("--tol", type=float, default=0.10,
                   help="насколько короче контейнера считать битым")
    p.add_argument("--mark", action="store_true",
                   help="пометить найденные файлы как error (скрыть из автосведения)")
    args = p.parse_args(argv)

    conn = dbmod.connect(args.db)
    sql = "SELECT id, path FROM tracks"
    rows = [dict(r) for r in conn.execute(sql)]
    folders = [f.strip().replace("\\", "/").lower()
               for f in (args.folders or "").split(";") if f.strip()]
    if folders:
        rows = [r for r in rows
                if any(r["path"].replace("\\", "/").lower().startswith(f)
                       for f in folders)]
    print(f"проверяю {len(rows)} файлов", flush=True)

    broken = 0
    for i, r in enumerate(rows, 1):
        path = r["path"]
        exp = expected_duration(path)
        if not exp or exp < 1.0:
            continue
        try:
            y = load_mono(path, 22050)
            got = y.size / 22050.0
        except Exception as e:  # noqa: BLE001
            got, err = 0.0, f"{type(e).__name__}: {e}"
        if got < exp * (1.0 - args.tol) - 0.5:
            broken += 1
            if args.mark:
                conn.execute(
                    "UPDATE tracks SET error = ? WHERE id = ?",
                    (f"битый файл: декодируется {got:.0f} из {exp:.0f} c",
                     r["id"]))
            print(f"  [{i}/{len(rows)}] БИТЫЙ {Path(path).name[:40]} "
                  f"({got:.0f}/{exp:.0f} c)", flush=True)
        elif i % 25 == 0:
            print(f"  [{i}/{len(rows)}] ок", flush=True)
    conn.commit()
    tail = " (помечены в базе)" if args.mark else ""
    print(f"готово: битых {broken}{tail}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
