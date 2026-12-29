"""Проверка перемотки: секунды не должны превращаться в сэмплы.

Ручной скрипт (не pytest-функция: открывает реальную library.db):
    .venv\\Scripts\\python.exe tests\\test_seek.py
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main() -> int:
    from autodj import db as dbmod  # noqa: E402
    from autodj.desktop.engine import Deck  # noqa: E402

    conn = dbmod.connect(os.environ.get("AUTODJ_DB", "library.db"))
    row = conn.execute(
        "SELECT * FROM tracks WHERE kind='track' AND grid_ok=1 "
        "AND duration > 150 ORDER BY bpm LIMIT 1"
    ).fetchone()
    if row is None:
        print("SKIP: нет подходящего трека в базе")
        return 0

    d = Deck()
    d.load(row["path"], meta=dict(row))
    print("длительность:", round(d.duration(), 2), "с")

    for t in (0.0, 10.0, 42.5, 90.0):
        d.seek(t)
        got = d.seconds()
        print(f"seek({t:5.1f}) -> {got:6.2f} с")
        assert abs(got - t) < 0.05, f"перемотка сломана: ждали {t}, получили {got}"

    print("\nперемотка работает")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
