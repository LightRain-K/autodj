"""Проверка запланированного перехода: старт B по сэмплам + кроссфейд."""

from __future__ import annotations
import os

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from autodj import db as dbmod  # noqa: E402
from autodj.desktop.engine import BLOCK, SR, Mixer  # noqa: E402

SR = SR


def rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(x ** 2)))


def main() -> int:
    conn = dbmod.connect(os.environ.get("AUTODJ_DB", "library.db"))
    rows = conn.execute(
        "SELECT * FROM tracks WHERE kind='track' AND grid_ok=1 ORDER BY bpm LIMIT 2"
    ).fetchall()

    m = Mixer()
    m.load("A", rows[0]["path"], dict(rows[0]))
    m.A.pos = 30.0 * SR
    m.A.playing = True
    m.load("B", rows[1]["path"], dict(rows[1]))

    # переход через 1 секунду, кроссфейд 2 секунды до B
    m.schedule_start("B", 1.0, 0.0, 1.0)
    m.schedule_fade(1.0, 1.0, 2.0)

    chunks = []
    for _ in range(int(4.0 * SR / BLOCK)):
        buf = np.zeros((BLOCK, 2), dtype=np.float32)
        m.callback(buf, BLOCK, None, None)
        chunks.append(buf.copy())
    y = np.concatenate(chunks)

    print(f"B играет: {m.B.playing}   позиция B: {m.B.seconds():.2f} с")
    print(f"кроссфейдер: {m.xfade:.3f} (ждали 1.000)")
    print(f"RMS весь буфер: {rms(y):.4f}")
    print(f"RMS в начале: {rms(y[: SR // 2]):.4f}   "
          f"RMS в конце: {rms(y[-SR // 2:]):.4f}")

    assert m.B.playing, "B не стартовал"
    assert abs(m.xfade - 1.0) < 0.02, "кроссфейд не дошёл до B"
    assert rms(y) > 0.01, "тишина"
    assert np.all(np.abs(y) <= 1.0), "клиппинг"
    # фильтр-свип (для filter-перехода)
    m2 = Mixer()
    m2.load("A", rows[0]["path"], dict(rows[0]))
    m2.A.playing = True
    m2.schedule_filter("A", 0.0, 1.0, 0.0, 0.9)
    for _ in range(int(1.3 * SR / BLOCK)):
        buf2 = np.zeros((BLOCK, 2), dtype=np.float32)
        m2.callback(buf2, BLOCK, None, None)
    print(f"фильтр после свипа: {m2.A.filter:.2f} (ждали 0.90)")
    assert m2.A.filter > 0.85, "фильтр не доехал"

    print("\nавто-переход работает")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
