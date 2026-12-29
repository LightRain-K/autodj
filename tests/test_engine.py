"""Проверка аудио-движка без интерфейса: два дека, EQ, фильтр, кроссфейдер."""

from __future__ import annotations
import os

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from autodj import db as dbmod  # noqa: E402
from autodj.desktop.engine import BLOCK, Mixer  # noqa: E402

DB = os.environ.get("AUTODJ_DB", "library.db")


def run_deck(m: Mixer, which: str, path: str, meta: dict) -> np.ndarray:
    m.load(which, path, meta)
    deck = m.A if which == "A" else m.B
    # первые секунды трека часто тишина — берём плотное место
    deck.pos = min(30.0, deck.duration() * 0.3) * m.sr
    deck.playing = True
    chunks = []
    for _ in range(40):
        buf = np.zeros((BLOCK, 2), dtype=np.float32)
        m.callback(buf, BLOCK, None, None)
        chunks.append(buf.copy())
    return np.concatenate(chunks)


def main() -> int:
    conn = dbmod.connect(DB)
    rows = conn.execute(
        "SELECT * FROM tracks WHERE kind='track' AND grid_ok=1 "
        "AND duration BETWEEN 120 AND 240 ORDER BY bpm LIMIT 2"
    ).fetchall()
    if len(rows) < 2:
        print("мало треков")
        return 1

    m = Mixer()
    a = run_deck(m, "A", rows[0]["path"], dict(rows[0]))
    b = run_deck(m, "B", rows[1]["path"], dict(rows[1]))

    rms = lambda x: float(np.sqrt(np.mean(x ** 2)))  # noqa: E731
    print(f"A: {rms(a):.4f}  B: {rms(b):.4f}  длина {a.shape[0]} сэмплов")
    assert rms(a) > 0.01 and rms(b) > 0.01, "деки молчат"
    assert np.all(np.abs(a) <= 1.0), "клиппинг"

    # кроссфейдер: в крайнем левом положении B почти не слышно
    m.xfade = 0.0
    ga, gb = m.gains()
    print(f"кроссфейдер слева: A={ga:.2f} B={gb:.2f}")
    assert ga > 0.9 and gb < 0.2

    # EQ и фильтр не ломают звук
    d = m.A
    d.eq = [-24.0, 0.0, 0.0]
    d.filter = 0.5
    d.dirty = True
    d.playing = True
    buf = np.zeros((BLOCK, 2), dtype=np.float32)
    m.callback(buf, BLOCK, None, None)
    print(f"после EQ/фильтра: rms={rms(buf):.4f}")
    assert np.all(np.isfinite(buf)), "NaN в выходе"

    print("\nдвижок в порядке")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
