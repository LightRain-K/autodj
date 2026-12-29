"""Роль трека в вечере: песня, вставка, подложка.

Библиотека мероприятий состоит не только из песен: есть фанфары, отбивки,
«выход ведущих», фоновые подложки. Сводить их в сет бессмысленно, а
планировщик без этого лезет в них как в обычные треки.

Классификация намеренно простая и объяснимая: длительность, имя файла,
энергия. ML тут не нужен и только добавит сюрпризов.
"""

from __future__ import annotations

from pathlib import Path

STING_WORDS = (
    "фанфар", "отбивк", "выход", "награжд", "заставк", "начало",
    "трансляц", "jingle", "sting", "fanfare", "intro",
)
BACKGROUND_WORDS = ("фон", "background", "ambient")

# пороги
STING_MAX_S = 75.0
BACKGROUND_HARD_S = 900.0      # 15 минут — это уже подложка, а не трек
BACKGROUND_MAX_ENERGY = 0.05


def classify(duration: float, path: str, energy: float | None,
             rhythmic: bool) -> str:
    name = Path(path).stem.lower()

    if not rhythmic:
        return "unstable"

    # длинный транс (7-8 минут) — это музыка, а не фон: порог по имени,
    # а не только по длительности
    if any(w in name for w in BACKGROUND_WORDS):
        return "background"
    if duration >= BACKGROUND_HARD_S and (energy or 0.0) < BACKGROUND_MAX_ENERGY:
        return "background"

    if duration <= STING_MAX_S or any(w in name for w in STING_WORDS):
        return "sting"

    return "track"


def classify_existing(conn) -> dict:
    """Проставляет kind всем уже разобранным трекам, без повторного анализа."""
    rows = conn.execute(
        "SELECT id, path, duration, energy_mean, grid_ok FROM tracks "
        "WHERE error IS NULL"
    ).fetchall()
    counts: dict[str, int] = {}
    for r in rows:
        kind = classify(
            float(r["duration"] or 0.0), r["path"],
            r["energy_mean"], bool(r["grid_ok"]),
        )
        conn.execute("UPDATE tracks SET kind = ? WHERE id = ?", (kind, r["id"]))
        counts[kind] = counts.get(kind, 0) + 1
    conn.commit()
    return counts
