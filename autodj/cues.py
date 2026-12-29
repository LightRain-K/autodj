"""Опорные точки трека для сведения.

Для попсы важны три разные точки, их нельзя смешивать:

* mix_in  — откуда трек можно начать вести под уходящий (обычно первый
            даунбит после интро). Здесь начинается бленд.
* drop    — первый настоящий удар (обычно первый припев). Сюда нужно
            прийти ровно в момент переключения.
* mix_out — откуда начинать уходить (обычно начало аутро), пока ещё есть
            ритм и не начался фейд.
"""

from __future__ import annotations

from .beats import BeatGrid


def pick_cues(sections: list[dict], grid: BeatGrid, duration: float) -> dict:
    ts = grid.time_signature
    n = grid.n_beats

    def t_at(beat: int) -> float:
        i = int(max(0, min(beat, n - 1)))
        return float(grid.beat_times[i])

    # откуда начинать вести трек: по умолчанию с самого начала.
    # Пропускаем только заведомо тихое/эмбиентное интро, в которое не въехать.
    mix_in_beat = 0
    if sections:
        e_sorted = sorted(s["energy"] for s in sections)
        gmed = e_sorted[len(e_sorted) // 2]
        first = sections[0]
        if (first["label"] in ("intro", "breakdown")
                and first["energy"] < 0.55 * gmed
                and first["end_beat"] >= 8):
            mix_in_beat = int(first["end_beat"])

    # куда нужно попасть: первый настоящий подъём энергии
    drop_beat = mix_in_beat
    if sections:
        emax = max(s["energy"] for s in sections)
        for s in sections:
            if s["start_beat"] > 0 and s["energy"] >= 0.90 * emax:
                drop_beat = int(s["start_beat"])
                break
    drop_beat = max(drop_beat, mix_in_beat)

    # откуда уходить: начало аутро, иначе последние 8 тактов
    mix_out_beat = n - 2 * ts
    for s in sections:
        if s["label"] == "outro":
            mix_out_beat = int(s["start_beat"])
            break
    mix_out_beat = max(mix_out_beat, drop_beat + 4 * ts)
    mix_out_beat = min(mix_out_beat, n - ts)

    intro_end = 0.0
    if sections and sections[0]["label"] == "intro":
        intro_end = float(sections[0]["end"])

    outro_start = duration
    for s in sections:
        if s["label"] == "outro":
            outro_start = float(s["start"])
            break

    return {
        "mix_in": round(t_at(mix_in_beat), 3),
        "drop": round(t_at(drop_beat), 3),
        "mix_out": round(t_at(mix_out_beat), 3),
        "intro_end": round(intro_end, 3),
        "outro_start": round(outro_start, 3),
    }
