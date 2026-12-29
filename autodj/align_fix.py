"""Выравнивание точки перехода и фазы B по A.

Общая логика для движка (`live.schedule_anchor_transition`) и офлайн-демо:
  * точка ухода A прижимается к ближайшему такту;
  * вход B сдвигается так, чтобы совпала доля такта;
  * позиция B не уезжает за конец трека / в прошлое.

Важно: `point`/`start_b` — позиции ВНУТРИ треков, а `at_seconds` — часы
аудиодвижка (тикают с запуска приложения). Их нельзя смешивать: сдвигать
`start_b` на `(at_out - point)` нельзя, иначе после первых минут работы вход
B уезжает за конец трека (переход = 2 секунды тишины в конце B).
"""

from __future__ import annotations


def fix_timing(a_meta: dict, b_meta: dict, point: float, start_b: float,
               at_seconds: float | None, bpm_a: float, bpm_b: float,
               rate_a: float = 1.0, now: float = 0.0) -> dict:
    # bpm_a — темп воспроизведения (уже умножен на rate_a), а сетка/фаза
    # трека заданы в исходном темпе. Иначе при rate!=1 точка уезжает с такта.
    bpm_track = max(1.0, bpm_a / max(0.01, rate_a))
    beat_a = 60.0 / bpm_track
    bar_a = 4.0 * beat_a
    off_a = float(a_meta.get("grid_offset") or a_meta.get("offset") or 0.0)
    at_out = float(at_seconds if at_seconds is not None else point)
    at_out = max(at_out, now + 0.03)

    snapped = off_a + round((point - off_a) / bar_a) * bar_a
    if abs(snapped - point) < 0.35 * bar_a:
        if at_seconds is not None:
            # точка ухода сдвинулась на (snapped - point) секунд трека A —
            # время старта сдвигаем на столько же реальных секунд
            at_out = max(now + 0.03,
                         at_out + (snapped - point) / max(0.01, rate_a))
        else:
            at_out = snapped
        point = snapped

    start_b = max(0.0, float(start_b))
    try:
        beat_b = 60.0 / max(1.0, bpm_b)
        off_b = float(b_meta.get("grid_offset") or b_meta.get("offset") or 0.0)
        phase_a = ((point - off_a) % beat_a) / beat_a
        phase_b = ((start_b - off_b) % beat_b) / beat_b
        shift = (phase_a - phase_b) % 1.0
        if shift > 0.5:
            shift -= 1.0
        start_b = max(0.0, start_b + shift * beat_b)
    except Exception:  # noqa: BLE001
        pass

    dur_b = float(b_meta.get("duration") or 0.0)
    if dur_b > 0.0:
        start_b = min(start_b, max(0.0, dur_b - 2.0))
    return {"point": point, "at_out": at_out, "start_b": start_b}
