"""Рендер сета живым движком: тот же звук, что играет приложение.

В отличие от старого `mix.py`, здесь нет отдельных «стилей на переходах»:
каждый стык планируется тем же `schedule_transition`, что и в приложении,
с keylock, фильтрами, свопом баса, эхом, роллом и лимитером.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import soundfile as sf

from .live import schedule_transition
from .planner import transition_point


def transition_target(meta: dict, rate: float = 1.0, variant: int = 0) -> float:
    dur = float(meta.get("duration") or 0.0)
    bpm = float(meta.get("bpm") or 120.0) * max(0.01, rate)
    bar = 4 * 60.0 / max(1.0, bpm)
    offset = float(meta.get("grid_offset") or 0.0)
    tp = transition_point(meta, variant)
    phrase = 8 * bar
    target = offset + math.ceil((tp - offset) / phrase) * phrase
    if target > dur - 1.0:
        target = max(offset + bar, dur - 1.0)
    return max(0.0, target)


def render_set_live(slots: list[dict], out_path, xfade_bars: int = 8,
                    progress=None, use_anchor: bool = True,
                    keylock: bool = True) -> dict:
    if not slots:
        raise ValueError("пустой сет")

    from .desktop.engine import BLOCK, Mixer, load_audio

    mixer = Mixer()
    # та же громкость, что в приложении (иначе экспорт был на ~8 дБ громче)
    mixer.master = 0.9
    mixer.xfade = 0.0
    mixer.A.keylock = keylock
    mixer.B.keylock = keylock
    sr = mixer.sr

    first = dict(slots[0])
    y0 = load_audio(first["path"], sr)
    mixer.A.set_buffer(y0, meta=first)
    mixer.A.seek(0.0)
    mixer.A.playing = True
    mixer.samples = 0

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    wav = sf.SoundFile(str(out_path), mode="w", samplerate=sr, channels=2,
                       format="FLAC", subtype="PCM_24")
    buf = np.zeros((BLOCK, 2), dtype=np.float32)
    total_samples = 0
    peak = 0.0
    sum_sq = 0.0
    transitions: list[dict] = []

    def pump_until(abs_seconds: float) -> None:
        nonlocal total_samples, peak, sum_sq
        need = int(abs_seconds * sr) - total_samples
        while need > 0:
            # рендерим ровно столько, сколько пишем: иначе микшер уходит
            # вперёд файла и «хвост» блока терялся (щелчок на стыке)
            m = min(BLOCK, need)
            mixer.callback(buf[:m], m, None, None)
            block = buf[:m]
            wav.write(block)
            total_samples += m
            need -= m
            if block.size:
                peak = max(peak, float(np.max(np.abs(block))))
                sum_sq += float(np.sum(block.astype(np.float64) ** 2))

    cur_which = "A"
    cur_start_abs = 0.0
    cur_start_pos = 0.0
    cur_rate = 1.0
    last_arch: str | None = None

    for i in range(len(slots) - 1):
        a_meta = dict(slots[i])
        b_meta = dict(slots[i + 1])
        if progress:
            progress(f"переход {i + 1}/{len(slots) - 1}: "
                     f"{Path(a_meta['path']).name} → {Path(b_meta['path']).name}")

        idle_which = "B" if cur_which == "A" else "A"
        idle = mixer.B if idle_which == "B" else mixer.A
        idle.set_buffer(load_audio(b_meta["path"], sr), meta=b_meta)

        point = transition_target(a_meta, cur_rate, variant=i)
        point_abs = cur_start_abs + (point - cur_start_pos) / max(0.01, cur_rate)
        recipe = None
        if use_anchor:
            try:
                from .anchor_align import best_near

                joint = best_near(a_meta, b_meta, around=point, tol=24.0,
                                  avoid=last_arch)
                if joint:
                    from .live import schedule_anchor_transition

                    recipe = schedule_anchor_transition(
                        mixer, a_meta, b_meta, joint, which=cur_which,
                        at_seconds=point_abs)
                    last_arch = recipe.get("archetype")
            except Exception:
                recipe = None
        if recipe is None:
            recipe = schedule_transition(
                mixer, a_meta, b_meta, point,
                at_seconds=point_abs, xfade_bars=xfade_bars, which=cur_which,
                variant=i,
            )
        if not recipe:
            continue
        pump_until(point_abs + float(recipe.get("fade") or 1.0) + 0.5)

        transitions.append({
            "i": i + 1,
            "at": round(point_abs, 2),
            "style": recipe.get("style"),
            "why": recipe.get("why") or [],
        })
        cur_which = idle_which
        cur_start_pos = float(recipe.get("pos_b") or 0.0)
        cur_rate = float(recipe.get("rate_b") or 1.0)
        cur_start_abs = point_abs - cur_start_pos / max(0.01, cur_rate)

    # последний трек — до конца
    last = dict(slots[-1])
    last_end = cur_start_abs + (
        float(last.get("duration") or 0.0) - cur_start_pos
    ) / max(0.01, cur_rate)
    pump_until(max(last_end, total_samples / sr + 1.0))
    wav.close()

    # Лимитер уже держит пик; отдельная нормировка всего сета делала экспорт
    # громче живого звука. Оставляем только аварийный запас.
    peak = min(1.0, peak)
    dur = total_samples / sr
    rms = math.sqrt(sum_sq / max(1, total_samples * 2))
    return {
        "path": str(out_path),
        "duration": dur,
        "peak": peak,
        "rms": rms,
        "transitions": transitions,
        "tracks": len(slots),
        "placements": [
            {
                "i": t["i"],
                "start": t["at"],
                "style": t["style"],
                "why": t["why"],
            }
            for t in transitions
        ],
    }
