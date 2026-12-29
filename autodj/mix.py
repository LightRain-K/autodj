"""Рендер сета в один файл: кроссфейды, своп баса, стили переходов.

Треки не «склеиваются» кроссфейдером в конце, как в автомиксах. Переход
строится вокруг точек mix_out/mix_in, привязанных к даунбитам: входящий
начинается так, чтобы его первый даунбит совпал с даунбитом уходящего.
Оба приведены к одному темпу (varispeed — как питч-фейдер).

Стиль перехода задаётся в слоте (planner._assign_styles):
blend / filter / echo / roll / slam.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import butter, sosfiltfilt

from .stems import load_stereo
from .transitions import beat_roll, echo as echo_fx, lowpass_sweep

SR = 44100
LOW_CUT = 170.0
TARGET_RMS = 0.09
CUT_RAMP = 0.01          # 10 мс — чтобы не щёлкало при обрыве


def _normalize(y: np.ndarray, target: float = TARGET_RMS) -> np.ndarray:
    mono = y.mean(axis=1)
    hop = 2048
    n = mono.size // hop
    if n < 4:
        return y
    frames = mono[: n * hop].reshape(n, hop)
    rms = np.sqrt(np.mean(frames ** 2, axis=1))
    ref = float(np.percentile(rms, 90))
    if ref < 1e-6:
        return y
    return (y * (target / ref)).astype(np.float32)


def _split_low(y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    sos = butter(4, LOW_CUT / (SR / 2.0), btype="low", output="sos")
    low = sosfiltfilt(sos, y, axis=0).astype(np.float32)
    return low, (y - low).astype(np.float32)


def _fade_curves(n: int) -> tuple[np.ndarray, np.ndarray]:
    t = np.linspace(0.0, 1.0, n, dtype=np.float32)
    return np.sin(t * np.pi / 2.0), np.cos(t * np.pi / 2.0)


def _ramp(n: int, a: float, b: float) -> np.ndarray:
    return np.linspace(a, b, max(1, n), dtype=np.float32)


def _resample(y: np.ndarray, sr_from: int, sr_to: int) -> np.ndarray:
    try:
        import soxr

        return soxr.resample(y, sr_from, sr_to).astype(np.float32)
    except ImportError:
        from math import gcd

        from scipy.signal import resample_poly

        g = gcd(int(sr_from), int(sr_to))
        return resample_poly(y, sr_to // g, sr_from // g, axis=0).astype(np.float32)


def _resolve_device(device: str) -> str:
    if device and device != "auto":
        return device
    try:
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"
    except ImportError:
        return "cpu"


def _strip_vocals(seg: np.ndarray, device: str) -> np.ndarray:
    """Оставляет инструментал уходящего: убирает вокал через демукса."""
    from .stems import separate_array

    parts = separate_array(seg, device=_resolve_device(device))
    return (parts["drums"] + parts["bass"] + parts["other"]).astype(np.float32)


def _prepare(slot: dict, target_bpm: float) -> dict:
    y = load_stereo(slot["path"], SR)
    y = _normalize(y)

    bpm = float(slot["bpm"])
    r = target_bpm / bpm if bpm > 0 else 1.0
    if abs(r - 1.0) > 1e-4:
        y = _resample(y, int(round(SR * r)), SR)

    start_at = float(slot.get("start_at") or 0.0)
    if start_at > 0.5:
        i0 = int((start_at / r) * SR)
        if 0 < i0 < y.shape[0] - SR:
            y = y[i0:]
            offset = 0.0                      # срез начинается с даунбита
            mix_out = float(slot["mix_out"]) / r - start_at / r
        else:
            start_at, offset = 0.0, float(slot.get("grid_offset") or 0.0) / r
            mix_out = float(slot["mix_out"]) / r
    else:
        offset = float(slot.get("grid_offset") or 0.0) / r
        mix_out = float(slot["mix_out"]) / r

    dur = y.shape[0] / SR
    return {
        "y": y,
        "dur": dur,
        "offset": offset,
        "mix_in": min(float(slot["mix_in"]) / r, max(0.0, dur - 1.0)),
        "mix_out": min(max(mix_out, 0.0), max(0.0, dur - 1.0)),
        "style": slot.get("style", "blend"),
    }


def render_set(slots: list[dict], out_path, target_bpm: float,
               xfade_bars: int = 8, sr: int = SR, progress=None,
               device: str = "auto", clip_window=None) -> dict:
    if not slots:
        raise ValueError("пустой сет")

    xfade = max(1.0, xfade_bars * 4 * 60.0 / target_bpm)
    bar = 4.0 * 60.0 / target_bpm
    items = []
    for k, s in enumerate(slots):
        if progress:
            progress(f"готовлю {k + 1}/{len(slots)}: {Path(s['path']).name}")
        items.append(_prepare(s, target_bpm))

    # точка выхода — строго по сетке
    for it in items:
        limit = it["dur"] - xfade - 0.05
        k_max = int(np.floor((limit - it["offset"]) / bar))
        k_min = int(np.ceil((it["mix_in"] + 5.0 - it["offset"]) / bar))
        if k_max < k_min:
            k_max = k_min
        it["mix_out"] = it["offset"] + k_max * bar
        it["mix_out"] = max(0.0, min(it["mix_out"], it["dur"] - 1.0))

    placements = []
    t_start = 0.0
    for i, it in enumerate(items):
        if i > 0:
            prev = placements[-1]
            transition = prev["t_start"] + prev["mix_out"]
            t_start = max(0.0, transition - it["offset"])
        placements.append({"t_start": t_start, **it})

    total = int((placements[-1]["t_start"] + placements[-1]["dur"]) * sr)
    out = np.zeros((total, 2), dtype=np.float32)

    marked = []
    n_tracks = len(placements)

    for i, it in enumerate(placements):
        style_in = it["style"]                      # как входим в этот трек
        style_out = placements[i + 1]["style"] if i + 1 < n_tracks else None

        a = int(it["mix_out"] * sr)
        m = int(min(xfade, max(0.0, it["dur"] - it["mix_out"])) * sr)

        # --- эффект на хвост уходящего (до разбиения на полосы)
        if style_out == "filter" and m > 1:
            it["y"][a:a + m] = lowpass_sweep(it["y"][a:a + m], sr)
        elif style_out == "echo" and m > 1:
            it["y"][a:a + m] = echo_fx(it["y"][a:a + m], sr, 60.0 / target_bpm)
        elif style_out == "roll" and m > 1:
            beat = max(1, int(60.0 / target_bpm * sr))
            last = it["y"][max(0, a - beat):a].copy()
            it["y"][a:a + m] = beat_roll(it["y"][a:a + m], last, repeats=4)
        elif style_out == "vocal" and m > 1:
            if progress:
                progress(f"убираю вокал: {Path(it.get('path', '')).name or ''}")
            it["y"][a:a + m] = _strip_vocals(it["y"][a:a + m], device)

        low, high = _split_low(it["y"])
        n_samp = it["y"].shape[0]
        g_lo = np.ones(n_samp, dtype=np.float32)
        g_hi = np.ones(n_samp, dtype=np.float32)

        # --- вход
        if i > 0:
            if style_in == "slam":
                r = int(CUT_RAMP * sr)
                if r > 1:
                    g_hi[:r] = _ramp(r, 0.0, 1.0)
            elif m > 1:
                fin, _ = _fade_curves(m)
                g_hi[:m] *= fin
                sw0 = int(0.40 * m)
                sw1 = min(int(0.40 * m + min(4.0 * sr, 0.35 * m)), m)
                g_lo[:sw0] = 0.0
                if sw1 > sw0:
                    g_lo[sw0:sw1] = _ramp(sw1 - sw0, 0.0, 1.0)

        # --- выход
        if style_out is not None and m > 1:
            if style_out == "slam":
                r = int(CUT_RAMP * sr)
                if r > 1:
                    g_hi[a:a + r] *= _ramp(r, 1.0, 0.0)
                g_hi[a + r:] = 0.0
                g_lo[a:] = 0.0
            elif style_out == "blend":
                _, fout = _fade_curves(m)
                g_hi[a:a + m] *= fout
                sw0 = int(0.40 * m)
                sw1 = min(int(0.40 * m + min(4.0 * sr, 0.35 * m)), m)
                if sw1 > sw0:
                    g_lo[a + sw0:a + sw1] = _ramp(sw1 - sw0, 1.0, 0.0)
                g_lo[a + sw1:a + m] = 0.0
                g_hi[a + m:] = 0.0
                g_lo[a + m:] = 0.0
            else:
                # filter / echo / roll: характер даёт эффект в аудио,
                # гейном только убираем бас и обрываем в конце
                r = int(CUT_RAMP * sr)
                g_lo[a:a + r] *= _ramp(r, 1.0, 0.0)
                g_lo[a + r:] = 0.0
                tail = min(2048, m)
                g_hi[a + m - tail:a + m] *= _ramp(tail, 1.0, 0.0)
                g_hi[a + m:] = 0.0
                g_lo[a + m:] = 0.0

            marked.append((it["t_start"] + it["mix_out"], xfade, style_out))

        seg = low * g_lo[:, None] + high * g_hi[:, None]
        p0 = int(it["t_start"] * sr)
        out[p0:p0 + n_samp] += seg

    peak = float(np.max(np.abs(out))) if out.size else 0.0
    if peak > 1e-6:
        out *= 0.95 / peak
        peak = 0.95

    if clip_window is not None and marked:
        pre, post = clip_window
        t0 = marked[0][0]
        a0 = max(0, int((t0 - pre) * sr))
        a1 = min(out.shape[0], int((t0 + post) * sr))
        out = np.ascontiguousarray(out[a0:a1])

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fmt = "FLAC" if out_path.suffix.lower() == ".flac" else None
    sf.write(str(out_path), out, sr, format=fmt,
             subtype="PCM_24" if fmt == "FLAC" else "PCM_16")

    return {
        "path": str(out_path),
        "duration": out.shape[0] / sr,
        "peak": peak,
        "transitions": marked,
        "tracks": len(placements),
        "placements": [
            {
                "i": i,
                "start": float(it["t_start"]),
                "end": float(min(
                    it["t_start"] + it["dur"],
                    it["t_start"] + it["mix_out"] + xfade
                    if i + 1 < n_tracks else it["t_start"] + it["dur"],
                )),
                "style": it["style"],
            }
            for i, it in enumerate(placements)
        ],
    }


def write_m3u(slots: list[dict], path) -> None:
    path = Path(path)
    lines = ["#EXTM3U"]
    for s in slots:
        lines.append(f"#EXTINF:-1,{Path(s['path']).stem}")
        lines.append(str(s["path"]))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
