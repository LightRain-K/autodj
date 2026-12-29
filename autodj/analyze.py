"""Оркестратор анализа одного трека."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from . import ANALYZER_VERSION
from .audio import ANALYSIS_SR, duration_of, load_mono
from .beats import analyze_beats
from .cues import pick_cues
from .key_detect import detect_key
from .structure import detect_sections


def analyze_file(path: str | Path, sr: int = ANALYSIS_SR) -> dict:
    path = Path(path)
    t0 = time.perf_counter()

    st = path.stat()
    if st.st_size == 0:
        raise ValueError("файл пустой (0 байт) — недокачан")
    if st.st_size < 4096:
        raise ValueError(f"файл слишком маленький ({st.st_size} байт)")

    y = load_mono(path, sr)
    duration = float(y.size / sr)
    if duration < 5.0:
        raise ValueError(f"слишком короткий или битый файл ({duration:.1f} с)")
    if float(np.max(np.abs(y))) < 1e-4:
        raise ValueError("дорожка пустая (тишина)")

    grid = analyze_beats(y, sr)
    key = detect_key(y, sr)
    sections, energy = detect_sections(y, sr, grid)
    cues = pick_cues(sections, grid, duration)

    e_mean = float(np.mean(energy))
    from .classify import classify

    return {
        "path": str(path),
        "size": int(st.st_size),
        "mtime": float(st.st_mtime),
        "duration": round(duration, 3),
        "bpm": round(grid.bpm, 3),
        "bpm_conf": grid.confidence,
        "grid_offset": grid.offset,
        "grid_stability_ms": grid.stability_ms,
        "fit": grid.fit_ratio,
        "line_ratio": round(grid.line_ratio, 3),
        "grid_constant": int(grid.constant),
        "grid_ok": int(grid.rhythmic),
        "time_signature": grid.time_signature,
        "n_bars": grid.n_beats // grid.time_signature,
        "key_root": key["root"],
        "key_mode": key["mode"],
        "key_name": key["name"],
        "camelot": key["camelot"],
        "key_conf": key["confidence"],
        "energy_mean": round(float(np.mean(energy)), 5),        "energy_peak": round(float(np.percentile(energy, 95)), 5),
        "mix_in": cues["mix_in"],
        "drop_at": cues["drop"],
        "mix_out": cues["mix_out"],
        "intro_end": cues["intro_end"],
        "outro_start": cues["outro_start"],
        "sections_json": sections,
        "analyzer_version": ANALYZER_VERSION,
        "analyzed_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "error": None,
        "kind": classify(duration, str(path), e_mean, grid.rhythmic),
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
