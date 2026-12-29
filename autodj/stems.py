"""Стемы: разделение на вокал / барабаны / бас / остальное.

Зачем: в попсе вокал — это всё. Вокал-конфликт убивает переход, а
инструментальные окна (где вокала нет) — лучшее место, чтобы въехать.

Тяжёлое. Считается офлайн на рабочей машине, на гейг-ноут едет кэш.
Считаем не весь трек, а окно перехода: 650 треков целиком — это сутки.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
import soundfile as sf

STEMS = ("drums", "bass", "other", "vocals")
DEMUCS_SR = 44100

_MODEL_CACHE: dict = {}


def _torch():
    try:
        import torch
    except ImportError as e:  # pragma: no cover - зависит от окружения
        raise RuntimeError(
            "для стемов нужен torch: "
            "pip install --index-url https://download.pytorch.org/whl/cu124 "
            "torch torchaudio demucs"
        ) from e
    return torch


def _get_model(name: str = "htdemucs", device: str = "cuda"):
    key = (name, device)
    if key not in _MODEL_CACHE:
        torch = _torch()

        # torch >= 2.6 по умолчанию грузит чекпоинты с weights_only=True,
        # а demucs сохранял их старым способом — без этого он падает.
        if not getattr(torch, "_autodj_load_patched", False):
            _orig_load = torch.load

            def _load(*args, **kwargs):
                kwargs.setdefault("weights_only", False)
                return _orig_load(*args, **kwargs)

            torch.load = _load
            torch._autodj_load_patched = True

        from demucs.pretrained import get_model

        m = get_model(name)
        m.to(device)
        m.eval()
        _MODEL_CACHE[key] = m
    return _MODEL_CACHE[key]


def load_stereo(path, sr: int = DEMUCS_SR) -> np.ndarray:
    """Стерео float32 (samples, 2) на нужной частоте."""
    from .paths import to_abs

    path = to_abs(path)
    try:
        y, fs = sf.read(str(path), dtype="float32", always_2d=True)
        if y.shape[1] == 1:
            y = np.repeat(y, 2, axis=1)
        elif y.shape[1] > 2:
            y = y[:, :2]
        if fs != sr:
            import soxr

            # soxr ждёт (frames, channels) — не транспонируем
            y = soxr.resample(y, fs, sr)
        return np.ascontiguousarray(y, dtype=np.float32)
    except Exception:
        from .audio import _decode_ffmpeg, _ffmpeg_exe
        import subprocess

        exe = _ffmpeg_exe()
        if not exe:
            raise RuntimeError(f"не читается {path} и нет ffmpeg")
        proc = subprocess.run(
            [exe, "-v", "error", "-i", str(path), "-f", "f32le",
             "-ac", "2", "-ar", str(sr), "-"],
            capture_output=True, check=True,
        )
        y = np.frombuffer(proc.stdout, dtype="<f4").reshape(-1, 2)
        return np.ascontiguousarray(y, dtype=np.float32)


def separate_array(y: np.ndarray, device: str = "cuda",
                   model_name: str = "htdemucs") -> dict[str, np.ndarray]:
    """y: (samples, 2) float32. Возвращает dict стем -> (samples, 2)."""
    torch = _torch()
    from demucs.apply import apply_model

    model = _get_model(model_name, device)
    wav = torch.from_numpy(np.ascontiguousarray(y.T))
    ref = wav.mean(0)
    wav = (wav - ref.mean()) / (ref.std() + 1e-8)

    with torch.no_grad():
        sources = apply_model(model, wav[None], device=device,
                              split=True, overlap=0.25)[0]
    sources = sources * ref.std() + ref.mean()

    names = list(model.sources)
    return {name: sources[i].cpu().numpy().T.astype(np.float32)
            for i, name in enumerate(names)}


def separate_window(path, start: float, end: float, out_dir,
                    device: str = "cuda", model_name: str = "htdemucs") -> dict:
    """Разделяет участок трека и пишет стемы в FLAC. Возвращает пути."""
    y = load_stereo(path, DEMUCS_SR)
    i0 = max(0, int(start * DEMUCS_SR))
    i1 = min(y.shape[0], int(end * DEMUCS_SR))
    if i1 - i0 < DEMUCS_SR:
        raise ValueError("окно слишком короткое")

    parts = separate_array(y[i0:i1], device=device, model_name=model_name)

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    key = f"{Path(path).stem[:60]}_{start:.1f}_{end:.1f}".replace(" ", "_")

    paths: dict[str, str] = {}
    for stem in STEMS:
        if stem not in parts:
            continue
        dst = out_dir / f"{key}.{stem}.flac"
        sf.write(str(dst), parts[stem], DEMUCS_SR, format="FLAC")
        paths[stem] = str(dst)
    return paths


def vocal_curve(vocals_path, hop_s: float = 0.25) -> tuple[np.ndarray, np.ndarray]:
    """RMS вокала по времени. Возвращает (времена, значения 0..1)."""
    y, sr = sf.read(str(vocals_path), dtype="float32", always_2d=True)
    mono = y.mean(axis=1)
    hop = max(1, int(hop_s * sr))
    n = mono.size // hop
    if n == 0:
        return np.zeros(0), np.zeros(0)
    frames = mono[: n * hop].reshape(n, hop)
    rms = np.sqrt(np.mean(frames ** 2, axis=1))
    peak = float(np.percentile(rms, 98)) if rms.size else 0.0
    if peak > 1e-9:
        rms = rms / peak
    times = np.arange(n) * hop_s
    return times, rms.astype(np.float64)


def instrumental_windows(vocals_path, rel_thresh: float = 0.18,
                         min_len: float = 3.0) -> list[tuple[float, float]]:
    """Непрерывные участки без вокала."""
    times, rms = vocal_curve(vocals_path)
    if times.size == 0:
        return []
    quiet = rms < rel_thresh
    windows: list[tuple[float, float]] = []
    start = None
    for i, q in enumerate(quiet):
        if q and start is None:
            start = times[i]
        elif not q and start is not None:
            if times[i] - start >= min_len:
                windows.append((round(float(start), 2), round(float(times[i]), 2)))
            start = None
    if start is not None:
        end = float(times[-1])
        if end - start >= min_len:
            windows.append((round(float(start), 2), round(end, 2)))
    return windows
