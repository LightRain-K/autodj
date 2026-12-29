"""Декодирование аудиофайлов в моно float32 для анализа.

Всё, что тяжело (стемы, эмбеддинги, обучение), живёт отдельно и считается
офлайн. Здесь — только то, что нужно для быстрого анализа трека.
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import numpy as np
import soundfile as sf

ANALYSIS_SR = 22050

AUDIO_EXTS = {
    ".mp3", ".flac", ".wav", ".ogg", ".opus", ".m4a",
    ".aac", ".aiff", ".aif", ".wma", ".ape", ".alac",
}


def is_audio(path: str | Path) -> bool:
    return Path(path).suffix.lower() in AUDIO_EXTS


def _resample(y: np.ndarray, src_sr: int, dst_sr: int) -> np.ndarray:
    if src_sr == dst_sr:
        return y.astype(np.float32, copy=False)
    import soxr

    return soxr.resample(y, src_sr, dst_sr, quality="HQ").astype(np.float32, copy=False)


def _ffmpeg_exe() -> str | None:
    """Ищет ffmpeg: PATH, переменная окружения, установка через winget."""
    global _FFMPEG_CACHE
    if _FFMPEG_CACHE is not None:
        return _FFMPEG_CACHE or None

    import os
    from glob import glob

    candidates: list[str] = []
    env = os.environ.get("AUTODJ_FFMPEG")
    if env:
        candidates.append(env)
    found = shutil.which("ffmpeg")
    if found:
        candidates.append(found)

    local = os.environ.get("LOCALAPPDATA", "")
    if local:
        candidates.extend(glob(
            os.path.join(local, "Microsoft", "WinGet", "Packages",
                         "Gyan.FFmpeg*", "**", "bin", "ffmpeg.exe"),
            recursive=True,
        ))
        candidates.append(os.path.join(local, "Microsoft", "WinGet", "Links", "ffmpeg.exe"))

    for c in candidates:
        if c and Path(c).is_file():
            _FFMPEG_CACHE = c
            return c

    _FFMPEG_CACHE = ""
    return None


_FFMPEG_CACHE: str | None = None


def _decode_ffmpeg(path: Path, sr: int) -> np.ndarray:
    exe = _ffmpeg_exe()
    if not exe:
        raise RuntimeError(
            f"ffmpeg не найден, а libsndfile не умеет читать {path.suffix}. "
            "Поставь ffmpeg или задай путь в переменной AUTODJ_FFMPEG."
        )
    proc = subprocess.run(
        [exe, "-nostdin", "-v", "error", "-i", str(path),
         "-f", "f32le", "-ac", "1", "-ar", str(sr), "-"],
        capture_output=True,
        check=True,
        timeout=300,
    )
    return np.frombuffer(proc.stdout, dtype="<f4").copy()


_PROBE_CACHE: dict[tuple[str, float], float | None] = {}


def _probe_duration(path: str | Path) -> float | None:
    """Длительность по контейнеру через ffprobe (кэш по mtime)."""
    try:
        st = Path(path).stat()
        key = (str(path), float(st.st_mtime))
    except OSError:
        return None
    if key in _PROBE_CACHE:
        return _PROBE_CACHE[key]
    exe = _ffmpeg_exe()
    result = None
    if exe:
        probe = Path(exe).with_name("ffprobe.exe")
        if probe.exists():
            try:
                res = subprocess.run(
                    [str(probe), "-v", "error", "-show_entries",
                     "format=duration", "-of",
                     "default=nw=1:nk=1", str(path)],
                    capture_output=True, text=True, timeout=8,
                    encoding="utf-8", errors="replace")
                if res.returncode == 0:
                    result = float((res.stdout or "").strip() or 0) or None
            except Exception:  # noqa: BLE001
                result = None
    _PROBE_CACHE[key] = result
    return result


def expected_duration(path: str | Path) -> float | None:
    """Длительность по контейнеру (для проверки на обрезанный файл)."""
    best = None
    try:
        info = sf.info(str(path))
        if info.frames and info.samplerate:
            best = float(info.frames) / float(info.samplerate)
    except Exception:  # noqa: BLE001
        best = None
    probed = _probe_duration(path)
    if probed and probed > 1.0:
        # берём максимум: усечённый файл читалка может уже не видеть целиком
        best = max(best or 0.0, probed)
    return best


def _wav_declared_bytes(path: Path) -> tuple[int, int] | None:
    """(заявленный размер data, реально доступно байт) для WAV."""
    try:
        total = path.stat().st_size
        with open(path, "rb") as f:
            head = f.read(12)
            if len(head) < 12 or head[:4] != b"RIFF" or head[8:12] != b"WAVE":
                return None
            f.seek(12)
            while True:
                hdr = f.read(8)
                if len(hdr) < 8:
                    return None
                cid = hdr[:4]
                size = int.from_bytes(hdr[4:8], "little")
                if cid == b"data":
                    start = f.tell()
                    return size, max(0, total - start)
                f.seek(size + (size & 1), 1)
    except OSError:
        return None


def ensure_not_truncated(path: str | Path, got_seconds: float,
                         tol: float = 0.03, min_gap: float = 0.5) -> None:
    """Бросает, если декодировано заметно меньше, чем в контейнере."""
    p = Path(path)
    if p.suffix.lower() == ".wav":
        declared = _wav_declared_bytes(p)
        if declared is not None:
            size, actual = declared
            if size > 0 and actual < size * (1.0 - tol) - 1024:
                raise RuntimeError(
                    f"файл обрезан: {actual / max(1, size) * 100:.0f}% данных")
    exp = expected_duration(p)
    if exp and exp > 1.0 and got_seconds < exp * (1.0 - tol) - min_gap:
        raise RuntimeError(
            f"файл обрезан: {got_seconds:.1f} из {exp:.1f} c")


def load_mono(path: str | Path, sr: int = ANALYSIS_SR) -> np.ndarray:
    """Читает файл в моно float32 с частотой `sr`, без нормализации уровня."""
    from .paths import to_abs

    path = to_abs(path)
    y = None
    try:
        y, file_sr = sf.read(str(path), dtype="float32", always_2d=True)
        y = y.mean(axis=1)
        y = _resample(y, file_sr, sr)
    except Exception:  # noqa: BLE001
        y = None
    if y is None:
        y = _decode_ffmpeg(path, sr)
        ensure_not_truncated(path, y.size / float(sr))
    else:
        try:
            ensure_not_truncated(path, y.size / float(sr))
        except RuntimeError:
            # libsndfile часто обрывается на битом mp3 — пробуем ffmpeg,
            # но результат обязательно проверяем ещё раз (обрезанный файл
            # не должен попадать в библиотеку как валидный)
            y = _decode_ffmpeg(path, sr)
            ensure_not_truncated(path, y.size / float(sr))

    if y.size == 0:
        raise ValueError(f"пустой файл: {path}")
    y = np.nan_to_num(y, copy=False)
    return np.ascontiguousarray(y, dtype=np.float32)


def duration_of(path: str | Path) -> float:
    """Длительность без полного декодирования, если возможно."""
    try:
        info = sf.info(str(path))
        return float(info.frames) / float(info.samplerate)
    except Exception:
        y = load_mono(path)
        return y.size / ANALYSIS_SR
