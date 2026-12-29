"""Доступ к стемам библиотеки (vocals / no_vocals).

`data/stems/lib/<track_id>/{vocals,no_vocals}.flac` создаётся
`tools/build_library_stems.py`.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "data" / "stems" / "lib"
SR = 44100


def folder(meta: dict | None) -> Path | None:
    if not meta:
        return None
    tid = str(meta.get("id") or "")
    if tid:
        d = BASE / tid
        if (d / "vocals.flac").exists() and (d / "no_vocals.flac").exists():
            return d
    # fallback: демо-стемы (wav) по имени файла
    name = Path(str(meta.get("path") or "")).stem
    d = ROOT / "data" / "stems" / "demo" / "htdemucs" / name
    if (d / "vocals.wav").exists() and (d / "no_vocals.wav").exists():
        return d
    return None


def _paths(d: Path) -> tuple[Path, Path]:
    for ext in ("flac", "wav"):
        v = d / f"vocals.{ext}"
        i = d / f"no_vocals.{ext}"
        if v.exists() and i.exists():
            return v, i
    raise FileNotFoundError(d)


def available(meta: dict | None) -> bool:
    return folder(meta) is not None


def load(meta: dict | None, sr: int = SR):
    """Возвращает (vocals, instrumental) как float32 stereo или None."""
    import soundfile as sf

    d = folder(meta)
    if d is None:
        return None
    vp, ip = _paths(d)
    v, sr1 = sf.read(str(vp), dtype="float32", always_2d=True)
    i, sr2 = sf.read(str(ip), dtype="float32", always_2d=True)
    if v.shape[1] == 1:
        v = np.repeat(v, 2, axis=1)
    if i.shape[1] == 1:
        i = np.repeat(i, 2, axis=1)
    if sr1 != sr:
        import librosa

        v = np.stack([librosa.resample(v[:, c], orig_sr=sr1, target_sr=sr)
                      for c in range(v.shape[1])], axis=1)
    if sr2 != sr:
        import librosa

        i = np.stack([librosa.resample(i[:, c], orig_sr=sr2, target_sr=sr)
                      for c in range(i.shape[1])], axis=1)
    n = min(len(v), len(i))
    return (np.ascontiguousarray(v[:n], np.float32),
            np.ascontiguousarray(i[:n], np.float32))
