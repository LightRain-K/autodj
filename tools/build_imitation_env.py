"""Компактные огибающие полных треков для imitation-бенчмарка.

Из мел-кэша (`data/mels/<key>.npy`, 80 mel, 86.1 кадр/с) считаем блочные
(≈0.255 с) признаки: e_all/e_low/e_mid/e_high/flux. Из Demucs-стемов
(`data/stems/htdemucs/<id>/vocals.flac`), если есть, — нормированную кривую
вокала (RMS/95-й перцентиль → 0..2) и флаг has_vocal.

Выход `data/imitation_env.npz`:
  ids (N,) str, offsets (N+1,) int32, feats (total, 8) float32,
  hop (float), names (json).
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

MEL_FPS = 22050.0 / 256.0
BLOCK_FRAMES = 22                 # ≈0.2554 с
HOP_SEC = BLOCK_FRAMES / MEL_FPS
NAMES = ["e_all", "e_low", "e_mid", "e_high", "flux", "vocal", "v_local",
         "has_vocal"]


def _mel_bands():
    import librosa

    freqs = librosa.mel_frequencies(n_mels=80, fmin=20.0, fmax=11000.0)
    return {
        "low": freqs < 200.0,
        "mid": (freqs >= 200.0) & (freqs < 2000.0),
        "high": freqs >= 2000.0,
    }


def _vocal_curve(track_id: str, n_blocks: int, vocal_path=None):
    p = Path(vocal_path) if vocal_path else (
        ROOT / "data" / "stems" / "htdemucs" / track_id / "vocals.flac")
    if not p.exists():
        return None
    try:
        import soundfile as sf

        y, sr = sf.read(str(p), dtype="float32", always_2d=True)
        m = y.mean(axis=1)
        step = max(1, int(round(sr * 0.25)))
        k = m.size // step
        if k <= 0:
            return None
        rms = np.sqrt(np.mean(m[: k * step].reshape(k, step) ** 2, axis=1))
        ref = float(np.percentile(rms, 95)) + 1e-6
        v = np.clip(rms / ref, 0.0, 2.0).astype(np.float32)
        t_src = np.arange(k) * 0.25
        t_dst = np.arange(n_blocks) * HOP_SEC
        return np.interp(t_dst, t_src, v, left=v[0], right=v[-1]).astype(
            np.float32)
    except Exception:  # noqa: BLE001
        return None


def track_features(track_id: str, mel_key: str, bands: dict,
                   vocal_path=None) -> np.ndarray:
    z = np.load(str(ROOT / "data" / "mels" / f"{mel_key}.npy"))
    x = z.astype(np.float32)  # (T, 80)
    T = x.shape[0]
    nb = max(1, T // BLOCK_FRAMES)
    x = x[: nb * BLOCK_FRAMES].reshape(nb, BLOCK_FRAMES, 80).mean(axis=1)
    e_all = x.mean(axis=1)
    e_low = x[:, bands["low"]].mean(axis=1)
    e_mid = x[:, bands["mid"]].mean(axis=1)
    e_high = x[:, bands["high"]].mean(axis=1)
    flux = np.zeros(nb, np.float32)
    if nb > 1:
        flux[1:] = np.abs(np.diff(x, axis=0)).mean(axis=1)
    v = _vocal_curve(track_id, nb, vocal_path)
    feats = np.zeros((nb, len(NAMES)), np.float32)
    feats[:, 0] = e_all
    feats[:, 1] = e_low
    feats[:, 2] = e_mid
    feats[:, 3] = e_high
    feats[:, 4] = flux
    if v is not None:
        feats[:, 5] = v
        feats[:, 6] = 1.0 - v
        feats[:, 7] = 1.0
    else:
        feats[:, 6] = 1.0
        feats[:, 7] = 0.0
    return feats


def main() -> int:
    t0 = time.time()
    clean = json.loads((ROOT / "data" / "transition_cache_clean.json").read_text(
        encoding="utf-8"))
    clips = [c for c in clean["clips"] if not c.get("dup") and c.get("keep")]
    ids = sorted({str(c["track_a"]) for c in clips}
                 | {str(c["track_b"]) for c in clips})
    mel_by_id = {}
    for line in (ROOT / "data" / "mels_manifest.jsonl").read_text(
            encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            if r.get("kind") == "ds":
                mel_by_id[str(r["id"])] = r["key"]
    bands = _mel_bands()
    out_ids, chunks, offsets = [], [], [0]
    ok = miss = 0
    for i, tid in enumerate(ids, 1):
        key = mel_by_id.get(tid)
        if key is None or not (ROOT / "data" / "mels" / f"{key}.npy").exists():
            miss += 1
            continue
        try:
            f = track_features(tid, key, bands)
        except Exception as e:  # noqa: BLE001
            print(f"skip {tid}: {type(e).__name__}: {e}", flush=True)
            miss += 1
            continue
        out_ids.append(tid)
        chunks.append(f)
        offsets.append(offsets[-1] + f.shape[0])
        ok += 1
        if i % 25 == 0:
            print(f"{i}/{len(ids)} tracks, total frames {offsets[-1]}, "
                  f"{time.time() - t0:.0f}s", flush=True)
    feats = np.concatenate(chunks, 0)
    np.savez_compressed(
        str(ROOT / "data" / "imitation_env.npz"),
        ids=np.array(out_ids), offsets=np.array(offsets, np.int32),
        feats=feats, hop=np.array([HOP_SEC], np.float32),
        names=np.array(NAMES))
    print(f"saved {ok} tracks ({miss} missing), feats {feats.shape}, "
          f"hop {HOP_SEC:.4f}s, {time.time() - t0:.0f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
