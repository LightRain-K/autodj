"""Индекс треков для set planner: BPM, key/Camelot, energy, vocal, MERT.

Не трогает library.db. Читает только аудио и существующие pair_windows.
Сохраняет `data/track_index.json` + `data/track_mert.npz`.
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import soundfile as sf

SR = 22050
KEY_MAJOR = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09,
                      2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
KEY_MINOR = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53,
                      2.54, 4.75, 3.98, 2.69, 3.34, 3.17])
NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
CAMELOT_MAJOR = {0: "8B", 7: "9B", 2: "10B", 9: "11B", 4: "12B", 11: "1B",
                 6: "2B", 1: "3B", 8: "4B", 3: "5B", 10: "6B", 5: "7B"}
CAMELOT_MINOR = {9: "8A", 4: "9A", 11: "10A", 6: "11A", 1: "12A",
                 8: "1A", 3: "2A", 10: "3A", 5: "4A", 0: "5A",
                 7: "6A", 2: "7A"}


def key_of(chroma: np.ndarray) -> tuple[str, str]:
    c = chroma.mean(axis=1)
    c = c / (c.sum() + 1e-9)
    best = (-9.0, "C", "major")
    for i in range(12):
        maj = float(np.corrcoef(np.roll(KEY_MAJOR, i), c)[0, 1])
        mnr = float(np.corrcoef(np.roll(KEY_MINOR, i), c)[0, 1])
        if maj > best[0]:
            best = (maj, NAMES[i], "major")
        if mnr > best[0]:
            best = (mnr, NAMES[i], "minor")
    _, name, mode = best
    pc = NAMES.index(name)
    camelot = (CAMELOT_MAJOR if mode == "major" else CAMELOT_MINOR)[pc]
    return f"{name} {mode}", camelot


def track_features(path: Path) -> dict | None:
    import librosa

    try:
        info = sf.info(str(path))
    except Exception:
        return None
    dur = float(info.frames / max(1, info.samplerate))
    start = max(0.0, min(dur - 1.0, dur * 0.25))
    length = min(40.0, max(5.0, dur - start))
    y, _ = librosa.load(str(path), sr=SR, offset=start, duration=length,
                        mono=True)
    if y.size < SR:
        return None
    yh = librosa.effects.harmonic(y, margin=3.0)
    C = librosa.feature.chroma_cqt(y=yh, sr=SR, hop_length=1024)
    key, camelot = key_of(C)
    rms = float(np.sqrt(np.mean(y ** 2)))
    spec = np.abs(librosa.stft(y, n_fft=1024, hop_length=512))
    centroid = float((librosa.feature.spectral_centroid(
        S=spec, sr=SR).mean()) / (SR / 2))
    flux = float(np.mean(np.abs(np.diff(spec, axis=1))))
    return {"duration": round(dur, 2), "key": key, "camelot": camelot,
            "rms": round(rms, 5), "centroid": round(centroid, 4),
            "flux": round(flux, 4)}


def main() -> int:
    metas, wins = [], []
    for pp in ("data/pair_windows.npz", "data/pair_windows_real.npz"):
        z = np.load(pp, allow_pickle=False)
        metas += [json.loads(x) for x in z["meta"]]
        wins.append(np.asarray(z["win"], np.float32))
    win = np.concatenate(wins, axis=0)
    bpm: dict[str, list[float]] = {}
    genre: dict[str, Counter] = {}
    mert_sum: dict[str, np.ndarray] = {}
    mert_n: Counter = Counter()
    for m, w in zip(metas, win):
        for side in ("a", "b"):
            tid = str(m.get(f"track_{side}") or "")
            if not tid:
                continue
            b = float(m.get(f"bpm_{side}") or 0.0)
            if b > 0:
                bpm.setdefault(tid, []).append(b)
            g = str(m.get("genre") or "")
            if g:
                genre.setdefault(tid, Counter())[g] += 1
            vec = (w[:3].mean(axis=0) if side == "a"
                   else w[3:].mean(axis=0))
            if tid in mert_sum:
                mert_sum[tid] = mert_sum[tid] + vec
            else:
                mert_sum[tid] = vec.copy()
            mert_n[tid] += 1
    mert = {k: v / max(1, mert_n[k]) for k, v in mert_sum.items()}
    tracks = Path("data/tracks")
    ids = sorted(bpm)
    out = {}
    for i, tid in enumerate(ids, 1):
        p = tracks / f"{tid}.mp3"
        if not p.exists():
            continue
        f = track_features(p)
        if not f:
            continue
        f["bpm"] = round(float(np.median(bpm[tid])), 2)
        f["genre"] = (genre[tid].most_common(1)[0][0]
                      if tid in genre else "")
        f["has_stems"] = (Path("data/stems/htdemucs") / tid).exists()
        if f["has_stems"]:
            vp = Path("data/stems/htdemucs") / tid / "vocals.flac"
            try:
                v, _ = sf.read(str(vp), frames=SR * 30, dtype="float32",
                               always_2d=True)
                v = v.mean(axis=1)
                f["vocal"] = round(float(np.sqrt(np.mean(v ** 2))), 5)
            except Exception:
                f["vocal"] = 0.0
        out[tid] = f
        if i % 50 == 0:
            print(f"{i}/{len(ids)}", flush=True)
    ids = sorted(out)
    vecs = np.stack([mert[t] for t in ids if t in mert]).astype(np.float32)
    ids_m = [t for t in ids if t in mert]
    np.savez_compressed("data/track_mert.npz",
                        ids=np.array(ids_m), vec=vecs)
    # энергия в перцентили
    rms = np.array([out[t]["rms"] for t in ids])
    lo, hi = np.percentile(rms, 5), np.percentile(rms, 95)
    for t in ids:
        out[t]["energy"] = round(float(np.clip(
            (out[t]["rms"] - lo) / (hi - lo + 1e-9), 0, 1)), 3)
    Path("data/track_index.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"saved {len(out)} tracks → data/track_index.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
