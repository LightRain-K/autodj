"""Кэш реальных переходов: A, B, mix — выровненные по времени и темпу.

Для self-supervised обучения политики: policy → кривые → SpectralMixer(A,B)
→ сравнение с реальным M. Без weak-меток.

Формат: data/transition_cache/{i:03d}.npz
  a, b, m  float32 (n,)  — 44.1 кГц, выровнены, длина overlap (≤30 с)
  feat     float32 (6,768) — MERT-окна пары
  meta     json-строка
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import soundfile as sf

SR = 44100
MAX_SEC = 30.0
OUT = Path("data/transition_cache")


def _read(path: Path, start: float, dur: float) -> np.ndarray:
    n = int(dur * SR)
    if n <= 0:
        return np.zeros(0, np.float32)
    with sf.SoundFile(str(path)) as f:
        sr = f.samplerate
        a = max(0, int(start * sr))
        f.seek(min(a, max(0, len(f) - 1)))
        y = f.read(int(dur * sr) + 2, dtype="float32", always_2d=False)
    if y.ndim > 1:
        y = y.mean(axis=1)
    if sr != SR and y.size:
        from scipy.signal import resample

        y = resample(y, int(y.size * SR / sr)).astype(np.float32)
    if y.size < n:
        y = np.pad(y, (0, n - y.size))
    return np.ascontiguousarray(y[:n], np.float32)


def _stretch(y: np.ndarray, want: int) -> np.ndarray:
    if want <= 0:
        return np.zeros(0, np.float32)
    if abs(y.size - want) <= 1:
        return y[:want]
    try:
        import librosa

        out = librosa.effects.time_stretch(np.asarray(y, np.float32),
                                           rate=y.size / want)
    except Exception:
        from scipy.signal import resample

        out = resample(y, want).astype(np.float32)
    if out.size < want:
        out = np.pad(out, (0, want - out.size))
    return np.ascontiguousarray(out[:want], np.float32)


def main() -> int:
    pair_paths = ["data/pair_windows.npz", "data/pair_windows_real.npz",
                  "data/pair_windows_unlock.npz",
                  "data/pair_windows_readymix.npz",
                  "data/pair_windows_packs.npz"]
    metas, wins = [], []
    for pp in pair_paths:
        if not Path(pp).exists():
            continue
        z = np.load(pp, allow_pickle=False)
        metas += [json.loads(x) for x in z["meta"]]
        wins.append(np.asarray(z["win"], np.float32))
    win = np.concatenate(wins, axis=0)
    by_key, by_pair = {}, {}
    for i, m in enumerate(metas):
        by_key.setdefault((str(m.get("mix_id")), str(m.get("track_a")),
                           str(m.get("track_b"))), i)
        by_pair.setdefault((str(m.get("track_a")), str(m.get("track_b"))), i)

    rows = [json.loads(l) for l in Path(
        "data/action_trajectories.jsonl").open(encoding="utf-8") if l.strip()]
    OUT.mkdir(parents=True, exist_ok=True)
    made, skipped = 0, 0
    for k, r in enumerate(rows):
        mix = Path("data/mixes") / f"{r['mix_id']}.mp3"
        ta = Path("data/tracks") / f"{r['track_a']}.mp3"
        tb = Path("data/tracks") / f"{r['track_b']}.mp3"
        if not (mix.exists() and ta.exists() and tb.exists()):
            skipped += 1
            continue
        ov = min(MAX_SEC, float(r.get("overlap") or 0.0))
        t0 = float(r.get("mix_time") or 0.0)
        if ov < 4.0:
            skipped += 1
            continue
        bpm_mix = float(r.get("bpm_mix") or r.get("bpm_a") or 120.0)
        ra = bpm_mix / max(1.0, float(r.get("bpm_a") or bpm_mix))
        rb = bpm_mix / max(1.0, float(r.get("bpm_b") or bpm_mix))
        pa = float(r.get("a_pos_at_b") or 0.0)
        pb = float(r.get("b_in_pos") or 0.0)
        a = _stretch(_read(ta, pa, ov * ra), int(ov * SR))
        b = _stretch(_read(tb, pb, ov * rb), int(ov * SR))
        m = _read(mix, t0, ov)
        n = min(a.size, b.size, m.size)
        if n < 2 * SR:
            skipped += 1
            continue
        i = by_key.get((str(r.get("mix_id")), str(r.get("track_a")),
                        str(r.get("track_b"))))
        if i is None:
            i = by_pair.get((str(r.get("track_a")), str(r.get("track_b"))))
        feat = win[i] if i is not None else np.zeros((6, 768), np.float32)
        meta = {
            "mix_id": r.get("mix_id"), "track_a": r.get("track_a"),
            "track_b": r.get("track_b"), "bpm_mix": bpm_mix,
            "bpm_a": r.get("bpm_a"), "bpm_b": r.get("bpm_b"),
            "point_frac": r.get("point_frac_a"),
            "entry_frac": r.get("entry_frac_b"),
            "overlap": ov, "macro": r.get("macro"),
        }
        np.savez_compressed(OUT / f"{k:03d}.npz", a=a[:n], b=b[:n], m=m[:n],
                            feat=feat.astype(np.float32),
                            meta=np.array(json.dumps(meta, ensure_ascii=False)))
        made += 1
        if made % 10 == 0:
            print(f"{made} clips, skipped {skipped}", flush=True)
    print(f"done {made}, skipped {skipped} → {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
