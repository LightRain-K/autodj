"""Fingerprint-выравнивание трека в миксе (landmark hashes).

Спектральные пики → пары (f1,f2,dt) → голоса за сдвиг mix_time - track_time.
Устойчиво к EQ/уровню; тест на одном переходе.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from scipy.ndimage import maximum_filter

SR = 11025
N_FFT = 1024
HOP = 256


def peaks(y: np.ndarray) -> list[tuple[int, int]]:
    from scipy.signal import stft

    _, _, Z = stft(y, fs=SR, nperseg=N_FFT, noverlap=N_FFT - HOP,
                   boundary=None, padded=False)
    S = np.log1p(np.abs(Z))
    mx = maximum_filter(S, size=(7, 7))
    cand = (S == mx) & (S > np.percentile(S, 92))
    freqs = np.fft.rfftfreq(N_FFT, 1 / SR)
    out = []
    for t in range(cand.shape[1]):
        fs = np.where(cand[:, t])[0]
        if fs.size == 0:
            continue
        # не больше 4 пиков на кадр, выше по частоте
        fs = fs[np.argsort(S[fs, t])[-4:]]
        for f in fs:
            out.append((int(t), int(f)))
    return out


def hashes(pk: list[tuple[int, int]], fan: int = 5,
           max_dt: int = 8) -> dict[tuple[int, int, int], list[int]]:
    by_t: dict[int, list[int]] = {}
    for t, f in pk:
        by_t.setdefault(t, []).append(f)
    h: dict[tuple[int, int, int], list[int]] = {}
    for t, f in pk:
        for dt in range(1, max_dt + 1):
            for f2 in by_t.get(t + dt, [])[:fan]:
                key = (min(f, f2), max(f, f2), dt)
                h.setdefault(key, []).append(t)
    return h


def vote(track: dict, mix: dict) -> tuple[int, int, int]:
    counts: dict[int, int] = {}
    total = 0
    for key, ts in track.items():
        ms = mix.get(key)
        if not ms:
            continue
        for t in ts:
            for m in ms:
                counts[m - t] = counts.get(m - t, 0) + 1
                total += 1
    if not counts:
        return 0, 0, 0
    off = max(counts, key=counts.get)
    return off, counts[off], total


def main() -> int:
    import json

    from autodj.audio import load_mono

    r = json.loads(open("data/action_trajectories.jsonl",
                        encoding="utf-8").readline())
    mix = load_mono("data/mixes/" + r["mix_id"] + ".mp3", SR)
    print("mix dur", round(mix.size / SR, 1), "t0", r["mix_time"])
    mh = hashes(peaks(mix))
    print("mix hashes", len(mh))
    for side, key, pos in (("a", "track_a", r["a_pos_at_b"]),
                           ("b", "track_b", r["b_in_pos"])):
        y = load_mono("data/tracks/" + r[key] + ".mp3", SR)
        th = hashes(peaks(y))
        off, votes, total = vote(th, mh)
        print(side, "hashes", len(th), "votes", total, "peak", votes,
              "offset_s", round(off * HOP / SR, 2),
              "-> mix_time", round(pos + off * HOP / SR, 2),
              "expected", r["mix_time"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
