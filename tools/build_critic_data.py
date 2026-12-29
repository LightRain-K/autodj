"""Датасет критика: real transition vs rendered negatives.

Для каждого реального клипа (A/B/mix) берём 3 окна (start/center/end) и
строим негативы:
  1. curve      — тот же A/B, выученная глобальная кривая;
  2. wrong_b    — B из другого микса (другой fold), та же кривая;
  3. shift      — B сдвинут на полтакта, та же кривая;
  4. equalpower — A/B с equal-power кроссфейдом.

Сохраняет log-mel в `data/critic_data.npz`.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from autodj.dj_render import SpectralMixer
from autodj.torch_env import ensure_torch
from autodj.transition_plan import load_params, curves as plan_curves
from tools.train_policy_render import (HOP, baseline, crop, load_cache)

torch = ensure_torch()
SR = 44100
N_MEL = 64
N_FFT = 2048
MEL_HOP = 1024
WIN_SEC = 8.0


def logmel(y: np.ndarray) -> np.ndarray:
    import librosa

    y = np.asarray(y, np.float32)
    y = y / (float(np.sqrt(np.mean(y ** 2))) + 1e-9)
    S = librosa.feature.melspectrogram(
        y=y, sr=SR, n_fft=N_FFT, hop_length=MEL_HOP, n_mels=N_MEL,
        fmin=20, fmax=16000, power=1.0)
    return np.log1p(S).astype(np.float16)


def match_domain(y: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Приближает рендер к домену реального микса: RMS, спектр, компрессия."""
    from scipy.signal import istft, stft

    y = np.asarray(y, np.float32)
    t = np.asarray(target, np.float32)
    n = min(len(y), len(t))
    y, t = y[:n], t[:n]
    rt = float(np.sqrt(np.mean(t ** 2))) + 1e-9
    y = y * (rt / (float(np.sqrt(np.mean(y ** 2))) + 1e-9))
    _, _, Y = stft(y, fs=SR, nperseg=N_FFT, noverlap=N_FFT - MEL_HOP)
    _, _, T = stft(t, fs=SR, nperseg=N_FFT, noverlap=N_FFT - MEL_HOP)
    my = np.abs(Y).mean(axis=1) + 1e-6
    mt = np.abs(T).mean(axis=1) + 1e-6
    ratio = np.clip(mt / my, 0.3, 3.0).astype(np.float32)
    _, y2 = istft(Y * ratio[:, None], fs=SR, nperseg=N_FFT,
                  noverlap=N_FFT - MEL_HOP)
    y2 = np.asarray(y2[:n], np.float32)
    s = float(np.std(y2)) + 1e-9
    y2 = np.tanh(1.2 * y2 / s) * s / np.tanh(1.2)
    y2 *= rt / (float(np.sqrt(np.mean(y2 ** 2))) + 1e-9)
    return y2


def curves_tensor(params, nf, dev):
    ga, gb, ea, eb = plan_curves(params, nf)
    return (torch.tensor(ga, device=dev), torch.tensor(gb, device=dev),
            torch.tensor(ea, device=dev, dtype=torch.float32),
            torch.tensor(eb, device=dev, dtype=torch.float32))


def fold_of(mix_id: str) -> int:
    return abs(hash(str(mix_id))) % 5


def main() -> int:
    rows = load_cache()
    if not rows:
        raise SystemExit("нет transition_cache")
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mixer = SpectralMixer(sr=SR).to(dev)
    params = load_params()
    mels, labels, groups, kinds = [], [], [], []
    rng = np.random.RandomState(7)
    for i, r in enumerate(rows):
        n_full = min(len(r["a"]), len(r["b"]), len(r["m"]))
        if n_full < 3 * SR:
            continue
        n = min(n_full, int(WIN_SEC * SR))
        starts = sorted({0, (n_full - n) // 2, n_full - n})
        # wrong B из другого fold
        cand = [j for j, q in enumerate(rows)
                if fold_of(q["meta"]["mix_id"]) != fold_of(
                    r["meta"]["mix_id"])
                and len(q["b"]) >= n]
        j = cand[rng.randint(0, len(cand))] if cand else i
        B_wrong = rows[j]["b"]
        bpm = float(r["meta"].get("bpm_mix") or 120.0)
        bar = 4 * 60.0 / bpm
        shift = int(round(bar / 2 * SR))
        for start in starts:
            a, b, m = crop(r, start, n, dev)
            nf = n // HOP + 1
            ga, gb, ea, eb = curves_tensor(params, nf, dev)
            with torch.no_grad():
                out = {
                    "real": m,
                    "curve": mixer(a, b, ga, gb, ea, eb),
                    "equalpower": mixer(a, b, *baseline(
                        nf, n_full // HOP + 1, start // HOP, dev)),
                }
                bw = torch.tensor(B_wrong[start:start + n],
                                  device=dev).unsqueeze(0)
                if bw.shape[1] < n:
                    bw = torch.nn.functional.pad(bw, (0, n - bw.shape[1]))
                out["wrong_b"] = mixer(a, bw, ga, gb, ea, eb)
                bs = np.roll(B_wrong, shift)[start:start + n]
                if bs.size < n:
                    bs = np.pad(bs, (0, n - bs.size))
                bst = torch.tensor(bs, device=dev).unsqueeze(0)
                out["shift"] = mixer(a, bst, ga, gb, ea, eb)
            for kind, y in out.items():
                wav = y[0].detach().cpu().numpy()
                if kind != "real":
                    wav = match_domain(wav, m[0].detach().cpu().numpy())
                mels.append(logmel(wav))
                kinds.append(kind)
                labels.append(0 if kind == "real" else 1)
                groups.append(str(r["meta"]["mix_id"]))
        if (i + 1) % 10 == 0:
            print(f"{i + 1}/{len(rows)} clips, {len(mels)} examples",
                  flush=True)
    T = max(x.shape[1] for x in mels)
    arr = np.zeros((len(mels), N_MEL, T), np.float16)
    for k, x in enumerate(mels):
        arr[k, :, :x.shape[1]] = x
    out = Path("data/critic_data.npz")
    np.savez_compressed(out, mel=arr, label=np.array(labels, np.int8),
                        kind=np.array(kinds),
                        group=np.array(groups))
    print(json.dumps({"examples": len(mels), "T": int(T),
                      "real": int((np.array(labels) == 0).sum()),
                      "fake": int((np.array(labels) == 1).sum())}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
