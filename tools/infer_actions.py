"""Извлечение траекторий действий из реального перехода.

Берём микс и исходные A/B, выравниваем по времени, считаем STFT и решаем
по кадрам/полосам `mix ≈ gA*A + gB*B`. Получаем кривые канальных фейдеров
и EQ — слабые, но автоматические action-метки для обучения policy.

    python tools/infer_actions.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from scipy.signal import savgol_filter, stft

from autodj.audio import load_mono

SR = 44100
N_FFT = 2048
HOP = 512
BANDS = {
    "low": (20.0, 200.0),
    "mid": (200.0, 2000.0),
    "high": (2000.0, 12000.0),
}


def _align(y: np.ndarray, start: float, length: float,
           rate: float) -> np.ndarray:
    a = max(0, int(start * SR))
    b = min(y.size, int((start + length * max(0.2, rate)) * SR))
    seg = y[a:b] if b > a else np.zeros(int(length * SR), np.float32)
    want = int(length * SR)
    if want <= 0:
        return np.zeros(0, np.float32)
    if abs(rate - 1.0) > 0.01:
        try:
            import librosa

            seg = librosa.effects.time_stretch(
                np.asarray(seg, np.float32), rate=float(rate))
        except Exception:
            from scipy.signal import resample

            seg = resample(seg, want).astype(np.float32)
    if seg.size < want:
        seg = np.pad(seg, (0, want - seg.size))
    return np.asarray(seg[:want], np.float32)


def _solve_gains(A: np.ndarray, B: np.ndarray, M: np.ndarray,
                 freqs: np.ndarray) -> tuple[dict, dict, float]:
    out_a, out_b = {}, {}
    residual = 0.0
    total = 1e-9
    for name, (lo, hi) in BANDS.items():
        mask = (freqs >= lo) & (freqs < hi)
        if not mask.any():
            out_a[name] = np.ones(M.shape[1], np.float32)
            out_b[name] = np.ones(M.shape[1], np.float32)
            continue
        a = np.abs(A[mask])
        b = np.abs(B[mask])
        m = np.abs(M[mask])
        ga = np.zeros(M.shape[1], np.float32)
        gb = np.zeros(M.shape[1], np.float32)
        for t in range(M.shape[1]):
            X = np.stack([a[:, t], b[:, t]], axis=1).astype(np.float64)
            y = m[:, t].astype(np.float64)
            xtx = X.T @ X + np.eye(2) * 1e-3
            xty = X.T @ y
            try:
                g = np.linalg.solve(xtx, xty)
            except np.linalg.LinAlgError:
                g = np.zeros(2)
            ga[t], gb[t] = max(0.0, float(g[0])), max(0.0, float(g[1]))
        if ga.size > 9:
            ga = savgol_filter(ga, 9, 2)
            gb = savgol_filter(gb, 9, 2)
        out_a[name] = np.clip(ga, 0.0, 2.0)
        out_b[name] = np.clip(gb, 0.0, 2.0)
        # остаток
        pred = (out_a[name][None, :] * a + out_b[name][None, :] * b)
        residual += float(np.mean((m - pred) ** 2))
        total += float(np.mean(m ** 2))
    conf = max(0.0, min(1.0, 1.0 - residual / total))
    return out_a, out_b, conf


def _macro(a: dict, b: dict, n: int) -> str:
    lo_a = a["low"]
    lo_b = b["low"]
    hi_a = a["high"]
    mids = max(1, n // 2)
    d_low = float(np.mean(lo_a[:mids]) - np.mean(lo_a[-mids:]))
    d_hi = float(np.mean(hi_a[:mids]) - np.mean(hi_a[-mids:]))
    rise_b = float(np.mean(lo_b[-mids:]) - np.mean(lo_b[:mids]))
    end_a = float(np.mean(lo_a[-mids:]))
    if end_a < 0.08:
        return "loop_cut" if d_low > 0.5 else "cut"
    if d_low > 0.45 and rise_b > 0.2:
        return "bass_swap"
    if d_hi > 0.45:
        return "filter_out"
    if rise_b > 0.4:
        return "filter_in"
    return "blend"


def main(argv: list[str] | None = None) -> int:
    import argparse

    p = argparse.ArgumentParser("infer_actions")
    p.add_argument("--pairs", default="data/pair_windows.npz")
    p.add_argument("--mixes", default="data/mixes")
    p.add_argument("--tracks", default="data/tracks")
    p.add_argument("--out", default="data/action_trajectories.jsonl")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--append", action="store_true",
                   help="дописывать новые, не перезаписывать существующие")
    args = p.parse_args(argv)

    z = np.load(args.pairs, allow_pickle=False)
    metas = [json.loads(x) for x in z["meta"]]
    if args.limit:
        metas = metas[:args.limit]
    mixes = Path(args.mixes)
    tracks = Path(args.tracks)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    existing = set()
    if args.append and out.exists():
        for line in out.open(encoding="utf-8"):
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
                existing.add((str(r.get("mix_id")), str(r.get("track_a")),
                              str(r.get("track_b"))))
            except json.JSONDecodeError:
                continue
    mode = "a" if args.append and out.exists() else "w"
    done = 0
    with out.open(mode, encoding="utf-8") as f:
        for i, m in enumerate(metas, 1):
            key = (str(m.get("mix_id")), str(m.get("track_a")),
                   str(m.get("track_b")))
            if key in existing:
                continue
            mix_path = mixes / f"{m['mix_id']}.mp3"
            pa = tracks / f"{m['track_a']}.mp3"
            pb = tracks / f"{m['track_b']}.mp3"
            if not (mix_path.exists() and pa.exists() and pb.exists()):
                continue
            try:
                mix = load_mono(str(mix_path), SR)
                ya = load_mono(str(pa), SR)
                yb = load_mono(str(pb), SR)
            except Exception as e:  # noqa: BLE001
                print(f"skip {m.get('mix_id')}: {e}", flush=True)
                continue
            t0 = float(m.get("mix_time") or 0.0)
            ov = float(m.get("overlap") or 0.0)
            bpm_mix = float(m.get("bpm_mix") or m.get("bpm_a") or 120.0)
            bpm_a = float(m.get("bpm_a") or bpm_mix)
            bpm_b = float(m.get("bpm_b") or bpm_mix)
            ov = min(ov, 45.0)
            if ov < 3.0 or t0 + ov > mix.size / SR:
                continue
            ra, rb = bpm_mix / max(1.0, bpm_a), bpm_mix / max(1.0, bpm_b)
            A = _align(ya, float(m.get("a_pos_at_b") or 0.0), ov, ra)
            B = _align(yb, float(m.get("b_in_pos") or 0.0), ov, rb)
            M = mix[int(t0 * SR):int((t0 + ov) * SR)]
            n = min(A.size, B.size, M.size)
            if n < SR:
                continue
            freqs, _, Zm = stft(M[:n], fs=SR, nperseg=N_FFT,
                                noverlap=N_FFT - HOP,
                                boundary=None, padded=False)
            _, _, Za = stft(A[:n], fs=SR, nperseg=N_FFT,
                            noverlap=N_FFT - HOP,
                            boundary=None, padded=False)
            _, _, Zb = stft(B[:n], fs=SR, nperseg=N_FFT,
                            noverlap=N_FFT - HOP,
                            boundary=None, padded=False)
            k = min(Zm.shape[1], Za.shape[1], Zb.shape[1])
            Zm, Za, Zb = Zm[:, :k], Za[:, :k], Zb[:, :k]
            ga, gb, conf = _solve_gains(Za, Zb, Zm, freqs)
            bar = 4 * 60.0 / max(1.0, bpm_mix)
            nbar = max(1, int(ov / bar))
            actions = []
            for j in range(nbar):
                i0 = int(j / nbar * k)
                i1 = int((j + 1) / nbar * k)
                if i1 <= i0:
                    continue
                vals_a = {b: float(np.mean(v[i0:i1])) for b, v in ga.items()}
                vals_b = {b: float(np.mean(v[i0:i1])) for b, v in gb.items()}
                ch_a = max(vals_a.values())
                ch_b = max(vals_b.values())
                actions.append({
                    "at_bar": round(j, 3),
                    "tool": "mixer.channel", "target": "A",
                    "params": {"value": round(ch_a, 4)},
                })
                actions.append({
                    "at_bar": round(j, 3),
                    "tool": "mixer.channel", "target": "B",
                    "params": {"value": round(ch_b, 4)},
                })
                for band in ("low", "mid", "high"):
                    for side, vals, ch in (("A", vals_a, ch_a),
                                           ("B", vals_b, ch_b)):
                        if ch > 1e-4:
                            db = 20 * np.log10(max(1e-4, vals[band] / ch))
                            db = float(np.clip(db, -24.0, 12.0))
                            actions.append({
                                "at_bar": round(j, 3), "tool": f"eq.{band}",
                                "target": side, "params": {"db": round(db, 2)},
                            })
            macro = _macro(ga, gb, k)
            rec = {
                **m, "macro": macro, "confidence": round(conf, 3),
                "actions": actions,
            }
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            done += 1
            print(f"{i}/{len(metas)} {m.get('mix_id')} {macro} "
                  f"conf={conf:.2f} bars={nbar}", flush=True)
    print(f"done {done} → {out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
