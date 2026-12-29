"""Точное выравнивание треков A/B внутри реального микса по хромаграммам.

Для каждого трека берём несколько 15-секундных запросов, ищем их в хромаграмме
микса (CENS) и робастно фитим линейное отображение
`mix_time = alpha + beta * track_time` (beta учитывает time-stretch).

Результат: `data/alignment_fixed.json` — для каждой траектории исправленные
`mix_time`, `a_pos_at_b`, `b_in_pos`, `overlap` и метрики качества.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

SR = 22050
HOP = 1024
QUERY_SEC = 15.0
N_QUERIES = 6
MIN_INLIERS = 3


def _chroma(y: np.ndarray) -> np.ndarray:
    import librosa

    return librosa.feature.chroma_cens(
        y=np.asarray(y, np.float32), sr=SR, hop_length=HOP)


def _xcorr(Cq: np.ndarray, Cm: np.ndarray) -> np.ndarray:
    from scipy.signal import fftconvolve

    q = Cq.shape[1]
    if q < 5 or Cm.shape[1] < q + 5:
        return np.zeros(1, np.float32)
    num = np.zeros(Cm.shape[1] - q + 1, np.float64)
    for b in range(12):
        num += fftconvolve(Cm[b], Cq[b][::-1], mode="valid")
    return (num / q).astype(np.float32)


def _query_positions(dur: float) -> list[float]:
    if dur <= QUERY_SEC * 1.2:
        return [max(0.0, (dur - QUERY_SEC) / 2)]
    pos = np.linspace(0.08, 0.80, N_QUERIES) * max(0.0, dur - QUERY_SEC)
    return [float(x) for x in pos]


class TrackMatcher:
    def __init__(self):
        self.cache: dict[str, dict] = {}

    def match(self, tid: str, path: Path, mix_chroma: np.ndarray,
              mix_dur: float) -> dict:
        if tid in self.cache:
            return self.cache[tid]
        from autodj.audio import load_mono

        y = load_mono(str(path), SR)
        C = _chroma(y)
        dur = y.size / SR
        pairs, scores = [], []
        for pos in _query_positions(dur):
            q0 = int(pos * SR / HOP)
            q1 = q0 + int(QUERY_SEC * SR / HOP)
            if q1 >= C.shape[1]:
                continue
            Cq = C[:, q0:q1]
            sc = _xcorr(Cq, mix_chroma)
            if sc.size <= 1:
                continue
            i = int(np.argmax(sc))
            mix_pos = i * HOP / SR
            pairs.append((pos, mix_pos))
            scores.append(float(sc[i]))
        out = {"pairs": pairs, "scores": scores, "dur": dur}
        self.cache[tid] = out
        return out


def _ransac(pairs: list[tuple[float, float]]):
    if len(pairs) < 2:
        return None
    from sklearn.linear_model import RANSACRegressor

    X = np.array([[p[0]] for p in pairs], np.float64)
    y = np.array([p[1] for p in pairs], np.float64)
    try:
        m = RANSACRegressor(residual_threshold=2.5, random_state=7,
                            min_samples=2).fit(X, y)
        pred = m.predict(X)
        inl = np.abs(pred - y) < 2.5
        if inl.sum() < MIN_INLIERS:
            return None
        return {"alpha": float(m.estimator_.intercept_),
                "beta": float(m.estimator_.coef_[0]),
                "inliers": int(inl.sum()), "n": len(pairs),
                "residual": float(np.median(np.abs(pred[inl] - y[inl])))}
    except Exception:
        return None


def _envelope_corr(a: np.ndarray, b: np.ndarray, lag_s: float) -> float:
    """Корреляция band-envelope при заданном сдвиге b относительно a."""

    def env(y):
        win = 2048
        hop = 512
        fr = np.lib.stride_tricks.sliding_window_view(
            np.pad(y.astype(np.float32), (0, win)), win)[::hop]
        S = np.abs(np.fft.rfft(fr * np.hanning(win), axis=1))
        f = np.fft.rfftfreq(win, 1 / 44100)
        masks = [(f < 200), (f >= 200) & (f < 2000), (f >= 2000)]
        return np.stack([np.log1p(S[:, k].mean(1)) for k in masks], 1)

    Ea, Eb = env(a), env(b)
    sh = int(round(lag_s * 44100 / 512))
    if sh >= 0:
        x, y = Ea[:len(Ea) - sh], Eb[sh:]
    else:
        x, y = Ea[-sh:], Eb[:len(Eb) + sh]
    n = min(len(x), len(y))
    if n < 20:
        return 0.0
    x, y = x[:n], y[:n]
    x = (x - x.mean(0)) / (x.std(0) + 1e-6)
    y = (y - y.mean(0)) / (y.std(0) + 1e-6)
    return float((x * y).mean())


def main() -> int:
    import argparse

    p = argparse.ArgumentParser("align_tracks_to_mix")
    p.add_argument("--trajectories", default="data/action_trajectories.jsonl")
    p.add_argument("--mixes", default="data/mixes")
    p.add_argument("--tracks", default="data/tracks")
    p.add_argument("--out", default="data/alignment_fixed.json")
    p.add_argument("--limit", type=int, default=0)
    args = p.parse_args()

    from autodj.audio import load_mono

    rows = [json.loads(l) for l in Path(args.trajectories).open(
        encoding="utf-8") if l.strip()]
    if args.limit:
        rows = rows[:args.limit]
    mixes = Path(args.mixes)
    tracks = Path(args.tracks)
    matcher = TrackMatcher()
    chroma_cache: dict[str, np.ndarray] = {}
    out = []
    ok = 0
    for i, r in enumerate(rows, 1):
        mix_id = str(r.get("mix_id"))
        ta, tb = str(r.get("track_a")), str(r.get("track_b"))
        mp = mixes / f"{mix_id}.mp3"
        pa = tracks / f"{ta}.mp3"
        pb = tracks / f"{tb}.mp3"
        if not (mp.exists() and pa.exists() and pb.exists()):
            continue
        if mix_id not in chroma_cache:
            y = load_mono(str(mp), SR)
            chroma_cache[mix_id] = _chroma(y)
        Cm = chroma_cache[mix_id]
        mix_dur = Cm.shape[1] * HOP / SR
        ma = matcher.match(ta, pa, Cm, mix_dur)
        mb = matcher.match(tb, pb, Cm, mix_dur)
        fa = _ransac(ma["pairs"])
        fb = _ransac(mb["pairs"])
        if not fa or not fb:
            print(f"{i}/{len(rows)} {mix_id} fit fail", flush=True)
            continue
        anchor_a = float(r.get("a_pos_at_b") or 0.0)
        anchor_b = float(r.get("b_in_pos") or 0.0)
        mix_anchor_a = fa["alpha"] + fa["beta"] * anchor_a
        mix_anchor_b = fb["alpha"] + fb["beta"] * anchor_b
        t0 = mix_anchor_b
        ra = 1.0 / max(1e-4, fa["beta"])
        rb = 1.0 / max(1e-4, fb["beta"])
        a_pos = anchor_a + (t0 - mix_anchor_a) * ra
        b_pos = anchor_b
        ov = min(float(r.get("overlap") or 0.0), 45.0)
        rec = {
            "mix_id": mix_id, "track_a": ta, "track_b": tb,
            "mix_time": round(t0, 3), "a_pos_at_b": round(a_pos, 3),
            "b_in_pos": round(b_pos, 3), "overlap": round(ov, 3),
            "bpm_mix": r.get("bpm_mix"), "bpm_a": r.get("bpm_a"),
            "bpm_b": r.get("bpm_b"),
            "fit_a": fa, "fit_b": fb,
            "shift_a": round(mix_anchor_a - t0, 2),
        }
        # проверка: корреляция огибающих на новых позициях
        ya = load_mono(str(pa), 44100)
        yb = load_mono(str(pb), 44100)
        mix = load_mono(str(mp), 44100)
        a = _slice_stretch(ya, a_pos, ov, ra)
        b = _slice_stretch(yb, b_pos, ov, rb)
        m = mix[int(t0 * 44100):int((t0 + ov) * 44100)]
        n = min(len(a), len(b), len(m))
        ca = _envelope_corr(a[:n], m[:n], 0.0)
        cb = _envelope_corr(b[:n], m[:n], 0.0)
        rec["corr_a"] = round(ca, 3)
        rec["corr_b"] = round(cb, 3)
        rec["ok"] = bool(ca >= 0.2 and cb >= 0.2 and fa["inliers"] >= 3
                         and fb["inliers"] >= 3)
        out.append(rec)
        if rec["ok"]:
            ok += 1
        print(f"{i}/{len(rows)} {mix_id} shift_a={rec['shift_a']:+.1f}s "
              f"corr A={ca:.2f} B={cb:.2f} inl={fa['inliers']}/"
              f"{fb['inliers']} {'OK' if rec['ok'] else 'weak'}", flush=True)
    Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=1),
                              encoding="utf-8")
    print(f"aligned {len(out)}, ok {ok} → {args.out}")
    return 0


def _slice_stretch(y: np.ndarray, start: float, length: float,
                   rate: float) -> np.ndarray:
    a = max(0, int(start * 44100))
    b = min(y.size, int((start + length * max(0.2, rate)) * 44100))
    seg = y[a:b] if b > a else np.zeros(int(length * 44100), np.float32)
    want = int(length * 44100)
    if abs(rate - 1.0) > 0.01 and seg.size:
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


if __name__ == "__main__":
    raise SystemExit(main())
