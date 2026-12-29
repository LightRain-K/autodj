"""Чистка `data/transition_cache`: дубликаты, сдвиги A/B, фильтр качества.

Проблемы кэша (см. разбор 18.12.2026):
  * 296 файлов, но только 275 уникальных переходов (21 дубликат);
  * A/B местами сдвинуты относительно микса M на 0.1–1 с (таймкоды из
    треклистов + time-stretch): при плохом выравнивании псевдо-метки кривых
    шумные, и ML учит «среднюю кривую» вместо контента.

Метрика выравнивания: огибающие 3 полос (20–200, 200–2000, 2000–12000 Гц),
кадр 1024 сэмпла (23.2 мс); объяснённая доля энергии M глобальными
неотрицательными гейнами gA·A + gB·B по каждой полосе. Ищем сдвиги da, db
в кадрах (±2 с), максимизируя explained. Выход — `data/transition_cache_clean.json`:

  {"clips": [{"file", "orig_idx", "mix_id", "track_a", "track_b", "overlap",
              "exp0", "exp", "shift_a", "shift_b", "keep"}], ...}

Сдвиг применяется к эмпирическим массивам так:
  i0 = max(0, -da, -db); i1 = min(Tm, Ta - da, Tb - db)
  m_trim = m[i0:i1]; a_trim = a[i0+da:i1+da]; b_trim = b[i0+db:i1+db]
в кадрах по hop_samples (по умолчанию 1024 сэмпла при 44.1 кГц).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

SR = 44100
HOP = 1024
N_FFT = 2048
BANDS = ((20.0, 200.0), (200.0, 2000.0), (2000.0, 12000.0))


def band_env(y: np.ndarray, hop: int = HOP) -> np.ndarray:
    y = np.asarray(y, np.float32)
    if y.ndim > 1:
        y = y.mean(axis=1)
    n = max(0, (len(y) - N_FFT) // hop + 1)
    if n <= 0:
        return np.zeros((0, len(BANDS)), np.float32)
    frames = np.lib.stride_tricks.sliding_window_view(
        np.pad(y, (0, N_FFT)), N_FFT)[::hop][:n]
    win = np.hanning(N_FFT).astype(np.float32)
    S = np.abs(np.fft.rfft(frames * win, axis=1))
    freqs = np.fft.rfftfreq(N_FFT, 1.0 / SR)
    return np.stack([
        S[:, (freqs >= lo) & (freqs < hi)].mean(axis=1)
        for lo, hi in BANDS
    ], 1).astype(np.float32)


def _sm(x: np.ndarray, k: int = 3) -> np.ndarray:
    if x.shape[0] < k + 1:
        return x
    ker = np.ones(k, np.float32) / k
    return np.apply_along_axis(lambda v: np.convolve(v, ker, mode="same"),
                               0, x).astype(np.float32)


def explained(ea: np.ndarray, eb: np.ndarray, em: np.ndarray,
              da: int = 0, db: int = 0, margin: int = 0) -> float:
    """Объяснённая доля энергии M на ядре [margin, T-margin].

    Ядро одинаковое при всех сдвигах |da|,|db| <= margin, чтобы сдвиг не
    «выигрывал» простым усечением окна сравнения.
    """
    Ta, Tb, Tm = len(ea), len(eb), len(em)
    i0 = margin + max(0, -da, -db)
    i1 = min(Tm - margin, Ta - da, Tb - db)
    if i1 - i0 < 30:
        return 0.0
    a = ea[i0 + da:i1 + da]
    b = eb[i0 + db:i1 + db]
    m = em[i0:i1]
    tot_exp, wsum = 0.0, 0.0
    for bi in range(len(BANDS)):
        xa, xb, y = a[:, bi], b[:, bi], m[:, bi]
        A2 = float(xa @ xa) + 1e-9
        B2 = float(xb @ xb) + 1e-9
        AB = float(xa @ xb)
        Ay = float(xa @ y)
        By = float(xb @ y)
        det = A2 * B2 - AB * AB
        if det > 1e-6 * A2 * B2:
            ga = (Ay * B2 - By * AB) / det
            gb = (By * A2 - Ay * AB) / det
        else:
            ga, gb = max(0.0, Ay / A2), 0.0
        ga = min(3.0, max(0.0, ga))
        gb = min(3.0, max(0.0, gb))
        res = float(np.sum((y - ga * xa - gb * xb) ** 2))
        tot = float(y @ y) + 1e-9
        e = 1.0 - res / tot
        tot_exp += e * tot
        wsum += tot
    return float(tot_exp / max(1e-9, wsum))


def best_shifts(ea: np.ndarray, eb: np.ndarray, em: np.ndarray,
                max_shift: int = 65) -> tuple[float, int, int]:
    """Координатный поиск da, db (шаг 4 кадра, затем 1) в ±max_shift.

    Все оценки explained — на общем ядре margin=max_shift.
    """
    margin = max_shift
    da, db = 0, 0
    e_best = explained(ea, eb, em, 0, 0, margin)
    # coarse: da
    for d in range(-max_shift, max_shift + 1, 4):
        e = explained(ea, eb, em, d, db, margin)
        if e > e_best:
            e_best, da = e, d
    # coarse: db
    for d in range(-max_shift, max_shift + 1, 4):
        e = explained(ea, eb, em, da, d, margin)
        if e > e_best:
            e_best, db = e, d
    # refine alternate
    for _ in range(3):
        for d in range(da - 4, da + 5):
            if abs(d) <= max_shift:
                e = explained(ea, eb, em, d, db, margin)
                if e > e_best:
                    e_best, da = e, d
        for d in range(db - 4, db + 5):
            if abs(d) <= max_shift:
                e = explained(ea, eb, em, da, d, margin)
                if e > e_best:
                    e_best, db = e, d
    return e_best, da, db


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser("clean_transition_cache")
    p.add_argument("--cache", default="data/transition_cache")
    p.add_argument("--out", default="data/transition_cache_clean.json")
    p.add_argument("--min-exp", type=float, default=0.60)
    p.add_argument("--test", type=int, default=0)
    args = p.parse_args(argv)

    files = sorted(Path(args.cache).glob("*.npz"))
    if args.test:
        files = files[:args.test]
    seen_hash: set[str] = set()
    seen_key: set[tuple] = set()
    clips = []
    for idx, fp in enumerate(files):
        z = np.load(fp, allow_pickle=False)
        meta = json.loads(str(z["meta"]))
        m2s = np.ascontiguousarray(z["m"][: SR * 2])
        mh = hashlib.md5(m2s.tobytes()).hexdigest()
        key = (str(meta.get("mix_id")), str(meta.get("track_a")),
               str(meta.get("track_b")))
        if mh in seen_hash or key in seen_key:
            clips.append({"file": fp.name, "orig_idx": idx,
                          "mix_id": key[0], "track_a": key[1],
                          "track_b": key[2],
                          "overlap": float(meta.get("overlap") or 0.0),
                          "dup": True, "keep": False, "exp0": 0.0, "exp": 0.0,
                          "shift_a": 0, "shift_b": 0})
            continue
        seen_hash.add(mh)
        seen_key.add(key)
        ea = _sm(band_env(z["a"]))
        eb = _sm(band_env(z["b"]))
        em = _sm(band_env(z["m"]))
        max_shift = 65  # ±1.5 с
        e0 = explained(ea, eb, em, 0, 0, max_shift)
        e_best, da, db = best_shifts(ea, eb, em, max_shift)
        if e_best < e0 + 0.02:  # сдвиг не даёт значимого улучшения
            da = db = 0
            e_best = e0
        keep = bool(e_best >= args.min_exp)
        clips.append({
            "file": fp.name, "orig_idx": idx,
            "mix_id": key[0], "track_a": key[1], "track_b": key[2],
            "overlap": float(meta.get("overlap") or 0.0),
            "dup": False, "exp0": round(float(e0), 4),
            "exp": round(float(e_best), 4),
            "shift_a": int(da), "shift_b": int(db), "keep": keep,
        })
        if idx % 25 == 0:
            print(f"{idx}/{len(files)} {fp.name} exp {e0:.3f}->{e_best:.3f} "
                  f"shift=({da},{db})", flush=True)

    uniq = [c for c in clips if not c["dup"]]
    kept = [c for c in uniq if c["keep"]]
    shifted = [c for c in uniq if c["shift_a"] or c["shift_b"]]
    exps = np.array([c["exp"] for c in uniq])
    print(f"files={len(clips)} unique={len(uniq)} shifted={len(shifted)} "
          f"keep(exp>={args.min_exp})={len(kept)}", flush=True)
    print("explained after cleaning quantiles:",
          {q: round(float(np.quantile(exps, q)), 3)
           for q in (0.05, 0.1, 0.25, 0.5, 0.75, 0.9)}, flush=True)
    out = {
        "cache_dir": str(args.cache), "hop_samples": HOP, "sr": SR,
        "min_exp": float(args.min_exp),
        "n_files": len(clips), "n_unique": len(uniq),
        "n_shifted": len(shifted), "n_keep": len(kept),
        "explained_quantiles": {str(q): round(float(np.quantile(exps, q)), 4)
                                for q in (0.05, 0.1, 0.25, 0.5, 0.75, 0.9)},
        "clips": clips,
    }
    Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=1),
                              encoding="utf-8")
    print(f"saved {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
