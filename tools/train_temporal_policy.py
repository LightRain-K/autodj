"""Temporal content-conditioned transition policy на очищенном кэше.

В отличие от прежних попыток:
  * клипы из `data/transition_cache_clean.json` — без дубликатов, со сдвигами
    A/B (метрика explained = 0.92 медиана), с фильтром exp >= min_exp;
  * вход — время-сохраняющие mel-спектрограммы A и B (64×T→64 шагов) +
    метаданные окна, а НЕ усреднённый по времени эмбеддинг;
  * выход — 12 контрольных точек кривых gain/EQ на всё окно;
  * loss — self-supervised рендер `SpectralMixer` против реального микса M,
    без псевдо-меток действий;
  * честный контроль content-conditioning: `shuffled` берёт контент A/B
    только из ДРУГОГО микса (в старой eval-функции 2/3 сдвигов брали тот же
    клип, что скрывало эффект контента);
  * CV GroupKFold(5) по mix_id; в каждом фолде — отчёт learned / shuffled /
    zero-content / equal-power.

    python tools/train_temporal_policy.py --epochs 12 --steps 30
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from autodj.dj_render import SpectralMixer  # noqa: E402
from autodj.torch_env import ensure_torch  # noqa: E402
from tools.train_policy_render import P, baseline, loss_fn_norm, pol_curves  # noqa: E402

SR = 44100
HOP = 1024          # кадр сдвигов в clean-манифесте / band_env
MEL_HOP = 11025     # 0.25 с
N_MELS = 64
T_FIX = 64          # временных шагов после resize
CROP_SEC = 8.0
MAX_EXP_DEFAULT = 0.0


# ------------------------------------------------------------------ данные
def _log_mel(y: np.ndarray, torch) -> np.ndarray:
    import librosa

    S = librosa.feature.melspectrogram(
        y=np.asarray(y, np.float32), sr=SR, n_fft=2048, hop_length=MEL_HOP,
        n_mels=N_MELS, fmin=20.0, fmax=16000.0, power=2.0)
    db = librosa.power_to_db(S, ref=np.max, top_db=80.0)
    return ((db + 80.0) / 80.0).astype(np.float32)  # (64, T)


def load_clean_clips(manifest: str | Path, min_exp: float = 0.6,
                     cache_dir: str | Path | None = None):
    torch = ensure_torch()
    d = json.loads(Path(manifest).read_text(encoding="utf-8"))
    base = Path(cache_dir or d.get("cache_dir") or "data/transition_cache")
    clips = []
    for c in d["clips"]:
        if c.get("dup") or not c.get("keep"):
            continue
        if float(c.get("exp") or 0.0) < min_exp:
            continue
        fp = base / c["file"]
        if not fp.exists():
            continue
        z = np.load(str(fp), allow_pickle=False)
        try:
            meta = json.loads(str(z["meta"]))
        except Exception:
            meta = {}
        a = z["a"].astype(np.float32)
        b = z["b"].astype(np.float32)
        m = z["m"].astype(np.float32)
        T = min(len(a), len(b), len(m))
        a, b, m = a[:T], b[:T], m[:T]
        da = int(c.get("shift_a") or 0)
        db = int(c.get("shift_b") or 0)
        Tf = T // HOP
        i0 = max(0, -da, -db)
        i1 = min(Tf, Tf - da, Tf - db)
        n = (i1 - i0) * HOP
        if n < int(5.0 * SR):
            continue
        a = a[i0 * HOP + da * HOP: i0 * HOP + da * HOP + n]
        b = b[i0 * HOP + db * HOP: i0 * HOP + db * HOP + n]
        m = m[i0 * HOP: i0 * HOP + n]
        if min(len(a), len(b), len(m)) < n:
            continue
        # mel для входа политики; аудио — float16 в памяти (экономия RAM)
        mel_a = _log_mel(a, torch)
        mel_b = _log_mel(b, torch)
        clips.append({
            "file": c["file"], "mix_id": str(c.get("mix_id") or meta.get("mix_id") or ""),
            "track_a": str(c.get("track_a") or ""), "track_b": str(c.get("track_b") or ""),
            "exp": float(c.get("exp") or 0.0), "n": int(n),
            "a": a.astype(np.float16), "b": b.astype(np.float16),
            "m": m.astype(np.float16),
            "mel_a": mel_a, "mel_b": mel_b,
            "bpm_mix": float(meta.get("bpm_mix") or 120.0),
            "bpm_a": float(meta.get("bpm_a") or meta.get("bpm_mix") or 120.0),
            "bpm_b": float(meta.get("bpm_b") or meta.get("bpm_mix") or 120.0),
            "overlap": float(meta.get("overlap") or n / SR),
        })
    return clips


def _crop_mel(mel: np.ndarray, s: int, n: int, torch):
    """Срез mel-матрицы (64, T_mel) под аудио-окно [s, s+n] → (64, T_FIX)."""
    a = max(0, int(round(s / MEL_HOP)))
    b = min(mel.shape[1], int(round((s + n) / MEL_HOP)) + 1)
    seg = mel[:, a:b]
    if seg.shape[1] < 2:
        seg = np.pad(mel, ((0, 0), (0, 2 - seg.shape[1])), mode="edge")[:, :2]
    x = torch.tensor(seg, dtype=torch.float32).unsqueeze(0).unsqueeze(0)
    x = torch.nn.functional.interpolate(x, size=(N_MELS, T_FIX),
                                        mode="bilinear", align_corners=False)
    return x[0]  # (1, 64, T_FIX)


def _scalars(clip: dict, s: int, n: int, torch) -> np.ndarray:
    dur = max(1.0, clip["n"] / SR)
    bm = max(1.0, clip["bpm_mix"])
    ba = max(1.0, clip["bpm_a"])
    bb = max(1.0, clip["bpm_b"])
    return np.array([
        bm / 200.0, ba / 200.0, bb / 200.0,
        abs(math.log2(bm / ba)), abs(math.log2(bm / bb)),
        clip["overlap"] / 30.0, s / max(1, clip["n"]),
        n / max(1, clip["n"]), dur / 30.0,
    ], np.float32)


# ------------------------------------------------------------------ модель
def build_model(torch, scal_dim: int = 9):
    nn = torch.nn
    F = torch.nn.functional

    class Branch(nn.Module):
        def __init__(self):
            super().__init__()
            self.net = nn.Sequential(
                nn.Conv2d(1, 16, 3, padding=1), nn.BatchNorm2d(16), nn.GELU(),
                nn.MaxPool2d((2, 1)),
                nn.Conv2d(16, 32, 3, padding=1), nn.BatchNorm2d(32), nn.GELU(),
                nn.MaxPool2d((2, 1)),
                nn.Conv2d(32, 32, 3, padding=1), nn.BatchNorm2d(32), nn.GELU(),
                nn.MaxPool2d((2, 1)),
            )

        def forward(self, x):  # (B,1,64,T)
            h = self.net(x).mean(2)  # (B,32,T)
            return h.permute(0, 2, 1)  # (B,T,32)

    class TemporalPolicy(nn.Module):
        def __init__(self):
            super().__init__()
            self.branch = Branch()
            self.proj = nn.Sequential(
                nn.Linear(64 + scal_dim, 128), nn.LayerNorm(128), nn.GELU())
            self.tcn = nn.Sequential(
                nn.Conv1d(128, 128, 5, padding=2, dilation=1),
                nn.BatchNorm1d(128), nn.GELU(),
                nn.Conv1d(128, 128, 5, padding=4, dilation=2),
                nn.BatchNorm1d(128), nn.GELU(),
                nn.Conv1d(128, 128, 5, padding=8, dilation=4),
                nn.BatchNorm1d(128), nn.GELU(),
            )
            self.head = nn.Conv1d(128, 8 * P, 1)

        def forward(self, ma, mb, sc):
            # ma, mb: (B,1,64,T), sc: (B,S)
            ha, hb = self.branch(ma), self.branch(mb)  # (B,T,32)
            T = ha.shape[1]
            s = sc.unsqueeze(1).expand(-1, T, -1)
            z = self.proj(torch.cat([ha, hb, s], dim=-1))  # (B,T,128)
            z = self.tcn(z.transpose(1, 2))  # (B,128,T)
            out = self.head(z)  # (B,8P,T)
            out = F.adaptive_avg_pool1d(out, P)  # (B,8P,P)
            out = out.view(out.shape[0], 8, P, P)
            out = out.diagonal(dim1=2, dim2=3)  # (B,8,P)
            return out.reshape(out.shape[0], 8 * P)

    return TemporalPolicy()


# ------------------------------------------------------------------ batch
def make_item(clip: dict, s: int, n: int, torch):
    a = torch.tensor(clip["a"][s:s + n], dtype=torch.float32)
    b = torch.tensor(clip["b"][s:s + n], dtype=torch.float32)
    m = torch.tensor(clip["m"][s:s + n], dtype=torch.float32)
    ma = _crop_mel(clip["mel_a"], s, n, torch)
    mb = _crop_mel(clip["mel_b"], s, n, torch)
    sc = torch.tensor(_scalars(clip, s, n, torch))
    return {"a": a, "b": b, "m": m, "ma": ma, "mb": mb, "sc": sc, "n": n}


def window_for(clip: dict, pos: str, crop_n: int):
    n_full = clip["n"]
    n = min(crop_n, n_full)
    if n <= 0:
        return 0, 0
    if pos == "start":
        s = 0
    elif pos == "mid":
        s = max(0, (n_full - n) // 2)
    elif pos == "end":
        s = max(0, n_full - n)
    else:
        s = np.random.randint(0, max(1, n_full - n + 1))
    return int(s), int(n)


def eval_fold(model, val_clips, mixer, dev, torch, crop_n: int,
              exclude_mix: bool = True):
    model.eval()
    items = []
    for clip in val_clips:
        for pos in ("start", "mid", "end"):
            s, n = window_for(clip, pos, crop_n)
            if n < int(3.0 * SR):
                continue
            items.append((clip, s, n))
    if not items:
        return {}
    # доноры контента: другой микс
    donors = []
    for i, (clip, s, n) in enumerate(items):
        donor = None
        for k in range(1, len(items)):
            c2, s2, n2 = items[(i + k) % len(items)]
            if c2["mix_id"] != clip["mix_id"]:
                donor = (c2, s2, n2)
                break
        donors.append(donor or (clip, s, n))
    res = {"learned": [], "shuffled": [], "zero": [], "baseline": []}
    with torch.no_grad():
        for (clip, s, n), (dclip, ds, dn) in zip(items, donors):
            real = make_item(clip, s, n, torch)
            a = real["a"].to(dev).unsqueeze(0)
            b = real["b"].to(dev).unsqueeze(0)
            m = real["m"].to(dev).unsqueeze(0)
            sc = real["sc"].to(dev).unsqueeze(0)
            ma = real["ma"].to(dev).unsqueeze(0)
            mb = real["mb"].to(dev).unsqueeze(0)
            nf = n // 512 + 1
            # настоящее содержимое
            raw = model(ma, mb, sc)
            ga, gb, ea, eb = pol_curves(raw[0], nf)
            res["learned"].append(float(loss_fn_norm(
                mixer(a, b, ga, gb, ea, eb), m, dev)))
            # чужой контент (мел A/B из другого микса), метаданные окна — цели
            n2 = min(dn, dclip["n"])
            s2 = min(ds, max(0, dclip["n"] - n2))
            d_real = make_item(dclip, s2, n2, torch)
            da_ = d_real["ma"].to(dev).unsqueeze(0)
            db_ = d_real["mb"].to(dev).unsqueeze(0)
            raw_s = model(da_, db_, sc)
            ga, gb, ea, eb = pol_curves(raw_s[0], nf)
            res["shuffled"].append(float(loss_fn_norm(
                mixer(a, b, ga, gb, ea, eb), m, dev)))
            # нулевой контент
            zeros = torch.zeros_like(ma)
            raw_z = model(zeros, zeros, sc)
            ga, gb, ea, eb = pol_curves(raw_z[0], nf)
            res["zero"].append(float(loss_fn_norm(
                mixer(a, b, ga, gb, ea, eb), m, dev)))
            # equal-power baseline (по длине окна)
            bga, bgb, bea, beb = baseline(nf, nf, 0, dev)
            res["baseline"].append(float(loss_fn_norm(
                mixer(a, b, bga, bgb, bea, beb), m, dev)))
    out = {k: round(float(np.mean(v)), 4) for k, v in res.items()}
    out["gain_vs_base_pct"] = round(
        100.0 * (1.0 - out["learned"] / max(1e-9, out["baseline"])), 2)
    out["gap_vs_shuffled_pct"] = round(
        100.0 * (1.0 - out["learned"] / max(1e-9, out["shuffled"])), 3)
    out["gap_vs_zero_pct"] = round(
        100.0 * (1.0 - out["learned"] / max(1e-9, out["zero"])), 3)
    out["n_items"] = len(items)
    return out


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser("train_temporal_policy")
    p.add_argument("--manifest", default="data/transition_cache_clean.json")
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--epochs", type=int, default=12)
    p.add_argument("--steps", type=int, default=30)
    p.add_argument("--batch", type=int, default=2)
    p.add_argument("--crop", type=float, default=CROP_SEC)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--tv", type=float, default=0.002)
    p.add_argument("--min-exp", type=float, default=0.6)
    p.add_argument("--limit-folds", type=int, default=0)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--out", default="data/temporal_policy_metrics.json")
    args = p.parse_args(argv)

    torch = ensure_torch()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t0 = time.time()
    clips = load_clean_clips(args.manifest, min_exp=args.min_exp)
    print(f"loaded {len(clips)} clips, mixes={len({c['mix_id'] for c in clips})} "
          f"({time.time() - t0:.0f}s) dev={dev}", flush=True)
    if len(clips) < 20:
        raise SystemExit("мало клипов")
    crop_n = int(args.crop * SR)
    mixer = SpectralMixer(sr=SR).to(dev)
    mixes = sorted({c["mix_id"] for c in clips})
    fold_of = {m: i % args.folds for i, m in enumerate(mixes)}
    res = []
    folds = range(args.folds)
    if args.limit_folds:
        folds = list(range(args.limit_folds))
    for k in folds:
        tr = [c for c in clips if fold_of[c["mix_id"]] != k]
        va = [c for c in clips if fold_of[c["mix_id"]] == k]
        if len(tr) < 10 or not va:
            continue
        model = build_model(torch).to(dev)
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr,
                                weight_decay=1e-2)
        tf = time.time()
        for ep in range(args.epochs):
            model.train()
            run = 0.0
            for st in range(args.steps):
                batch = [tr[int(np.random.randint(0, len(tr)))]
                         for _ in range(args.batch)]
                items = []
                for clip in batch:
                    s, n = window_for(clip, "rand", crop_n)
                    if n < int(3.0 * SR):
                        continue
                    items.append(make_item(clip, s, n, torch))
                if not items:
                    continue
                opt.zero_grad()
                L = 0.0
                for it in items:
                    a = it["a"].to(dev).unsqueeze(0)
                    b = it["b"].to(dev).unsqueeze(0)
                    m = it["m"].to(dev).unsqueeze(0)
                    sc = it["sc"].to(dev).unsqueeze(0)
                    ma = it["ma"].to(dev).unsqueeze(0)
                    mb = it["mb"].to(dev).unsqueeze(0)
                    raw = model(ma, mb, sc)
                    nf = it["n"] // 512 + 1
                    ga, gb, ea, eb = pol_curves(raw[0], nf)
                    out = mixer(a, b, ga, gb, ea, eb)
                    l = loss_fn_norm(out, m, dev)
                    if args.tv > 0:
                        rr = raw[0].reshape(8, P)
                        l = l + args.tv * (rr[:, 1:] - rr[:, :-1]).pow(2).mean()
                    L = L + l
                L = L / len(items)
                L.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                opt.step()
                run += float(L)
            if (ep + 1) % 4 == 0 or ep == 0:
                print(f"  fold {k} ep {ep + 1}/{args.epochs} "
                      f"loss={run / max(1, args.steps):.4f} "
                      f"({time.time() - tf:.0f}s)", flush=True)
        m = eval_fold(model, va, mixer, dev, torch, crop_n)
        m["fold"] = k
        m["n_train"] = len(tr)
        m["n_val"] = len(va)
        res.append(m)
        print(f"fold {k}: {json.dumps(m, ensure_ascii=False)}", flush=True)

    def _mean(key):
        vals = [r[key] for r in res if key in r]
        return round(float(np.mean(vals)), 4) if vals else None

    out = {
        "folds": res,
        "learned": _mean("learned"), "shuffled": _mean("shuffled"),
        "zero": _mean("zero"), "baseline": _mean("baseline"),
        "gain_vs_base_pct": _mean("gain_vs_base_pct"),
        "gap_vs_shuffled_pct": _mean("gap_vs_shuffled_pct"),
        "gap_vs_zero_pct": _mean("gap_vs_zero_pct"),
        "crop_sec": args.crop, "epochs": args.epochs, "steps": args.steps,
        "batch": args.batch, "min_exp": args.min_exp,
        "n_clips": len(clips), "n_mixes": len(mixes),
    }
    print(json.dumps({k: v for k, v in out.items() if k != "folds"},
                     ensure_ascii=False, indent=1), flush=True)
    Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=1),
                              encoding="utf-8")
    print("saved", args.out, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
