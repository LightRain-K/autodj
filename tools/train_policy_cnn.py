"""CNN-РїРѕР»РёС‚РёРєР°: Р»РѕРєР°Р»СЊРЅС‹Рµ mel A/B в†’ РєСЂРёРІС‹Рµ в†’ SpectralMixer в†’ СЂРµР°Р»СЊРЅС‹Р№ РјРёРєСЃ.

РўРѕС‚ Р¶Рµ self-supervised loss, РЅРѕ РІРјРµСЃС‚Рѕ MERT-СЃСЂРµРґРЅРёС… РјРѕРґРµР»СЊ РІРёРґРёС‚ Р»РѕРєР°Р»СЊРЅС‹Р№
Р·РІСѓРє РІРѕРєСЂСѓРі РїРµСЂРµС…РѕРґР°. РљРѕРЅС‚СЂРѕР»СЊ вЂ” РїРµСЂРµРјРµС€Р°РЅРЅС‹Рµ mel РґСЂСѓРіРѕРіРѕ РєР»РёРїР°.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from autodj.dj_render import SpectralMixer
from autodj.torch_env import ensure_torch
from tools.train_policy_render import (HOP, P, baseline, crop, load_cache,
                                       loss_fn_norm, pol_curves)

torch = ensure_torch()
SR = 44100
N_MEL = 64


def mel(y: np.ndarray) -> np.ndarray:
    import librosa

    S = librosa.feature.melspectrogram(
        y=y, sr=SR, n_fft=1024, hop_length=HOP, n_mels=N_MEL,
        fmin=20, fmax=16000, power=1.0)
    return np.log1p(S).astype(np.float32)


def prepare(rows):
    for r in rows:
        if "ma" not in r:
            r["ma"] = mel(r["a"])
            r["mb"] = mel(r["b"])
    return rows


def scalars(r: dict, start_frac: float, len_frac: float) -> np.ndarray:
    m = r["meta"]
    a_rms = float(np.sqrt(np.mean(r["a"] ** 2)) + 1e-6)
    b_rms = float(np.sqrt(np.mean(r["b"] ** 2)) + 1e-6)
    ba = float(m.get("bpm_a") or 120)
    bb = float(m.get("bpm_b") or 120)
    bm = float(m.get("bpm_mix") or ba)
    return np.array([
        ba / 200.0, bb / 200.0, bm / 200.0,
        abs(ba / max(1.0, bb) - 1.0),
        float(m.get("point_frac") or 0.5),
        float(m.get("entry_frac") or 0.1),
        min(1.0, float(m.get("overlap") or 0) / 30.0),
        np.log(a_rms), np.log(b_rms), start_frac, len_frac,
    ], np.float32)


class CNNPolicy(torch.nn.Module):
    def __init__(self, scal_dim: int = 11):
        super().__init__()
        self.enc = torch.nn.Sequential(
            torch.nn.Conv2d(1, 8, 3, padding=1),
            torch.nn.BatchNorm2d(8), torch.nn.ReLU(),
            torch.nn.MaxPool2d((4, 2)),
            torch.nn.Conv2d(8, 16, 3, padding=1),
            torch.nn.BatchNorm2d(16), torch.nn.ReLU(),
            torch.nn.MaxPool2d((4, 2)),
            torch.nn.Conv2d(16, 32, 3, padding=1),
            torch.nn.BatchNorm2d(32), torch.nn.ReLU(),
            torch.nn.AdaptiveAvgPool2d((1, None)),
            torch.nn.Flatten(start_dim=2),
            torch.nn.Conv1d(32, 32, 5, padding=2),
            torch.nn.ReLU(),
            torch.nn.AdaptiveAvgPool1d(1),
        )
        self.head = torch.nn.Sequential(
            torch.nn.Linear(64 + scal_dim, 128), torch.nn.GELU(),
            torch.nn.Dropout(0.25),
            torch.nn.Linear(128, 8 * P),
        )

    def forward(self, ma, mb, sc):
        fa = self.enc(ma).flatten(1)
        fb = self.enc(mb).flatten(1)
        return self.head(torch.cat([fa, fb, sc], dim=1))


def batch_crop(rows_idx, rows, dev, crop_n, train=True, starts=None):
    ma, mb, sc, sig = [], [], [], []
    nf_fix = int(crop_n // HOP) + 1
    for k, i in enumerate(rows_idx):
        r = rows[int(i)]
        n_full = min(len(r["a"]), len(r["b"]), len(r["m"]))
        n = min(crop_n, n_full)
        if starts is not None:
            start = int(starts[k])
        elif train:
            start = int(np.random.randint(0, max(1, n_full - n)))
        else:
            start = (n_full - n) // 2
        sf = start // HOP
        A = r["ma"][:, sf:sf + nf_fix]
        B = r["mb"][:, sf:sf + nf_fix]
        if A.shape[1] < nf_fix:
            A = np.pad(A, ((0, 0), (0, nf_fix - A.shape[1])))
        if B.shape[1] < nf_fix:
            B = np.pad(B, ((0, 0), (0, nf_fix - B.shape[1])))
        ma.append(A)
        mb.append(B)
        sc.append(scalars(r, start / n_full, n / n_full))
        a, b, m = crop(r, start, n, dev)
        sig.append((a, b, m, n, n_full, start))
    return (torch.tensor(np.stack(ma), device=dev).unsqueeze(1),
            torch.tensor(np.stack(mb), device=dev).unsqueeze(1),
            torch.tensor(np.stack(sc), device=dev), sig)


def eval_fold(model, rows, dev, mixer, crop_sec=8.0):
    model.eval()
    crop_n = int(crop_sec * SR)
    idx, starts = [], []
    for i, r in enumerate(rows):
        n_full = min(len(r["a"]), len(r["b"]), len(r["m"]))
        n = min(crop_n, n_full)
        for st in (0, (n_full - n) // 2, n_full - n):
            idx.append(i)
            starts.append(st)
    with torch.no_grad():
        ma, mb, sc, sig = batch_crop(idx, rows, dev, crop_n,
                                     train=False, starts=starts)
        mshift = ma.roll(1, 0)
        bshift = mb.roll(1, 0)
        out = {}
        for tag, (X, Y) in (("learned", (ma, mb)),
                            ("shuffled", (mshift, bshift))):
            raw = model(X, Y, sc)
            losses = []
            for j, (a, b, m, n, _, _) in enumerate(sig):
                ga, gb, ea, eb = pol_curves(raw[j], n // HOP + 1)
                losses.append(float(loss_fn_norm(
                    mixer(a, b, ga, gb, ea, eb), m, dev)))
            out[tag] = float(np.mean(losses))
        base = []
        for (a, b, m, n, n_full, start) in sig:
            nf = n // HOP + 1
            bga, bgb, bea, beb = baseline(nf, n_full // HOP + 1,
                                          start // HOP, dev)
            base.append(float(loss_fn_norm(
                mixer(a, b, bga, bgb, bea, beb), m, dev)))
        out["baseline"] = float(np.mean(base))
    return out


def main() -> int:
    import argparse

    p = argparse.ArgumentParser("train_policy_cnn")
    p.add_argument("--folds", type=int, default=3)
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--steps", type=int, default=30)
    p.add_argument("--batch", type=int, default=3)
    p.add_argument("--crop", type=float, default=6.0)
    p.add_argument("--out", default="data/policy_cnn_metrics.json")
    p.add_argument("--quality", default="data/clip_quality.json")
    p.add_argument("--mode", default="all",
                   choices=("all", "keep", "weight"),
                   help="keep — учить только на чистых клипах; "
                        "weight — взвешивать лосс по confidence/качеству")
    args = p.parse_args()

    rows = prepare(load_cache())
    qpath = Path(args.quality)
    if qpath.exists():
        q = json.loads(qpath.read_text(encoding="utf-8"))
        for r in rows:
            meta = r["meta"]
            key = (f"{meta.get('mix_id')}|{meta.get('track_a')}|"
                   f"{meta.get('track_b')}")
            d = q.get(key) or {}
            r["keep"] = bool(d.get("keep"))
            r["w"] = float(d.get("weight") or 1.0)
        kept = sum(1 for r in rows if r.get("keep"))
        print(f"quality: keep={kept}/{len(rows)} mode={args.mode}")
    print(f"clips={len(rows)}")
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mixer = SpectralMixer(sr=SR).to(dev)
    mixes = sorted({str(r["meta"].get("mix_id")) for r in rows})
    fold_of = {m: i % args.folds for i, m in enumerate(mixes)}
    res = []
    crop_n = int(args.crop * SR)
    for k in range(args.folds):
        tr = [r for r in rows if fold_of[str(r["meta"].get("mix_id"))] != k]
        if args.mode == "keep":
            tr = [r for r in tr if r.get("keep")]
        va = [r for r in rows if fold_of[str(r["meta"].get("mix_id"))] == k]
        if not tr or not va:
            continue
        model = CNNPolicy().to(dev)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3,
                                weight_decay=1e-2)
        for ep in range(args.epochs):
            model.train()
            last = 0.0
            for _ in range(args.steps):
                idx = np.random.randint(0, len(tr), size=args.batch)
                ma, mb, sc, sig = batch_crop(idx, tr, dev, crop_n)
                ws = ([float(tr[int(i)].get("w", 1.0)) for i in idx]
                      if args.mode == "weight" else None)
                raw = model(ma, mb, sc)
                opt.zero_grad()
                L = 0.0
                for j, (a, b, m, n, _, _) in enumerate(sig):
                    ga, gb, ea, eb = pol_curves(raw[j], n // HOP + 1)
                    w = ws[j] if ws is not None else 1.0
                    L = L + w * loss_fn_norm(
                        mixer(a, b, ga, gb, ea, eb), m, dev)
                L = L / len(sig)
                L.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                opt.step()
                last = float(L)
            print(f"fold {k} ep {ep + 1}/{args.epochs} loss={last:.4f}",
                  flush=True)
        m = eval_fold(model, va, dev, mixer, crop_sec=args.crop)
        m["fold"] = k
        m["gain_pct"] = round(100 * (1 - m["learned"] /
                                     max(1e-6, m["baseline"])), 1)
        res.append(m)
        print(m, flush=True)
    out = {"folds": res,
           "mode": args.mode,
           "learned": round(float(np.mean([r["learned"] for r in res])), 4),
           "baseline": round(float(np.mean([r["baseline"] for r in res])), 4),
           "shuffled": round(float(np.mean([r["shuffled"] for r in res])), 4),
           "gain_pct": round(float(np.mean([r["gain_pct"] for r in res])), 1)}
    print(json.dumps(out, indent=1))
    Path(args.out).write_text(json.dumps(out, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
