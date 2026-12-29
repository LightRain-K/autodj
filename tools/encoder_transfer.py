"""C8: перенос замороженных энкодеров v1/v3 на политику сведения.

1. Считает эмбеддинги A/B для 257 клипов `data/transition_cache` (v1 и v3).
2. Учит маленькую политику (MLP) поверх эмбеддингов предсказывать кривые
   (12 точек gain/EQ), рендерит SpectralMixer'ом и сравнивает LOMO по миксам:
   learned vs shuffled vs equal-power.
3. Pair-compatibility: косинус эмбеддингов реальных пар (332 Raveform)
   против случайных пар — AUC.

    python tools/encoder_transfer.py --pairs 0
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from autodj.torch_env import ensure_torch  # noqa: E402
from tools.train_policy_render import (  # noqa: E402
    P, baseline, crop, loss_fn_norm, pol_curves,
)

SR_AUDIO = 44100
MEL_SR = 22050
PATCH_T = PATCH_F = 16
N_FREQ = 5
CROP = 336
N_TOK = 105
PATCH_DIM = 256


def mel_from_audio(torch, y: np.ndarray) -> np.ndarray:
    import librosa

    if y.ndim > 1:
        y = y.mean(axis=1)
    if SR_AUDIO != MEL_SR:
        y = librosa.resample(y.astype(np.float32), orig_sr=SR_AUDIO,
                             target_sr=MEL_SR)
    S = librosa.feature.melspectrogram(
        y=y, sr=MEL_SR, n_fft=1024, hop_length=256, n_mels=80,
        fmin=20.0, fmax=11000.0, power=2.0)
    db = librosa.power_to_db(S, ref=np.max, top_db=80.0)
    x = ((db + 80.0) / 80.0).astype(np.float32).T  # (T,80)
    return x


def window_patches(x: np.ndarray, start: int) -> np.ndarray:
    seg = x[start:start + CROP]
    if seg.shape[0] < CROP:
        seg = np.pad(seg, ((0, CROP - seg.shape[0]), (0, 0)))
    p = seg.reshape(CROP // PATCH_T, PATCH_T, N_FREQ, PATCH_F)
    return p.transpose(0, 2, 1, 3).reshape(N_TOK, PATCH_DIM)


def make_encoder(torch, ckpt: str, dev):
    import torch.nn as nn

    st = torch.load(ckpt, map_location=dev, weights_only=False)
    a = st.get("args") or {}
    d, layers = int(a.get("d", 512)), int(a.get("layers", 10))
    heads, dropout = int(a.get("heads", 8)), float(a.get("dropout", 0.05))

    class MelViT(nn.Module):
        def __init__(self):
            super().__init__()
            self.patch = nn.Linear(PATCH_DIM, d)
            self.pos = nn.Parameter(torch.randn(1, N_TOK, d) * 0.02)
            self.cls = nn.Parameter(torch.randn(1, 1, d) * 0.02)
            self.mask = nn.Parameter(torch.randn(1, 1, d) * 0.02)
            layer = nn.TransformerEncoderLayer(
                d, heads, d * 4, dropout=dropout, activation="gelu",
                batch_first=True, norm_first=True)
            self.enc = nn.TransformerEncoder(layer, layers)
            self.norm = nn.LayerNorm(d)
            self.head = nn.Linear(d, PATCH_DIM)

        @torch.no_grad()
        def embed(self, x):
            tok = self.patch(x) + self.pos
            cls = self.cls.expand(x.shape[0], 1, self.cls.shape[-1])
            h = self.norm(self.enc(torch.cat([cls, tok], 1)))
            return h[:, 0], h[:, 1:]

    mod = MelViT().to(dev)
    mod.load_state_dict(st["model"], strict=False)
    mod.eval()
    return mod, d


def embed_mel(torch, encoder, x: np.ndarray, dev, n_win: int = 2):
    """Усреднённый CLS+mean-token эмбеддинг по n_win окнам 4 с."""
    n = max(CROP, x.shape[0])
    starts = [0] if x.shape[0] <= CROP else list(
        np.linspace(0, x.shape[0] - CROP, n_win).astype(int))
    mats = [window_patches(x, int(s)) for s in starts]
    out = []
    for i in range(0, len(mats), 16):
        xt = torch.tensor(np.stack(mats[i:i + 16]), device=dev,
                          dtype=torch.float32)
        cls, tok = encoder.embed(xt)
        e = torch.cat([cls.float(), tok.float().mean(1)], -1)
        out.append(e.cpu().numpy())
    return np.concatenate(out, 0).mean(0)


def main() -> int:
    p = argparse.ArgumentParser("encoder_transfer")
    p.add_argument("--pairs", type=int, default=0)
    p.add_argument("--folds", type=int, default=3)
    p.add_argument("--epochs", type=int, default=12)
    p.add_argument("--steps", type=int, default=30)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--crop", type=float, default=6.0)
    p.add_argument("--only", default="")
    args = p.parse_args()
    torch = ensure_torch()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    mpath = Path("data/enc_clip_emb.npz")
    if mpath.exists():
        z = np.load(str(mpath), allow_pickle=False)
        rows = json.loads(str(z["meta"]))
        emb = {k: z[k].astype(np.float32) for k in z.files
               if k in ("v1", "v3", "mert")}
        print("loaded clip embeddings", len(rows), flush=True)
    else:
        e1, _ = make_encoder(torch, "data/enc/enc_v1.pt", dev)
        e3, _ = make_encoder(torch, "data/enc/enc_v3.pt", dev)
        cache = sorted(Path("data/transition_cache").glob("*.npz"))
        rows, E1, E3 = [], [], []
        for k, fp in enumerate(cache, 1):
            z = np.load(fp, allow_pickle=False)
            meta = json.loads(str(z["meta"]))
            ea1, eb1, ea3, eb3 = [], [], [], []
            for side, r1, r3 in (("a", ea1, ea3), ("b", eb1, eb3)):
                y = z[side].astype(np.float32)
                x = mel_from_audio(torch, y)
                r1.append(embed_mel(torch, e1, x, dev))
                r3.append(embed_mel(torch, e3, x, dev))
            E1.append(np.concatenate([np.mean(ea1, 0), np.mean(eb1, 0)]))
            E3.append(np.concatenate([np.mean(ea3, 0), np.mean(eb3, 0)]))
            rows.append({"mix": str(meta.get("mix_id")), "fp": str(fp),
                         "bpm": float(meta.get("bpm_mix") or 120.0),
                         "overlap": float(meta.get("overlap") or 10.0)})
            if k % 25 == 0:
                print(f"clip emb {k}/{len(cache)}", flush=True)
        emb = {"v1": np.stack(E1).astype(np.float32),
               "v3": np.stack(E3).astype(np.float32)}
        np.savez_compressed(str(mpath), v1=emb["v1"], v3=emb["v3"],
                            meta=np.array(json.dumps(rows)))
        print("saved clip embeddings", len(rows), flush=True)

    import torch.nn as nn
    from autodj.dj_render import SpectralMixer

    mixes = sorted({r["mix"] for r in rows})
    fold_of = {m: i % args.folds for i, m in enumerate(mixes)}
    mixer = SpectralMixer(sr=SR_AUDIO).to(dev)
    scal = np.stack([np.array([r["bpm"] / 200.0,
                               min(1.0, r["overlap"] / 30.0),
                               r["overlap"] / 10.0], np.float32)
                     for r in rows])
    results = {}
    # заранее загрузим кропы аудио в память
    clips = []
    for fp in [r["fp"] for r in rows]:
        z = np.load(fp, allow_pickle=False)
        clips.append({"a": z["a"].astype(np.float32),
                      "b": z["b"].astype(np.float32),
                      "m": z["m"].astype(np.float32)})

    for ename in [e for e in ("v1", "v3", "mert") if e in emb
                  and (not args.only or e == args.only)]:
        E = emb[ename]
        Xall = np.concatenate([E, np.abs(E[:, E.shape[1] // 2:] -
                                          E[:, :E.shape[1] // 2]),
                               E[:, :E.shape[1] // 2] *
                               E[:, E.shape[1] // 2:]], axis=1)
        Xall = np.concatenate([Xall, scal], axis=1).astype(np.float32)
        Xall = (Xall - Xall.mean(0)) / (Xall.std(0) + 1e-5)
        X_all = torch.tensor(Xall, device=dev)
        dim = Xall.shape[1]

        class Policy(nn.Module):
            def __init__(self):
                super().__init__()
                self.net = nn.Sequential(
                    nn.Linear(dim, 256), nn.GELU(), nn.Dropout(0.2),
                    nn.Linear(256, 128), nn.GELU(), nn.Linear(128, 8 * P))

            def forward(self, x):
                return self.net(x)

        res = []
        for k in range(args.folds):
            tr = [i for i, r in enumerate(rows)
                  if fold_of[r["mix"]] != k]
            va = [i for i, r in enumerate(rows)
                  if fold_of[r["mix"]] == k]
            if not tr or not va:
                continue
            model = Policy().to(dev)
            opt = torch.optim.AdamW(model.parameters(), lr=1e-3,
                                    weight_decay=1e-2)
            crop_n = int(args.crop * SR_AUDIO)
            for ep in range(args.epochs):
                model.train()
                for _ in range(args.steps):
                    idx = np.random.randint(0, len(tr), size=args.batch)
                    rows_i = [tr[int(i)] for i in idx]
                    starts = [int(np.random.randint(
                        0, max(1, min(len(clips[i]["a"]), len(clips[i]["b"]),
                                      len(clips[i]["m"])) - crop_n)))
                        for i in rows_i]
                    A, B, M = [], [], []
                    for j, i in enumerate(rows_i):
                        st = starts[j]
                        for arr, dst in ((clips[i]["a"], A),
                                         (clips[i]["b"], B),
                                         (clips[i]["m"], M)):
                            seg = arr[st:st + crop_n]
                            if len(seg) < crop_n:
                                seg = np.pad(seg, (0, crop_n - len(seg)))
                            dst.append(seg)
                    a_t = torch.tensor(np.stack(A), device=dev)
                    b_t = torch.tensor(np.stack(B), device=dev)
                    m_t = torch.tensor(np.stack(M), device=dev)
                    raw = model(X_all[rows_i])
                    opt.zero_grad()
                    L = 0.0
                    for j in range(a_t.shape[0]):
                        ga, gb, ea, eb = pol_curves(
                            raw[j], crop_n // 512 + 1)
                        out = mixer(a_t[j].unsqueeze(0),
                                    b_t[j].unsqueeze(0), ga, gb, ea, eb)
                        L = L + loss_fn_norm(out, m_t[j].unsqueeze(0), dev)
                    (L / a_t.shape[0]).backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                    opt.step()
            model.eval()
            learned, shuffled, base = [], [], []
            with torch.no_grad():
                for j, i in enumerate(va):
                    cl = clips[i]
                    n = min(len(cl["a"]), len(cl["b"]), len(cl["m"]))
                    nn_ = min(crop_n, n)
                    st = (n - nn_) // 2
                    a_t = torch.tensor(cl["a"][st:st + nn_], device=dev
                                       ).unsqueeze(0)
                    b_t = torch.tensor(cl["b"][st:st + nn_], device=dev
                                       ).unsqueeze(0)
                    m_t = torch.tensor(cl["m"][st:st + nn_], device=dev
                                       ).unsqueeze(0)
                    # learned
                    raw = model(X_all[i:i + 1])
                    ga, gb, ea, eb = pol_curves(raw[0], nn_ // 512 + 1)
                    learned.append(float(loss_fn_norm(
                        mixer(a_t, b_t, ga, gb, ea, eb), m_t, dev)))
                    # shuffled: чужие эмбеддинги
                    i2 = va[(j + 1) % len(va)]
                    raw = model(X_all[i2:i2 + 1])
                    ga, gb, ea, eb = pol_curves(raw[0], nn_ // 512 + 1)
                    shuffled.append(float(loss_fn_norm(
                        mixer(a_t, b_t, ga, gb, ea, eb), m_t, dev)))
                    # equal-power
                    nf = nn_ // 512 + 1
                    bga, bgb, bea, beb = baseline(nf, nf, 0, dev)
                    base.append(float(loss_fn_norm(
                        mixer(a_t, b_t, bga, bgb, bea, beb), m_t, dev)))
            res.append({"fold": k, "learned": round(float(np.mean(learned)), 4),
                        "shuffled": round(float(np.mean(shuffled)), 4),
                        "baseline": round(float(np.mean(base)), 4),
                        "n": len(va)})
            print(ename, res[-1], flush=True)
        out = {"folds": res,
               "learned": round(float(np.mean([r["learned"] for r in res])), 4),
               "shuffled": round(float(np.mean([r["shuffled"] for r in res])), 4),
               "baseline": round(float(np.mean([r["baseline"] for r in res])), 4)}
        out["gap_pct"] = round(100 * (out["shuffled"] - out["learned"]) /
                               max(1e-6, out["shuffled"]), 2)
        results[ename] = out
        print(json.dumps(out, indent=1), flush=True)
    Path("data/encoder_transfer.json").write_text(
        json.dumps(results, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
