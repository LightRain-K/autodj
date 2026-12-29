"""Пробы на замороженном энкодере (C1 вокал, C2 энергия, C4 похожесть).

    python tools/probe_encoder.py --ckpt data/enc/enc_v1.pt --name enc_v1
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

PATCH_T, PATCH_F, N_FREQ, CROP = 16, 16, 5, 336
N_TOK, PATCH_DIM = (CROP // PATCH_T) * N_FREQ, PATCH_T * PATCH_F


def patches(x: np.ndarray) -> np.ndarray:
    p = x.reshape(CROP // PATCH_T, PATCH_T, N_FREQ, PATCH_F)
    return p.transpose(0, 2, 1, 3).reshape(N_TOK, PATCH_DIM)


def main() -> int:
    p = argparse.ArgumentParser("probe_encoder")
    p.add_argument("--ckpt", default="data/enc/enc_v1.pt")
    p.add_argument("--name", default="enc_v1")
    p.add_argument("--max-tracks", type=int, default=474)
    args = p.parse_args()
    torch = ensure_torch()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    st = torch.load(str(Path(args.ckpt)), map_location=dev,
                    weights_only=False)
    a = st.get("args") or {}
    d, layers, heads = int(a.get("d", 512)), int(a.get("layers", 10)), \
        int(a.get("heads", 8))
    dropout = float(a.get("dropout", 0.05))

    import torch.nn as nn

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

        def embed(self, x):
            b, n, _ = x.shape
            tok = self.patch(x) + self.pos
            cls = self.cls.expand(b, 1, self.cls.shape[-1])
            h = self.enc(torch.cat([cls, tok], 1))
            h = self.norm(h)
            return h[:, 0], h[:, 1:]   # cls, tokens

    model = MelViT().to(dev)
    model.load_state_dict(st["model"], strict=False)
    model.eval()

    man = [json.loads(x) for x in (ROOT / "data" / "mels_manifest.jsonl")
           .read_text(encoding="utf-8").splitlines() if x.strip()]
    lib = [r for r in man if r.get("kind") == "lib"
           and r.get("frames", 0) > CROP]

    # метки вокала/энергии из _feat.npz (по имени файла)
    feat_path = ROOT / "data" / "stems" / "lib" / "_feat.npz"
    fd = np.load(str(feat_path), allow_pickle=False)
    f_names = [Path(str(x)).name for x in fd["paths"]]
    f_index = {n: i for i, n in enumerate(f_names)}
    f_hop = float(np.asarray(fd["hop"]).reshape(-1)[0])

    def feat_for(rec):
        i = f_index.get(Path(rec["path"]).name)
        if i is None:
            return None
        n = int(fd["counts"][i])
        if n < 8:
            return None
        return (fd["voc"][i, :n].astype(np.float32),
                fd["inst"][i, :n].astype(np.float32))

    @torch.no_grad()
    def embed_batch(mats):
        xs = torch.tensor(np.stack([patches(m) for m in mats]), device=dev)
        cls, tok = model.embed(xs)
        return cls.float().cpu().numpy(), tok.float().mean(1).cpu().numpy()

    recs = [r for r in lib if feat_for(r) is not None][:args.max_tracks]
    print(f"tracks with stems+mel: {len(recs)}", flush=True)
    E, Yv, Yi, Yact, SPL, TID = [], [], [], [], [], []
    for k, r in enumerate(recs, 1):
        fv, fi = feat_for(r)
        try:
            mm = np.load(str(ROOT / "data" / "mels" / f"{r['key']}.npy"),
                         mmap_mode="r")
        except Exception:  # noqa: BLE001
            continue
        n = int(mm.shape[0])
        dur = n * 256 / 22050.0
        # окна по 4 с с шагом 4 с (не более 48 окон на трек)
        starts = list(range(0, max(1, n - CROP), CROP))
        if len(starts) > 48:
            starts = list(np.linspace(0, n - CROP - 1, 48).astype(int))
        batch, meta = [], []
        for s in starts:
            x = np.asarray(mm[s:s + CROP], dtype=np.float32)
            if x.shape[0] < CROP:
                x = np.pad(x, ((0, CROP - x.shape[0]), (0, 0)))
            batch.append(x)
            t0 = s * 256 / 22050.0
            a0 = int(t0 / f_hop)
            a1 = min(fv.size, int((t0 + 4.0) / f_hop))
            if a1 - a0 < 2:
                meta.append(None)
                continue
            v = float(fv[a0:a1].mean())
            ins = float(fi[a0:a1].mean())
            meta.append((v, ins))
        for i0 in range(0, len(batch), 64):
            cls, pooled = embed_batch(batch[i0:i0 + 64])
            for j, (cv, pl) in enumerate(zip(cls, pooled)):
                m = meta[i0 + j]
                if m is None:
                    continue
                # concat cls + mean-token
                E.append(np.concatenate([cv, pl]))
                Yv.append(m[0])
                Yi.append(m[1])
                Yact.append(1.0 if m[0] > 0.35 else 0.0)
                SPL.append(0 if r["split"] == "train" else 1)
                TID.append(k)
        if k % 50 == 0:
            print(f"embedded {k}/{len(recs)} windows={len(E)}", flush=True)
    E = np.stack(E).astype(np.float32)
    Yv = np.array(Yv, np.float32)
    Yi = np.array(Yi, np.float32)
    Yact = np.array(Yact, np.float32)
    SPL = np.array(SPL)
    TID = np.array(TID)
    print(f"windows={len(E)} feat_dim={E.shape[1]} "
          f"train={int((SPL==0).sum())} val={int((SPL==1).sum())}", flush=True)
    out = {"windows": int(len(E)), "dim": int(E.shape[1]),
           "train": int((SPL == 0).sum()), "val": int((SPL == 1).sum())}

    # ---- C1/C2: ridge-регрессия на замороженных эмбеддингах
    def ridge(Xtr, ytr, Xva, alpha=10.0):
        mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
        Z = (Xtr - mu) / sd
        Zv = (Xva - mu) / sd
        W = np.linalg.solve(Z.T @ Z + alpha * np.eye(Z.shape[1]),
                            Z.T @ (ytr - ytr.mean()))
        return Zv @ W + ytr.mean()

    trm, vam = SPL == 0, SPL == 1
    if trm.sum() > 100 and vam.sum() > 50:
        for name, y in (("vocal", Yv), ("inst", Yi)):
            pv = ridge(E[trm], y[trm], E[vam])
            ss_res = float(np.sum((y[vam] - pv) ** 2))
            ss_tot = float(np.sum((y[vam] - y[vam].mean()) ** 2)) + 1e-9
            corr = float(np.corrcoef(y[vam], pv)[0, 1])
            out[name] = {"r2": round(1 - ss_res / ss_tot, 3),
                         "corr": round(corr, 3),
                         "mae": round(float(np.mean(np.abs(y[vam] - pv))), 3)}
        # активность вокала (порог)
        yb = (Yact[trm] > 0.5).astype(np.float32)
        pv = ridge(E[trm], yb, E[vam], alpha=30.0)
        acc = float(np.mean((pv > 0.5) == (Yact[vam] > 0.5)))
        pos = float(np.mean(pv[Yact[vam] > 0.5] > 0.5)) if (Yact[vam] > 0.5).any() else 0.0
        neg = float(np.mean(pv[Yact[vam] <= 0.5] < 0.5)) if (Yact[vam] <= 0.5).any() else 0.0
        out["vocal_active"] = {"acc": round(acc, 3),
                               "tpr": round(pos, 3), "tnr": round(neg, 3),
                               "base_rate": round(float(np.mean(Yact[vam])), 3)}
    # ---- C4: поиск окна -> центроид трека (val треки)
    vmask = SPL == 1
    E_v, T_v = E[vmask], TID[vmask]
    uniq = np.unique(T_v)
    if len(uniq) >= 5:
        cents, keys = [], []
        for t in uniq:
            idx = np.where(T_v == t)[0]
            rng = np.random.default_rng(int(t))
            pick = rng.choice(idx, size=min(len(idx), 6), replace=False)
            cents.append(E_v[np.setdiff1d(idx, pick)].mean(0))
            keys.append(t)
            # leave-out окна для запроса
        cents = np.stack(cents)
        cents = cents / (np.linalg.norm(cents, axis=1, keepdims=True) + 1e-9)
        qs, qy = [], []
        for t in uniq:
            idx = np.where(T_v == t)[0]
            rng = np.random.default_rng(int(t) + 1)
            qs.append(idx[int(rng.integers(0, len(idx)))])
            qy.append(t)
        Q = E_v[qs]
        Q = Q / (np.linalg.norm(Q, axis=1, keepdims=True) + 1e-9)
        sim = Q @ cents.T
        order = np.argsort(-sim, axis=1)
        key_to_i = {int(k): i for i, k in enumerate(keys)}
        r1 = np.mean([int(key_to_i[int(T_v[q])]) == int(order[j, 0])
                      for j, q in enumerate(qs)])
        r5 = np.mean([int(key_to_i[int(T_v[q])]) in order[j, :5].tolist()
                      for j, q in enumerate(qs)])
        out["retrieval_val"] = {"tracks": int(len(uniq)),
                                "recall@1": round(float(r1), 3),
                                "recall@5": round(float(r5), 3),
                                "chance@1": round(1.0 / len(uniq), 4)}
    print(json.dumps(out, indent=1))
    Path(f"data/encoder_probe_{args.name}.json").write_text(
        json.dumps(out, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
