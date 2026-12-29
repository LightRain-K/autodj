"""Pair-NN: cross-attention по MERT-окнам A/B + метаданные.

Сравнивается с простой logistic-моделью на тех же данных. Групповая CV по
миксам, hard negatives (похожий BPM/жанр), early stopping. Это offline-
эксперимент: приложение не меняется.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

from autodj.torch_env import ensure_torch

torch = ensure_torch()
nn = torch.nn


def load_pairs(path: str):
    z = np.load(path, allow_pickle=False)
    win = z["win"].astype(np.float32)
    meta = [json.loads(x) for x in z["meta"]]
    return win, meta


def meta_vec(m: dict) -> np.ndarray:
    a = float(m.get("bpm_a") or 120.0)
    b = float(m.get("bpm_b") or 120.0)
    return np.array([
        float(m.get("point_frac_a") or 0.5),
        float(m.get("entry_frac_b") or 0.1),
        abs(a / max(1.0, b) - 1.0),
        np.log(max(1e-3, float(m.get("duration_a_audio") or 1.0)
                  / max(1e-3, float(m.get("duration_b_audio") or 1.0)))),
        min(1.0, float(m.get("overlap") or 0.0) / 60.0),
    ], np.float32)


def build(win, meta, neg_per=4, seed=7):
    rng = np.random.RandomState(seed)
    n = len(win)
    pos = list(range(n))
    Xa, Xb, Xm, y, groups = [], [], [], [], []
    for i in range(n):
        Xa.append(win[i][:3])
        Xb.append(win[i][3:])
        Xm.append(meta_vec(meta[i]))
        y.append(1)
        groups.append(str(meta[i].get("mix_id") or ""))
    for i in range(n):
        mix = meta[i].get("mix_id")
        ba = float(meta[i].get("bpm_a") or 120.0)
        genre = str(meta[i].get("genre") or "")
        cand = [j for j in range(n)
                if j != i and meta[j].get("mix_id") != mix]
        if not cand:
            cand = [j for j in range(n) if j != i]
        # hard: близкий BPM, тот же жанр
        hard = sorted(cand, key=lambda j: (
            abs(ba - float(meta[j].get("bpm_b") or 120.0))
            + (0.0 if str(meta[j].get("genre") or "") == genre else 8.0)))[:2]
        rest = [j for j in cand if j not in hard]
        rng.shuffle(rest)
        negs = hard + rest[:max(0, neg_per - len(hard))]
        for j in negs[:neg_per]:
            Xa.append(win[i][:3])
            Xb.append(win[j][3:])
            Xm.append(meta_vec(meta[i]))
            y.append(0)
            groups.append(str(meta[i].get("mix_id") or ""))
    return (np.stack(Xa), np.stack(Xb), np.stack(Xm),
            np.array(y, np.float32), groups)


class PairNet(nn.Module):
    def __init__(self, d: int = 128, heads: int = 4, layers: int = 2,
                 meta_dim: int = 5, p: float = 0.2):
        super().__init__()
        self.proj = nn.Linear(768, d)
        self.side = nn.Embedding(2, d)
        self.pos = nn.Embedding(6, d)
        self.cls = nn.Parameter(torch.zeros(1, 1, d))
        self.meta = nn.Linear(meta_dim, d)
        layer = nn.TransformerEncoderLayer(
            d_model=d, nhead=heads, dim_feedforward=d * 4,
            dropout=p, batch_first=True, activation="gelu",
            norm_first=True)
        self.enc = nn.TransformerEncoder(layer, layers)
        self.head = nn.Sequential(
            nn.LayerNorm(d), nn.Linear(d, d), nn.GELU(),
            nn.Dropout(p), nn.Linear(d, 1))

    def forward(self, a, b, m):
        x = torch.cat([a, b], dim=1)                  # B,6,768
        side = torch.cat([
            torch.zeros(a.shape[:2], dtype=torch.long, device=a.device),
            torch.ones(b.shape[:2], dtype=torch.long, device=a.device)], 1)
        pos = torch.arange(6, device=a.device).unsqueeze(0).expand(
            x.shape[0], -1)
        tokens = self.proj(x) + self.side(side) + self.pos(pos)
        cls = self.cls.expand(x.shape[0], -1, -1) + self.meta(m).unsqueeze(1)
        out = self.enc(torch.cat([cls, tokens], dim=1))
        return self.head(out[:, 0]).squeeze(1)


def _logistic(Xa, Xb, Xm, y):
    # те же mean-эмбеддинги + мета
    feats = np.concatenate([Xa.mean(axis=1), Xb.mean(axis=1), Xm], axis=1)
    return feats


def run_fold(Xa_tr, Xb_tr, Xm_tr, y_tr, Xa_va, Xb_va, Xm_va, y_va,
             device, epochs=80):
    mu = Xm_tr.mean(axis=0)
    sd = Xm_tr.std(axis=0) + 1e-6
    model = PairNet().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-3)
    a_tr = torch.tensor(Xa_tr, device=device)
    b_tr = torch.tensor(Xb_tr, device=device)
    m_tr = torch.tensor((Xm_tr - mu) / sd, device=device)
    yt = torch.tensor(y_tr, device=device)
    a_va = torch.tensor(Xa_va, device=device)
    b_va = torch.tensor(Xb_va, device=device)
    m_va = torch.tensor((Xm_va - mu) / sd, device=device)
    best_auc, best_state = 0.0, None
    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(len(yt), device=device)
        for i in range(0, len(perm), 256):
            j = perm[i:i + 256]
            opt.zero_grad()
            logits = model(a_tr[j], b_tr[j], m_tr[j])
            loss = torch.nn.functional.binary_cross_entropy_with_logits(
                logits, yt[j])
            loss.backward()
            opt.step()
        if ep % 5 == 0 or ep == epochs:
            model.eval()
            with torch.no_grad():
                p = torch.sigmoid(model(a_va, b_va, m_va)).cpu().numpy()
            if len(set(y_va)) > 1:
                auc = roc_auc_score(y_va, p)
                if auc > best_auc:
                    best_auc = auc
                    best_state = {k: v.detach().cpu().clone()
                                  for k, v in model.state_dict().items()}
    return best_auc, best_state


def main(argv: list[str] | None = None) -> int:
    import argparse

    p = argparse.ArgumentParser("train_pair_nn")
    p.add_argument("--pairs", default="data/pair_windows.npz")
    p.add_argument("--out", default="data/pair_model_nn.pt")
    p.add_argument("--metrics", default="data/pair_nn_metrics.json")
    p.add_argument("--epochs", type=int, default=80)
    args = p.parse_args(argv)

    win, meta = load_pairs(args.pairs)
    Xa, Xb, Xm, y, groups = build(win, meta, neg_per=4)
    print(f"pairs={len(win)} samples={len(y)} pos={int(y.sum())} "
          f"mixes={len(set(groups))}")
    folds = sorted(set(groups))
    rng = np.random.RandomState(7)
    rng.shuffle(folds)
    fold_of = {g: i % 5 for i, g in enumerate(folds)}
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    aucs, simple_aucs = [], []
    best_state = None
    best_auc = 0.0
    for k in range(5):
        va = np.array([fold_of[g] == k for g in groups])
        tr = ~va
        if len(set(y[va])) < 2 or len(set(y[tr])) < 2:
            continue
        auc, state = run_fold(Xa[tr], Xb[tr], Xm[tr], y[tr],
                              Xa[va], Xb[va], Xm[va], y[va], dev,
                              args.epochs)
        aucs.append(auc)
        # logistic baseline на тех же фолдах
        Ftr = _logistic(Xa[tr], Xb[tr], Xm[tr], y[tr])
        Fva = _logistic(Xa[va], Xb[va], Xm[va], y[va])
        sc = StandardScaler().fit(Ftr)
        clf = LogisticRegression(C=0.3, max_iter=2000,
                                 class_weight="balanced")
        clf.fit(sc.transform(Ftr), y[tr])
        simple_aucs.append(roc_auc_score(
            y[va], clf.predict_proba(sc.transform(Fva))[:, 1]))
        if auc > best_auc:
            best_auc = auc
            best_state = state
        print(f"fold {k}: nn={auc:.3f} simple={simple_aucs[-1]:.3f}",
              flush=True)
    metrics = {
        "pairs": len(win), "samples": int(len(y)),
        "pos": int(y.sum()), "mixes": len(set(groups)),
        "nn_auc_mean": round(float(np.mean(aucs)), 3) if aucs else None,
        "simple_auc_mean": round(float(np.mean(simple_aucs)), 3)
        if simple_aucs else None,
        "folds": len(aucs),
    }
    print(json.dumps(metrics, ensure_ascii=False, indent=1))
    if best_state is not None:
        torch.save({"state": best_state, "meta": {
            "pairs": len(win), "auc": best_auc}}, args.out)
    Path(args.metrics).write_text(json.dumps(metrics, ensure_ascii=False,
                                             indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
