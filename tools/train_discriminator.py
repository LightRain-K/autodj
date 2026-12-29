"""Критик: real transition vs rendered negatives (CNN на log-mel).

Grouped CV по миксам. Отчёт AUC общий и по типам негативов.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from sklearn.metrics import roc_auc_score

from autodj.critic import CROP, N_MEL, Critic
from autodj.torch_env import ensure_torch

torch = ensure_torch()


def norm(x):
    m = x.mean(axis=(1, 2), keepdims=True)
    s = x.std(axis=(1, 2), keepdims=True) + 1e-6
    return (x - m) / s


def augment(x):
    """x (B,F,T) numpy → random crop + masks."""
    B, F, T = x.shape
    if T > CROP:
        i = np.random.randint(0, T - CROP, size=B)
        x = np.stack([x[b, :, i[b]:i[b] + CROP] for b in range(B)])
    for b in range(B):
        if np.random.rand() < 0.5:
            f0 = np.random.randint(0, F - 12)
            x[b, f0:f0 + np.random.randint(4, 12), :] = 0.0
        if np.random.rand() < 0.5:
            t0 = np.random.randint(0, max(1, x.shape[2] - 20))
            x[b, :, t0:t0 + np.random.randint(4, 20)] = 0.0
    return x


def train_fold(Xtr, ytr, Xva, yva, dev, epochs=14, seed=7, pos_weight=1.0):
    torch.manual_seed(seed)
    model = Critic().to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    lossf = torch.nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor(float(pos_weight), device=dev))
    n = len(Xtr)
    for ep in range(epochs):
        model.train()
        perm = np.random.permutation(n)
        for i in range(0, n, 64):
            idx = perm[i:i + 64]
            xb = augment(np.asarray(Xtr[idx], np.float32))
            xb = norm(xb)
            xb = torch.tensor(xb, device=dev).unsqueeze(1)
            yb = torch.tensor(ytr[idx], dtype=torch.float32, device=dev)
            opt.zero_grad()
            loss = lossf(model(xb), yb)
            loss.backward()
            opt.step()
    model.eval()
    with torch.no_grad():
        xv = norm(np.asarray(Xva, np.float32))
        # center crop
        if xv.shape[2] > CROP:
            s = (xv.shape[2] - CROP) // 2
            xv = xv[:, :, s:s + CROP]
        p = torch.sigmoid(model(
            torch.tensor(xv, device=dev).unsqueeze(1))).cpu().numpy()
    return model, p


def main() -> int:
    import argparse

    p = argparse.ArgumentParser("train_discriminator")
    p.add_argument("--data", default="data/critic_data.npz")
    p.add_argument("--epochs", type=int, default=14)
    p.add_argument("--out", default="data/critic.pt")
    p.add_argument("--metrics", default="data/critic_metrics.json")
    args = p.parse_args()
    d = np.load(args.data, allow_pickle=False)
    mel = d["mel"]
    label = d["label"].astype(np.int64)
    kind = d["kind"]
    group = d["group"]
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    groups = sorted(set(group.tolist()))
    fold_of = {g: i % 5 for i, g in enumerate(groups)}
    folds = np.array([fold_of[g] for g in group])
    pos_weight = float((label == 0).sum()) / max(1, int((label == 1).sum()))
    print(f"pos_weight={pos_weight:.2f}")
    pred = np.zeros(len(label))
    for k in range(5):
        va = folds == k
        tr = ~va
        model, p = train_fold(mel[tr], label[tr], mel[va], label[va], dev,
                              epochs=args.epochs, pos_weight=pos_weight)
        pred[va] = p
        auc = roc_auc_score(label[va], p)
        print(f"fold {k} n={va.sum()} auc={auc:.3f}", flush=True)
    out = {"overall_auc": round(float(roc_auc_score(label, pred)), 4),
           "n": int(len(label)), "groups": len(groups)}
    real = pred[label == 0]
    for kd in sorted(set(kind.tolist())):
        if kd == "real":
            continue
        fake = pred[(label == 1) & (kind == kd)]
        if len(fake):
            out[f"auc_{kd}"] = round(float(roc_auc_score(
                np.concatenate([real, fake]),
                np.concatenate([np.zeros(len(real)), np.ones(len(fake))])
            ) if False else roc_auc_score(
                np.r_[np.zeros(len(real)), np.ones(len(fake))],
                np.r_[real, fake])), 4)
    # финальная модель на всех данных
    model, _ = train_fold(mel, label, mel[:1], label[:1], dev,
                          epochs=args.epochs, seed=11,
                          pos_weight=pos_weight)
    torch.save({"state": model.state_dict(), "crop": CROP,
                "n_mel": N_MEL}, args.out)
    print(json.dumps(out, indent=1))
    Path(args.metrics).write_text(json.dumps(out, indent=1),
                                  encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
