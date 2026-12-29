"""Fine-tune control policy на реальных переходах, leave-one-mix-out.

Показывает, сколько даёт реальная адаптация и хватает ли 17 траекторий.
"""

from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from autodj.torch_env import ensure_torch
import tools.train_control_policy as T

torch = ensure_torch()


def train_base(X, Y, mu, sd, device, epochs=40):
    model = T.Policy(X.shape[1]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    Xt = torch.tensor((X - mu) / sd, device=device)
    Yt = torch.tensor(Y, device=device)
    for _ in range(epochs):
        model.train()
        perm = torch.randperm(len(Xt), device=device)
        for i in range(0, len(perm), 4096):
            j = perm[i:i + 4096]
            opt.zero_grad()
            loss = torch.nn.functional.mse_loss(model(Xt[j]), Yt[j])
            loss.backward()
            opt.step()
    return model


def tune(model, X, Y, mu, sd, device, epochs=20, lr=3e-4):
    m = copy.deepcopy(model)
    opt = torch.optim.AdamW(m.parameters(), lr=lr)
    Xt = torch.tensor((X - mu) / sd, device=device)
    Yt = torch.tensor(Y, device=device)
    for _ in range(epochs):
        m.train()
        perm = torch.randperm(len(Xt), device=device)
        for i in range(0, len(perm), 4096):
            j = perm[i:i + 4096]
            opt.zero_grad()
            loss = torch.nn.functional.mse_loss(m(Xt[j]), Yt[j])
            loss.backward()
            opt.step()
    return m


def main() -> int:
    from autodj.windows import WindowIndex

    idx = WindowIndex("windows.npz")
    syn = T._load_synthetic(Path("data/synthetic_actions.jsonl"), idx)
    real = T._load_real(["data/pair_windows.npz",
                         "data/pair_windows_real.npz"],
                        [Path("data/action_trajectories.jsonl")])
    Xs, Ys, _ = T._features(syn, 0)
    Xr, Yr, meta = T._features(real, 0)
    print(f"syn={len(Xs)} real={len(Xr)}")
    mu = Xs.mean(axis=0)
    sd = Xs.std(axis=0) + 1e-6
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    base = train_base(Xs, Ys, mu, sd, dev, epochs=40)
    # zero-shot
    base.eval()
    with torch.no_grad():
        p0 = base(torch.tensor((Xr - mu) / sd, device=dev)).cpu().numpy()
    print("zero", round(float(np.abs(p0 - Yr).mean()), 4))
    # группируем real по mix_id
    groups = [str(m[0].get("mix_id") or "") for m in meta]
    uniq = sorted(set(groups))
    maes = []
    for g in uniq:
        va = np.array([x == g for x in groups])
        tr = ~va
        if va.sum() == 0 or tr.sum() < 4:
            continue
        m = tune(base, Xr[tr], Yr[tr], mu, sd, dev, epochs=25)
        m.eval()
        with torch.no_grad():
            p = m(torch.tensor((Xr[va] - mu) / sd, device=dev)).cpu().numpy()
        mae = float(np.abs(p - Yr[va]).mean())
        maes.append(mae)
        print(f"  {g}: n={va.sum()} mae={mae:.4f}", flush=True)
    res = {"zero_shot": round(float(np.abs(p0 - Yr).mean()), 4),
           "lomo_mae": round(float(np.mean(maes)), 4) if maes else None,
           "folds": len(maes), "n_real": len(Xr)}
    Path("data/control_finetune_metrics.json").write_text(
        json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
