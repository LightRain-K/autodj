"""Сравнение pretrain-стратегий для control policy, leave-one-mix-out.

real_only: обучение только на 25 миксах, проверка на 26-м.
synth_pretrain: как в finetune_control.py (synthetic → tune на real).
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


def fit(X, Y, mu, sd, dev, epochs=80, seed=7):
    torch.manual_seed(seed)
    m = T.Policy(X.shape[1]).to(dev)
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=1e-4)
    Xt = torch.tensor((X - mu) / sd, device=dev)
    Yt = torch.tensor(Y, device=dev)
    for _ in range(epochs):
        m.train()
        perm = torch.randperm(len(Xt), device=dev)
        for i in range(0, len(perm), 1024):
            j = perm[i:i + 1024]
            opt.zero_grad()
            loss = torch.nn.functional.mse_loss(m(Xt[j]), Yt[j])
            loss.backward()
            opt.step()
    return m


def predict(m, X, mu, sd, dev):
    m.eval()
    with torch.no_grad():
        return m(torch.tensor((X - mu) / sd, device=dev)).cpu().numpy()


def main() -> int:
    from autodj.windows import WindowIndex

    idx = WindowIndex("windows.npz")
    syn = T._load_synthetic(Path("data/synthetic_actions.jsonl"), idx)
    real = T._load_real(["data/pair_windows.npz",
                         "data/pair_windows_real.npz"],
                        [Path("data/action_trajectories.jsonl")])
    Xs, Ys, _ = T._features(syn, 0)
    Xr, Yr, meta = T._features(real, 0)
    groups = [str(m[0].get("mix_id") or "") for m in meta]
    uniq = sorted(set(groups))
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # стандартизация для synthetic pretrain
    smu, ssd = Xs.mean(axis=0), Xs.std(axis=0) + 1e-6
    base = fit(Xs, Ys, smu, ssd, dev, epochs=40)

    res = {"real_only": [], "synth_pretrain": []}
    for g in uniq:
        va = np.array([x == g for x in groups])
        tr = ~va
        if va.sum() == 0 or tr.sum() < 8:
            continue
        # real only: своя стандартизация
        mu = Xr[tr].mean(axis=0)
        sd = Xr[tr].std(axis=0) + 1e-6
        m = fit(Xr[tr], Yr[tr], mu, sd, dev, epochs=80)
        p = predict(m, Xr[va], mu, sd, dev)
        a = float(np.abs(p - Yr[va]).mean())
        res["real_only"].append(a)

        # synthetic pretrain + tune
        t = copy.deepcopy(base)
        opt = torch.optim.AdamW(t.parameters(), lr=3e-4)
        Xt = torch.tensor((Xr[tr] - smu) / ssd, device=dev)
        Yt = torch.tensor(Yr[tr], device=dev)
        for _ in range(30):
            t.train()
            perm = torch.randperm(len(Xt), device=dev)
            for i in range(0, len(perm), 256):
                j = perm[i:i + 256]
                opt.zero_grad()
                loss = torch.nn.functional.mse_loss(t(Xt[j]), Yt[j])
                loss.backward()
                opt.step()
        p = predict(t, Xr[va], smu, ssd, dev)
        b = float(np.abs(p - Yr[va]).mean())
        res["synth_pretrain"].append(b)
        print(f"{g}: real_only={a:.4f} synth={b:.4f}", flush=True)

    out = {k: {"lomo_mae": round(float(np.mean(v)), 4), "folds": len(v)}
           for k, v in res.items()}
    out["n_real_samples"] = int(len(Xr))
    print(json.dumps(out, indent=1))
    Path("data/control_lomo_compare.json").write_text(
        json.dumps(out, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
