"""План перехода вместо покадровых кривых: 8 каналов × 5 точек (0..1).

LOMO real-only. Сравниваем с baseline «средний план по train-миксам».
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from autodj.torch_env import ensure_torch
import tools.train_control_policy as T

torch = ensure_torch()
PQ = 5  # точек плана


def resample_plan(curves: np.ndarray, q: int = PQ) -> np.ndarray:
    """curves (8, n_bars) → (8*q,) значения в q равномерных точках."""
    n = curves.shape[1]
    if n <= 1:
        return np.repeat(curves[:, :1], q, axis=1).reshape(-1)
    xs = np.linspace(0, n - 1, n)
    xq = np.linspace(0, n - 1, q)
    out = np.stack([np.interp(xq, xs, curves[c]) for c in range(8)])
    return out.reshape(-1).astype(np.float32)


def load_features(pair_paths, traj_path, per_window=True):
    metas, wins = [], []
    for pp in pair_paths:
        z = np.load(pp, allow_pickle=False)
        metas += [json.loads(x) for x in z["meta"]]
        wins.append(np.asarray(z["win"], np.float32))
    win = np.concatenate(wins, axis=0)
    by_key, by_pair = {}, {}
    for i, m in enumerate(metas):
        by_key.setdefault((str(m.get("mix_id")), str(m.get("track_a")),
                           str(m.get("track_b"))), i)
        by_pair.setdefault((str(m.get("track_a")), str(m.get("track_b"))), i)
    X, Y, meta = [], [], []
    for line in Path(traj_path).open(encoding="utf-8"):
        if not line.strip():
            continue
        r = json.loads(line)
        i = by_key.get((str(r.get("mix_id")), str(r.get("track_a")),
                        str(r.get("track_b"))))
        if i is None:
            i = by_pair.get((str(r.get("track_a")), str(r.get("track_b"))))
        actions = r.get("actions") or []
        if i is None or not actions:
            continue
        n_bars = T._n_bars(actions)
        curves = T._bar_curves(actions, n_bars)
        macro = T.MACRO_IX.get(str(r.get("macro") or ""), len(T.MACROS))
        onehot = np.zeros(len(T.MACROS) + 1, np.float32)
        onehot[macro] = 1.0
        overlap_bars = float(r.get("overlap") or 0) * max(
            1.0, float(r.get("bpm_mix") or r.get("bpm_a") or 120)) / 240.0
        scal = np.array([
            float(r.get("bpm_a") or 120) / 200.0,
            float(r.get("bpm_b") or 120) / 200.0,
            abs(float(r.get("bpm_a") or 120) / max(1.0, float(
                r.get("bpm_b") or 120)) - 1.0),
            float(r.get("point_frac_a") or 0.5),
            float(r.get("entry_frac_b") or 0.1),
            min(1.0, overlap_bars / 32.0),
            float(r.get("confidence") or 1.0),
            min(1.0, n_bars / 32.0),
        ], np.float32)
        audio = (win[i].reshape(-1) if per_window
                 else np.concatenate([win[i, :3].mean(0),
                                      win[i, 3:].mean(0)]))
        X.append(np.concatenate([audio, scal, onehot]))
        Y.append(resample_plan(curves))
        meta.append(r)
    return (np.stack(X).astype(np.float32), np.stack(Y).astype(np.float32),
            meta)


class PlanNet(torch.nn.Module):
    def __init__(self, dim: int, out: int):
        super().__init__()
        self.net = torch.nn.Sequential(
            torch.nn.Linear(dim, 256), torch.nn.GELU(),
            torch.nn.Dropout(0.25),
            torch.nn.Linear(256, 128), torch.nn.GELU(),
            torch.nn.Linear(128, out))

    def forward(self, x):
        return self.net(x)


def fit(X, Y, dev, epochs=120, wd=1e-2, seed=7):
    torch.manual_seed(seed)
    mu, sd = X.mean(0), X.std(0) + 1e-6
    m = PlanNet(X.shape[1], Y.shape[1]).to(dev)
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=wd)
    Xt = torch.tensor((X - mu) / sd, device=dev)
    Yt = torch.tensor(Y, device=dev)
    for _ in range(epochs):
        m.train()
        perm = torch.randperm(len(Xt), device=dev)
        for i in range(0, len(perm), 512):
            j = perm[i:i + 512]
            opt.zero_grad()
            loss = torch.nn.functional.mse_loss(m(Xt[j]), Yt[j])
            loss.backward()
            opt.step()
    return m, mu, sd


def main() -> int:
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = {}
    for kind in ("mean", "window"):
        X, Y, meta = load_features(
            ["data/pair_windows.npz", "data/pair_windows_real.npz"],
            "data/action_trajectories.jsonl",
            per_window=(kind == "window"))
        groups = [str(r.get("mix_id") or "") for r in meta]
        maes, base = [], []
        for g in sorted(set(groups)):
            va = np.array([x == g for x in groups])
            tr = ~va
            if va.sum() == 0 or tr.sum() < 8:
                continue
            m, mu, sd = fit(X[tr], Y[tr], dev)
            m.eval()
            with torch.no_grad():
                p = m(torch.tensor((X[va] - mu) / sd,
                                   device=dev)).cpu().numpy()
            maes.append(float(np.abs(p - Y[va]).mean()))
            base.append(float(np.abs(Y[va] - Y[tr].mean(0)).mean()))
        out[kind] = {"lomo_mae": round(float(np.mean(maes)), 4),
                     "baseline": round(float(np.mean(base)), 4),
                     "dim": int(X.shape[1]), "folds": len(maes)}
        print(kind, out[kind], flush=True)
    Path("data/control_plan_compare.json").write_text(
        json.dumps(out, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
