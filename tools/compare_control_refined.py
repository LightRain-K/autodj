"""Refined-метки vs weak + honest LOMO без macro/confidence.

Проверяет две вещи:
1. насколько refined-кривые отличаются от weak (были ли метки шумными);
2. учится ли policy на refined без утечки macro/confidence.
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


def curves(rows):
    out = {}
    for r in rows:
        k = (str(r.get("mix_id")), str(r.get("track_a")),
             str(r.get("track_b")))
        a = r.get("actions") or []
        if not a:
            continue
        n = T._n_bars(a)
        out[k] = T._bar_curves(a, n)
    return out


def load(pair_paths, traj, per_window=True, use_macro=False):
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
    for line in Path(traj).open(encoding="utf-8"):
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
        cv = T._bar_curves(actions, n_bars)
        audio = (win[i].reshape(-1) if per_window
                 else np.concatenate([win[i, :3].mean(0),
                                      win[i, 3:].mean(0)]))
        overlap_bars = float(r.get("overlap") or 0) * max(
            1.0, float(r.get("bpm_mix") or r.get("bpm_a") or 120)) / 240.0
        scal = [
            float(r.get("bpm_a") or 120) / 200.0,
            float(r.get("bpm_b") or 120) / 200.0,
            abs(float(r.get("bpm_a") or 120) / max(1.0, float(
                r.get("bpm_b") or 120)) - 1.0),
            float(r.get("point_frac_a") or 0.5),
            float(r.get("entry_frac_b") or 0.1),
            min(1.0, overlap_bars / 32.0),
            min(1.0, n_bars / 32.0),
        ]
        extra = []
        if use_macro:
            onehot = np.zeros(len(T.MACROS) + 1, np.float32)
            onehot[T.MACRO_IX.get(str(r.get("macro") or ""),
                                  len(T.MACROS))] = 1.0
            extra = list(onehot)
        for b in range(n_bars):
            X.append(np.concatenate([
                audio, np.array(scal + extra, np.float32),
                np.array([b / max(1, n_bars)], np.float32)]))
            Y.append(cv[:, b])
            meta.append(r)
    return (np.stack(X).astype(np.float32),
            np.stack(Y).astype(np.float32), meta)


class Net(torch.nn.Module):
    def __init__(self, dim, out=8):
        super().__init__()
        self.net = torch.nn.Sequential(
            torch.nn.Linear(dim, 256), torch.nn.GELU(),
            torch.nn.Dropout(0.25),
            torch.nn.Linear(256, 128), torch.nn.GELU(),
            torch.nn.Linear(128, out), torch.nn.Sigmoid())

    def forward(self, x):
        o = self.net(x)
        return torch.cat([o[:, :2], o[:, 2:] * 2 - 1], dim=1)


def fit(X, Y, dev, epochs=80, seed=7):
    torch.manual_seed(seed)
    mu, sd = X.mean(0), X.std(0) + 1e-6
    m = Net(X.shape[1]).to(dev)
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=1e-2)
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
    return m, mu, sd


def main() -> int:
    weak = curves([json.loads(l) for l in Path(
        "data/action_trajectories.jsonl").open(encoding="utf-8") if l.strip()])
    ref = curves([json.loads(l) for l in Path(
        "data/refined_actions.jsonl").open(encoding="utf-8") if l.strip()])
    common = sorted(set(weak) & set(ref))
    l1, corr = [], []
    for k in common:
        a, b = weak[k], ref[k]
        n = min(a.shape[1], b.shape[1])
        a, b = a[:, :n], b[:, :n]
        l1.append(float(np.abs(a - b).mean()))
        corr.append(float(np.corrcoef(a.reshape(-1), b.reshape(-1))[0, 1]))
    print(f"common={len(common)} weak-vs-refined "
          f"L1={np.mean(l1):.3f} corr={np.mean(corr):.3f}")

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = {}
    for tag, traj in (("weak", "data/action_trajectories.jsonl"),
                      ("refined", "data/refined_actions.jsonl")):
        X, Y, meta = load(["data/pair_windows.npz",
                           "data/pair_windows_real.npz"], traj,
                          per_window=True, use_macro=False)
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
        out[tag] = {"lomo_mae": round(float(np.mean(maes)), 4),
                    "baseline": round(float(np.mean(base)), 4),
                    "folds": len(maes)}
        print(tag, out[tag], flush=True)
    out["label_diff"] = {"n": len(common),
                         "l1": round(float(np.mean(l1)), 4),
                         "corr": round(float(np.mean(corr)), 4)}
    Path("data/control_refined_compare.json").write_text(
        json.dumps(out, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
