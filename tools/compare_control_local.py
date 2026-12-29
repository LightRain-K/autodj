"""Локальные MERT-окна (3 A + 3 B) вместо среднего: LOMO real-only.

Сравнивает MAE с baseline «среднее по train-миксам».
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


def load_local(pair_paths):
    metas, wins = [], []
    for pp in pair_paths:
        z = np.load(pp, allow_pickle=False)
        metas += [json.loads(x) for x in z["meta"]]
        wins.append(np.asarray(z["win"], np.float32))
    return metas, np.concatenate(wins, axis=0)


def feats(rows, metas, win, per_window=True):
    by_key, by_pair = {}, {}
    for i, m in enumerate(metas):
        key = (str(m.get("mix_id")), str(m.get("track_a")),
               str(m.get("track_b")))
        by_key.setdefault(key, i)
        by_pair.setdefault((str(m.get("track_a")), str(m.get("track_b"))), i)
    X, Y, meta = [], [], []
    for r in rows:
        key = (str(r.get("mix_id")), str(r.get("track_a")),
               str(r.get("track_b")))
        i = by_key.get(key)
        if i is None:
            i = by_pair.get((str(r.get("track_a")), str(r.get("track_b"))))
        if i is None:
            continue
        actions = r.get("actions") or []
        n_bars = T._n_bars(actions)
        curves = T._bar_curves(actions, n_bars)
        macro = T.MACRO_IX.get(str(r.get("macro") or ""), len(T.MACROS))
        onehot = np.zeros(len(T.MACROS) + 1, np.float32)
        onehot[macro] = 1.0
        scal = np.array([
            float(r.get("bpm_a") or 120) / 200.0,
            float(r.get("bpm_b") or 120) / 200.0,
            abs(float(r.get("bpm_a") or 120) / max(1.0, float(
                r.get("bpm_b") or 120)) - 1.0),
            float(r.get("point_frac_a") or 0.5),
            float(r.get("entry_frac_b") or 0.1),
            min(1.0, float(r.get("overlap") or 0) / 60.0),
            float(r.get("confidence") or 1.0),
        ], np.float32)
        audio = (win[i].reshape(-1) if per_window
                 else np.concatenate([win[i, :3].mean(0),
                                      win[i, 3:].mean(0)]))
        for b in range(n_bars):
            X.append(np.concatenate([
                audio, scal, onehot,
                np.array([b / max(1, n_bars)], np.float32)]))
            Y.append(curves[:, b])
            meta.append((r, b, n_bars))
    return (np.stack(X).astype(np.float32),
            np.stack(Y).astype(np.float32), meta)


def fit(X, Y, dev, epochs=80, seed=7, wd=1e-3):
    torch.manual_seed(seed)
    mu = X.mean(0)
    sd = X.std(0) + 1e-6
    m = T.Policy(X.shape[1]).to(dev)
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=wd)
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
    pair_paths = ["data/pair_windows.npz", "data/pair_windows_real.npz"]
    metas, win = load_local(pair_paths)
    rows = [json.loads(l) for l in Path(
        "data/action_trajectories.jsonl").open(encoding="utf-8") if l.strip()]
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = {}
    for name, per_window in (("mean_audio", False), ("per_window", True)):
        X, Y, meta = feats(rows, metas, win, per_window=per_window)
        groups = [str(m[0].get("mix_id") or "") for m in meta]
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
        out[name] = {"lomo_mae": round(float(np.mean(maes)), 4),
                     "baseline": round(float(np.mean(base)), 4),
                     "dim": int(X.shape[1]), "folds": len(maes)}
        print(name, out[name], flush=True)
    Path("data/control_local_compare.json").write_text(
        json.dumps(out, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
