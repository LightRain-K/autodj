"""Transition world model: предсказание «следующего» эмбеддинга без разметки.

Пока это честный baseline: по pre-окнам (что играет до перехода) предсказать
post-окна (что играет после), затем ранжировать реальные post-окна. Если
retrieval заметно выше случайного и выше identity-бейзлайна — модель реально
выучила направление перехода, а не просто скопировала окно.

Использование:
    python -m autodj.transitionmodel --windows data/real_windows_rf.npz \
        --windows real_windows.npz --out data/transition_model.npz --eval
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np


def load_windows(paths: list[str | Path]) -> dict:
    wins, sides, masks, mix_ids = [], [], [], []
    for p in paths:
        path = Path(p)
        if not path.exists():
            continue
        z = np.load(str(path), allow_pickle=False)
        wins.append(z["win"].astype(np.float32))
        sides.append(z["side"].astype(np.int64))
        masks.append(z["mask"].astype(bool))
        mix_ids.append(z["mix_id"].astype(str))
    if not wins:
        raise ValueError("нет real_windows*.npz")
    return {
        "win": np.concatenate(wins),
        "side": np.concatenate(sides),
        "mask": np.concatenate(masks),
        "mix_id": np.concatenate(mix_ids),
    }


def split_pre_post(data: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    win = data["win"]
    side = data["side"]
    pre = np.stack([
        (w[s == 0][:2].mean(axis=0) if (s == 0).sum() >= 2
         else w[s == 0].mean(axis=0) if (s == 0).any() else w.mean(axis=0))
        for w, s in zip(win, side)
    ])
    # t+10 — уже в основном следующий трек, меньше утечки из A
    post = np.stack([
        (w[s == 1][-1] if (s == 1).any() else w.mean(axis=0))
        for w, s in zip(win, side)
    ])
    return pre, post, data["mix_id"]


def _fit_ridge(P: np.ndarray, Q: np.ndarray, k: int = 64,
               lam: float = 1.0) -> dict:
    mu_p = P.mean(axis=0, keepdims=True)
    mu_q = Q.mean(axis=0, keepdims=True)
    Pc = P - mu_p
    Qc = Q - mu_q
    # PCA по pre
    try:
        _, s, vt = np.linalg.svd(Pc, full_matrices=False)
    except np.linalg.LinAlgError:
        k = min(k, max(1, min(P.shape) - 1))
        _, s, vt = np.linalg.svd(Pc, full_matrices=False)
    k = max(1, min(k, vt.shape[0]))
    V = vt[:k].T                      # (768, k)
    Z = Pc @ V                        # (n, k)
    W = np.linalg.solve(Z.T @ Z + lam * np.eye(k), Z.T @ Qc)
    return {"mu_p": mu_p, "mu_q": mu_q, "V": V, "W": W, "k": k}


def _predict(model: dict, P: np.ndarray) -> np.ndarray:
    return (P - model["mu_p"]) @ model["V"] @ model["W"] + model["mu_q"]


def _cos_matrix(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    A = A / (np.linalg.norm(A, axis=1, keepdims=True) + 1e-9)
    B = B / (np.linalg.norm(B, axis=1, keepdims=True) + 1e-9)
    return A @ B.T


def _metrics(sim: np.ndarray, exclude_self: bool = True) -> dict:
    n = sim.shape[0]
    rank = []
    for i in range(n):
        s = sim[i].copy()
        if exclude_self:
            s[i] = -np.inf
        # ранг правильного post (i)
        better = int((s > sim[i, i]).sum())
        rank.append(better + 1)
    rank = np.array(rank)
    return {
        "n": n,
        "recall@1": round(float((rank <= 1).mean()), 3),
        "recall@5": round(float((rank <= 5).mean()), 3),
        "median_rank": int(np.median(rank)),
        "mrr": round(float((1.0 / rank).mean()), 3),
    }


def evaluate(data: dict, k: int = 64, lam: float = 1.0,
             mode: str = "all") -> dict:
    pre, post, mixes = split_pre_post(data)
    uniq = sorted(set(mixes.tolist()))
    pred = np.zeros_like(post)
    for mix in uniq:
        va = mixes == mix
        tr = ~va
        if va.sum() == 0 or tr.sum() < 4:
            pred[va] = pre[va]
            continue
        model = _fit_ridge(pre[tr], post[tr], k=k, lam=lam)
        pred[va] = _predict(model, pre[va])
    if mode == "cross":
        # ранжируем только post из других миксов
        sim = _cos_matrix(pred, post)
        for i in range(len(mixes)):
            sim[i, mixes == mixes[i]] = -np.inf
        m = _metrics(sim, exclude_self=False)
    else:
        m = _metrics(_cos_matrix(pred, post))
    ident = _metrics(_cos_matrix(pre, post))
    # случайный уровень
    m["identity_recall@1"] = ident["recall@1"]
    m["identity_recall@5"] = ident["recall@5"]
    m["random_recall@1"] = round(1.0 / max(1, len(pre)), 3)
    m["mixes"] = len(set(mixes.tolist()))
    return m


def train(data: dict, out: str | Path = "data/transition_model.npz",
          k: int = 64, lam: float = 1.0) -> dict:
    pre, post, _ = split_pre_post(data)
    model = _fit_ridge(pre, post, k=k, lam=lam)
    np.savez_compressed(
        str(out),
        mu_p=model["mu_p"], mu_q=model["mu_q"],
        V=model["V"], W=model["W"], k=np.array([model["k"]]),
    )
    return {"out": str(out), "k": model["k"], "n": int(len(pre))}


def main(argv: list[str] | None = None) -> int:
    import argparse

    p = argparse.ArgumentParser("transitionmodel")
    p.add_argument("--windows", nargs="+",
                   default=["data/real_windows_rf.npz", "real_windows.npz"])
    p.add_argument("--out", default="data/transition_model.npz")
    p.add_argument("--k", type=int, default=64)
    p.add_argument("--lam", type=float, default=1.0)
    p.add_argument("--eval", action="store_true")
    args = p.parse_args(argv)
    data = load_windows(args.windows)
    print(f"transitions={len(data['win'])} mixes={len(set(data['mix_id']))}")
    if args.eval:
        for mode in ("all", "cross"):
            print(mode, json.dumps(evaluate(data, k=args.k, lam=args.lam,
                                            mode=mode), ensure_ascii=False))
    print(json.dumps(train(data, out=args.out, k=args.k, lam=args.lam),
                     ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
