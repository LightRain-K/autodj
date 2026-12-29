"""Проверка: средняя реальная DJ-кривая (weak) на holdout-миксах.

LOMO: строим средний план по train-миксам, рендерим на val-клипах
(start/center/end) и сравниваем с equal-power под scale-invariant loss.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from autodj.dj_render import SpectralMixer
from autodj.torch_env import ensure_torch
from tools.train_policy_render import (HOP, baseline, crop, load_cache,
                                       loss_fn_norm)

torch = ensure_torch()
SR = 44100
Q = 20


def plan_of(rec):
    import tools.train_control_policy as T

    actions = rec.get("actions") or []
    if not actions:
        return None
    c = T._bar_curves(actions, T._n_bars(actions))
    n = c.shape[1]
    xs = np.linspace(0, n - 1, n)
    xq = np.linspace(0, n - 1, Q)
    return np.stack([np.interp(xq, xs, c[i]) for i in range(8)])


def curves_from_plan(plan, nf, dev):
    P = torch.tensor(plan, device=dev, dtype=torch.float32)
    x = torch.linspace(0, Q - 1, nf, device=dev)
    i0 = torch.floor(x).long().clamp(0, Q - 2)
    f = (x - i0.float()).unsqueeze(0)
    c = P[:, i0] * (1 - f) + P[:, i0 + 1] * f
    return c[0], c[1], c[2:5], c[5:8]


def main() -> int:
    rows = load_cache()
    traj = {(r.get("mix_id"), r.get("track_a"), r.get("track_b")): r
            for r in map(json.loads, open(
                "data/action_trajectories.jsonl", encoding="utf-8"))}
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mixer = SpectralMixer(sr=SR).to(dev)
    plans = []
    for r in rows:
        key = (r["meta"]["mix_id"], r["meta"]["track_a"],
               r["meta"]["track_b"])
        p = plan_of(traj.get(key) or {})
        if p is not None:
            plans.append((r, p))
    mixes = sorted({r["meta"]["mix_id"] for r, _ in plans})
    fold_of = {m: i % 5 for i, m in enumerate(mixes)}
    learned, base, nclip = [], [], 0
    for k in range(5):
        tr = [p for r, p in plans if fold_of[r["meta"]["mix_id"]] != k]
        va = [(r, p) for r, p in plans if fold_of[r["meta"]["mix_id"]] == k]
        if not tr or not va:
            continue
        mean_plan = np.mean(tr, axis=0)
        with torch.no_grad():
            for r, p in va:
                n_full = min(len(r["a"]), len(r["b"]), len(r["m"]))
                n = min(n_full, int(6 * SR))
                for start in (0, (n_full - n) // 2, n_full - n):
                    a, b, m = crop(r, start, n, dev)
                    nf = n // HOP + 1
                    ga, gb, ea, eb = curves_from_plan(mean_plan, nf, dev)
                    learned.append(float(loss_fn_norm(
                        mixer(a, b, ga, gb, ea, eb), m, dev)))
                    bga, bgb, bea, beb = baseline(
                        nf, n_full // HOP + 1, start // HOP, dev)
                    base.append(float(loss_fn_norm(
                        mixer(a, b, bga, bgb, bea, beb), m, dev)))
                    nclip += 1
    print("clips", nclip, "mean-real-plan", round(float(np.mean(learned)), 4),
          "baseline", round(float(np.mean(base)), 4),
          "gain %", round(100 * (1 - np.mean(learned) / np.mean(base)), 1))
    Path("data/mean_real_plan_metrics.json").write_text(json.dumps({
        "clips": nclip,
        "learned": round(float(np.mean(learned)), 4),
        "baseline": round(float(np.mean(base)), 4),
        "gain_pct": round(100 * (1 - np.mean(learned) / np.mean(base)), 1),
    }, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
