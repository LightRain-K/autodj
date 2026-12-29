"""Retrieval-РїР»Р°РЅРёСЂРѕРІС‰РёРє: РїР»Р°РЅ РѕС‚ РїРѕС…РѕР¶РµРіРѕ СЂРµР°Р»СЊРЅРѕРіРѕ РїРµСЂРµС…РѕРґР°.

LOMO РїРѕ РјРёРєСЃР°Рј: РґР»СЏ val-РєР»РёРїР° РёС‰РµРј Р±Р»РёР¶Р°Р№С€РёРµ train-РїРµСЂРµС…РѕРґС‹ РїРѕ MERT A/B +
BPM/key, Р±РµСЂС‘Рј РёС… РєСЂРёРІС‹Рµ (k=1 Рё k=3) Рё СЃСЂР°РІРЅРёРІР°РµРј render loss СЃ mean_real.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from autodj.dj_render import SpectralMixer, torch
from autodj.transition_policy import curves_from_plan
from tools.train_policy_render import HOP, crop, load_cache, loss_fn_norm

SR = 44100
Q = 24


def plan_of(rec):
    import tools.train_control_policy as T

    a = rec.get("actions") or []
    if not a:
        return None
    c = T._bar_curves(a, T._n_bars(a))
    n = c.shape[1]
    xs = np.linspace(0, n - 1, n)
    xq = np.linspace(0, n - 1, Q)
    return np.stack([np.interp(xq, xs, c[i]) for i in range(8)])


def main() -> int:
    rows = load_cache()
    traj = {(r.get("mix_id"), r.get("track_a"), r.get("track_b")): r
            for r in map(json.loads, open(
                "data/action_trajectories.jsonl", encoding="utf-8"))}
    items = []
    for r in rows:
        key = (r["meta"]["mix_id"], r["meta"]["track_a"],
               r["meta"]["track_b"])
        p = plan_of(traj.get(key) or {})
        if p is None:
            continue
        items.append((r, p))
    groups = sorted({r["meta"]["mix_id"] for r, _ in items})
    fold_of = {g: i % 5 for i, g in enumerate(groups)}
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mixer = SpectralMixer(sr=SR).to(dev)
    res = {"k1": [], "k3": [], "mean": [], "oracle": []}
    for i, (r, p) in enumerate(items, 1):
        g = fold_of[r["meta"]["mix_id"]]
        tr = [x for x in items if fold_of[x[0]["meta"]["mix_id"]] != g]
        if not tr:
            continue
        a_vec = r["feat"][:3].mean(0)
        b_vec = r["feat"][3:].mean(0)
        bpm = float(r["meta"].get("bpm_mix") or 120.0)
        scored = []
        for q, qp in tr:
            sa = float(a_vec @ q["feat"][:3].mean(0)
                       / (np.linalg.norm(a_vec)
                          * np.linalg.norm(q["feat"][:3].mean(0)) + 1e-9))
            sb = float(b_vec @ q["feat"][3:].mean(0)
                       / (np.linalg.norm(b_vec)
                          * np.linalg.norm(q["feat"][3:].mean(0)) + 1e-9))
            qb = float(q["meta"].get("bpm_mix") or 120.0)
            bd = abs(np.log2(max(1e-3, qb) / max(1e-3, bpm)))
            scored.append((sa + sb - 0.5 * bd, qp))
        scored.sort(key=lambda x: -x[0])
        mean_plan = np.mean([qp for _, qp in tr], axis=0)
        n = min(len(r["a"]), len(r["b"]), len(r["m"]), int(20 * SR))
        a, b, m = crop(r, 0, n, dev)
        nf = n // HOP + 1
        losses = {}
        for tag, plan in (("k1", scored[0][1]),
                          ("k3", np.mean([qp for _, qp in scored[:3]],
                                         axis=0)),
                          ("mean", mean_plan)):
            ga, gb, ea, eb = curves_from_plan(plan, nf)
            with torch.no_grad():
                out = mixer(a, b,
                            torch.tensor(ga, device=dev),
                            torch.tensor(gb, device=dev),
                            torch.tensor(ea, device=dev, dtype=torch.float32),
                            torch.tensor(eb, device=dev, dtype=torch.float32))
            n2 = min(out.shape[1], m.shape[1])
            losses[tag] = float(loss_fn_norm(out[:, :n2], m[:, :n2], dev))
        for k, v in losses.items():
            res[k].append(v)
        # oracle РїРѕ train-РїР»Р°РЅР°Рј (РІРµСЂС…РЅСЏСЏ РіСЂР°РЅРёС†Р° retrieval)
        best = 1e9
        for _, qp in scored[:10]:
            ga, gb, ea, eb = curves_from_plan(qp, nf)
            with torch.no_grad():
                out = mixer(a, b,
                            torch.tensor(ga, device=dev),
                            torch.tensor(gb, device=dev),
                            torch.tensor(ea, device=dev, dtype=torch.float32),
                            torch.tensor(eb, device=dev, dtype=torch.float32))
            n2 = min(out.shape[1], m.shape[1])
            best = min(best, float(loss_fn_norm(out[:, :n2], m[:, :n2], dev)))
        res["oracle"].append(best)
        if i % 10 == 0:
            print(f"{i}/{len(items)}", flush=True)
    out = {k: round(float(np.mean(v)), 4) for k, v in res.items()}
    out["clips"] = len(res["k1"])
    print(json.dumps(out, indent=1))
    Path("data/retrieval_plan_eval.json").write_text(json.dumps(out, indent=1),
                                                     encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
