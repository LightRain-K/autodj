"""Сравнение weak vs calibrated на полной длине: raw и normalized loss."""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from autodj.dj_render import SpectralMixer, curves_from_actions
from autodj.torch_env import ensure_torch
from tools.train_policy_render import (HOP, baseline, crop, load_cache,
                                       loss_fn, loss_fn_norm)

torch = ensure_torch()
SR = 44100


def load(path):
    return {(r.get("mix_id"), r.get("track_a"), r.get("track_b")): r
            for r in map(json.loads, open(path, encoding="utf-8"))}


def main() -> int:
    rows = load_cache()
    weak = load("data/action_trajectories.jsonl")
    cal = load("data/refined_actions.jsonl")
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mixer = SpectralMixer(sr=SR).to(dev)
    res = {k: {"raw": [], "norm": []} for k in ("weak", "cal", "base")}
    for r in rows:
        key = (r["meta"]["mix_id"], r["meta"]["track_a"],
               r["meta"]["track_b"])
        if key not in weak or key not in cal:
            continue
        n_full = min(len(r["a"]), len(r["b"]), len(r["m"]))
        if n_full < 4 * SR:
            continue
        a, b, m = crop(r, 0, n_full, dev)
        nf = n_full // HOP + 1
        outs = {}
        ok = True
        for tag, rec in (("weak", weak[key]), ("cal", cal[key])):
            try:
                ga, gb, ea, eb = curves_from_actions(
                    rec["actions"], float(r["meta"]["bpm_mix"]), n_full,
                    hop=HOP, sr=SR)
            except Exception:
                ok = False
                break
            nf2 = min(nf, ga.numel())
            outs[tag] = mixer(a, b, ga[:nf2].to(dev), gb[:nf2].to(dev),
                              ea[:, :nf2].to(dev), eb[:, :nf2].to(dev))
        if not ok:
            continue
        bga, bgb, bea, beb = baseline(nf, nf, 0, dev)
        outs["base"] = mixer(a, b, bga, bgb, bea, beb)
        with torch.no_grad():
            for tag, out in outs.items():
                n = min(out.shape[1], m.shape[1])
                res[tag]["raw"].append(float(loss_fn(out[:, :n], m[:, :n], dev)))
                res[tag]["norm"].append(float(loss_fn_norm(out[:, :n], m[:, :n], dev)))
    out = {}
    for tag in ("weak", "cal", "base"):
        out[tag] = {k: round(float(np.mean(v)), 4) for k, v in res[tag].items()}
    out["cal_win_raw_pct"] = round(100 * float(np.mean(
        np.array(res["cal"]["raw"]) < np.array(res["weak"]["raw"]))), 1)
    out["cal_win_base_raw_pct"] = round(100 * float(np.mean(
        np.array(res["cal"]["raw"]) < np.array(res["base"]["raw"]))), 1)
    out["cal_win_base_norm_pct"] = round(100 * float(np.mean(
        np.array(res["cal"]["norm"]) < np.array(res["base"]["norm"]))), 1)
    out["clips"] = len(res["weak"]["raw"])
    print(json.dumps(out, indent=1))
    Path("data/calibrated_eval.json").write_text(json.dumps(out, indent=1),
                                                 encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
