"""Финальная проверка weak-траекторий на полной длине перехода.

Для каждого клипа рендерим все действия поверх всего перехода (<=30 c)
и сравниваем с equal-power при scale-invariant loss.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from autodj.dj_render import SpectralMixer, curves_from_actions
from autodj.torch_env import ensure_torch
from tools.train_policy_render import HOP, baseline, crop, load_cache, loss_fn_norm

torch = ensure_torch()
SR = 44100


def main() -> int:
    rows = load_cache()
    acts = {(r.get("mix_id"), r.get("track_a"), r.get("track_b")): r
            for r in map(json.loads, open(
                "data/action_trajectories.jsonl", encoding="utf-8"))}
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mixer = SpectralMixer(sr=SR).to(dev)
    learned, base, wins = [], [], 0
    used = 0
    for r in rows:
        key = (r["meta"]["mix_id"], r["meta"]["track_a"],
               r["meta"]["track_b"])
        rec = acts.get(key)
        if not rec or not rec.get("actions"):
            continue
        n_full = min(len(r["a"]), len(r["b"]), len(r["m"]))
        if n_full < 4 * SR:
            continue
        a, b, m = crop(r, 0, n_full, dev)
        nf = n_full // HOP + 1
        try:
            ga, gb, ea, eb = curves_from_actions(
                rec["actions"], float(r["meta"]["bpm_mix"]), n_full,
                hop=HOP, sr=SR)
        except Exception:
            continue
        ga = ga[:nf].to(dev)
        gb = gb[:nf].to(dev)
        ea = ea[:, :nf].to(dev)
        eb = eb[:, :nf].to(dev)
        nf2 = min(nf, ga.numel())
        ga, gb = ga[:nf2], gb[:nf2]
        ea, eb = ea[:, :nf2], eb[:, :nf2]
        with torch.no_grad():
            lw = float(loss_fn_norm(mixer(a, b, ga, gb, ea, eb), m, dev))
            bga, bgb, bea, beb = baseline(nf2, nf, 0, dev)
            lb = float(loss_fn_norm(
                mixer(a, b, bga, bgb, bea, beb), m, dev))
        learned.append(lw)
        base.append(lb)
        wins += int(lw < lb)
        used += 1
    print("clips", used)
    print("full-transition weak", round(float(np.mean(learned)), 4),
          "baseline", round(float(np.mean(base)), 4),
          "gain %", round(100 * (1 - np.mean(learned) / np.mean(base)), 1),
          "win rate %", round(100 * wins / max(1, used), 1))
    Path("data/full_transition_eval.json").write_text(json.dumps({
        "clips": used,
        "weak": round(float(np.mean(learned)), 4),
        "baseline": round(float(np.mean(base)), 4),
        "gain_pct": round(100 * (1 - np.mean(learned) / np.mean(base)), 1),
        "win_rate_pct": round(100 * wins / max(1, used), 1),
    }, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
