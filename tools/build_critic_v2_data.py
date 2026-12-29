"""Critic v2: 20-СЃРµРєСѓРЅРґРЅС‹Р№ РєРѕРЅС‚РµРєСЃС‚ Рё РЅРµРіР°С‚РёРІС‹ РІ РѕРґРЅРѕРј РґРѕРјРµРЅРµ.

Positives: СЂРµР°Р»СЊРЅС‹Р№ РјРёРєСЃ.
Negatives:
  - mean_real render (РґРѕРјРµРЅ-РјР°С‚С‡РёРЅРі),
  - equal-power render,
  - СЃРґРІРёРЅСѓС‚РѕРµ СЂРµР°Р»СЊРЅРѕРµ РѕРєРЅРѕ С‚РѕРіРѕ Р¶Рµ РјРёРєСЃР° (С‚РѕС‚ Р¶Рµ РґРѕРјРµРЅ),
  - wrong-B render.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from autodj.dj_render import SpectralMixer, torch
from autodj.transition_policy import curves_from_plan, load_archetypes
from autodj.torch_env import ensure_torch
from tools.build_critic_data import logmel, match_domain
from tools.build_transition_cache import _read
from tools.train_policy_render import HOP, crop, load_cache

torch = ensure_torch()
SR = 44100
MAX_SEC = 20.0


def main() -> int:
    rows = load_cache()
    traj = {(r.get("mix_id"), r.get("track_a"), r.get("track_b")): r
            for r in map(json.loads, open(
                "data/action_trajectories.jsonl", encoding="utf-8"))}
    arch = load_archetypes()
    mean_plan = arch["mean_real"]
    eq_plan = None
    from autodj.transition_policy import equalpower_plan

    eq_plan = equalpower_plan()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mixer = SpectralMixer(sr=SR).to(dev)
    mels, labels, kinds, groups = [], [], [], []
    rng = np.random.RandomState(7)
    for i, r in enumerate(rows):
        key = (r["meta"]["mix_id"], r["meta"]["track_a"],
               r["meta"]["track_b"])
        rec = traj.get(key) or {}
        n_full = min(len(r["a"]), len(r["b"]), len(r["m"]))
        n = min(n_full, int(MAX_SEC * SR))
        if n < 4 * SR:
            continue
        a, b, m = crop(r, 0, n, dev)
        nf = n // HOP + 1
        t0 = float(rec.get("mix_time") or 0.0)
        ov = float(rec.get("overlap") or n / SR)
        # СЃРґРІРёРЅСѓС‚РѕРµ СЂРµР°Р»СЊРЅРѕРµ РѕРєРЅРѕ С‚РѕРіРѕ Р¶Рµ РјРёРєСЃР°
        shift = min(max(2.0, ov * 0.4), max(2.0, ov - 2.0))
        mix_path = Path("data/mixes") / f"{r['meta']['mix_id']}.mp3"
        shifted = _read(mix_path, t0 + shift, n / SR)
        cand_idx = [j for j, q in enumerate(rows)
                    if q["meta"]["mix_id"] != r["meta"]["mix_id"]
                    and len(q["b"]) >= n]
        j = cand_idx[rng.randint(0, len(cand_idx))] if cand_idx else i
        bw = torch.tensor(rows[j]["b"][:n], device=dev).unsqueeze(0)
        outs = {"real": m}
        for name, plan in (("mean_real", mean_plan), ("equalpower", eq_plan)):
            ga, gb, ea, eb = curves_from_plan(plan, nf)
            with torch.no_grad():
                outs[name] = mixer(
                    a, b, torch.tensor(ga, device=dev),
                    torch.tensor(gb, device=dev),
                    torch.tensor(ea, device=dev, dtype=torch.float32),
                    torch.tensor(eb, device=dev, dtype=torch.float32))
        with torch.no_grad():
            gaw, gbw, eaw, ebw = curves_from_plan(mean_plan, nf)
            outs["wrong_b"] = mixer(
                a, bw, torch.tensor(gaw, device=dev),
                torch.tensor(gbw, device=dev),
                torch.tensor(eaw, device=dev, dtype=torch.float32),
                torch.tensor(ebw, device=dev, dtype=torch.float32))
        for kind, y in outs.items():
            wav = y[0].detach().cpu().numpy()
            if kind not in ("real", "shift_real"):
                wav = match_domain(wav, m[0].detach().cpu().numpy())
            mels.append(logmel(wav))
            labels.append(0 if kind == "real" else 1)
            kinds.append(kind)
            groups.append(str(r["meta"]["mix_id"]))
        if shifted.size >= n:
            wav = shifted[:n]
            mels.append(logmel(wav))
            labels.append(1)
            kinds.append("shift_real")
            groups.append(str(r["meta"]["mix_id"]))
        if (i + 1) % 10 == 0:
            print(f"{i + 1}/{len(rows)}", flush=True)
    T = max(x.shape[1] for x in mels)
    arr = np.zeros((len(mels), 64, T), np.float16)
    for k, x in enumerate(mels):
        arr[k, :, :x.shape[1]] = x
    np.savez_compressed("data/critic_v2_data.npz", mel=arr,
                        label=np.array(labels, np.int8),
                        kind=np.array(kinds), group=np.array(groups))
    print(json.dumps({"examples": len(mels), "T": int(T),
                      "real": int((np.array(labels) == 0).sum())}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
