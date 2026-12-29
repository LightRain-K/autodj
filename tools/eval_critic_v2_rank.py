"""РџСЂРѕРІРµСЂРєР° critic v2 РєР°Рє СЂР°РЅРєРµСЂР° Р°СЂС…РµС‚РёРїРѕРІ.

Р”Р»СЏ РєР°Р¶РґРѕРіРѕ held-out РєР»РёРїР° СЂРµРЅРґРµСЂРёРј РєР°РЅРґРёРґР°С‚РѕРІ, СЃС‡РёС‚Р°РµРј critic score
(fold-РјРѕРґРµР»СЊ) Рё normalized loss Рє СЂРµР°Р»СЊРЅРѕРјСѓ РјРёРєСЃСѓ, Р·Р°С‚РµРј Spearman.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from scipy.stats import spearmanr

from autodj.critic import CROP, Critic
from autodj.dj_render import SpectralMixer, torch
from autodj.transition_policy import candidates, curves_from_plan, load_archetypes
from tools.train_policy_render import HOP, crop, load_cache, loss_fn_norm

SR = 44100


def score(model, y, dev):
    from autodj.transition_policy import logmel

    m = logmel(y)
    if m.shape[1] > CROP:
        s = (m.shape[1] - CROP) // 2
        m = m[:, s:s + CROP]
    elif m.shape[1] < CROP:
        m = np.pad(m, ((0, 0), (0, CROP - m.shape[1])))
    m = (m - m.mean()) / (m.std() + 1e-6)
    x = torch.tensor(m, device=dev).unsqueeze(0).unsqueeze(0)
    with torch.no_grad():
        return float(torch.sigmoid(model(x)).item())


def main() -> int:
    rows = load_cache()
    groups = sorted({str(r["meta"]["mix_id"]) for r in rows})
    fold_of = {g: i % 5 for i, g in enumerate(groups)}
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mixer = SpectralMixer(sr=SR).to(dev)
    cands = candidates(load_archetypes())
    models = {}
    corrs = []
    per_name = {k: [] for k in cands}
    for i, r in enumerate(rows, 1):
        k = fold_of[str(r["meta"]["mix_id"])]
        if k not in models:
            p = Path(f"data/critic_v2_fold{k}.pt")
            if not p.exists():
                continue
            m = Critic().to(dev)
            m.load_state_dict(torch.load(str(p), map_location=dev,
                                         weights_only=False)["state"])
            m.eval()
            models[k] = m
        model = models.get(k)
        if model is None:
            continue
        n = min(len(r["a"]), len(r["b"]), len(r["m"]), int(20 * SR))
        a, b, m = crop(r, 0, n, dev)
        nf = n // HOP + 1
        cs, ls, names = [], [], []
        with torch.no_grad():
            for name, cv in cands.items():
                ga, gb, ea, eb = curves_from_plan(cv, nf)
                out = mixer(a, b,
                            torch.tensor(ga, device=dev),
                            torch.tensor(gb, device=dev),
                            torch.tensor(ea, device=dev, dtype=torch.float32),
                            torch.tensor(eb, device=dev, dtype=torch.float32))
                n2 = min(out.shape[1], m.shape[1])
                ls.append(float(loss_fn_norm(out[:, :n2], m[:, :n2], dev)))
                cs.append(score(model, out[0].detach().cpu().numpy(), dev))
                names.append(name)
                per_name[name].append(ls[-1])
        cs = np.array(cs)
        ls = np.array(ls)
        if len(set(cs.round(5))) > 1:
            corrs.append(spearmanr(cs, -ls).correlation)
        if i % 10 == 0:
            print(f"{i}/{len(rows)}", flush=True)
    out = {"clips": len(corrs),
           "mean_spearman": round(float(np.mean([c for c in corrs
                                                 if np.isfinite(c)] or [0])), 3),
           "per_candidate_loss": {k: round(float(np.mean(v)), 4)
                                  for k, v in per_name.items()},
           "folds": len(models)}
    print(json.dumps(out, indent=1))
    Path("data/critic_v2_rank.json").write_text(json.dumps(out, indent=1),
                                                encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
