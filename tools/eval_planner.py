"""РџСЂРѕРІРµСЂРєР° РїР»Р°РЅРёСЂРѕРІС‰РёРєР° РЅР° СЂРµР°Р»СЊРЅС‹С… РїРµСЂРµС…РѕРґР°С….

Р”Р»СЏ РєР°Р¶РґРѕРіРѕ РєР»РёРїР° СЂРµРЅРґРµСЂРёРј РєР°РЅРґРёРґР°С‚РѕРІ (learned / equalpower / Р°СЂС…РµС‚РёРїС‹)
Рё СЃСЂР°РІРЅРёРІР°РµРј:
- normalized render loss Рє СЂРµР°Р»СЊРЅРѕРјСѓ РјРёРєСЃСѓ (oracle);
- critic score;
- seamlessness score.

РЎРјРѕС‚СЂРёРј, РІС‹Р±РёСЂР°РµС‚ Р»Рё РїР»Р°РЅРёСЂРѕРІС‰РёРє РєР°РЅРґРёРґР°С‚РѕРІ Р»СѓС‡С€Рµ С„РёРєСЃРёСЂРѕРІР°РЅРЅРѕР№ РєСЂРёРІРѕР№.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from scipy.stats import spearmanr

from autodj.dj_render import SpectralMixer, torch
from autodj.transition_policy import (CriticScorer, candidates, curves_from_plan,
                            load_archetypes)
from autodj.seamlessness import metrics as seam_metrics
from tools.train_policy_render import HOP, crop, load_cache, loss_fn_norm

SR = 44100


def main() -> int:
    rows = load_cache()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mixer = SpectralMixer(sr=SR).to(dev)
    scorer = CriticScorer()
    arch = load_archetypes()
    cands = candidates(arch)
    print("candidates", list(cands))
    per_name = {k: [] for k in cands}
    oracle, learned, chosen_c, chosen_s, chosen_t = [], [], [], [], []
    corr_c, corr_s = [], []
    for i, r in enumerate(rows, 1):
        n_full = min(len(r["a"]), len(r["b"]), len(r["m"]))
        n = min(n_full, int(20 * SR))
        a, b, m = crop(r, 0, n, dev)
        nf = n // HOP + 1
        names, losses, cs, ss = [], [], [], []
        with torch.no_grad():
            for name, cv in cands.items():
                ga, gb, ea, eb = curves_from_plan(cv, nf)
                out = mixer(a, b,
                            torch.tensor(ga, device=dev),
                            torch.tensor(gb, device=dev),
                            torch.tensor(ea, device=dev, dtype=torch.float32),
                            torch.tensor(eb, device=dev, dtype=torch.float32))
                n2 = min(out.shape[1], m.shape[1])
                loss = float(loss_fn_norm(out[:, :n2], m[:, :n2], dev))
                y = out[0].detach().cpu().numpy()
                c = scorer.score(y)
                s = seam_metrics(y, r["a"][:n], r["b"][:n])["score"]
                names.append(name)
                losses.append(loss)
                cs.append(c)
                ss.append(s)
                per_name[name].append(loss)
        losses = np.array(losses)
        cs = np.array(cs)
        ss = np.array(ss)
        oracle.append(float(losses.min()))
        learned.append(float(losses[names.index("learned")]))
        chosen_c.append(float(losses[int(np.argmax(cs))]))
        chosen_s.append(float(losses[int(np.argmax(ss))]))
        cs_n = (cs - cs.mean()) / (cs.std() + 1e-6)
        ss_n = (ss - ss.mean()) / (ss.std() + 1e-6)
        chosen_t.append(float(losses[int(np.argmax(cs_n + ss_n))]))
        if len(set(cs.round(4))) > 1:
            corr_c.append(spearmanr(cs, -losses).correlation)
        if len(set(ss.round(4))) > 1:
            corr_s.append(spearmanr(ss, -losses).correlation)
        if i % 10 == 0:
            print(f"{i}/{len(rows)}", flush=True)
    out = {
        "clips": len(rows),
        "per_candidate_loss": {k: round(float(np.mean(v)), 4)
                               for k, v in per_name.items()},
        "oracle_best": round(float(np.mean(oracle)), 4),
        "learned": round(float(np.mean(learned)), 4),
        "chosen_critic": round(float(np.mean(chosen_c)), 4),
        "chosen_seam": round(float(np.mean(chosen_s)), 4),
        "chosen_total": round(float(np.mean(chosen_t)), 4),
        "spearman_critic": round(float(np.mean([x for x in corr_c
                                                if np.isfinite(x)] or [0])), 3),
        "spearman_seam": round(float(np.mean([x for x in corr_s
                                              if np.isfinite(x)] or [0])), 3),
    }
    print(json.dumps(out, indent=1))
    Path("data/planner_eval.json").write_text(json.dumps(out, indent=1),
                                              encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
