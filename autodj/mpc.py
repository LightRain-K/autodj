"""MPC v0: РїРѕРёСЃРє Р»СѓС‡С€РµРіРѕ РїР»Р°РЅР° РїРµСЂРµС…РѕРґР° РїРѕ РєР°РЅРґРёРґР°С‚Р°Рј Рё СЃРґРІРёРіР°Рј РІС…РѕРґР°.

РџРѕРєР° РіР»СѓР±РёРЅР° 1 (РѕРґРёРЅ РїРµСЂРµС…РѕРґ): Р°СЂС…РµС‚РёРїС‹ Г— СЃРґРІРёРі B РЅР° В±1 С‚Р°РєС‚.
Score = РєСЂРёС‚РёРє + seamlessness; С„СѓРЅРєС†РёСЋ score РјРѕР¶РЅРѕ Р·Р°РјРµРЅРёС‚СЊ РЅР° world model.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from autodj.dj_render import SpectralMixer, torch
from autodj.transition_policy import (CriticScorer, candidates, curves_from_plan,
                            load_archetypes)
from autodj.seamlessness import metrics as seam_metrics

SR = 44100


def search_transition(a: np.ndarray, b: np.ndarray, bpm: float,
                      scorer: CriticScorer | None = None,
                      archetypes: dict | None = None,
                      shift_bars: tuple[int, ...] = (-1, 0, 1),
                      beam: int = 3,
                      weights: tuple[float, float] = (0.6, 1.0)) -> list[dict]:
    dev = scorer.device if scorer is not None else torch.device("cpu")
    mixer = SpectralMixer(sr=SR).to(dev)
    bar = 4 * 60.0 / max(1.0, bpm)
    shift = int(round(bar * SR))
    n = min(len(a), len(b))
    at = torch.tensor(a[:n], device=dev).unsqueeze(0)
    nf = n // 512 + 1
    results = []
    for name, cv in candidates(archetypes or load_archetypes()).items():
        ga, gb, ea, eb = curves_from_plan(cv, nf)
        gats = [torch.tensor(ga, device=dev),
                torch.tensor(gb, device=dev),
                torch.tensor(ea, device=dev, dtype=torch.float32),
                torch.tensor(eb, device=dev, dtype=torch.float32)]
        for sb in shift_bars:
            off = sb * shift
            if off >= 0:
                bs = np.pad(b[:n - off], (off, 0))
            else:
                bs = np.pad(b[-off:n], (0, -off))
            bt = torch.tensor(bs[:n], device=dev).unsqueeze(0)
            with torch.no_grad():
                out = mixer(at, bt, *gats)
            y = out[0].detach().cpu().numpy()
            crit = scorer.score(y) if scorer is not None else 0.5
            seam = seam_metrics(y, a[:n], b[:n])["score"]
            total = weights[0] * crit + weights[1] * seam
            results.append({"name": name, "shift_bars": sb,
                            "critic": round(crit, 4), "seam": seam,
                            "total": round(float(total), 4)})
    results.sort(key=lambda x: -x["total"])
    return results[:beam]


def main() -> int:
    import json
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from tools.train_policy_render import load_cache

    rows = load_cache()
    if not rows:
        print("РЅРµС‚ РєР»РёРїРѕРІ")
        return 0
    r = rows[0]
    bpm = float(r["meta"].get("bpm_mix") or 120.0)
    n = min(len(r["a"]), len(r["b"]), 20 * SR)
    res = search_transition(r["a"][:n], r["b"][:n], bpm,
                            scorer=CriticScorer())
    print(json.dumps(res, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
