"""Качество каждой реальной траектории: round-trip против equal-power.

Для каждого клипа рендерим его реальные кривые и сравниваем с equal-power
через scale-invariant loss. Если реальные кривые хуже equal-power — метка
шумная. Дополнительно учитываем confidence экстрактора.

Выход `data/clip_quality.json`:
  key -> {loss_real, loss_eq, conf, keep, weight}

    python tools/eval_clip_quality.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from autodj.dj_render import SpectralMixer, curves_from_actions  # noqa: E402
from autodj.torch_env import ensure_torch  # noqa: E402
from tools.train_policy_render import HOP, SR, baseline, loss_fn_norm  # noqa: E402

OUT = Path("data/clip_quality.json")


def main() -> int:
    torch = ensure_torch()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    traj = [json.loads(x) for x in Path(
        "data/action_trajectories.jsonl").read_text(
            encoding="utf-8").splitlines() if x.strip()]
    mixer = SpectralMixer(sr=SR).to(dev)
    res, keep = {}, 0
    files = sorted(Path("data/transition_cache").glob("*.npz"))
    for n_done, p in enumerate(files, 1):
        k = int(p.stem)
        if k >= len(traj):
            continue
        rec = traj[k]
        z = np.load(p, allow_pickle=False)
        meta = json.loads(str(z["meta"]))
        key = f"{meta.get('mix_id')}|{meta.get('track_a')}|{meta.get('track_b')}"
        a = torch.tensor(z["a"], device=dev).unsqueeze(0)
        b = torch.tensor(z["b"], device=dev).unsqueeze(0)
        m = torch.tensor(z["m"], device=dev).unsqueeze(0)
        n = m.shape[1]
        try:
            ga, gb, ea, eb = curves_from_actions(
                rec.get("actions") or [], float(meta.get("bpm_mix") or 120.0),
                n, HOP, SR)
            out = mixer(a, b,
                        torch.tensor(np.asarray(ga, np.float32), device=dev),
                        torch.tensor(np.asarray(gb, np.float32), device=dev),
                        torch.tensor(np.asarray(ea, np.float32), device=dev),
                        torch.tensor(np.asarray(eb, np.float32), device=dev))
            lr = float(loss_fn_norm(out, m, dev))
        except Exception as e:  # noqa: BLE001
            print(f"skip {p.name}: {e}")
            continue
        nf = n // HOP + 1
        bga, bgb, bea, beb = baseline(nf, nf, 0, dev)
        le = float(loss_fn_norm(mixer(a, b, bga, bgb, bea, beb), m, dev))
        conf = float(rec.get("confidence") or 0.0)
        good = lr < le * 0.98 and conf >= 0.55
        res[key] = {"loss_real": round(lr, 4), "loss_eq": round(le, 4),
                    "conf": round(conf, 3), "keep": bool(good),
                    "weight": round(min(1.0, max(0.15, conf)), 3)}
        keep += int(good)
        if n_done % 25 == 0:
            print(f"{n_done}/{len(files)} keep={keep}", flush=True)
    OUT.write_text(json.dumps(res, ensure_ascii=False, indent=0),
                   encoding="utf-8")
    print(f"clips={len(res)} keep={keep} ({100 * keep / max(1, len(res)):.0f}%)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
