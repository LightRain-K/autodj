"""Калибровка weak-траекторий по уровню реального микса.

Форма кривых сохраняется, подбирается только общий масштаб гейнов, чтобы
рендер совпадал с миксом по громкости. Это исправляет refined-метки без
вырождения «оба канала громко».
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from autodj.dj_render import SpectralMixer, curves_from_actions, torch
from tools.build_transition_cache import _read, _stretch
from tools.refine_actions import _to_actions
from tools.train_policy_render import loss_fn

SR = 44100


def calibrate(rec: dict, dev) -> dict | None:
    mix_path = Path("data/mixes") / f"{rec['mix_id']}.mp3"
    pa = Path("data/tracks") / f"{rec['track_a']}.mp3"
    pb = Path("data/tracks") / f"{rec['track_b']}.mp3"
    if not (mix_path.exists() and pa.exists() and pb.exists()):
        return None
    t0 = float(rec.get("mix_time") or 0.0)
    ov = min(float(rec.get("overlap") or 0.0), 30.0)
    if ov < 4.0:
        return None
    bpm = float(rec.get("bpm_mix") or rec.get("bpm_a") or 120.0)
    ra = bpm / max(1.0, float(rec.get("bpm_a") or bpm))
    rb = bpm / max(1.0, float(rec.get("bpm_b") or bpm))
    A = _stretch(_read(pa, float(rec.get("a_pos_at_b") or 0.0),
                       ov * ra), int(ov * SR))
    B = _stretch(_read(pb, float(rec.get("b_in_pos") or 0.0),
                       ov * rb), int(ov * SR))
    M = _read(mix_path, t0, ov)
    n = min(A.size, B.size, M.size)
    if n < 2 * SR:
        return None
    ga, gb, ea, eb = curves_from_actions(rec.get("actions") or [], bpm, n,
                                         hop=512, sr=SR)
    mixer = SpectralMixer(sr=SR).to(dev)
    with torch.no_grad():
        a = torch.tensor(A[:n], device=dev).unsqueeze(0)
        b = torch.tensor(B[:n], device=dev).unsqueeze(0)
        out = mixer(a, b, ga.to(dev), gb.to(dev), ea.to(dev), eb.to(dev))
    pred = out[0].detach().cpu().numpy()
    target = M[:n]
    rp = float(np.sqrt(np.mean(pred ** 2)) + 1e-9)
    rt = float(np.sqrt(np.mean(target ** 2)) + 1e-9)
    scale = float(np.clip(rt / rp, 0.5, 1.45))
    ga2 = np.clip(ga.numpy() * scale, 0.0, 1.5)
    gb2 = np.clip(gb.numpy() * scale, 0.0, 1.5)
    with torch.no_grad():
        tgt = torch.tensor(target, device=dev).unsqueeze(0)
        weak_out = torch.tensor(pred, device=dev).unsqueeze(0)
        lw = float(loss_fn(weak_out, tgt, dev))
        o2 = mixer(a, b, torch.tensor(ga2, device=dev),
                   torch.tensor(gb2, device=dev), ea.to(dev), eb.to(dev))
        ls = float(loss_fn(o2, tgt, dev))
    if ls >= lw:
        return {**rec, "calibrated": False, "gain_scale": 1.0}
    bar = 4 * 60.0 / max(1.0, bpm)
    n_bars = max(1, int(ov / bar))
    actions = _to_actions(ga2, gb2, ea.numpy(), eb.numpy(), bpm, n_bars)
    return {**rec, "actions": actions, "calibrated": True,
            "gain_scale": round(scale, 3),
            "confidence": rec.get("confidence")}


def main() -> int:
    import argparse

    p = argparse.ArgumentParser("calibrate_actions")
    p.add_argument("--trajectories", default="data/action_trajectories.jsonl")
    p.add_argument("--out", default="data/refined_actions.jsonl")
    p.add_argument("--identity", action="store_true",
                   help="refinement disabled: copy weak trajectories")
    args = p.parse_args()
    rows = [json.loads(l) for l in Path(args.trajectories).open(
        encoding="utf-8") if l.strip()]
    if args.identity:
        out = Path(args.out)
        with out.open("w", encoding="utf-8") as f:
            for r in rows:
                r = dict(r)
                r["calibrated"] = False
                r["note"] = "identity: refinement disabled"
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"copied {len(rows)} weak → {out}")
        return 0
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = Path(args.out)
    done = 0
    with out.open("w", encoding="utf-8") as f:
        for i, r in enumerate(rows, 1):
            try:
                res = calibrate(r, dev)
            except Exception as e:  # noqa: BLE001
                print(f"skip {i}: {type(e).__name__}: {e}", flush=True)
                continue
            if res is None:
                continue
            f.write(json.dumps(res, ensure_ascii=False) + "\n")
            done += 1
            print(f"{i}/{len(rows)} scale={res['gain_scale']}", flush=True)
    print(f"done {done} → {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
