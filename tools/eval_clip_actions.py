"""Фильтр clip-траекторий: реальный клип vs рендер actions vs equal-power."""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from autodj.dj_render import SpectralMixer, curves_from_actions, torch
from tools.build_transition_cache import _read, _stretch
from tools.train_policy_render import HOP, baseline, loss_fn_norm

SR = 44100


def main() -> int:
    import argparse

    p = argparse.ArgumentParser("eval_clip_actions")
    p.add_argument("--actions", default="data/clip_actions.jsonl")
    p.add_argument("--out", default="data/clip_actions_filtered.jsonl")
    p.add_argument("--min-gain", type=float, default=0.0)
    args = p.parse_args()
    rows = [json.loads(l) for l in Path(args.actions).open(
        encoding="utf-8") if l.strip()]
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mixer = SpectralMixer(sr=SR).to(dev)
    kept = []
    metrics = []
    for i, r in enumerate(rows, 1):
        clip = Path("data/real_clips_rf") / str(r.get("mix_id")) / str(
            r.get("clip") or "")
        ta = Path("data/tracks") / f"{r.get('track_a')}.mp3"
        tb = Path("data/tracks") / f"{r.get('track_b')}.mp3"
        if not (clip.exists() and ta.exists() and tb.exists()):
            continue
        ov = float(r.get("overlap") or 20.0)
        bpm = float(r.get("bpm_mix") or r.get("bpm_a") or 120.0)
        ra = bpm / max(1.0, float(r.get("bpm_a") or bpm))
        rb = bpm / max(1.0, float(r.get("bpm_b") or bpm))
        A = _stretch(_read(ta, float(r.get("a_pos_at_b") or 0.0), ov * ra),
                     int(ov * SR))
        B = _stretch(_read(tb, float(r.get("b_in_pos") or 0.0), ov * rb),
                     int(ov * SR))
        M = _read(clip, 0.0, ov)
        n = min(A.size, B.size, M.size)
        if n < 4 * SR:
            continue
        nf = n // HOP + 1
        try:
            ga, gb, ea, eb = curves_from_actions(
                r.get("actions") or [], bpm, n, hop=HOP, sr=SR)
        except Exception:
            continue
        nf2 = min(nf, ga.numel())
        a = torch.tensor(A[:n], device=dev).unsqueeze(0)
        b = torch.tensor(B[:n], device=dev).unsqueeze(0)
        m = torch.tensor(M[:n], device=dev).unsqueeze(0)
        with torch.no_grad():
            out = mixer(a, b, ga[:nf2].to(dev), gb[:nf2].to(dev),
                        ea[:, :nf2].to(dev), eb[:, :nf2].to(dev))
            n2 = min(out.shape[1], m.shape[1])
            lw = float(loss_fn_norm(out[:, :n2], m[:, :n2], dev))
            bg = baseline(nf2, n, 0, dev)
            lb = float(loss_fn_norm(mixer(a, b, *bg), m[:, :n2], dev))
        gain = 100.0 * (1.0 - lw / max(1e-6, lb))
        metrics.append(gain)
        if gain >= args.min_gain:
            r = dict(r)
            r["clip_loss"] = round(lw, 4)
            r["clip_baseline"] = round(lb, 4)
            r["clip_gain_pct"] = round(gain, 1)
            kept.append(r)
        if i % 20 == 0:
            print(f"{i}/{len(rows)}", flush=True)
    with Path(args.out).open("w", encoding="utf-8") as f:
        for r in kept:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    out = {"rows": len(rows), "kept": len(kept),
           "mean_gain_pct": round(float(np.mean(metrics)), 1) if metrics else 0,
           "win_rate_pct": round(100.0 * float(np.mean(
               np.array(metrics) > 0)), 1) if metrics else 0}
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
