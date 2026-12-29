"""Параметрический refine: DJ-структура вместо свободных кривых.

Модель перехода:
  A: старт a0, конец a0*ra (ra<=1)
  B: старт b0, конец b0+rb (rb>=0)
  кроссовер: s = sigmoid(k*(t-m))
  bass swap: low A -da*s, low B -db*(1-s)

Оптимизируются ~10 параметров под реальный микс. Структура гарантирует,
что A уходит, B приходит, а не «оба громко».
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from autodj.audio import load_mono
from autodj.dj_render import SpectralMixer, curves_from_actions, torch
from tools.refine_actions import _align, _to_actions

SR = 44100


def _norm_loss(out, target, dev):
    scale = (target.pow(2).mean().sqrt()
             / (out.pow(2).mean().sqrt() + 1e-9)).clamp(0.1, 10.0)
    out = out * scale
    L = 0.0
    for nfft in (512, 1024, 2048):
        so = torch.stft(out[0], nfft, nfft // 4,
                        window=torch.hann_window(nfft, device=dev),
                        center=True, return_complex=True).abs()
        st = torch.stft(target[0], nfft, nfft // 4,
                        window=torch.hann_window(nfft, device=dev),
                        center=True, return_complex=True).abs()
        k = min(so.shape[1], st.shape[1])
        so, st = so[:, :k], st[:, :k]
        L = L + (so - st).abs().mean() / (st.abs().mean() + 1e-6)
    return L + 0.2 * (out - target).pow(2).mean()


def _params_to_curves(p, nf, dev):
    a0 = 1.5 * torch.sigmoid(p[0])
    ra = torch.sigmoid(p[1])
    b0 = 1.5 * torch.sigmoid(p[2])
    rb = 1.5 * torch.sigmoid(p[3])
    k = torch.nn.functional.softplus(p[4]) + 1.0
    m = torch.sigmoid(p[5])
    da = 24.0 * torch.sigmoid(p[6])
    db = 24.0 * torch.sigmoid(p[7])
    ema = 6.0 * torch.tanh(p[8])
    emb = 6.0 * torch.tanh(p[9])
    t = torch.linspace(0, 1, nf, device=dev)
    s = torch.sigmoid(k * (t - m))
    ga = a0 * (1.0 - (1.0 - ra) * s)
    gb = b0 + rb * s
    z = torch.zeros(nf, device=dev)
    ea = torch.stack([-da * s, ema * torch.ones_like(z), z])
    eb = torch.stack([-db * (1 - s), emb * torch.ones_like(z), z])
    return ga, gb, ea, eb


def _init_params(rec, bpm, n, dev):
    ga, gb, ea, eb = curves_from_actions(rec.get("actions") or [], bpm, n,
                                         hop=512, sr=SR)
    a0 = float(ga[0].clamp(1e-3, 1.49))
    a1 = float(ga[-1].clamp(1e-3, a0))
    b0 = float(gb[0].clamp(1e-3, 1.49))
    b1 = float(gb[-1].clamp(b0, 1.5))
    da = float((-ea[0].mean()).clamp(0, 23.9))
    db = float((-eb[0].mean()).clamp(0, 23.9))

    def inv_sig(x):
        x = min(max(x, 1e-4), 1 - 1e-4)
        return float(np.log(x / (1 - x)))

    p = [
        inv_sig(a0 / 1.5),
        inv_sig(a1 / max(1e-4, a0)),
        inv_sig(b0 / 1.5),
        inv_sig(max(0.0, b1 - b0) / 1.5),
        inv_sig(0.2),  # softplus ~0.55 -> k~1.5
        inv_sig(0.5),
        inv_sig(da / 24.0),
        inv_sig(db / 24.0),
        0.0, 0.0,
    ]
    return torch.tensor(p, device=dev, requires_grad=True)


def refine(rec: dict, iters: int = 60) -> dict | None:
    mix_path = Path("data/mixes") / f"{rec['mix_id']}.mp3"
    pa = Path("data/tracks") / f"{rec['track_a']}.mp3"
    pb = Path("data/tracks") / f"{rec['track_b']}.mp3"
    if not (mix_path.exists() and pa.exists() and pb.exists()):
        return None
    mix = load_mono(str(mix_path), SR)
    ya = load_mono(str(pa), SR)
    yb = load_mono(str(pb), SR)
    t0 = float(rec.get("mix_time") or 0.0)
    ov = min(float(rec.get("overlap") or 0.0), 30.0)
    if ov < 4.0 or t0 + ov > mix.size / SR:
        return None
    bpm = float(rec.get("bpm_mix") or rec.get("bpm_a") or 120.0)
    ra = bpm / max(1.0, float(rec.get("bpm_a") or bpm))
    rb = bpm / max(1.0, float(rec.get("bpm_b") or bpm))
    A = _align(ya, float(rec.get("a_pos_at_b") or 0.0), ov, ra)
    B = _align(yb, float(rec.get("b_in_pos") or 0.0), ov, rb)
    M = mix[int(t0 * SR):int((t0 + ov) * SR)]
    n = min(A.size, B.size, M.size)
    if n < 2 * SR:
        return None
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    a = torch.tensor(A[:n], device=dev).unsqueeze(0)
    b = torch.tensor(B[:n], device=dev).unsqueeze(0)
    target = torch.tensor(M[:n], device=dev).unsqueeze(0)
    mixer = SpectralMixer(sr=SR).to(dev)
    nf = n // 512 + 1
    p = _init_params(rec, bpm, n, dev)
    opt = torch.optim.Adam([p], lr=0.05)
    best = None
    initial = None
    for it in range(iters):
        opt.zero_grad()
        ga, gb, ea, eb = _params_to_curves(p, nf, dev)
        out = mixer(a, b, ga, gb, ea, eb)
        L = _norm_loss(out, target, dev)
        L = L + 0.01 * (ga[1:] - ga[:-1]).pow(2).mean()
        L = L + 0.01 * (gb[1:] - gb[:-1]).pow(2).mean()
        L.backward()
        opt.step()
        val = float(L)
        if initial is None:
            initial = val
        if best is None or val < best[0]:
            best = (val, {k: v.detach().clone() for k, v in
                          {"p": p}.items()})
        if it % 20 == 0:
            print(f"  iter {it}/{iters} loss={val:.4f}", flush=True)
    val, bp = best
    ga, gb, ea, eb = _params_to_curves(bp["p"], nf, dev)
    ga, gb = ga.detach().cpu().numpy(), gb.detach().cpu().numpy()
    ea, eb = ea.detach().cpu().numpy(), eb.detach().cpu().numpy()
    bar = 4 * 60.0 / max(1.0, bpm)
    n_bars = max(1, int(ov / bar))
    actions = _to_actions(ga, gb, ea, eb, bpm, n_bars)
    conf = max(0.0, min(1.0, 1.0 - val / max(1e-6, initial or 1.0)))
    return {**rec, "actions": actions, "refined": True,
            "refine_loss": round(val, 4),
            "refine_initial": round(float(initial or 0.0), 4),
            "confidence": round(conf, 3),
            "macro": rec.get("macro") or "blend"}


def main(argv: list[str] | None = None) -> int:
    import argparse

    p = argparse.ArgumentParser("refine_param")
    p.add_argument("--trajectories", default="data/action_trajectories.jsonl")
    p.add_argument("--out", default="data/refined_param_actions.jsonl")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--iters", type=int, default=60)
    args = p.parse_args(argv)
    rows = [json.loads(l) for l in Path(args.trajectories).open(
        encoding="utf-8") if l.strip()]
    if args.limit:
        rows = rows[:args.limit]
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = 0
    with out.open("w", encoding="utf-8") as f:
        for i, r in enumerate(rows, 1):
            try:
                res = refine(r, iters=args.iters)
            except Exception as e:  # noqa: BLE001
                print(f"skip {i}: {type(e).__name__}: {e}", flush=True)
                continue
            if res is None:
                continue
            f.write(json.dumps(res, ensure_ascii=False) + "\n")
            done += 1
            print(f"{i}/{len(rows)} loss={res['refine_loss']} "
                  f"conf={res['confidence']}", flush=True)
    print(f"done {done} → {out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
