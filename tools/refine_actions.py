"""Уточнение weak action-траекторий через analysis-by-synthesis.

Берём реальный микс, A/B и черновые действия. Инициализируем кривые
фейдеров/EQ этими действиями и оптимизируем их через differentiable mixer,
чтобы рендер был максимально похож на реальный микс.

Это превращает слабую STFT-инверсию в более точные action-метки.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from autodj.audio import load_mono
from autodj.dj_render import SpectralMixer, curves_from_actions, torch

SR = 44100


def _align(y, start, length, rate):
    a = max(0, int(start * SR))
    b = min(y.size, int((start + length * max(0.2, rate)) * SR))
    seg = y[a:b] if b > a else np.zeros(int(length * SR), np.float32)
    want = int(length * SR)
    if want <= 0:
        return np.zeros(0, np.float32)
    if abs(rate - 1.0) > 0.01:
        try:
            import librosa

            seg = librosa.effects.time_stretch(
                np.asarray(seg, np.float32), rate=float(rate))
        except Exception:
            from scipy.signal import resample

            seg = resample(seg, want).astype(np.float32)
    if seg.size < want:
        seg = np.pad(seg, (0, want - seg.size))
    return np.asarray(seg[:want], np.float32)


def _to_actions(ga, gb, ea, eb, bpm, n_bars):
    actions = []
    n = ga.shape[0]
    for j in range(n_bars):
        i0 = int(j / max(1, n_bars) * n)
        i1 = int((j + 1) / max(1, n_bars) * n)
        if i1 <= i0:
            continue
        va = float(ga[i0:i1].mean())
        vb = float(gb[i0:i1].mean())
        actions += [
            {"at_bar": j, "tool": "mixer.channel", "target": "A",
             "params": {"value": round(va, 4)}},
            {"at_bar": j, "tool": "mixer.channel", "target": "B",
             "params": {"value": round(vb, 4)}},
        ]
        for bi, band in enumerate(("low", "mid", "high")):
            for side, arr, ch in (("A", ea, va), ("B", eb, vb)):
                if ch > 1e-4:
                    db = float(np.clip(
                        20 * np.log10(max(1e-4, arr[bi, i0:i1].mean() / ch)),
                        -24, 12))
                    actions.append({"at_bar": j, "tool": f"eq.{band}",
                                    "target": side,
                                    "params": {"db": round(db, 2)}})
    return actions


def refine(rec: dict, iters: int = 120, lr: float = 0.05) -> dict | None:
    mix_path = Path("data/mixes") / f"{rec['mix_id']}.mp3"
    pa = Path("data/tracks") / f"{rec['track_a']}.mp3"
    pb = Path("data/tracks") / f"{rec['track_b']}.mp3"
    if not (mix_path.exists() and pa.exists() and pb.exists()):
        return None
    mix = load_mono(str(mix_path), SR)
    ya = load_mono(str(pa), SR)
    yb = load_mono(str(pb), SR)
    t0 = float(rec.get("mix_time") or 0.0)
    ov = min(float(rec.get("overlap") or 0.0), 45.0)
    if ov < 3.0 or t0 + ov > mix.size / SR:
        return None
    bpm = float(rec.get("bpm_mix") or rec.get("bpm_a") or 120.0)
    ra = bpm / max(1.0, float(rec.get("bpm_a") or bpm))
    rb = bpm / max(1.0, float(rec.get("bpm_b") or bpm))
    A = _align(ya, float(rec.get("a_pos_at_b") or 0.0), ov, ra)
    B = _align(yb, float(rec.get("b_in_pos") or 0.0), ov, rb)
    M = mix[int(t0 * SR):int((t0 + ov) * SR)]
    n = min(A.size, B.size, M.size)
    if n < SR:
        return None

    if torch.cuda.is_available():
        dev = torch.device("cuda")
    else:
        dev = torch.device("cpu")
    a = torch.tensor(A[:n], device=dev).unsqueeze(0)
    b = torch.tensor(B[:n], device=dev).unsqueeze(0)
    target = torch.tensor(M[:n], device=dev).unsqueeze(0)

    # старт из weak actions
    ga0, gb0, ea0, eb0 = curves_from_actions(
        rec.get("actions") or [], bpm, n, hop=512, sr=SR)
    ga0, gb0 = ga0.to(dev), gb0.to(dev)
    ea0, eb0 = ea0.to(dev), eb0.to(dev)

    # параметризация: gains sigmoid, eq tanh
    ga_p = torch.logit((ga0 / 1.5).clamp(1e-3, 1 - 1e-3)).requires_grad_(True)
    gb_p = torch.logit((gb0 / 1.5).clamp(1e-3, 1 - 1e-3)).requires_grad_(True)
    ea_p = torch.atanh((ea0 / 24.0).clamp(-0.99, 0.99)).requires_grad_(True)
    eb_p = torch.atanh((eb0 / 24.0).clamp(-0.99, 0.99)).requires_grad_(True)

    mixer = SpectralMixer(sr=SR).to(dev)
    opt = torch.optim.Adam([ga_p, gb_p, ea_p, eb_p], lr=lr)
    best = None
    initial = None
    for it in range(iters):
        opt.zero_grad()
        ga = torch.sigmoid(ga_p) * 1.5
        gb = torch.sigmoid(gb_p) * 1.5
        ea = torch.tanh(ea_p) * 24.0
        eb = torch.tanh(eb_p) * 24.0
        out = mixer(a, b, ga, gb, ea, eb)
        # scale-invariant: громкость не должна быть источником выигрыша
        scale = (target.pow(2).mean().sqrt()
                 / (out.pow(2).mean().sqrt() + 1e-9)).clamp(0.1, 10.0)
        out = out * scale
        # multi-resolution-ish magnitude loss + waveform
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
        L = L + 0.2 * (out - target).pow(2).mean()
        # smoothness + DJ-семантика: A не растёт, B не падает
        L = L + 0.01 * (ga[1:] - ga[:-1]).pow(2).mean()
        L = L + 0.01 * (gb[1:] - gb[:-1]).pow(2).mean()
        L = L + 0.05 * torch.relu(ga[1:] - ga[:-1]).mean()
        L = L + 0.05 * torch.relu(gb[:-1] - gb[1:]).mean()
        L.backward()
        opt.step()
        val = float(L.detach())
        if initial is None:
            initial = val
        if best is None or val < best[0]:
            best = (val, ga.detach().cpu().numpy(),
                    gb.detach().cpu().numpy(),
                    ea.detach().cpu().numpy(),
                    eb.detach().cpu().numpy())
        if it % 20 == 0:
            print(f"  iter {it}/{iters} loss={val:.4f}", flush=True)
    if best is None:
        return None
    val, ga, gb, ea, eb = best
    bar = 4 * 60.0 / max(1.0, bpm)
    n_bars = max(1, int(ov / bar))
    actions = _to_actions(ga, gb, ea, eb, bpm, n_bars)
    conf = (max(0.0, min(1.0, 1.0 - val / max(1e-6, initial)))
            if initial else 0.0)
    return {**rec, "actions": actions, "refined": True,
            "refine_loss": round(val, 4),
            "refine_initial": round(float(initial or 0.0), 4),
            "confidence": round(conf, 3),
            "macro": rec.get("macro") or "blend"}


def main(argv: list[str] | None = None) -> int:
    import argparse

    p = argparse.ArgumentParser("refine_actions")
    p.add_argument("--trajectories", default="data/action_trajectories.jsonl")
    p.add_argument("--out", default="data/refined_actions.jsonl")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--iters", type=int, default=120)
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
