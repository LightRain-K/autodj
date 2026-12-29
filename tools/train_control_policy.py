"""Control policy pretrain: контекст A/B → кривые каналов/EQ по тактам.

Synthetic 2000 траекторий дают покрытие инструментов, real 17 — проверку
переноса. Модель не генерирует звук: она предсказывает действия, которые
рендерит `live.py`/`dj_render.py`.

    python tools/train_control_policy.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from autodj.torch_env import ensure_torch

torch = ensure_torch()
nn = torch.nn

MACROS = [
    "bass_swap", "filter_out", "echo_out", "loop_cut", "drum_loop",
    "vocal_over", "start_at_drop", "double_drop", "filter_in",
    "build_up", "breakdown_blend", "backspin", "tape_stop",
]
MACRO_IX = {m: i for i, m in enumerate(MACROS)}
MAX_BARS = 32
OUT_DIM = 8  # gainA, gainB, eqA low/mid/high, eqB low/mid/high


def _bar_curves(actions: list[dict], n_bars: int) -> np.ndarray:
    g = np.ones((2, n_bars), np.float32)
    eq = np.zeros((2, 3, n_bars), np.float32)
    for a in actions:
        tool = str(a.get("tool") or "")
        target = str(a.get("target") or "A")
        side = 0 if target == "A" else 1
        p = a.get("params") or {}
        t0 = float(a.get("at_bar") or 0.0)
        dur = max(0.0, float(a.get("duration_bars") or 0.0))
        i0 = max(0, min(n_bars - 1, int(round(t0))))
        i1 = max(i0 + 1, min(n_bars, int(round(t0 + max(dur, 0.01)))))
        base = g[side, i0] if tool.startswith("mixer") else 0.0

        def ramp(arr, value):
            if i1 - i0 <= 1:
                arr[i0] = value
            else:
                arr[i0:i1] = np.linspace(arr[i0], value, i1 - i0,
                                         dtype=np.float32)
        if tool == "mixer.channel":
            ramp(g[side], float(p.get("value", 1.0)))
        elif tool == "mixer.crossfader":
            v = float(p.get("value", 0.5))
            ramp(g[0], 1.0 - v)
            ramp(g[1], v)
        elif tool.startswith("eq."):
            band = {"low": 0, "mid": 1, "high": 2}.get(tool.split(".")[-1])
            if band is not None:
                ramp(eq[side, band], float(p.get("db", 0.0)) / 24.0)
        elif tool in ("filter.lpf", "filter.hpf"):
            band = 2 if tool.endswith("lpf") else 0
            c = float(p.get("cutoff", 1.0))
            db = (-24.0 * (1.0 - c) if band == 2 else -24.0 * c) / 24.0
            ramp(eq[side, band], db)
    gain = np.clip(g, 0.0, 1.0)
    return np.stack([gain[0], gain[1],
                     eq[0, 0], eq[0, 1], eq[0, 2],
                     eq[1, 0], eq[1, 1], eq[1, 2]], axis=0).astype(np.float32)


def _n_bars(actions: list[dict], default: int = 8) -> int:
    mx = 0.0
    for a in actions:
        mx = max(mx, float(a.get("at_bar") or 0.0)
                 + max(1.0, float(a.get("duration_bars") or 0.0)))
    return int(max(default, min(MAX_BARS, round(mx))))


def _load_synthetic(path: Path, index):
    rows = []
    for line in path.open(encoding="utf-8"):
        line = line.strip()
        if not line:
            continue
        r = json.loads(line)
        if not r.get("actions"):
            continue
        va = index.get(str(r.get("track_a") or ""))
        vb = index.get(str(r.get("track_b") or ""))
        if va is None or vb is None:
            continue
        pa = np.asarray(va[1], np.float32).mean(axis=0)
        pb = np.asarray(vb[1], np.float32).mean(axis=0)
        rows.append((r, pa, pb))
    return rows


def _load_real(pair_paths, traj_paths: list[Path]):
    if isinstance(pair_paths, (str, Path)):
        pair_paths = [pair_paths]
    metas, wins = [], []
    for pp in pair_paths:
        pp = Path(pp)
        if not pp.exists():
            continue
        z = np.load(pp, allow_pickle=False)
        metas += [json.loads(x) for x in z["meta"]]
        wins.append(np.asarray(z["win"], np.float32))
    if not metas:
        return []
    win = np.concatenate(wins, axis=0)
    by_key = {}
    by_pair = {}
    for i, m in enumerate(metas):
        key = (str(m.get("mix_id")), str(m.get("track_a")),
               str(m.get("track_b")))
        by_key.setdefault(key, i)
        by_pair.setdefault((str(m.get("track_a")), str(m.get("track_b"))), i)
    rows = []
    for p in traj_paths:
        if not p.exists():
            continue
        for line in p.open(encoding="utf-8"):
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            key = (str(r.get("mix_id")), str(r.get("track_a")),
                   str(r.get("track_b")))
            i = by_key.get(key)
            if i is None:
                i = by_pair.get((str(r.get("track_a")), str(r.get("track_b"))))
            if i is None or not r.get("actions"):
                continue
            pa = win[i, :3].mean(axis=0)
            pb = win[i, 3:].mean(axis=0)
            rows.append((r, pa, pb))
    return rows


def _features(rows, dim: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    X, Y, meta = [], [], []
    for r, pa, pb in rows:
        actions = r.get("actions") or []
        n_bars = _n_bars(actions)
        curves = _bar_curves(actions, n_bars)
        macro = MACRO_IX.get(str(r.get("macro") or ""), len(MACROS))
        onehot = np.zeros(len(MACROS) + 1, np.float32)
        onehot[macro] = 1.0
        scal = np.array([
            float(r.get("bpm_a") or 120) / 200.0,
            float(r.get("bpm_b") or 120) / 200.0,
            abs(float(r.get("bpm_a") or 120) / max(1.0, float(
                r.get("bpm_b") or 120)) - 1.0),
            float(r.get("point_frac_a") or 0.5),
            float(r.get("entry_frac_b") or 0.1),
            min(1.0, float(r.get("overlap") or 0) / 60.0),
            float(r.get("confidence") or 1.0),
        ], np.float32)
        for b in range(n_bars):
            f = np.concatenate([pa, pb, scal, onehot,
                                np.array([b / max(1, n_bars)], np.float32)])
            X.append(f)
            Y.append(curves[:, b])
            meta.append((r, b, n_bars))
    return (np.stack(X).astype(np.float32),
            np.stack(Y).astype(np.float32), meta)


class Policy(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, 512), nn.GELU(), nn.Dropout(0.1),
            nn.Linear(512, 256), nn.GELU(),
            nn.Linear(256, OUT_DIM),
            nn.Sigmoid(),
        )

    def forward(self, x):
        out = self.net(x)
        # gains 0..1; eq -1..1
        return torch.cat([out[:, :2],
                          out[:, 2:] * 2.0 - 1.0], dim=1)


def _metrics(pred, true):
    mae = float(np.abs(pred - true).mean())
    per = [round(float(np.abs(pred[:, i] - true[:, i]).mean()), 4)
           for i in range(pred.shape[1])]
    return {"mae": round(mae, 4), "per_dim": per}


def main(argv: list[str] | None = None) -> int:
    import argparse

    p = argparse.ArgumentParser("train_control_policy")
    p.add_argument("--synthetic", default="data/synthetic_actions.jsonl")
    p.add_argument("--pairs", nargs="+", default=[
        "data/pair_windows.npz", "data/pair_windows_real.npz"])
    p.add_argument("--real", nargs="*", default=[
        "data/action_trajectories.jsonl"])
    p.add_argument("--windows", default="windows.npz")
    p.add_argument("--out", default="data/control_policy.pt")
    p.add_argument("--metrics", default="data/control_policy_metrics.json")
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--device", default="cuda")
    args = p.parse_args(argv)

    from autodj.windows import WindowIndex

    index = WindowIndex(args.windows)
    syn = _load_synthetic(Path(args.synthetic), index)
    real = _load_real(args.pairs, [Path(x) for x in args.real])
    print(f"synthetic={len(syn)} real={len(real)}")
    if not syn:
        raise SystemExit("нет synthetic data")
    Xs, Ys, _ = _features(syn, 0)
    if real:
        Xr, Yr, _ = _features(real, 0)
    else:
        Xr = np.zeros((0, Xs.shape[1]), np.float32)
        Yr = np.zeros((0, OUT_DIM), np.float32)
    print(f"synthetic samples={len(Xs)} real samples={len(Xr)} dim={Xs.shape[1]}")

    # split synthetic by row index; real — holdout
    rng = np.random.RandomState(7)
    idx = rng.permutation(len(Xs))
    cut = int(0.9 * len(idx))
    tr, va = idx[:cut], idx[cut:]
    mu = Xs[tr].mean(axis=0)
    sd = Xs[tr].std(axis=0) + 1e-6
    Xtr = (Xs[tr] - mu) / sd
    Xva = (Xs[va] - mu) / sd
    Xr = (Xr - mu) / sd if len(Xr) else Xr

    dev = torch.device(args.device if torch.cuda.is_available() else "cpu")
    model = Policy(Xs.shape[1]).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    Xtr_t = torch.tensor(Xtr, device=dev)
    Ytr_t = torch.tensor(Ys[tr], device=dev)
    Xva_t = torch.tensor(Xva, device=dev)
    Yva_t = torch.tensor(Ys[va], device=dev)
    for ep in range(1, args.epochs + 1):
        model.train()
        perm = torch.randperm(len(Xtr_t), device=dev)
        for i in range(0, len(perm), 4096):
            j = perm[i:i + 4096]
            opt.zero_grad()
            loss = torch.nn.functional.mse_loss(model(Xtr_t[j]), Ytr_t[j])
            loss.backward()
            opt.step()
        if ep % 10 == 0 or ep == 1:
            model.eval()
            with torch.no_grad():
                pv = model(Xva_t).cpu().numpy()
            print(f"ep {ep} loss={float(loss):.4f} "
                  f"val_mae={np.abs(pv - Ys[va]).mean():.4f}", flush=True)
    model.eval()
    with torch.no_grad():
        pv = model(Xva_t).cpu().numpy()
    metrics = {"synthetic": _metrics(pv, Ys[va]),
               "n_synthetic": len(Xs), "n_real": len(real)}
    if len(Xr):
        Xr_t = torch.tensor(Xr, device=dev)
        with torch.no_grad():
            pr = model(Xr_t).cpu().numpy()
        metrics["real_zero_shot"] = _metrics(pr, Yr)
    Path(args.metrics).write_text(json.dumps(metrics, ensure_ascii=False,
                                             indent=1), encoding="utf-8")
    torch.save({"state": model.state_dict(), "dim": Xs.shape[1],
                "mu": mu, "sd": sd, "macros": MACROS}, args.out)
    print(json.dumps(metrics, ensure_ascii=False, indent=1))
    print(f"saved {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
