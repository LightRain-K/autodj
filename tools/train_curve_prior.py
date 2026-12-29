"""Кривые перехода из метаданных и признаков A/B (без CNN).

Гипотеза: форму перехода можно предсказать не из сырого mel, а из
музыкальных признаков пары — перекрытие, такты, BPM, доли входа/выхода,
баланс полос и «вокальность» (спектральная плоскостность 300–4 кГц).

Модель: PCA по реальным кривым + ridge по признакам. Оценка — LOMO
(leave-one-mix-out) через SpectralMixer и scale-invariant loss.

Сравниваем:
  mean_real  — средняя реальная кривая (текущий дефолт планировщика);
  ridge+meta — только метаданные;
  ridge+all  — метаданные + аудио-признаки;
  oracle     — реальная кривая клипа (верхняя граница).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from autodj.dj_render import SpectralMixer, curves_from_actions  # noqa: E402
from autodj.torch_env import ensure_torch  # noqa: E402
from tools.train_policy_render import HOP, SR, loss_fn_norm  # noqa: E402

P = 12
DEV = "cpu"


def _bands(y: np.ndarray) -> np.ndarray:
    """Доли энергии low/mid/high + плоскостность 300–4кГц."""
    if y.ndim > 1:
        y = y.mean(axis=1)
    n = min(y.size, SR * 4)
    if n < 2048:
        return np.zeros(4, np.float32)
    spec = np.abs(np.fft.rfft(y[:n] * np.hanning(n)))
    freqs = np.fft.rfftfreq(n, 1.0 / SR)
    tot = float(spec.sum()) + 1e-9
    low = float(spec[(freqs >= 20) & (freqs < 200)].sum()) / tot
    mid = float(spec[(freqs >= 200) & (freqs < 2000)].sum()) / tot
    high = float(spec[(freqs >= 2000) & (freqs < 12000)].sum()) / tot
    band = spec[(freqs >= 300) & (freqs < 4000)]
    flat = float(np.exp(np.mean(np.log(band + 1e-9))) /
                 (np.mean(band) + 1e-9)) if band.size else 0.0
    return np.array([low, mid, high, flat], np.float32)


def _points(curves: tuple[np.ndarray, ...]) -> np.ndarray:
    ga, gb, ea, eb = curves
    n = min(len(ga), len(gb), ea.shape[1], eb.shape[1])
    idx = np.linspace(0, n - 1, P).astype(int)
    return np.concatenate([ga[idx], gb[idx],
                           ea[:, idx].reshape(-1), eb[:, idx].reshape(-1)])


def load_rows() -> list[dict]:
    traj = [json.loads(x) for x in Path(
        "data/action_trajectories.jsonl").read_text(
            encoding="utf-8").splitlines() if x.strip()]
    out = []
    for p in sorted(Path("data/transition_cache").glob("*.npz")):
        k = int(p.stem)
        if k >= len(traj):
            continue
        z = np.load(p, allow_pickle=False)
        meta = json.loads(str(z["meta"]))
        rec = traj[k]
        if (str(rec.get("mix_id")) != str(meta.get("mix_id")) or
                str(rec.get("track_a")) != str(meta.get("track_a"))):
            print(f"skip {p.name}: индекс не совпал с траекторией")
            continue
        a, b, m = z["a"].astype(np.float32), z["b"].astype(np.float32), \
            z["m"].astype(np.float32)
        bpm = float(meta.get("bpm_mix") or meta.get("bpm_a") or 120.0)
        y = _points(curves_from_actions(rec.get("actions") or [], bpm,
                                        len(m), HOP, SR))
        meta_f = np.array([
            min(1.0, float(meta.get("overlap") or 0) / 30.0),
            min(1.0, float(meta.get("bars") or 0) / 16.0),
            abs(float(meta.get("bpm_a") or 120) /
                max(1.0, float(meta.get("bpm_b") or 120)) - 1.0),
            float(meta.get("point_frac_a") or 0.5),
            float(meta.get("entry_frac_b") or 0.1),
            np.log1p(float(np.sqrt(np.mean(a ** 2)) + 1e-6)),
            np.log1p(float(np.sqrt(np.mean(b ** 2)) + 1e-6)),
        ], np.float32)
        audio_f = np.concatenate([_bands(a), _bands(b)])
        out.append({"a": a, "b": b, "m": m, "y": y, "meta": meta,
                    "mix": str(meta.get("mix_id")),
                    "fmeta": meta_f, "faudio": audio_f})
    return out


def ridge_fit(X: np.ndarray, Y: np.ndarray, alpha: float = 5.0) -> tuple:
    mu, sd = X.mean(0), X.std(0) + 1e-6
    Z = (X - mu) / sd
    A = Z.T @ Z + alpha * np.eye(Z.shape[1])
    W = np.linalg.solve(A, Z.T @ Y)
    ymean = Y.mean(0)
    return mu, sd, W, ymean


def ridge_predict(model: tuple, X: np.ndarray) -> np.ndarray:
    mu, sd, W, ymean = model
    return ((X - mu) / sd) @ W + ymean


def curves_from_points(y: np.ndarray, n_frames: int):
    g = np.clip(y[:2 * P], 0.0, 1.0).reshape(2, P)
    eq = y[2 * P:].reshape(6, P)
    x = np.linspace(0, P - 1, n_frames)
    i0 = np.floor(x).astype(int).clip(0, P - 2)
    f = (x - i0)[None, :]
    def ip(arr):
        return arr[:, i0] * (1 - f) + arr[:, i0 + 1] * f
    gg = ip(g)
    ee = ip(eq)
    return gg[0], gg[1], ee[0:3], ee[3:6]


def main() -> int:
    global DEV
    torch = ensure_torch()
    DEV = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device={DEV}")
    rows = load_rows()
    if len(rows) < 40:
        print("мало клипов", len(rows))
        return 1
    print(f"clips={len(rows)} mixes={len({r['mix'] for r in rows})}")
    mixer = SpectralMixer(sr=SR).to(DEV)
    mixes = sorted({r["mix"] for r in rows})
    res = {k: [] for k in ("mean_real", "ridge_meta", "ridge_all", "oracle",
                           "equal_power")}
    preds = []
    for fold, mix in enumerate(mixes):
        tr = [r for r in rows if r["mix"] != mix]
        va = [r for r in rows if r["mix"] == mix]
        Ytr = np.stack([r["y"] for r in tr])
        Xm_tr = np.stack([r["fmeta"] for r in tr])
        Xa_tr = np.stack([np.concatenate([r["fmeta"], r["faudio"]])
                          for r in tr])
        mm = ridge_fit(Xm_tr, Ytr)
        ma = ridge_fit(Xa_tr, Ytr)
        for r in va:
            a = torch.tensor(r["a"], device=DEV).unsqueeze(0)
            b = torch.tensor(r["b"], device=DEV).unsqueeze(0)
            m = torch.tensor(r["m"], device=DEV).unsqueeze(0)
            n = m.shape[1]
            L = {}
            for name, y in (
                ("mean_real", Ytr.mean(0)),
                ("ridge_meta", ridge_predict(mm, r["fmeta"][None])[0]),
                ("ridge_all", ridge_predict(ma, np.concatenate(
                    [r["fmeta"], r["faudio"]])[None])[0]),
                ("oracle", r["y"]),
            ):
                g1, g2, e1, e2 = curves_from_points(y, n)
                out = mixer(a, b,
                            torch.tensor(np.asarray(g1, np.float32), device=DEV),
                            torch.tensor(np.asarray(g2, np.float32), device=DEV),
                            torch.tensor(np.asarray(e1, np.float32), device=DEV),
                            torch.tensor(np.asarray(e2, np.float32), device=DEV))
                L[name] = float(loss_fn_norm(out, m, DEV))
            ga = torch.cos(torch.linspace(0, np.pi / 2, n, device=DEV))
            gb = torch.sin(torch.linspace(0, np.pi / 2, n, device=DEV))
            za = torch.zeros(3, n, device=DEV)
            out = mixer(a, b, ga, gb, za, za)
            L["equal_power"] = float(loss_fn_norm(out, m, DEV))
            for k, v in L.items():
                res[k].append(v)
            preds.append({"mix": mix, **L})
        if (fold + 1) % 10 == 0:
            print(f"fold {fold + 1}/{len(mixes)}", flush=True)
    summary = {k: float(np.mean(v)) for k, v in res.items()}
    base = summary["mean_real"]
    summary["gain_vs_mean_pct"] = {
        k: round(100.0 * (base - v) / base, 2)
        for k, v in summary.items() if k in ("ridge_meta", "ridge_all",
                                             "equal_power")
    }
    summary["n"] = len(rows)
    summary["mixes"] = len(mixes)
    out = Path("data/curve_prior_metrics.json")
    out.write_text(json.dumps({"summary": summary, "clips": preds},
                              ensure_ascii=False, indent=1),
                   encoding="utf-8")
    print(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
