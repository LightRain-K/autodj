"""Imitation benchmark: учимся выбирать точку выхода A и входа B как DJ.

Данные — реальные переходы из `data/transition_cache_clean.json` (266 чистой,
соотнесены с `data/action_trajectories.jsonl`): истинные `a_pos_at_b` и
`b_in_pos`. Контент — компактные огибающие полного трека из
`data/imitation_env.npz` (мел-полосы/flux + вокал из Demucs, где есть).

Задачи (отдельно):
  * exit  — кандидаты в A на сетке 2 такта в [25%, 95%] длительности;
  * entry — кандидаты в B на сетке 1 такт в [0, min(55% длит., 150 с)].

Модель: линейная listwise-softmax (один score на кандидата, CE внутри
трека). CV — GroupKFold(5) по mix_id (×3 random seeds). Сравниваем:
  * position-only (только позиция/длина/BPM — без контента);
  * content-only (огибающие/громкости/вокал/flux);
  * full;
  * фиксированный prior (exit=64% трека, entry=12% трека);
  * random.

Метрики: top-1 (точный ближайший кандидат), top-3, MRR, попадание в
±2/±4 такта. Ответ: есть ли у контента сигнал на дискретном решении DJ.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from autodj.torch_env import ensure_torch  # noqa: E402
from autodj.imitation_features import build_candidate_matrix  # noqa: E402

CH_NAMES = ["e_all", "e_low", "e_mid", "e_high", "flux", "vocal", "v_loc"]
ENV_PATH = ROOT / "data" / "imitation_env.npz"


def load_env():
    z = np.load(str(ENV_PATH), allow_pickle=False)
    ids = [str(x) for x in z["ids"]]
    offs = np.asarray(z["offsets"])
    feats = np.asarray(z["feats"], np.float32)
    hop = float(np.asarray(z["hop"]).reshape(-1)[0])
    env = {tid: feats[offs[i]:offs[i + 1]] for i, tid in enumerate(ids)}
    return env, hop


def load_clips(env: dict):
    clean = json.loads((ROOT / "data" / "transition_cache_clean.json")
                       .read_text(encoding="utf-8"))
    clips = [c for c in clean["clips"] if not c.get("dup") and c.get("keep")]
    # майненые дополнительные переходы (tools/mine_more_transitions.py)
    mined = ROOT / "data" / "transition_cache_clean_mined.json"
    if mined.exists():
        try:
            dm = json.loads(mined.read_text(encoding="utf-8"))
            clips += [c for c in dm.get("clips", [])
                      if not c.get("dup") and c.get("keep")]
        except Exception:  # noqa: BLE001
            pass
    acts = {}
    for fname in ("action_trajectories.jsonl", "mined_actions.jsonl"):
        ap = ROOT / "data" / fname
        if not ap.exists():
            continue
        for line in ap.read_text(encoding="utf-8",
                                 errors="replace").splitlines():
            if line.strip():
                r = json.loads(line)
                acts[(str(r.get("mix_id")), str(r.get("track_a")),
                      str(r.get("track_b")))] = r
    out = []
    skipped = defaultdict(int)
    seen = set()
    for c in clips:
        key = (str(c["mix_id"]), str(c["track_a"]), str(c["track_b"]))
        if key in seen:
            skipped["dup_key"] += 1
            continue
        seen.add(key)
        x = acts.get(key)
        if not x:
            skipped["no_action"] += 1
            continue
        da, db = str(c["track_a"]), str(c["track_b"])
        if da not in env or db not in env:
            skipped["no_env"] += 1
            continue
        try:
            a_pos = float(x.get("a_pos_at_b") or 0.0)
            b_pos = float(x.get("b_in_pos") or 0.0)
            dur_a = float(x.get("duration_a") or 0.0)
            dur_b = float(x.get("duration_b") or 0.0)
            bpm_a = float(x.get("bpm_a") or 120.0)
            bpm_b = float(x.get("bpm_b") or 120.0)
        except (TypeError, ValueError):
            skipped["bad_meta"] += 1
            continue
        if (a_pos < 5.0 or b_pos < 0.05 or dur_a < 60.0 or dur_b < 60.0
                or bpm_a <= 30 or bpm_b <= 30):
            skipped["range"] += 1
            continue
        out.append({
            "mix": str(c["mix_id"]), "a": da, "b": db,
            "a_pos": a_pos, "b_pos": b_pos, "dur_a": dur_a, "dur_b": dur_b,
            "bpm_a": bpm_a, "bpm_b": bpm_b,
            "macro": x.get("macro"), "mined": bool(c.get("mined")),
        })
    print(f"imitation clips: {len(out)} skipped={dict(skipped)}", flush=True)
    return out


def _seg(arr: np.ndarray, t0: float, t1: float, hop: float):
    a = max(0, int(round(t0 / hop)))
    b = min(len(arr), int(round(t1 / hop)) + 1)
    if b <= a:
        b = min(len(arr), a + 1)
    if b <= a:
        return None
    return arr[a:b]


def _globals(arr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mu = arr.mean(axis=0)
    sd = arr.std(axis=0) + 1e-4
    return mu, sd


def _local_feats(arr: np.ndarray, t: float, hop: float, mu, sd) -> list[float]:
    n = len(arr)
    w_near = _seg(arr, t - 0.6, t + 0.6, hop)
    w_prev = _seg(arr, t - 4.0, t, hop)
    w_next = _seg(arr, t, t + 4.0, hop)
    w_far = _seg(arr, t + 4.0, t + 12.0, hop)
    w_early = _seg(arr, t - 8.0, t - 4.0, hop)
    out = []
    for c in range(arr.shape[1]):
        near = float(w_near[:, c].mean()) if w_near is not None else 0.0
        prev = float(w_prev[:, c].mean()) if w_prev is not None else 0.0
        nxt = float(w_next[:, c].mean()) if w_next is not None else 0.0
        far = float(w_far[:, c].mean()) if w_far is not None else 0.0
        early = float(w_early[:, c].mean()) if w_early is not None else 0.0
        out += [
            (near - mu[c]) / sd[c],
            (prev - mu[c]) / sd[c],
            (nxt - mu[c]) / sd[c],
            (far - mu[c]) / sd[c],
            (nxt - prev),          # локальный скачок вокруг точки
            (far - nxt),           # что будет дальше
            (prev - early),        # что было до
        ]
    # относительные доли полос (тембр) в окрестности точки
    if w_near is not None:
        m = w_near.mean(axis=0)
        s = float(m[0]) + 1e-4
        out += [float(m[1] / s), float(m[2] / s), float(m[3] / s),
                float(m[4])]
    else:
        out += [0.0, 0.0, 0.0, 0.0]
    return out


def _global_feats(arr: np.ndarray, dur: float, bpm: float) -> list[float]:
    mu, sd = _globals(arr)
    n = len(arr)
    q = max(1, n // 5)
    head = arr[:q].mean(axis=0)
    tail = arr[-q:].mean(axis=0)
    mid = arr[n // 4: 3 * n // 4].mean(axis=0) if n > 8 else mu
    out = [float(dur), float(bpm), float(mu[0]), float(sd[0]),
           float(mu[5]), float(sd[5]), float(mu[7])]
    out += [float(v) for v in head[:6]]
    out += [float(v) for v in tail[:6]]
    out += [float(v) for v in mid[:6]]
    out += [float(tail[0] - head[0]), float(tail[5] - head[5])]
    return out


def _pos_feats(t: float, dur: float, bpm: float, bar: float) -> list[float]:
    frac = t / max(1.0, dur)
    rem = max(0.0, dur - t)
    bar = max(1e-6, bar)
    return [
        frac, frac * frac, frac ** 3, math.sqrt(max(0.0, frac)),
        math.exp(-frac / 0.08), math.exp(-frac / 0.2),
        math.exp(-frac / 0.5),
        rem / 60.0, t / 60.0,
        math.log1p(max(0.0, dur - t)), math.log1p(max(0.0, t)),
        t / bar, rem / bar,
        1.0 if dur > 0 else 0.0,
        math.log(max(1.0, dur)),
        bpm / 120.0,
        bpm / 200.0,
        dur / 240.0,
    ]


def build_task(clips: list[dict], env: dict, hop: float, task: str):
    """Возвращает список записей: (mix, F_full, y_idx, times, pos_cols)."""
    records = []
    for c in clips:
        if task == "exit":
            sid, oid = c["a"], c["b"]
            t_true, dur_s, dur_o = c["a_pos"], c["dur_a"], c["dur_b"]
            bpm_s, bpm_o = c["bpm_a"], c["bpm_b"]
            step_bars = 2.0
            bar = 4.0 * 60.0 / bpm_s
            lo, hi = 0.25 * dur_s, 0.95 * dur_s if dur_s < 1e9 else dur_s
            hi = min(hi, dur_s - 2.0)
            if task == "exit":
                step = step_bars * bar
                j0 = int(math.ceil(lo / step))
                j1 = int(math.floor(hi / step))
                times = np.arange(j0, j1 + 1) * step
            bar_tol = bar
        else:
            sid, oid = c["b"], c["a"]
            t_true, dur_s, dur_o = c["b_pos"], c["dur_b"], c["dur_a"]
            bpm_s, bpm_o = c["bpm_b"], c["bpm_a"]
            step_bars = 1.0
            bar = 4.0 * 60.0 / bpm_s
            hi = min(0.55 * dur_s, 150.0)
            step = step_bars * bar
            j0 = 0
            j1 = int(math.floor(hi / step))
            times = np.arange(j0, j1 + 1) * step
            bar_tol = bar
        if len(times) < 4:
            continue
        # ближайший кандидат к истинной точке
        dist = np.abs(times - t_true)
        y_idx = int(np.argmin(dist))
        if dist[y_idx] > 0.75 * step:
            continue
        arr = env[sid]
        oarr = env[oid]
        if len(arr) < 8 or len(oarr) < 8:
            continue
        F, pos_cols = build_candidate_matrix(
            arr, oarr, times, dur_s, dur_o, bpm_s, bpm_o, bar, hop)
        records.append({
            "mix": c["mix"], "X": F, "y": y_idx, "times": times,
            "t_true": float(t_true), "bar": float(bar_tol),
            "pos_cols": pos_cols, "n": len(times), "dur_s": float(dur_s),
            "mined": bool(c.get("mined")),
            "frac": float(t_true / max(1.0, dur_s)),
            "local_cols": int(F.shape[1] - pos_cols - 34),
        })
    return records


def _softmax_scores(model, X):
    return model(X)


def train_listwise(Xs, ys, F, torch, dev, epochs=120, lr=0.05, wd=1e-2,
                   hidden=0, dropout=0.15, seed=0, weights=None):
    torch.manual_seed(seed)
    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            if hidden > 0:
                self.net = torch.nn.Sequential(
                    torch.nn.Linear(F, hidden), torch.nn.GELU(),
                    torch.nn.Dropout(dropout),
                    torch.nn.Linear(hidden, 1))
            else:
                self.net = torch.nn.Linear(F, 1)

        def forward(self, x):
            return self.net(x).squeeze(-1)

    model = Model().to(dev)
    allx = np.concatenate(Xs, 0)
    mu = allx.mean(0)
    sd = allx.std(0) + 1e-4
    n = len(Xs)
    kmax = max(x.shape[0] for x in Xs)
    Xpad = torch.zeros(n, kmax, F, device=dev)
    mask = torch.zeros(n, kmax, dtype=torch.bool, device=dev)
    for i, x in enumerate(Xs):
        k = x.shape[0]
        Xpad[i, :k] = torch.tensor((x - mu) / sd, device=dev)
        mask[i, :k] = True
    ys_t = torch.tensor(ys, dtype=torch.long, device=dev)
    w_t = (torch.tensor(weights, dtype=torch.float32, device=dev)
           if weights is not None else None)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    for ep in range(epochs):
        model.train()
        opt.zero_grad()
        logits = model(Xpad).masked_fill(~mask, -1e9)
        per = torch.nn.functional.cross_entropy(logits, ys_t,
                                                 reduction="none")
        loss = ((per * w_t).sum() / w_t.sum()) if w_t is not None else per.mean()
        loss.backward()
        opt.step()
    return {"model": model, "mu": mu, "sd": sd, "hidden": hidden}


def predict_record(state, rec, torch, dev):
    x = torch.tensor((rec["X"] - state["mu"]) / state["sd"], device=dev)
    with torch.no_grad():
        s = state["model"](x).cpu().numpy()
    return s


def metrics_for_records(records, scores_list):
    top1 = top3 = 0
    mrr = 0.0
    hit = defaultdict(float)
    n = len(records)
    for rec, sc in zip(records, scores_list):
        order = np.argsort(-sc)
        y = rec["y"]
        top1 += int(order[0] == y)
        top3 += int(y in order[:3])
        rank = int(np.where(order == y)[0][0]) + 1
        mrr += 1.0 / rank
        t_pred = rec["times"][order[0]]
        err = abs(t_pred - rec["t_true"])
        for tol in (2.0, 4.0, 8.0):
            hit[f"hit{int(tol)}bar"] += float(err <= tol * rec["bar"])
    out = {
        "n": n,
        "top1": round(top1 / max(1, n), 4),
        "top3": round(top3 / max(1, n), 4),
        "mrr": round(mrr / max(1, n), 4),
    }
    for k, v in hit.items():
        out[k] = round(v / max(1, n), 4)
    return out


def fixed_prior_metrics(records, frac: float):
    scores = []
    for rec in records:
        t_pick = frac * rec["times"][-1] / max(1e-6, rec["times"][-1])  # not used
        # выбираем кандидата, ближайшего к frac * (полная длительность)
        # dur восстановим из times[-1]/... нет — сохраним в rec ниже
        scores.append(rec)
    return None


def run_cv(records, seed_list, torch, dev, feature="full", hidden=0,
           epochs=120, lr=0.05, wd=1e-2, seeds=(0, 1, 2), weight_fn=None):
    mixes = sorted({r["mix"] for r in records})
    all_metrics = []
    for seed in seeds:
        rng = np.random.RandomState(seed)
        fold_of = {m: int(rng.randint(0, 5)) for m in mixes}
        for k in range(5):
            tr = [r for r in records if fold_of[r["mix"]] != k]
            va = [r for r in records if fold_of[r["mix"]] == k]
            if not tr or not va:
                continue
            def slice_feats(r):
                if feature == "full":
                    return r["X"]
                if feature == "pos":
                    return r["X"][:, :r["pos_cols"]]
                if feature == "content":
                    return r["X"][:, r["pos_cols"]:]
                return r["X"]
            Xs = [slice_feats(r) for r in tr]
            ys = [r["y"] for r in tr]
            ws = [weight_fn(r) for r in tr] if weight_fn is not None else None
            st = train_listwise(Xs, ys, Xs[0].shape[1], torch, dev,
                                epochs=epochs, lr=lr, wd=wd, hidden=hidden,
                                seed=seed * 10 + k, weights=ws)
            preds = []
            for r in va:
                rr = dict(r)
                rr["X"] = slice_feats(r)
                # model trained with mu/sd over sliced train
                preds.append(predict_record(st, rr, torch, dev))
            mm = metrics_for_records(va, preds)
            mm["fold"] = k
            mm["seed"] = seed
            all_metrics.append(mm)
    keys = [k for k in all_metrics[0] if k not in ("fold", "seed")]
    out = {}
    for k in keys:
        vals = [m[k] for m in all_metrics]
        out[k] = round(float(np.mean(vals)), 4)
        out[k + "_std"] = round(float(np.std(vals)), 4)
    return out


def random_baseline(records):
    rng = np.random.RandomState(0)
    hit2 = hit4 = 0.0
    n_top1 = 0.0
    for r in records:
        ks = r["n"]
        n_top1 += 1.0 / ks
        for _ in range(20):
            t = r["times"][rng.randint(0, ks)]
            err = abs(t - r["t_true"])
            hit2 += float(err <= 2 * r["bar"])
            hit4 += float(err <= 4 * r["bar"])
    n = len(records)
    return {"top1": round(n_top1 / n, 4),
            "hit2bar": round(hit2 / (n * 20), 4),
            "hit4bar": round(hit4 / (n * 20), 4)}


def main(argv=None) -> int:
    p = argparse.ArgumentParser("train_imitation")
    p.add_argument("--epochs", type=int, default=120)
    p.add_argument("--lr", type=float, default=0.05)
    p.add_argument("--wd", type=float, default=1e-2)
    p.add_argument("--hidden", type=int, default=0)
    p.add_argument("--seeds", type=int, default=3)
    p.add_argument("--mined-weight", type=float, default=1.0,
                   help="вес майненых записей (b_frac<6%); 1.0 — без баланса")
    p.add_argument("--tag", default="", help="суффикс файлов имитационных моделей")
    p.add_argument("--out", default="data/imitation_metrics.json")
    args = p.parse_args(argv)
    t0 = time.time()
    torch = ensure_torch()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    env, hop = load_env()
    clips = load_clips(env)
    seeds = list(range(args.seeds))
    weight_fn = ((lambda r: 1.0 if not r.get("mined") else args.mined_weight)
                 if args.mined_weight != 1.0 else None)
    out = {"n_clips": len(clips), "epochs": args.epochs, "hidden": args.hidden,
           "mined_weight": args.mined_weight}
    for task, prior_frac in (("exit", 0.64), ("entry", 0.12)):
        records = build_task(clips, env, hop, task)
        if not records:
            print(f"{task}: no records", flush=True)
            continue
        print(f"\n{task}: records={len(records)} "
              f"(mined={sum(1 for r in records if r.get('mined'))}) "
              f"mixes={len({r['mix'] for r in records})} "
              f"cands={np.mean([r['n'] for r in records]):.1f} "
              f"({time.time() - t0:.0f}s)", flush=True)
        res = {}
        # prior baseline: ближайший кандидат к frac*длительности
        # нужно знать dur: восстановим по times и frac не можем; добавим
        # метрики по записям отдельно через поле dur_s
        prior_scores = []
        for r in records:
            t_pick = prior_frac * r["dur_s"]
            prior_scores.append(-np.abs(r["times"] - t_pick))
        res["prior"] = metrics_for_records(records, prior_scores)
        res["random"] = random_baseline(records)
        for feat in ("pos", "content", "full"):
            res[feat] = run_cv(records, seeds, torch, dev, feature=feat,
                               hidden=args.hidden, epochs=args.epochs,
                               lr=args.lr, wd=args.wd, seeds=tuple(seeds),
                               weight_fn=weight_fn)
            print(f"  {feat:8s}: {json.dumps(res[feat])}", flush=True)
        out[task] = res
        print(f"  prior   : {json.dumps(res['prior'])}", flush=True)
        print(f"  random  : {json.dumps(res['random'])}", flush=True)
        if args.hidden == 0:
            Xs = [r["X"] for r in records]
            ys = [r["y"] for r in records]
            ws = ([weight_fn(r) for r in records]
                  if weight_fn is not None else None)
            st = train_listwise(Xs, ys, Xs[0].shape[1], torch, dev,
                                epochs=args.epochs, lr=args.lr, wd=args.wd,
                                hidden=0, seed=0, weights=ws)
            net = st["model"].net
            w = net.weight.detach().cpu().numpy().reshape(-1)
            b = float(net.bias.detach().cpu().numpy().reshape(-1)[0])
            mp = ROOT / "data" / f"imitation_{task}{args.tag}.json"
            mp.write_text(json.dumps({
                "task": task, "type": "linear_listwise",
                "n_features": int(len(w)),
                "pos_cols": int(records[0]["pos_cols"]),
                "local_cols": int(records[0].get("local_cols") or 60),
                "mean": [float(v) for v in st["mu"]],
                "scale": [float(v) for v in st["sd"]],
                "coef": [float(v) for v in w],
                "bias": b,
                "meta": {"epochs": args.epochs, "n_records": len(records),
                         "cands_mean": round(float(np.mean(
                             [r["n"] for r in records])), 2),
                         "cv_full": res.get("full")},
            }, ensure_ascii=False), encoding="utf-8")
            print(f"  saved {mp.name}", flush=True)
    Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=1),
                              encoding="utf-8")
    print(f"\nsaved {args.out} ({time.time() - t0:.0f}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
