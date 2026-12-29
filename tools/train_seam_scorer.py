"""Seam Scorer: обучение на контролируемых деградациях + проверка на 👍/👎.

1. Берём реальные библиотечные пары (BPM рядом) и их лучший anchor-переход
   как эталон (такт-в-такт, фраза, бас-своп, без вокал-на-вокал).
2. Генерируем hard negatives ТОЙ ЖЕ пары контролируемыми порчами:
      phase_shift   — вход B сдвинут на ±0.25 бита (фазовый фламаут);
      point_shift   — точка ухода A сдвинута на ±1 такт (мимо фразы/дропа);
      entry_shift   — вход B на ±2 такта (не попадает в дроп/вокал);
      bars_change   — другая длина бленда (2/4/8/16);
      alt_bad       — другой кандидат anchor с худшим вокал-конфликтом/провалом.
   Признаки — `autodj.seam_features` (37 шт., без рендера).
3. Pairwise логистика (winner−loser, симметричные d/−d), GroupKFold по паре
   треков; отчёт точности по типам деградаций и веса.
4. Валидация на реальных оценках: clean compare-группы из `feedback` (268):
   насколько seam-скор ранжирует 👍 выше 👎 (same-point / все группы), и
   даёт ли он прирост вместе с preference-ранкером (`feedback_ranker`).

    python tools/train_seam_scorer.py --pairs 300
"""

from __future__ import annotations

import argparse
import json
import random
import sqlite3
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from autodj.anchor_align import align  # noqa: E402
from autodj.seam_features import FEATURES, seam_features, vector  # noqa: E402

OUT_MODEL = ROOT / "data" / "seam_scorer.json"
OUT_METRICS = ROOT / "data" / "seam_scorer_metrics.json"
OUT_DATA = ROOT / "data" / "seam_synth.npz"


def load_index():
    idx = json.loads((ROOT / "data" / "library_index.json").read_text(
        encoding="utf-8"))
    tracks = {k: v for k, v in idx.items()
              if float(v.get("bpm") or 0) > 0
              and float(v.get("duration") or 0) > 120.0
              and str(v.get("camelot") or "")}
    return idx, tracks


def sample_pairs(tracks: dict, n_pairs: int, seed: int = 7):
    keys = sorted(tracks)
    bpm = np.array([float(tracks[k]["bpm"]) for k in keys])
    rng = np.random.RandomState(seed)
    order = list(range(len(keys)))
    rng.shuffle(order)
    pairs, seen = [], set()
    for i in order:
        la = np.log2(bpm / bpm[i])
        ok = np.flatnonzero((np.abs(la) <= 0.04) & (np.arange(len(keys)) != i))
        if ok.size == 0:
            continue
        j = int(ok[rng.randint(0, ok.size)])
        key = (keys[min(i, j)], keys[max(i, j)])
        if key in seen:
            continue
        seen.add(key)
        pairs.append((keys[i], keys[j]))
        if len(pairs) >= n_pairs:
            break
    return pairs


def degrade_candidates(a, b, base):
    """Контролируемые негативы для базового перехода (та же пара)."""
    point, start_b, bars = base["point"], base["start_b"], int(base["bars"])
    bpm_a = float(a.get("bpm") or 120.0)
    bpm_b = float(b.get("bpm") or 120.0)
    bar_a = 4.0 * 60.0 / bpm_a
    bar_b = 4.0 * 60.0 / bpm_b
    beat_b = 60.0 / bpm_b
    dur_a = float(a.get("duration") or 0.0)
    dur_b = float(b.get("duration") or 0.0)
    out = []

    def add(kind, pt, sb, br):
        if br < 1 or sb < 0 or pt < 0:
            return
        if br * bar_a < 2.0 or pt + br * bar_a > dur_a - 1.0:
            return
        if sb + br * bar_b > dur_b - 1.0:
            return
        out.append((kind, pt, sb, br))

    # фаза входа B (четверть/полубита)
    for k, d in (("phase_a", 0.25), ("phase_b", -0.25), ("phase_half", 0.5)):
        add(k, point, start_b + d * beat_b, bars)
    # сдвиг точки выхода A на такт/два
    for k, d in (("point_p1", 1), ("point_m1", -1)):
        add(k, point + d * bar_a, start_b, bars)
    # сдвиг входа B на 2 такта (вокал/дроп/энергия)
    for k, d in (("entry_p2", 2), ("entry_m2", -2)):
        add(k, point, start_b + d * bar_b, bars)
    # другая длина бленда при той же точке входа
    for k, nb in (("bars_short", max(2, bars // 2)),
                  ("bars_long", min(32, bars * 2))):
        if nb != bars:
            add(k, point, start_b, nb)
    return out


def _degrade_types():
    return ["phase_a", "phase_b", "phase_half", "point_p1", "point_m1",
            "entry_p2", "entry_m2", "bars_short", "bars_long", "alt_bad"]


def _score_breakdown(y, deg, groups, scores):
    accs = {}
    for kind in sorted(set(deg.tolist())):
        if kind == "base":
            continue
        ok = []
        for g in np.unique(groups):
            idx = np.where(groups == g)[0]
            pos = idx[y[idx] == 1]
            neg = idx[(y[idx] == 0) & (deg[idx] == kind)]
            if len(pos) and len(neg):
                ok.append(float(np.mean(scores[pos] > scores[neg])))
        if ok:
            accs[kind] = round(float(np.mean(ok)), 4)
    pair_all = []
    for g in np.unique(groups):
        idx = np.where(groups == g)[0]
        pos = idx[y[idx] == 1]
        neg = idx[y[idx] == 0]
        if len(pos) and len(neg):
            pair_all.append(float(np.mean(scores[pos] > scores[neg])))
    return {"auc": round(float(roc_auc_score(y, scores)), 4),
            "pair_acc": round(float(np.mean(pair_all)), 4),
            "by_degrade": accs}


def build_dataset(pairs, tracks, verbose=True):
    from autodj.anchor_align import cost_of

    X, y, deg, grp, costs = [], [], [], [], []

    def append_sample(ka, kb, kind, pt, sb, br, label):
        a, b = tracks[ka], tracks[kb]
        ff = seam_features(a, b, pt, sb, br)
        X.append(vector(ff))
        y.append(label)
        deg.append(kind)
        grp.append(f"{ka}|{kb}")
        try:
            costs.append(float(cost_of(a, b, pt, sb, br)["cost"]))
        except Exception:  # noqa: BLE001
            costs.append(9.0)

    skipped = 0
    for pi, (ka, kb) in enumerate(pairs):
        a, b = tracks[ka], tracks[kb]
        try:
            al = align(a, b, bars_options=(4, 8, 16), top=16)
        except Exception as e:  # noqa: BLE001
            if verbose:
                print(f"align fail {pi}: {type(e).__name__}: {e}", flush=True)
            skipped += 1
            continue
        if not al:
            skipped += 1
            continue
        base = al[0]
        try:
            append_sample(ka, kb, "base", base["point"], base["start_b"],
                          int(base["bars"]), 1)
        except Exception as e:  # noqa: BLE001
            if verbose and pi < 3:
                print("feat fail", e, flush=True)
            skipped += 1
            continue
        # контролируемые порчи
        for kind, pt, sb, br in degrade_candidates(a, b, base):
            try:
                append_sample(ka, kb, kind, pt, sb, br, 0)
            except Exception:  # noqa: BLE001
                continue
        # «плохие» альтернативные кандидаты из align
        base_cost = float(base.get("cost") or 0.0)
        base_voc = float(base.get("vocal") or 0.0)
        worse = [r for r in al[1:]
                 if float(r.get("cost") or 0.0) > base_cost + 0.15
                 and (float(r.get("vocal") or 0.0) > base_voc + 0.08
                      or float(r.get("dip") or 0.0) > 0.04)]
        rng = random.Random(pi)
        rng.shuffle(worse)
        for r in worse[:2]:
            try:
                append_sample(ka, kb, "alt_bad", r["point"], r["start_b"],
                              int(r["bars"]), 0)
            except Exception:  # noqa: BLE001
                continue
        if verbose and (pi + 1) % 25 == 0:
            print(f"pairs {pi + 1}/{len(pairs)} samples={len(y)}", flush=True)
    if not X:
        raise SystemExit("нет данных")
    return (np.stack(X).astype(np.float32), np.array(y, np.int32),
            np.array(deg), np.array(grp), np.array(costs, np.float32))


def fit_pairwise(X: np.ndarray, y: np.ndarray, deg: np.ndarray,
                 groups: np.ndarray):
    """Возвращает (scaler, coef) — pairwise LR на разницах base−neg."""
    sc = StandardScaler().fit(X)
    Z = sc.transform(X)
    D = []
    for g in np.unique(groups):
        idx = np.where(groups == g)[0]
        pos = idx[y[idx] == 1]
        neg = idx[y[idx] == 0]
        if len(pos) == 0 or len(neg) == 0:
            continue
        for p in pos:
            for n in neg:
                D.append(Z[p] - Z[n])
    D = np.stack(D)
    Xd = np.concatenate([D, -D], 0)
    yd = np.concatenate([np.ones(len(D)), np.zeros(len(D))])
    clf = LogisticRegression(C=0.1, max_iter=3000, fit_intercept=False)
    clf.fit(Xd, yd)
    return sc, clf.coef_[0].astype(np.float32)


def group_metrics(X, y, deg, groups, C_values=(0.05, 0.1, 0.2)):
    """GroupKFold по парам; pairwise LR на разницах внутри пар."""
    gkf = GroupKFold(n_splits=5)
    best = None
    for C in C_values:
        scores = np.zeros(len(y), np.float64)
        for tr, va in gkf.split(X, y, groups):
            sc = StandardScaler().fit(X[tr])
            Ztr, Zva = sc.transform(X[tr]), sc.transform(X[va])
            D = []
            for g in np.unique(groups[tr]):
                idx_tr = np.where(groups[tr] == g)[0]
                pos = idx_tr[y[tr][idx_tr] == 1]
                neg = idx_tr[y[tr][idx_tr] == 0]
                for p in pos:
                    for n in neg:
                        D.append(Ztr[p] - Ztr[n])
            if not D:
                continue
            D = np.stack(D)
            Xd = np.concatenate([D, -D], 0)
            yd = np.concatenate([np.ones(len(D)), np.zeros(len(D))])
            clf = LogisticRegression(C=C, max_iter=3000, fit_intercept=False)
            clf.fit(Xd, yd)
            scores[va] = Zva @ clf.coef_[0]
        out = _score_breakdown(y, deg, groups, scores)
        out["C"] = C
        if best is None or out["pair_acc"] > best["pair_acc"]:
            best = out
    return best


def _pair_acc(y, scores, clean_groups, kinds):
    """Точность ранжирования winner > среднего loser по группам."""
    out = {}
    for tag in ("all", "same", "diff"):
        ok = []
        for g, kind in zip(clean_groups, kinds):
            if tag != "all" and kind != tag:
                continue
            win = [i for i in g if y[i] == 1][0]
            lose = [i for i in g if y[i] == 0]
            ok.append(float(scores[win] > np.mean(scores[lose])))
        out[tag] = round(float(np.mean(ok)), 4) if ok else None
        out[tag + "_n"] = len(ok)
    return out


def _cv_pairwise(X, y, pair_groups, clean_groups, kinds, C=0.1):
    """GroupKFold(5) по паре треков; pairwise LR на разницах внутри групп."""
    uniq = sorted(set(pair_groups))
    fold_of = {p: i % 5 for i, p in enumerate(uniq)}
    pred = np.zeros(len(y), np.float64)
    for k in range(5):
        tr = np.array([i for i in range(len(y))
                       if fold_of[pair_groups[i]] != k])
        va = np.array([i for i in range(len(y))
                       if fold_of[pair_groups[i]] == k])
        if len(tr) < 8 or len(va) == 0:
            continue
        sc = StandardScaler().fit(X[tr])
        Ztr, Zva = sc.transform(X[tr]), sc.transform(X[va])
        pos = {int(orig): j for j, orig in enumerate(tr)}
        D = []
        for g in clean_groups:
            if any(i not in pos for i in g):
                continue
            wins = [pos[i] for i in g if y[i] == 1]
            lose = [pos[i] for i in g if y[i] == 0]
            for w in wins:
                for l in lose:
                    D.append(Ztr[w] - Ztr[l])
        if not D:
            continue
        D = np.stack(D)
        Xd = np.concatenate([D, -D], 0)
        yd = np.concatenate([np.ones(len(D)), np.zeros(len(D))])
        clf = LogisticRegression(C=C, max_iter=3000, fit_intercept=False)
        clf.fit(Xd, yd)
        pred[va] = Zva @ clf.coef_[0]
    return pred


def validate_on_feedback():
    """Проверка seam-признаков на clean compare-группах реальных 👍/👎.

    Сравниваем в одинаковой CV (GroupKFold по паре треков):
      * только preference-признаки (`feedback_ranker`);
      * только seam-признаки;
      * preference + seam.
    """
    from autodj import db
    from autodj.dataset import collect
    from autodj.feedback_ranker import enrich, vector as pref_vector

    idx, tracks = load_index()
    norm = lambda p: str(p or "").replace("\\", "/")
    idx_norm = {norm(k): k for k in idx}
    conn = db.connect(str(ROOT / "library.db"))
    rows = collect(conn, emb_path=None, vocals_path="vocals.npz")
    raw = [dict(r) for r in conn.execute(
        "SELECT * FROM feedback WHERE COALESCE(note,'') <> 'point_bad' "
        "ORDER BY id")]
    n = min(len(rows), len(raw))
    rows, raw = rows[:n], raw[:n]
    Xs, Xp, y, pts, pair, cmp = [], [], [], [], [], []
    for r, fr in zip(rows, raw):
        ka = idx_norm.get(norm(r.get("a_path")))
        kb = idx_norm.get(norm(r.get("b_path")))
        if ka is None or kb is None:
            continue
        a, b = idx[ka], idx[kb]
        point = float(r.get("point") or 0.0)
        start_b = float(r.get("start_b") or 0.0)
        bar_a = 4.0 * 60.0 / max(1.0, float(a.get("bpm") or 120.0))
        fade = float(r["features"].get("fade") or 0.0)
        bars = max(1, int(round(fade / bar_a))) if fade > 0.5 else 1
        try:
            sf = seam_features(a, b, point, start_b, bars)
        except Exception:  # noqa: BLE001
            continue
        try:
            ctx = json.loads(fr.get("context") or "{}")
        except Exception:  # noqa: BLE001
            ctx = {}
        b_bpm = float(fr.get("b_bpm") or 120.0)
        ef = enrich(r["features"], str(fr.get("track_a") or ""),
                    str(fr.get("track_b") or ""), point, start_b,
                    b_bpm=b_bpm, b_mix_in=float(ctx.get("b_mix_in") or 0.0),
                    b_drop=float(ctx.get("b_drop") or 0.0))
        Xs.append(vector(sf))
        Xp.append(pref_vector(ef))
        y.append(int(r["y"]))
        pts.append(round(point, 1))
        pair.append(f"{r['a_path']}|{r['b_path']}")
        cmp.append(str(r.get("cmp_group") or ""))
    if not Xs:
        return {"error": "no matched feedback rows"}
    Xs = np.stack(Xs).astype(np.float32)
    Xp = np.stack(Xp).astype(np.float32)
    y = np.array(y, np.int32)
    by = defaultdict(list)
    for i, g in enumerate(cmp):
        if g:
            by[g].append(i)
    clean_groups, kinds = [], []
    for g, ids in by.items():
        if len(ids) >= 2 and int(y[ids].sum()) == 1:
            clean_groups.append(ids)
            same = len({pts[i] for i in ids}) == 1
            kinds.append("same" if same else "diff")
    Xall = np.concatenate([Xp, Xs], 1)
    res = {"n_rows": int(len(y)), "pos": int(y.sum()),
           "n_clean_groups": len(clean_groups),
           "n_same": kinds.count("same"), "n_diff": kinds.count("diff")}
    for name, Xm in (("pref", Xp), ("seam", Xs), ("pref+seam", Xall)):
        pred = _cv_pairwise(Xm, y, pair, clean_groups, kinds)
        res[name] = _pair_acc(y, pred, clean_groups, kinds)
    # корреляция seam-скора с preference-скором на уровне швов
    return res


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser("train_seam_scorer")
    p.add_argument("--pairs", type=int, default=300)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--out", default=str(OUT_MODEL))
    p.add_argument("--metrics", default=str(OUT_METRICS))
    args = p.parse_args(argv)
    t0 = time.time()
    idx, tracks = load_index()
    print(f"tracks={len(tracks)}", flush=True)
    pairs = sample_pairs(tracks, args.pairs, seed=args.seed)
    print(f"pairs={len(pairs)}", flush=True)
    X, y, deg, groups, costs = build_dataset(pairs, tracks)
    print(f"samples={len(y)} pos={int(y.sum())} "
          f"degrade_types={len(set(deg))} ({time.time() - t0:.0f}s)", flush=True)
    np.savez_compressed(str(OUT_DATA), X=X, y=y, deg=deg, groups=groups,
                        costs=costs)
    res = group_metrics(X, y, deg, groups)
    print("CV learned seam:", json.dumps(res, ensure_ascii=False, indent=1),
          flush=True)
    heur = _score_breakdown(y, deg, groups, -costs.astype(np.float64))
    print("CV heuristic anchor cost:", json.dumps(heur, ensure_ascii=False,
                                                 indent=1), flush=True)
    sc, coef = fit_pairwise(X, y, deg, groups)
    order = np.argsort(-np.abs(coef))
    top = [(FEATURES[k], round(float(coef[k]), 3)) for k in order[:16]]
    print("top weights:", top, flush=True)
    fb = validate_on_feedback()
    print("feedback validation:", json.dumps(fb, ensure_ascii=False, indent=1),
          flush=True)
    # сохраняем модель
    Path(args.out).write_text(json.dumps({
        "features": FEATURES, "mean": [float(v) for v in sc.mean_],
        "scale": [float(v) for v in sc.scale_],
        "coef": [float(v) for v in coef],
        "meta": {"C": 0.1, "n_samples": int(len(y)),
                 "n_pairs": len(set(groups)), "cv": res,
                 "heuristic_cv": heur,
                 "degrade_types": sorted(set(deg.tolist()))},
    }, ensure_ascii=False), encoding="utf-8")
    Path(args.metrics).write_text(json.dumps({
        "cv": res, "heuristic": heur, "top_weights": top, "feedback": fb,
        "n_samples": int(len(y)), "n_pos": int(y.sum()),
        "n_pairs": int(len(set(groups))),
        "degrade_types": sorted(set(deg.tolist())),
    }, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"saved {args.out} ({time.time() - t0:.0f}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
