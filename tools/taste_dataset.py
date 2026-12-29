"""Аудит, сплиты и базовые метрики датасета пар AUTODJ-1.

Примеры:
    python tools/taste_dataset.py audit
    python tools/taste_dataset.py split --out-dir data/taste_splits
    python tools/taste_dataset.py baseline --splits-dir data/taste_splits --split val
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import re
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from autodj import paths as paths_mod  # noqa: E402
from autodj.taste_data import TasteStore, clean_title  # noqa: E402


def _default_dataset() -> Path:
    env = os.environ.get("AUTODJ_TASTE_PATH")
    if env:
        return Path(env)
    return paths_mod.app_dir() / "data" / "taste_pairs.jsonl"


def _title_group(rec: dict, side: str = "anchor") -> str:
    obj = rec.get(side) or {}
    name = str(obj.get("name") or clean_title(obj.get("path") or ""))
    s = name.lower()
    s = re.sub(r"[^a-zа-яё0-9]+", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s or str(obj.get("path") or "").lower()


def audit_records(records: list[dict], library_paths: list[str] | None = None,
                  target_anchor: int = 8,
                  target_candidate: int = 25) -> dict:
    total = len(records)
    chosen = [r for r in records if int(r.get("choice", -1)) >= 0]
    none = [r for r in records if int(r.get("choice", -1)) < 0]
    valid = [r for r in records if 0 <= int(r.get("choice", -1)) < len(
        r.get("candidates") or []) or int(r.get("choice", -1)) == -1]
    exp_a: Counter = Counter()
    exp_c: Counter = Counter()
    choices_pos: Counter = Counter()
    by_n: Counter = Counter()
    hashes: Counter = Counter()
    sessions: set[str] = set()
    dup_queries = 0
    for r in records:
        ap = str((r.get("anchor") or {}).get("path") or "")
        if ap:
            exp_a[ap] += 1
        cands = list(r.get("candidates") or [])
        for c in cands:
            cp = str((c or {}).get("path") or "")
            if cp:
                exp_c[cp] += 1
        ch = int(r.get("choice", -1))
        if ch >= 0:
            choices_pos[ch] += 1
        by_n[len(cands)] += 1
        h = str(r.get("query_hash") or "")
        if h:
            hashes[h] += 1
        s = str(r.get("session") or "")
        if s:
            sessions.add(s)
    dup_queries = sum(v - 1 for v in hashes.values() if v > 1)
    paths = set(str(p) for p in (library_paths or []) if p) or set(exp_a) | set(exp_c)
    n = len(paths)
    a_seen = sum(1 for p in paths if exp_a.get(p, 0) >= 1)
    a_target = sum(1 for p in paths if exp_a.get(p, 0) >= target_anchor)
    c_seen = sum(1 for p in paths if exp_c.get(p, 0) >= 1)
    c_target = sum(1 for p in paths if exp_c.get(p, 0) >= target_candidate)
    sum_a = sum(exp_a.get(p, 0) for p in paths)
    sum_c = sum(exp_c.get(p, 0) for p in paths)
    need_a = max(0, n * target_anchor - sum_a)
    need_c = max(0, n * target_candidate - sum_c)
    est_queries = max(need_a, int(math.ceil(need_c / 4.0))) if n else 0
    avg_n = (sum(k * v for k, v in by_n.items()) / total) if total else 0.0
    return {
        "total": total,
        "valid": len(valid),
        "invalid": total - len(valid),
        "chosen": len(chosen),
        "none": len(none),
        "none_ratio": round(len(none) / max(1, total), 3),
        "unique_anchors": len(exp_a),
        "library_tracks": n,
        "anchor_seen": a_seen,
        "anchor_target": a_target,
        "anchor_pct": round(100.0 * a_seen / max(1, n), 1),
        "anchor_target_pct": round(100.0 * a_target / max(1, n), 1),
        "candidate_seen": c_seen,
        "candidate_target": c_target,
        "candidate_pct": round(100.0 * c_seen / max(1, n), 1),
        "candidate_target_pct": round(100.0 * c_target / max(1, n), 1),
        "target_anchor": target_anchor,
        "target_candidate": target_candidate,
        "est_queries_to_target": est_queries,
        "by_n_options": {str(k): int(v) for k, v in sorted(by_n.items())},
        "choice_position_counts": {str(k): int(v) for k, v in sorted(choices_pos.items())},
        "duplicate_query_hashes": dup_queries,
        "sessions": len(sessions),
        "avg_n_options": round(avg_n, 2),
        "min_anchor_exposure": min((exp_a.get(p, 0) for p in paths), default=0),
        "min_candidate_exposure": min((exp_c.get(p, 0) for p in paths), default=0),
    }


def audit_dataset(dataset_path: Path | None = None, db_path: Path | None = None,
                  target_anchor: int = 8, target_candidate: int = 25) -> dict:
    store = TasteStore(dataset_path or _default_dataset())
    recs = store.load()
    lib_paths: list[str] | None = None
    if db_path is not None and Path(db_path).exists():
        try:
            from autodj import db as dbmod

            conn = dbmod.connect(str(db_path))
            try:
                lib_paths = [str(r[0]).replace("\\", "/").lower()
                             for r in conn.execute(
                                 "SELECT path FROM tracks WHERE error IS NULL "
                                 "AND kind='track' AND path IS NOT NULL")]
            finally:
                conn.close()
            # пути в датасете нормализуем к lower для сопоставления
            exp_a = {str((r.get("anchor") or {}).get("path") or "").lower()
                     for r in recs if r.get("anchor")}
            exp_c = set()
            for r in recs:
                for c in (r.get("candidates") or []):
                    if c.get("path"):
                        exp_c.add(str(c["path"]).lower())
            # пересчитаем покрытие с учётом библиотеки (audit_records ждёт
            # точные пути; передадим lower-пути и lower-пути из записей)
            recs_norm = recs
            out = audit_records(recs_norm, lib_paths,
                                target_anchor=target_anchor,
                                target_candidate=target_candidate)
            # audit_records использует пути как есть; для lower-библиотеки
            # пересчёт по lower-ключам:
            a_cnt: Counter = Counter()
            c_cnt: Counter = Counter()
            for r in recs:
                ap = str((r.get("anchor") or {}).get("path") or "").lower()
                if ap:
                    a_cnt[ap] += 1
                for c in (r.get("candidates") or []):
                    cp = str((c or {}).get("path") or "").lower()
                    if cp:
                        c_cnt[cp] += 1
            n = len(lib_paths)
            a_seen = sum(1 for p in lib_paths if a_cnt[p] >= 1)
            a_target = sum(1 for p in lib_paths if a_cnt[p] >= target_anchor)
            c_seen = sum(1 for p in lib_paths if c_cnt[p] >= 1)
            c_target = sum(1 for p in lib_paths if c_cnt[p] >= target_candidate)
            out.update({
                "library_tracks": n,
                "anchor_seen": a_seen,
                "anchor_target": a_target,
                "anchor_pct": round(100.0 * a_seen / max(1, n), 1),
                "anchor_target_pct": round(100.0 * a_target / max(1, n), 1),
                "candidate_seen": c_seen,
                "candidate_target": c_target,
                "candidate_pct": round(100.0 * c_seen / max(1, n), 1),
                "candidate_target_pct": round(100.0 * c_target / max(1, n), 1),
            })
            sum_a = sum(a_cnt[p] for p in lib_paths)
            sum_c = sum(c_cnt[p] for p in lib_paths)
            need_a = max(0, n * target_anchor - sum_a)
            need_c = max(0, n * target_candidate - sum_c)
            out["est_queries_to_target"] = (
                max(need_a, int(math.ceil(need_c / 4.0))) if n else 0)
            return out
        except Exception as e:  # noqa: BLE001
            out = audit_records(recs, None, target_anchor=target_anchor,
                                target_candidate=target_candidate)
            out["db_warning"] = str(e)
            return out
    return audit_records(recs, None, target_anchor=target_anchor,
                         target_candidate=target_candidate)


def _group_key(rec: dict) -> str:
    # группируем по названию трека A, чтобы дубли/ремейки не утекли в val
    return _title_group(rec, "anchor")


def split_records(records: list[dict], ratios: tuple[float, float, float] =
                  (0.8, 0.1, 0.1), seed: int = 42) -> dict[str, list[dict]]:
    """Разбить записи по группам якоря (без утечки одного A в разные сплиты)."""
    valid = [r for r in records if int(r.get("choice", -1)) >= 0]
    if not valid:
        return {"train": [], "val": [], "test": []}
    seen_h: set[str] = set()
    uniq: list[dict] = []
    for r in valid:
        h = str(r.get("query_hash") or "")
        if h and h in seen_h:
            continue
        if h:
            seen_h.add(h)
        uniq.append(r)
    groups: dict[str, list[dict]] = {}
    for r in uniq:
        groups.setdefault(_group_key(r), []).append(r)
    keys = sorted(groups.keys())
    rnd = random.Random(int(seed))
    rnd.shuffle(keys)
    total = len(keys)
    tr, va, te = (float(x) for x in ratios)
    s = max(1e-9, tr + va + te)
    tr, va, te = tr / s, va / s, te / s
    n_train = int(round(total * tr))
    n_val = int(round(total * va))
    if total >= 3:
        n_train = max(1, min(total - 2, n_train))
        n_val = max(1, min(total - n_train - 1, n_val))
    else:
        n_train = max(1, total - 1) if total > 1 else total
        n_val = total - n_train
    if total >= 3 and n_val == 0:
        n_val = 1
        n_train = max(1, total - 2)
    n_test = max(0, total - n_train - n_val)
    out = {"train": [], "val": [], "test": []}
    idx = 0
    for i, k in enumerate(keys):
        if i < n_train:
            part = "train"
        elif i < n_train + n_val:
            part = "val"
        else:
            part = "test"
        out[part].extend(groups[k])
        idx += 1
    # если тест/вал пустые при малом числе групп — не падаем, это нормально
    _ = n_test
    return out


def export_splits(records: list[dict], out_dir: Path,
                  ratios: tuple[float, float, float] = (0.8, 0.1, 0.1),
                  seed: int = 42) -> dict:
    parts = split_records(records, ratios=ratios, seed=seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = {"created_iso": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "seed": int(seed), "ratios": list(ratios),
            "counts": {}, "groups": {}}
    for name in ("train", "val", "test"):
        recs = parts[name]
        p = out_dir / f"{name}.jsonl"
        p.write_text("".join(
            json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n"
            for r in recs), encoding="utf-8")
        anchors = {_group_key(r) for r in recs}
        meta["counts"][name] = len(recs)
        meta["groups"][name] = len(anchors)
    # проверка отсутствия общих групп между сплитами
    gsets = {name: {_group_key(r) for r in parts[name]}
             for name in ("train", "val", "test")}
    meta["group_overlap"] = {
        "train_val": len(gsets["train"] & gsets["val"]),
        "train_test": len(gsets["train"] & gsets["test"]),
        "val_test": len(gsets["val"] & gsets["test"]),
    }
    (out_dir / "split_meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    return meta


def _load_split(splits_dir: Path, split: str) -> list[dict]:
    if split == "all":
        recs = []
        for n in ("train", "val", "test"):
            p = splits_dir / f"{n}.jsonl"
            if p.exists():
                recs.extend(TasteStore(p).load())
        return recs
    p = splits_dir / f"{split}.jsonl"
    return TasteStore(p).load() if p.exists() else []


def _metric_from_scores(records: list[dict], score_fn) -> dict:
    """score_fn(anchor, candidate) -> float; listwise top-1 и MRR."""
    top1 = 0
    mrr = 0.0
    n = 0
    for r in records:
        ch = int(r.get("choice", -1))
        cands = list(r.get("candidates") or [])
        if ch < 0 or not (0 <= ch < len(cands)):
            continue
        a = r.get("anchor") or {}
        try:
            scores = [float(score_fn(a, c)) for c in cands]
        except Exception:  # noqa: BLE001
            continue
        order = sorted(range(len(cands)), key=lambda i: scores[i], reverse=True)
        rank = order.index(ch) + 1
        top1 += 1 if rank == 1 else 0
        mrr += 1.0 / rank
        n += 1
    return {"n": n,
            "top1": round(top1 / n, 4) if n else 0.0,
            "mrr": round(mrr / n, 4) if n else 0.0}


def baseline_metrics(records: list[dict], data_dir: Path | None = None) -> dict:
    recs = [r for r in records if int(r.get("choice", -1)) >= 0]
    n_opt = [len(r.get("candidates") or []) for r in recs]
    out: dict = {"n": len(recs)}
    if not recs:
        return out
    out["random_expected_top1"] = round(
        sum(1.0 / max(1, x) for x in n_opt) / len(n_opt), 4)
    out["random_expected_mrr"] = round(
        sum(sum(1.0 / k for k in range(1, max(1, x) + 1)) / max(1, x)
            for x in n_opt) / len(n_opt), 4)

    def heur(a: dict, c: dict) -> float:
        s = 0.0
        try:
            if a.get("bpm") and c.get("bpm"):
                s -= abs(float(a["bpm"]) - float(c["bpm"])) / 10.0
            if a.get("energy_mean") is not None and c.get("energy_mean") is not None:
                s -= abs(float(a["energy_mean"]) - float(c["energy_mean"])) * 2.0
            if a.get("role") and c.get("role") and a["role"] == c["role"]:
                s += 0.25
        except (TypeError, ValueError):
            pass
        return s

    out["heuristic_bpm_energy"] = _metric_from_scores(recs, heur)

    # MERT audio baseline (если есть library_mert_audio.npz)
    dd = Path(data_dir or (paths_mod.app_dir() / "data"))
    mp = dd / "library_mert_audio.npz"
    if mp.exists():
        try:
            import numpy as np

            z = np.load(str(mp), allow_pickle=False)
            try:
                ids = [str(k).replace("\\", "/").lower() for k in z["ids"]]
                vec = np.asarray(z["vec"], np.float32)
                win = (np.asarray(z["win"], np.float32)
                       if "win" in z.files and z["win"].ndim == 3 else None)
            finally:
                z.close()
            pos = {k: i for i, k in enumerate(ids)}
            norms = np.linalg.norm(vec, axis=1) + 1e-9
            if win is not None:
                wn = np.linalg.norm(win, axis=2, keepdims=True) + 1e-9

            def cos(a: dict, c: dict) -> float:
                pa = str(a.get("path") or "").lower()
                pc = str(c.get("path") or "").lower()
                ia, ic = pos.get(pa), pos.get(pc)
                if ia is None or ic is None:
                    return -2.0
                return float(np.dot(vec[ia], vec[ic]) / (norms[ia] * norms[ic]))

            out["mert_cosine"] = _metric_from_scores(recs, cos)
        except Exception as e:  # noqa: BLE001
            out["mert_error"] = str(e)

    # Текстовый baseline: bge-m3 (название + смысл + темы + текст песни)
    tp = dd / "text_index.npz"
    if tp.exists():
        try:
            import numpy as np

            z = np.load(str(tp), allow_pickle=False)
            try:
                keys = [str(k).replace("\\", "/").lower() for k in z["keys"]]
                emb = np.asarray(z["emb"], np.float32)
            finally:
                z.close()
            tpos = {k: i for i, k in enumerate(keys)}
            tn = np.linalg.norm(emb, axis=1) + 1e-9

            def tcos(a: dict, c: dict) -> float:
                pa = str(a.get("path") or "").lower()
                pc = str(c.get("path") or "").lower()
                ia, ic = tpos.get(pa), tpos.get(pc)
                if ia is None or ic is None:
                    return -2.0
                return float(np.dot(emb[ia], emb[ic]) / (tn[ia] * tn[ic]))

            out["text_cosine"] = _metric_from_scores(recs, tcos)
        except Exception as e:  # noqa: BLE001
            out["text_error"] = str(e)
    return out


def _print_audit(st: dict) -> None:
    print("=== Аудит датасета пар AUTODJ-1 ===")
    print(f"файл: {st.get('path', '')}")
    print(f"записей: {st.get('total', 0)} (валидных {st.get('valid', 0)}, "
          f"выборов {st.get('chosen', 0)}, «никто» {st.get('none', 0)} "
          f"[{float(st.get('none_ratio') or 0) * 100:.1f}%])")
    print(f"уникальных A: {st.get('unique_anchors', 0)} · сессий: "
          f"{st.get('sessions', 0)} · дублей query_hash: "
          f"{st.get('duplicate_query_hashes', 0)} · вариантов в среднем: "
          f"{st.get('avg_n_options', 0)}")
    print(f"библиотека: {st.get('library_tracks', 0)} треков")
    print(f"покрытие A: {st.get('anchor_seen', 0)}/{st.get('library_tracks', 0)} "
          f"({st.get('anchor_pct', 0)}%) · цель {st.get('target_anchor', 8)}×: "
          f"{st.get('anchor_target', 0)}/{st.get('library_tracks', 0)} "
          f"({st.get('anchor_target_pct', 0)}%)")
    print(f"покрытие кандидатов: {st.get('candidate_seen', 0)}/"
          f"{st.get('library_tracks', 0)} ({st.get('candidate_pct', 0)}%) · "
          f"цель {st.get('target_candidate', 25)}×: "
          f"{st.get('candidate_target', 0)}/{st.get('library_tracks', 0)} "
          f"({st.get('candidate_target_pct', 0)}%)")
    print(f"до целей ~ ещё выборов: {st.get('est_queries_to_target', 0)}")
    if st.get("db_warning"):
        print("предупреждение БД:", st["db_warning"])


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser("taste_dataset")
    sub = p.add_subparsers(dest="cmd", required=True)

    pa = sub.add_parser("audit")
    pa.add_argument("--path", default="")
    pa.add_argument("--db", default="")
    pa.add_argument("--target-anchor", type=int, default=8)
    pa.add_argument("--target-candidate", type=int, default=25)
    pa.add_argument("--json", action="store_true")

    ps = sub.add_parser("split")
    ps.add_argument("--path", default="")
    ps.add_argument("--out-dir", default="data/taste_splits")
    ps.add_argument("--ratios", default="0.8,0.1,0.1")
    ps.add_argument("--seed", type=int, default=42)

    pb = sub.add_parser("baseline")
    pb.add_argument("--splits-dir", default="data/taste_splits")
    pb.add_argument("--split", default="val", choices=("train", "val", "test", "all"))
    pb.add_argument("--data-dir", default="")
    pb.add_argument("--json", action="store_true")

    args = p.parse_args(argv)
    if args.cmd == "audit":
        path = Path(args.path) if args.path else _default_dataset()
        dbp = Path(args.db) if args.db else (paths_mod.app_dir() / "library.db")
        st = audit_dataset(path, dbp if dbp.exists() else None,
                           target_anchor=args.target_anchor,
                           target_candidate=args.target_candidate)
        st["path"] = str(path)
        if args.json:
            print(json.dumps(st, ensure_ascii=False, indent=1))
        else:
            _print_audit(st)
        return 0
    if args.cmd == "split":
        path = Path(args.path) if args.path else _default_dataset()
        recs = TasteStore(path).load()
        ratios = tuple(float(x) for x in str(args.ratios).split(","))
        if len(ratios) != 3:
            raise SystemExit("ratios должны быть из 3 чисел через запятую")
        meta = export_splits(recs, Path(args.out_dir), ratios=ratios,
                             seed=args.seed)
        print(json.dumps(meta, ensure_ascii=False, indent=1))
        return 0
    if args.cmd == "baseline":
        recs = _load_split(Path(args.splits_dir), args.split)
        dd = Path(args.data_dir) if args.data_dir else None
        res = baseline_metrics(recs, data_dir=dd)
        res["split"] = args.split
        if args.json:
            print(json.dumps(res, ensure_ascii=False, indent=1))
        else:
            print("=== Базовые метрики (listwise top-1 / MRR) ===")
            print(f"выборок: {res.get('n', 0)} · случайный ориентир: "
                  f"top1 {res.get('random_expected_top1', 0):.3f}, "
                  f"MRR {res.get('random_expected_mrr', 0):.3f}")
            for k in ("heuristic_bpm_energy", "mert_cosine", "text_cosine"):
                if isinstance(res.get(k), dict):
                    m = res[k]
                    print(f"{k}: top1 {m['top1']:.3f}, MRR {m['mrr']:.3f} "
                          f"(n={m['n']})")
            if res.get("mert_error"):
                print("MERT baseline:", res["mert_error"])
            if res.get("text_error"):
                print("TEXT baseline:", res["text_error"])
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
