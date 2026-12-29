"""Проверка, насколько замороженные аудио- и текстовые признаки согласованы.

Это не обучение AUTODJ-1, а диагностический зонд:
- можно ли по аудио-признакам (MERT+CLAP) предсказать текстовый эмбеддинг
  (bge-m3: название + смысл + темы + lyrics) линейным отображением (ridge)
  и найти свой текст среди отложенных треков;
- насколько похожи матрицы сходства «аудио-аудио» и «текст-текст».

Если аудио и текст в принципе плохо соотносятся даже линейно, одной головы
ранжирования мало — нужна отдельная alignment-задача / 4B-башня с cross-attention.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from autodj import paths as paths_mod  # noqa: E402


def _norm_path(p) -> str:
    return str(p or "").replace("\\", "/").strip().lower()


def _l2_rows(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, np.float64)
    if x.ndim == 1:
        x = x[None, :]
    n = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.maximum(n, 1e-12)


def load_common_features(data_dir: Path) -> dict:
    """Загрузить три индекса и оставить треки, где есть и звук, и текст."""
    text: dict[str, np.ndarray] = {}
    tp = data_dir / "text_index.npz"
    if tp.exists():
        z = np.load(str(tp), allow_pickle=False)
        try:
            keys = [_norm_path(k) for k in z["keys"]]
            emb = np.asarray(z["emb"], np.float32)
            for i, k in enumerate(keys):
                text[k] = emb[i]
        finally:
            z.close()
    mert: dict[str, np.ndarray] = {}
    mp = data_dir / "library_mert_audio.npz"
    if mp.exists():
        z = np.load(str(mp), allow_pickle=False)
        try:
            ids = [_norm_path(k) for k in z["ids"]]
            src = z["vec"] if "vec" in z.files else z["win"].mean(axis=1)
            emb = np.asarray(src, np.float32)
            for i, k in enumerate(ids):
                mert[k] = emb[i]
        finally:
            z.close()
    clap: dict[str, np.ndarray] = {}
    cp = data_dir / "vibe_audio.npz"
    if cp.exists():
        z = np.load(str(cp), allow_pickle=False)
        try:
            keys = [_norm_path(k) for k in z["keys"]]
            emb = np.asarray(z["emb"], np.float32)
            for i, k in enumerate(keys):
                clap[k] = emb[i]
        finally:
            z.close()
    paths = sorted(set(text) & (set(mert) | set(clap)))
    clap_dim = len(next(iter(clap.values()))) if clap else 0
    mert_dim = len(next(iter(mert.values()))) if mert else 0
    audio = []
    text_m = []
    for p in paths:
        blocks = []
        if clap_dim:
            blocks.append(_l2_rows(clap[p])[0] if p in clap
                          else np.zeros(clap_dim, np.float64))
        if mert_dim:
            blocks.append(_l2_rows(mert[p])[0] if p in mert
                          else np.zeros(mert_dim, np.float64))
        if not blocks:
            continue
        audio.append(np.concatenate(blocks))
        text_m.append(_l2_rows(text[p])[0])
    return {
        "paths": paths,
        "audio": np.asarray(audio, np.float64),
        "text": np.asarray(text_m, np.float64),
        "n_text": len(text), "n_mert": len(mert), "n_clap": len(clap),
    }


def ridge_fit_predict(x_tr: np.ndarray, y_tr: np.ndarray,
                      x_te: np.ndarray, lam: float = 1.0) -> np.ndarray:
    """Двойственная ridge-регрессия X->Y (без huge-матриц при p>n)."""
    x_tr = np.asarray(x_tr, np.float64)
    y_tr = np.asarray(y_tr, np.float64)
    x_te = np.asarray(x_te, np.float64)
    n = x_tr.shape[0]
    if n == 0:
        return np.zeros((x_te.shape[0], y_tr.shape[1]))
    mx = x_tr.mean(axis=0, keepdims=True)
    my = y_tr.mean(axis=0, keepdims=True)
    xc = x_tr - mx
    yc = y_tr - my
    xt = x_te - mx
    # W = X^T (X X^T + lam I)^-1 Y; prediction = xt @ W
    gram = xc @ xc.T + float(lam) * np.eye(n)
    alpha = np.linalg.solve(gram, yc)
    return xt @ (xc.T @ alpha) + my


def retrieval_metrics(query: np.ndarray, gallery: np.ndarray) -> dict:
    q = _l2_rows(query)
    g = _l2_rows(gallery)
    if q.shape[0] == 0 or q.shape[1] != g.shape[1]:
        return {"n": 0, "recall@1": 0.0, "recall@5": 0.0,
                "recall@10": 0.0, "mrr": 0.0}
    sims = q @ g.T
    order = np.argsort(-sims, axis=1)
    n = q.shape[0]
    r1 = r5 = r10 = 0
    mrr = 0.0
    for i in range(n):
        pos = np.where(order[i] == i)[0]
        rank = int(pos[0]) + 1 if pos.size else n + 1
        if rank <= 1:
            r1 += 1
        if rank <= 5:
            r5 += 1
        if rank <= 10:
            r10 += 1
        mrr += 1.0 / rank
    return {
        "n": n,
        "recall@1": round(r1 / n, 4),
        "recall@5": round(r5 / n, 4),
        "recall@10": round(r10 / n, 4),
        "mrr": round(mrr / n, 4),
        "random_expected_mrr": round(float(np.mean(
            [sum(1.0 / k for k in range(1, n + 1)) / n])), 4),
    }


def similarity_correlation(x_te: np.ndarray, y_te: np.ndarray) -> float:
    """Корреляция Пирсона между попарными косинусами аудио и текста."""
    if x_te.shape[0] < 3:
        return 0.0
    xa = _l2_rows(x_te)
    yt = _l2_rows(y_te)
    sa = xa @ xa.T
    sy = yt @ yt.T
    iu = np.triu_indices(x_te.shape[0], k=1)
    a = sa[iu]
    b = sy[iu]
    if a.std() < 1e-12 or b.std() < 1e-12:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def probe(data_dir: Path, test_frac: float = 0.2, seed: int = 42,
          lam: float = 2.0) -> dict:
    data = load_common_features(data_dir)
    n = len(data["paths"])
    out: dict = {
        "files": {"text": data["n_text"], "mert": data["n_mert"],
                  "clap": data["n_clap"], "common_with_audio_and_text": n},
        "test_frac": test_frac, "seed": int(seed), "lambda": lam,
    }
    if n < 12:
        out["error"] = "слишком мало общих треков для зонда (нужно >= 12)"
        return out
    rng = np.random.default_rng(int(seed))
    idx = np.arange(n)
    rng.shuffle(idx)
    n_test = max(4, int(round(n * float(test_frac))))
    test_i = np.sort(idx[:n_test])
    train_i = np.sort(idx[n_test:])
    xa, yt = data["audio"], data["text"]
    # 1) audio -> text
    pred_t = ridge_fit_predict(xa[train_i], yt[train_i], xa[test_i], lam=lam)
    out["audio_to_text"] = retrieval_metrics(pred_t, yt[test_i])
    # 2) text -> audio
    pred_a = ridge_fit_predict(yt[train_i], xa[train_i], yt[test_i], lam=lam)
    out["text_to_audio"] = retrieval_metrics(pred_a, xa[test_i])
    # 3) согласованность структуры сходства (без обучения)
    out["similarity_corr_audio_vs_text"] = round(
        similarity_correlation(xa[test_i], yt[test_i]), 4)
    # 4) прямой текстовый/аудио baseline-поиск внутри своей модальности
    out["text_to_text"] = retrieval_metrics(yt[test_i], yt[test_i])
    out["audio_to_audio"] = retrieval_metrics(xa[test_i], xa[test_i])
    return out


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser("eval_crossmodal")
    p.add_argument("--data-dir", default="")
    p.add_argument("--out", default="")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--test-frac", type=float, default=0.2)
    p.add_argument("--lam", type=float, default=2.0)
    args = p.parse_args(argv)
    dd = Path(args.data_dir) if args.data_dir else (
        paths_mod.app_dir() / "data")
    res = probe(dd, test_frac=args.test_frac, seed=args.seed, lam=args.lam)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(res, ensure_ascii=False, indent=1),
                                  encoding="utf-8")
    print("=== Зонд кросс-модальной согласованности (аудио ↔ текст) ===")
    print(f"общих треков: {res.get('files', {}).get('common_with_audio_and_text')}"
          f" · text={res.get('files', {}).get('text')} mert={res.get('files', {}).get('mert')}"
          f" clap={res.get('files', {}).get('clap')}")
    if res.get("error"):
        print("ошибка:", res["error"])
        return 0
    for k, title in (("audio_to_text", "аудио → текст (ridge)"),
                     ("text_to_audio", "текст → аудио (ridge)"),
                     ("text_to_text", "текст → текст (та же модальность)"),
                     ("audio_to_audio", "аудио → аудио (та же модальность)")):
        m = res.get(k) or {}
        print(f"{title}: n={m.get('n')} R@1={m.get('recall@1')} "
              f"R@5={m.get('recall@5')} R@10={m.get('recall@10')} "
              f"MRR={m.get('mrr')} (random MRR {m.get('random_expected_mrr')})")
    print(f"корреляция попарных сходств аудио/текст: "
          f"{res.get('similarity_corr_audio_vs_text')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
