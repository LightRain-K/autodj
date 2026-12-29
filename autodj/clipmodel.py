"""Энкодер перехода: слышит сам клип, а не только треки до/после.

Обучается на отрендеренных переходах (`feedback.clip`): MERT-эмбеддинг
14-секундного клипа → логистика «победитель против проигравшего».
Это ловит то, чего не видит ranker по окнам: наложение, фильтр, эхо,
разрыв в точке.

    python -m autodj clipmodel --db library.db --clips clips
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from . import db as dbmod
from .pointmodel import _pair_acc, cross_validate_pairs, fit_pairwise


def _rows(conn) -> list[dict]:
    return [dict(r) for r in conn.execute(
        "SELECT id, ts, track_a, track_b, vote, clip, style "
        "FROM feedback WHERE note = 'compare' AND clip IS NOT NULL "
        "ORDER BY id")]


def build_embeddings(db: str = "library.db", clips: str = "clips",
                     out: str = "clip_emb.npz", device: str = "cuda",
                     limit: int = 0) -> dict:
    from .audio import load_mono
    from .embed import EMBED_SR, embed_arrays

    conn = dbmod.connect(db)
    rows = _rows(conn)
    if limit:
        rows = rows[-limit:]
    clips_dir = Path(clips)
    have: dict[str, np.ndarray] = {}
    if Path(out).exists():
        try:
            d = np.load(out, allow_pickle=False)
            have = {str(k): v for k, v in zip(d["ids"], d["vectors"])}
        except Exception:
            have = {}
    todo = [r for r in rows
            if r["clip"] and str(r["id"]) not in have
            and (clips_dir / r["clip"]).exists()]
    print(f"клипов в базе: {len(rows)}, уже посчитано: {len(have)}, "
          f"осталось: {len(todo)}", flush=True)
    arrays = []
    ids = []
    for r in todo:
        try:
            arrays.append(load_mono(str(clips_dir / r["clip"]), EMBED_SR))
            ids.append(str(r["id"]))
        except Exception as e:  # noqa: BLE001
            print(f"пропуск {r['clip']}: {e}")
    for start in range(0, len(arrays), 4):
        vecs = embed_arrays(arrays[start:start + 4], device=device,
                            batch_size=4)
        for i, v in zip(ids[start:start + 4], vecs):
            have[i] = v
        print(f"эмбеддинги: {min(len(arrays), start + 4)}/{len(arrays)}",
              flush=True)
    ks = list(have)
    np.savez_compressed(str(out), ids=np.array(ks),
                        vectors=np.stack([have[k] for k in ks]))
    return {"clips": len(rows), "embedded": len(have), "path": out}


def train(db: str = "library.db", emb: str = "clip_emb.npz",
          out: str = "clipmodel.json", since: str = "") -> dict:
    conn = dbmod.connect(db)
    rows = _rows(conn)
    if since:
        rows = [r for r in rows
                if str(r.get("ts") or "")[:10] >= since]
    if not Path(emb).exists():
        raise ValueError("нет эмбеддингов: сначала clipmodel --build")
    d = np.load(emb, allow_pickle=False)
    vec = {str(k): v for k, v in zip(d["ids"], d["vectors"])}

    groups: dict[tuple, list[dict]] = {}
    for r in rows:
        if str(r["id"]) in vec:
            groups.setdefault((r["ts"], r["track_a"], r["track_b"]),
                              []).append(r)
    pairs = []
    pair_groups = []
    for key, items in groups.items():
        if len(items) < 2:
            continue
        wins = [x for x in items if int(x["vote"] or 0) == 1]
        if len(wins) != 1:
            continue
        win = wins[0]
        xw = vec[str(win["id"])]
        for rec in items:
            if rec is win:
                continue
            diff = xw - vec[str(rec["id"])]
            if float(np.abs(diff).sum()) > 1e-9:
                pairs.append(diff)
                pair_groups.append("|".join(str(x) for x in key))
    if len(pairs) < 10:
        raise ValueError(f"мало пар с клипами: {len(pairs)}")
    cv = cross_validate_pairs(pairs, groups=pair_groups)
    w = fit_pairwise(pairs, l2=5.0)
    model = {"kind": "clip", "w": w, "dim": len(w), "cv": cv,
             "n": len(pairs)}
    Path(out).write_text(json.dumps(model, ensure_ascii=False, indent=1),
                         encoding="utf-8")
    return {"path": out, "n": len(pairs), **cv}


class ClipScorer:
    """Оценка готового клипа: sigmoid(w · MERT(clip))."""

    def __init__(self, model_path: str = "clipmodel.json",
                 device: str = "cuda"):
        self.model = json.loads(Path(model_path).read_text(encoding="utf-8"))
        self.device = device
        self.w = np.array(self.model["w"], dtype=np.float64)

    def score(self, clip_path: str) -> float | None:
        z = self.logit(clip_path)
        if z is None:
            return None
        return 1.0 / (1.0 + np.exp(-max(-30.0, min(30.0, z))))

    def logit(self, clip_path: str) -> float | None:
        from .audio import load_mono
        from .embed import EMBED_SR, embed_array

        try:
            vec = embed_array(load_mono(clip_path, EMBED_SR),
                              device=self.device)
        except Exception:  # noqa: BLE001
            return None
        return float(np.dot(self.w, vec.astype(np.float64)))
