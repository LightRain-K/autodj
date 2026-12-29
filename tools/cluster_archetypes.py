"""Макро-архетипы из реальных кривых: k-means по нормированным планам.

Сохраняет `data/archetypes.json`: центроиды (8×Q), имена и метки траекторий.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

import tools.train_control_policy as T

Q = 24


def plan_of(rec: dict) -> np.ndarray | None:
    actions = rec.get("actions") or []
    if not actions:
        return None
    c = T._bar_curves(actions, T._n_bars(actions))
    n = c.shape[1]
    xs = np.linspace(0, n - 1, n)
    xq = np.linspace(0, n - 1, Q)
    return np.stack([np.interp(xq, xs, c[i]) for i in range(8)])


def weighted(p: np.ndarray) -> np.ndarray:
    w = np.array([1.0, 1.0, 0.8, 0.5, 0.8, 0.5, 0.3, 0.3], np.float32)
    return (p * w[:, None]).reshape(-1)


def name_cluster(c: np.ndarray) -> str:
    ga, gb = c[0], c[1]
    low_a, low_b = c[2], c[5]
    a_drop = float(ga[0] - ga[-1])
    a_rise = float(ga[-1] - ga[0])
    b_rise = float(gb[-1] - gb[0])
    low_swap = float(low_b[0] - low_a[0])
    flat_gain = max(abs(a_drop), abs(b_rise)) < 0.1
    if a_rise > 0.08 and b_rise > 0.08:
        return "double_up"
    if flat_gain and abs(low_swap) > 2.0:
        return "bass_swap"
    if a_drop > 0.15 and b_rise > 0.15:
        return "blend"
    if b_rise > 0.2:
        return "filter_in"
    if a_drop > 0.2:
        return "filter_out"
    return "blend"


def main() -> int:
    rows = [json.loads(l) for l in Path(
        "data/action_trajectories.jsonl").open(encoding="utf-8")
        if l.strip()]
    items = []
    for r in rows:
        p = plan_of(r)
        if p is not None:
            items.append((r, p))
    X = np.stack([weighted(p) for _, p in items])
    print("trajectories", len(X))
    best = None
    for k in (3, 4, 5, 6):
        km = KMeans(n_clusters=k, n_init=20, random_state=7).fit(X)
        sil = silhouette_score(X, km.labels_)
        print(f"k={k} silhouette={sil:.3f}")
        if best is None or sil > best[0]:
            best = (sil, k, km)
    sil, k, km = best
    labels = km.labels_
    cents = []
    for c in range(k):
        idx = [i for i, l in enumerate(labels) if l == c]
        cent = np.mean([items[i][1] for i in idx], axis=0)
        cents.append({"id": c, "name": name_cluster(cent),
                      "n": len(idx), "curve": np.round(cent, 3).tolist(),
                      "mixes": len({items[i][0].get("mix_id") for i in idx})})
    # если имена совпали — добавить индекс
    seen = {}
    for c in cents:
        seen[c["name"]] = seen.get(c["name"], 0) + 1
        if seen[c["name"]] > 1:
            c["name"] = f"{c['name']}_{seen[c['name']]}"
    out = {"k": int(k), "silhouette": round(float(sil), 3),
           "centroids": cents,
           "labels": [{"mix_id": items[i][0].get("mix_id"),
                       "track_a": items[i][0].get("track_a"),
                       "track_b": items[i][0].get("track_b"),
                       "archetype": int(labels[i])}
                      for i in range(len(items))]}
    Path("data/archetypes.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    for c in cents:
        print(c["id"], c["name"], "n=", c["n"], "mixes=", c["mixes"])
    print("saved data/archetypes.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
