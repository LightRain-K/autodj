"""Предсказание архетипа перехода по MERT-окнам пары A/B.

Метка — кластер реальных кривых (`data/archetypes.json`). Проверяем,
есть ли в аудио пары сигнал для выбора рецепта, а не только для склейки.

Контроль — перемешанные признаки (если accuracy не падает до majority,
значит модель использует утечку, а не музыку).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import accuracy_score, confusion_matrix  # noqa: E402
from sklearn.model_selection import GroupKFold  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

FILES = ["data/pair_windows.npz", "data/pair_windows_real.npz",
         "data/pair_windows_unlock.npz"]


def load() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    arch = json.load(open("data/archetypes.json", encoding="utf-8"))
    lab = {(str(r["mix_id"]), str(r["track_a"]), str(r["track_b"])):
           int(r["archetype"]) for r in arch["labels"]}
    feats, y, groups = [], [], []
    seen: dict[tuple[str, str, str], int] = {}
    for fp in FILES:
        p = Path(fp)
        if not p.exists():
            continue
        z = np.load(p, allow_pickle=False)
        win = np.asarray(z["win"], np.float32)
        for i, raw in enumerate(z["meta"]):
            m = json.loads(raw)
            key = (str(m.get("mix_id")), str(m.get("track_a")),
                   str(m.get("track_b")))
            if key not in lab:
                continue
            w = win[i]
            vec = np.concatenate([w.mean(0), w.std(0)])
            if key in seen:
                # один и тот же переход может попасть в несколько npz:
                # дубликаты дают утечку между фолдами
                j = seen[key]
                if (np.abs(feats[j]).sum() < 1e-6
                        and np.abs(vec).sum() > 1e-6):
                    feats[j] = vec
                continue
            seen[key] = len(feats)
            feats.append(vec)
            y.append(lab[key])
            groups.append(key[0])
    return np.stack(feats), np.array(y), np.array(groups)


def cv(X, y, g, shuffle: bool = False) -> dict:
    rng = np.random.default_rng(0)
    pred = np.full(y.shape, -1)
    for tr, va in GroupKFold(n_splits=5).split(X, y, g):
        Xtr = X[tr]
        if shuffle:
            Xtr = Xtr[rng.permutation(len(Xtr))]
        clf = make_pipeline(StandardScaler(),
                            LogisticRegression(C=0.5, max_iter=3000,
                                               class_weight="balanced"))
        clf.fit(Xtr, y[tr])
        pred[va] = clf.predict(X[va])
    acc = float(accuracy_score(y, pred))
    cm = confusion_matrix(y, pred, labels=sorted(set(y.tolist())))
    counts = np.bincount(y, minlength=cm.shape[0])
    return {"acc": round(acc, 3), "majority": round(float(counts.max() / len(y)), 3),
            "confusion": cm.tolist(), "n": int(len(y)),
            "mixes": int(len(set(g.tolist())))}


def main() -> int:
    X, y, g = load()
    print(f"n={len(y)} mixes={len(set(g.tolist()))} feats={X.shape[1]}")
    real = cv(X, y, g)
    shuf = cv(X, y, g, shuffle=True)
    out = {"real": real, "shuffled": shuf,
           "margin_vs_majority": round(real["acc"] - real["majority"], 3)}
    Path("data/archetype_clf_metrics.json").write_text(
        json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
