"""Обучение role-классификатора (preparty/main/postparty/thematic/fanfare).

Метки — смысловые папки (слабый prior, не ручная разметка). Признаки:
- num: BPM/энергия/длительность/вокал (как раньше);
- card: Sound Card 2.0 (LUFS/динамика/танцевальность/доля вокала/спектр/флюкс);
- clap: CLAP-аудио;
- text: bge-m3 (название/summary/темы/текст);
- mert: MERT-v1-95M аудио-эмбеддинг (звучание/жанр/тембр).
Сравнивает наборы 5-fold CV по macro-F1 и сохраняет лучший в
`data/role_classifier.joblib` (старая модель — в `data/role_classifier_v1.joblib`).
"""
from __future__ import annotations

import json
import os
import shutil
import sqlite3
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from autodj import roles, sound_cards, text_embed  # noqa: E402

ROLE_IDS = ["preparty", "main", "postparty", "thematic", "fanfare"]

LAYOUTS = {
    "num": ["num"],
    "num+text": ["num", "text"],
    "num+clap": ["num", "clap"],
    "all": ["num", "clap", "text"],
    "num+card": ["num", "card"],
    "num+card+text": ["num", "card", "text"],
    "num+card+clap+text": ["num", "card", "clap", "text"],
    "all+mert": ["num", "clap", "text", "mert"],
    "full": ["num", "card", "clap", "text", "mert"],
}


def _npz_map(path: Path) -> dict[str, np.ndarray]:
    z = np.load(str(path), allow_pickle=False)
    ks = [str(k).replace("\\", "/").lower() for k in z["keys"]]
    return {k: np.asarray(v, np.float32) for k, v in zip(ks, z["emb"])}


def _mert_map() -> dict[str, np.ndarray]:
    p = ROOT / "data" / "library_mert.npz"
    if not p.exists():
        return {}
    z = np.load(str(p), allow_pickle=False)
    out = {}
    for k, v in zip(z["ids"], z["vec"]):
        vv = np.asarray(v, np.float32)
        n = float(np.linalg.norm(vv))
        out[str(k).replace("\\", "/").lower()] = vv / n if n > 0 else vv
    return out


def build_dataset():
    dbp = Path(os.environ.get("AUTODJ_DB_PATH") or (ROOT / "library.db"))
    conn = sqlite3.connect(f"file:{dbp.as_posix()}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    rows = [dict(r) for r in conn.execute(
        "SELECT id, path, bpm, energy_mean, duration FROM tracks "
        "WHERE error IS NULL AND kind='track' AND grid_ok=1 AND duration>45")]
    conn.close()
    idx = {}
    try:
        raw = json.loads((ROOT / "data" / "library_index.json").read_text(
            encoding="utf-8"))
        idx = {str(k).replace("\\", "/").lower(): v for k, v in raw.items()}
    except Exception:  # noqa: BLE001
        pass
    clap = _npz_map(ROOT / "data" / "vibe_audio.npz")
    txt = _npz_map(ROOT / "data" / "text_index.npz")
    mert = _mert_map()
    dim_c = len(next(iter(clap.values()))) if clap else 512
    dim_t = len(next(iter(txt.values()))) if txt else 1024
    dim_m = len(next(iter(mert.values()))) if mert else 768
    Xn, Xcard, Xc, Xt, Xm, y = [], [], [], [], [], []
    cover = {"clap": 0, "text": 0, "mert": 0, "card": 0}
    for r in rows:
        role = roles.folder_role(r["path"])
        if role not in ROLE_IDS:
            continue
        k = text_embed.norm_key(r)
        li = idx.get(k) or {}
        bpm = float(r.get("bpm") or 0.0)
        energy = float(r.get("energy_mean") or 0.0)
        if idx:
            energy = float(li.get("energy") if li.get("energy") is not None
                           else energy)
        dur = float(r.get("duration") or 0.0)
        vocal = float(li.get("vocal") if li.get("vocal") is not None else 0.0)
        Xn.append([np.log2(max(bpm, 1.0) / 120.0), energy,
                   np.log2(max(dur, 10.0) / 180.0), vocal])
        card = sound_cards.get_card(r)
        if card:
            cover["card"] += 1
        Xcard.append(sound_cards.features_for_model(r))
        cv = clap.get(k)
        if cv is None:
            Xc.append(np.zeros(dim_c, np.float32))
        else:
            cover["clap"] += 1
            Xc.append(cv)
        tv = txt.get(k)
        if tv is None:
            Xt.append(np.zeros(dim_t, np.float32))
        else:
            cover["text"] += 1
            Xt.append(tv)
        mv = mert.get(k)
        if mv is None:
            Xm.append(np.zeros(dim_m, np.float32))
        else:
            cover["mert"] += 1
            Xm.append(mv)
        y.append(ROLE_IDS.index(role))
    print("rows", len(y), "coverage", cover, "classes",
          {ROLE_IDS[i]: int((np.array(y) == i).sum())
           for i in range(len(ROLE_IDS))}, flush=True)
    return {
        "num": np.array(Xn, np.float32), "card": np.array(Xcard, np.float32),
        "clap": np.array(Xc, np.float32), "text": np.array(Xt, np.float32),
        "mert": np.array(Xm, np.float32), "y": np.array(y),
        "classes": ROLE_IDS, "dims": {"clap": dim_c, "text": dim_t,
                                      "mert": dim_m},
    }


def _stack(ds: dict, layout: list[str]) -> np.ndarray:
    return np.hstack([ds[p] for p in layout]).astype(np.float32)


def main() -> int:
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import accuracy_score, classification_report, f1_score
    from sklearn.model_selection import StratifiedKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    import joblib

    ds = build_dataset()
    y = ds["y"]
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    report = {}
    best = {"layout": "all", "C": 0.3, "f1": -1.0, "acc": 0.0}
    for name, layout in LAYOUTS.items():
        X = _stack(ds, layout)
        for C in (0.1, 0.3, 1.0):
            accs, f1s = [], []
            for tr, te in skf.split(X, y):
                clf = make_pipeline(
                    StandardScaler(),
                    LogisticRegression(C=C, max_iter=3000,
                                       class_weight="balanced",
                                       random_state=0))
                clf.fit(X[tr], y[tr])
                p = clf.predict(X[te])
                accs.append(accuracy_score(y[te], p))
                f1s.append(f1_score(y[te], p, average="macro"))
            a, m = float(np.mean(accs)), float(np.mean(f1s))
            report[f"{name}_C{C}"] = {"acc": round(a, 3),
                                      "macro_f1": round(m, 3)}
            print(f"{name:22s} C={C:<4} acc={a:.3f} macroF1={m:.3f}", flush=True)
            if m > best["f1"] + 1e-9:
                best = {"layout": name, "layout_parts": layout, "C": C,
                        "f1": m, "acc": a}
    Xb = _stack(ds, best["layout_parts"])
    clf = make_pipeline(
        StandardScaler(),
        LogisticRegression(C=best["C"], max_iter=3000,
                           class_weight="balanced", random_state=0))
    clf.fit(Xb, y)
    pred = clf.predict(Xb)
    labels = list(range(len(ROLE_IDS)))
    print("chosen", best, "\n",
          classification_report(y, pred, labels=labels,
                                target_names=ROLE_IDS), flush=True)
    out = ROOT / "data" / "role_classifier.joblib"
    old = ROOT / "data" / "role_classifier_v1.joblib"
    if out.exists() and not old.exists():
        shutil.copy2(out, old)
    if out.exists():
        # бэкап предыдущей (v2) на случай отката
        try:
            shutil.copy2(out, ROOT / "data" / "role_classifier_prev.joblib")
        except Exception:  # noqa: BLE001
            pass
    from autodj.atomic_io import atomic_joblib_dump, atomic_write_text

    atomic_joblib_dump({
        "model": clf, "classes": ROLE_IDS,
        "feature_set": best["layout"],
        "feature_layout": list(best["layout_parts"]),
        "C": best["C"], "n_train": int(len(y)),
        "dim_clap": int(ds["dims"]["clap"]),
        "dim_text": int(ds["dims"]["text"]),
        "dim_mert": int(ds["dims"]["mert"]),
    }, out)
    metrics = {
        "labels": "semantic folders (roles.py)",
        "n": int(len(y)), "feature_set": best["layout"],
        "feature_layout": list(best["layout_parts"]),
        "C": best["C"],
        "cv_macro_f1": round(best["f1"], 3),
        "cv_acc": round(best["acc"], 3),
        "cv_table": report,
        "classes": ROLE_IDS,
        "train_report": classification_report(
            y, pred, labels=labels, target_names=ROLE_IDS, output_dict=True),
    }
    atomic_write_text(ROOT / "data" / "role_classifier_metrics.json",
                      json.dumps(metrics, ensure_ascii=False, indent=1))
    print("saved", out, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
