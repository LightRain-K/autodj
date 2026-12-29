"""Архетипы звучания библиотеки по MERT-эмбеддингам.

Берёт `data/library_mert.npz` (голос MERT-v1-95M) и `data/sound_cards.json`,
делает PCA-whitening + KMeans, профилирует кластеры (BPM/энергия/вокал/
танцевальность/спектр/темы песен) и авто-подписывает их.

Выход:
- `data/music_archetypes.json` — кластеры, профили, названия;
- `data/track_archetypes.npz` — keys (lower path), cluster, vec (PCA, L2).
Запуск: `.venv\\Scripts\\python.exe -X utf8 tools\\build_music_archetypes.py`
"""
from __future__ import annotations

import argparse
import json
import math
import sqlite3
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from autodj import roles  # noqa: E402


def _db_path() -> Path:
    import os
    return Path(os.environ.get("AUTODJ_DB_PATH") or (ROOT / "library.db"))


def _norm(p) -> str:
    return str(p or "").replace("\\", "/").lower()


def _themes_map() -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    try:
        conn = sqlite3.connect(f"file:{_db_path().as_posix()}?mode=ro", uri=True)
        for path, tj in conn.execute(
                "SELECT t.path, l.themes_json FROM track_lyrics l "
                "JOIN tracks t ON t.id = l.track_id "
                "WHERE length(trim(l.themes_json)) > 2"):
            k = _norm(path)
            try:
                arr = json.loads(tj or "[]")
                if isinstance(arr, list):
                    out[k] = [str(x).strip().lower() for x in arr if str(x).strip()]
            except Exception:  # noqa: BLE001
                pass
        conn.close()
    except Exception:  # noqa: BLE001
        pass
    return out


def _cluster_name(profile: dict, themes: list[str]) -> str:
    bpm = float(profile.get("mean_bpm") or 0.0)
    energy = float(profile.get("mean_energy") or 0.0)
    dance = float(profile.get("mean_dance") or 0.0)
    vocal = float(profile.get("mean_vocal_frac") or 0.0)
    low = float(profile.get("mean_low_share") or 0.0)
    high = float(profile.get("mean_high_share") or 0.0)
    main_role = str(profile.get("top_role") or "")
    role_ru = roles.ROLE_LABELS.get(main_role, "")
    parts: list[str] = []
    if dance >= 0.72 and energy >= 0.55 and bpm >= 118:
        parts.append("энергичный танцпол")
    elif bpm >= 128 and low >= 0.78 and vocal < 0.25:
        parts.append("быстрая электроника/бас")
    elif vocal >= 0.45 and energy <= 0.35 and bpm <= 108:
        parts.append("лирика/медляк")
    elif vocal >= 0.40 and energy <= 0.50 and bpm < 122:
        parts.append("спокойная вокал/поп")
    elif energy >= 0.55 and dance >= 0.55:
        parts.append("драйвовый средний темп")
    elif vocal < 0.22:
        parts.append("инструментал")
    else:
        parts.append("универсальный поп/эстрада")
    if bpm:
        parts.append(f"{int(round(bpm/2)*2)} BPM")
    if role_ru:
        parts.append(role_ru)
    if themes:
        parts.append("темы: " + ", ".join(themes[:3]))
    return " · ".join(parts)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=24)
    ap.add_argument("--pca", type=int, default=96)
    ap.add_argument("--out", default=str(ROOT / "data" / "music_archetypes.json"))
    args = ap.parse_args()
    t0 = time.time()

    from sklearn.cluster import KMeans
    from sklearn.decomposition import PCA
    from sklearn.metrics import silhouette_score

    z = np.load(str(ROOT / "data" / "library_mert.npz"), allow_pickle=False)
    keys = [_norm(k) for k in z["ids"]]
    Xm = np.asarray(z["vec"], np.float32)
    # L2-нормировка MERT
    Xm = Xm / np.maximum(1e-9, np.linalg.norm(Xm, axis=1, keepdims=True))
    cards = {}
    p = ROOT / "data" / "sound_cards.json"
    if p.exists():
        cards = {_norm(kk): v for kk, v in json.loads(
            p.read_text(encoding="utf-8")).items()}
    # CLAP (звучание) — нормированные векторы
    xc_emb = np.zeros((len(keys), 512), np.float32)
    vp = ROOT / "data" / "vibe_audio.npz"
    if vp.exists():
        zc = np.load(str(vp), allow_pickle=False)
        cmap = {}
        for kk, vv in zip(zc["keys"], zc["emb"]):
            vv = np.asarray(vv, np.float32)
            cmap[_norm(kk)] = vv / max(1e-9, float(np.linalg.norm(vv)))
        xc_emb = np.stack([cmap.get(k, np.zeros(512, np.float32))
                           for k in keys]).astype(np.float32)
    # числовые признаки звука/темпа/вокала из sound cards
    from sklearn.preprocessing import StandardScaler

    conn = sqlite3.connect(f"file:{_db_path().as_posix()}?mode=ro", uri=True)
    bpm_by_key = {_norm(r[0]): float(r[1] or 0.0) for r in conn.execute(
        "SELECT path, bpm FROM tracks WHERE error IS NULL AND kind='track' "
        "AND grid_ok=1 AND duration>45")}
    conn.close()
    num_names = ["bpm", "energy", "dance", "vocal", "vocal_idx", "low",
                 "high", "flux", "pulse", "lufs", "dyn"]
    Xn_raw = []
    for k in keys:
        c = cards.get(k) or {}
        bpm = float(c.get("bpm") or bpm_by_key.get(k) or 120.0)
        Xn_raw.append([
            math.log2(max(bpm, 40.0) / 120.0),
            float(c.get("energy_index") if c.get("energy_index") is not None
                  else 0.2),
            float(c.get("dance_proxy") or 0.0),
            float(c.get("vocal_frac") or 0.0),
            float(c.get("vocal_index") or 0.0),
            float(c.get("low_share") or 0.0),
            float(c.get("high_share") or 0.0),
            float(c.get("flux_mean") or 0.0),
            float(c.get("pulse_clarity") or 0.0),
            float(c.get("lufs") or -10.0) / 10.0,
            float(c.get("dyn_db") or 5.0) / 10.0,
        ])
    Xnum = StandardScaler().fit_transform(
        np.asarray(Xn_raw, np.float32)).astype(np.float32)
    # fused: MERT (звук/жанр) + CLAP (звучание) + числовые (энергия/вокал/темп)
    X = np.hstack([
        Xm / math.sqrt(Xm.shape[1]),
        xc_emb / math.sqrt(512) * 0.5,
        Xnum / math.sqrt(Xnum.shape[1]) * 2.5 * 0.45,
    ]).astype(np.float32)
    X = X / np.maximum(1e-9, np.linalg.norm(X, axis=1, keepdims=True))
    Xp = X  # fused-вектор уже нормирован

    cands = []
    for k in sorted({max(6, args.k - 8), max(6, args.k - 4), args.k,
                     args.k + 4}):
        if k >= Xp.shape[0]:
            continue
        km = KMeans(n_clusters=k, n_init=12, random_state=42)
        lab = km.fit_predict(Xp)
        sil = float(silhouette_score(Xp, lab, metric="euclidean",
                                     sample_size=min(500, len(Xp)),
                                     random_state=0))
        sizes = np.bincount(lab, minlength=k)
        min_share = float(sizes.min()) / max(1, len(lab))
        score = sil - 0.25 * max(0.0, 0.015 - min_share) * 100 \
            - 0.0008 * abs(k - args.k)
        cands.append((score, k, sil, sizes.tolist(), km, lab))
        print(f"k={k:2d} silhouette={sil:.3f} sizes={sorted(sizes.tolist())[:3]}"
              f"..{max(sizes.tolist())} score={score:.3f}", flush=True)
    cands.sort(key=lambda x: -x[0])
    _score, k, sil, sizes, km, labels = cands[0]

    # профилирование
    themes = _themes_map()
    conn = sqlite3.connect(f"file:{_db_path().as_posix()}?mode=ro", uri=True)
    rows = {_norm(r[0]): {"id": r[1], "bpm": r[2], "camelot": r[3],
                          "energy_mean": r[4]}
            for r in conn.execute(
                "SELECT path, id, bpm, camelot, energy_mean FROM tracks "
                "WHERE error IS NULL AND kind='track' AND grid_ok=1 "
                "AND duration>45")}
    conn.close()

    clusters = []
    for cid in range(k):
        idx = [i for i, lab in enumerate(labels) if int(lab) == cid]
        cs = [cards.get(keys[i]) or {} for i in idx]
        role_counter = Counter()
        theme_counter = Counter()
        for i in idx:
            kkey = keys[i]
            role = roles.folder_role(str((rows.get(kkey) or {}).get("path") or kkey))
            if role:
                role_counter[role] += 1
            for th in themes.get(kkey, []):
                theme_counter[th] += 1

        def _mean(field: str, default: float = 0.0) -> float:
            vals = []
            for c in cs:
                v = c.get(field)
                if v is None and field == "mean_bpm":
                    v = (rows.get(keys[idx[0]]) or {}).get("bpm")
                if isinstance(v, (int, float)):
                    vals.append(float(v))
            return float(np.mean(vals)) if vals else default

        bpms = [float((rows.get(keys[i]) or {}).get("bpm") or 0.0) for i in idx]
        bpms = [b for b in bpms if b > 0]
        energies = [float(c.get("energy_index")) for c in cs
                    if c.get("energy_index") is not None]
        profile = {
            "mean_bpm": round(float(np.mean(bpms)), 1) if bpms else 0.0,
            "std_bpm": round(float(np.std(bpms)), 1) if bpms else 0.0,
            "mean_energy": round(float(np.mean(energies)), 3) if energies else 0.0,
            "mean_dance": round(_mean("dance_proxy"), 3),
            "mean_pulse": round(_mean("pulse_clarity"), 3),
            "mean_vocal_frac": round(_mean("vocal_frac"), 3),
            "mean_vocal_index": round(_mean("vocal_index"), 3),
            "mean_low_share": round(_mean("low_share"), 3),
            "mean_high_share": round(_mean("high_share"), 3),
            "mean_lufs": round(_mean("lufs"), 2),
            "mean_dyn_db": round(_mean("dyn_db"), 2),
            "top_role": (role_counter.most_common(1)[0][0]
                         if role_counter else ""),
            "roles": dict(role_counter),
            "top_themes": [x for x, _ in theme_counter.most_common(6)],
        }
        top_themes = [x for x, _ in theme_counter.most_common(4)]
        name = _cluster_name(profile, top_themes)
        clusters.append({
            "id": cid, "name": name, "size": len(idx),
            "profile": profile,
            "examples": [Path(keys[i]).stem[:60] for i in idx[:6]],
        })

    # сохранить метки/векторы
    clusters_sorted = sorted(clusters, key=lambda c: -c["size"])
    remap = {c["id"]: i for i, c in enumerate(clusters_sorted)}
    new_clusters = []
    for i, c in enumerate(clusters_sorted):
        c = dict(c)
        c["id"] = i
        new_clusters.append(c)
    cluster_arr = np.array([remap[int(l)] for l in labels], np.int32)
    from autodj.atomic_io import atomic_savez, atomic_write_text

    atomic_savez(
        ROOT / "data" / "track_archetypes.npz",
        keys=np.array(keys), cluster=cluster_arr,
        vec=Xp.astype(np.float32),
    )
    meta = {
        "version": 2, "generated": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "k": int(k), "features": "mert+clap+sound_numbers",
        "feature_dim": int(Xp.shape[1]),
        "silhouette": round(float(sil), 4),
        "n_tracks": int(len(keys)),
        "clusters": new_clusters,
        "elapsed_s": round(time.time() - t0, 1),
    }
    atomic_write_text(args.out,
                      json.dumps(meta, ensure_ascii=False, indent=1))
    print(f"saved {args.out}: k={k}, silhouette={sil:.3f}, "
          f"tracks={len(keys)}, {time.time()-t0:.1f}s", flush=True)
    for c in new_clusters:
        pr = c["profile"]
        print(f"  {c['id']:2d} n={c['size']:3d} bpm={pr['mean_bpm']:5.1f} "
              f"E={pr['mean_energy']:.2f} dance={pr['mean_dance']:.2f} "
              f"voc={pr['mean_vocal_frac']:.2f} | {c['name']}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
