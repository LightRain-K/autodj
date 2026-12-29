"""Построение вайб-оценок треков v2 (`data/track_vibes.npz`).

Для каждого из 25 вайб-фасетов (`autodj/vibe_facets.py`):
1) bge-m3: сходство текстового индекса трека с описанием фасета → z-оценка;
2) лексические свидетельства (название/смысл/темы/текст) с анти-словами;
   для предметных тем — обязательный гейт (без свидетельства трек не в топе),
   для «русской попсы» — гейт по языку текста/кириллице;
3) звуковой профиль по sound card (вокал, энергия, танцевальность, темп,
   лад, бас/яркость и т.п.);
4) перенос вайба по звучанию: топ-16 треков-якорей (текст+звук+слова) →
   среднее MERT+CLAP → косинус всех треков → z-оценка;
5) итог = стандартизованная сумма частей (веса фасета), для не прошедших
   гейт — сильный штраф, чтобы они не попадали в топ.

Запуск: `.venv\\\\Scripts\\\\python.exe -X utf8 tools\\\\build_track_vibes.py`
"""
from __future__ import annotations

import json
import os
import re
import sqlite3
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from autodj import vibe_facets as vf  # noqa: E402
from autodj import text_embed  # noqa: E402

SEED_K = 16
# признаки sound card, которые z-нормируются
_BASE_FEATURES = (
    "energy_index", "vocal_index", "vocal_frac", "dance_proxy",
    "pulse_clarity", "flux_mean", "low_share", "mid_share", "high_share",
    "crest_db", "env_range", "dyn_db", "lufs",
)
_BPM_FITS = (100, 105, 110, 115, 120, 125, 132, 135)


def zstd(a: np.ndarray) -> np.ndarray:
    a = np.asarray(a, np.float64)
    sd = float(a.std())
    if sd < 1e-9:
        return np.zeros_like(a)
    return (a - float(a.mean())) / sd


def _norm_key(x) -> str:
    return str(x or "").replace("\\", "/").lower()


def _cyr(s: str) -> bool:
    return any("\u0400" <= ch <= "\u04ff" for ch in str(s or ""))


def _z_feature(raw: dict[str, np.ndarray], name: str) -> np.ndarray:
    arr = np.asarray(raw[name], np.float64)
    return np.clip(zstd(arr), -3.0, 3.0)


def main() -> int:
    t0 = time.time()
    ti = text_embed.TextIndex()
    keys = [_norm_key(k) for k in ti.keys]
    n = len(keys)
    pos = {k: i for i, k in enumerate(keys)}

    dbp = Path(os.environ.get("AUTODJ_DB_PATH") or (ROOT / "library.db"))
    conn = sqlite3.connect(f"file:{dbp.as_posix()}?mode=ro",
                           uri=True)
    db_rows = {}
    docs = {}
    lang_of = {}
    mode_of = {}
    for tid, path, bpm, mode, lang, summary, themes, plain in conn.execute(
        "SELECT t.id, t.path, t.bpm, t.key_mode, l.lang, l.summary_ru, "
        "l.themes_json, l.plain FROM tracks t "
        "LEFT JOIN track_lyrics l ON l.track_id = t.id "
        "WHERE t.error IS NULL AND t.kind='track' AND t.grid_ok=1 "
        "AND t.duration > 45"
    ):
        k = _norm_key(path)
        db_rows[k] = {"id": tid, "path": path, "bpm": float(bpm or 0.0)}
        lang_of[k] = str(lang or "")
        mode_of[k] = str(mode or "")
        docs[k] = " ".join(str(x or "") for x in (
            path, summary, themes, str(plain or "")[:2200])).lower()
    conn.close()

    # --- 1) семантика bge ---
    enc = text_embed.BgeEncoder(device="cpu")
    fids = list(vf.SPECS.keys())
    qs = [vf.SPECS[f]["query"] for f in fids]
    qemb = enc.encode(qs, batch_size=4)
    qemb = qemb / np.maximum(1e-9, np.linalg.norm(qemb, axis=1, keepdims=True))
    doc = np.asarray(ti.emb, np.float32)
    doc = doc / np.maximum(1e-9, np.linalg.norm(doc, axis=1, keepdims=True))
    sims = doc @ qemb.T  # (N, F)
    print(f"tracks={n}, facets={len(fids)}; text sims {time.time()-t0:.1f}s",
          flush=True)

    # --- 2) звуковые признаки ---
    sc = json.load(open(ROOT / "data" / "sound_cards.json", encoding="utf-8"))
    cards = {_norm_key(k): v for k, v in sc.items()}
    raw: dict[str, np.ndarray] = {f: np.zeros(n, np.float64) for f in _BASE_FEATURES}
    has_card = np.zeros(n, bool)
    bpm_arr = np.array([float(db_rows.get(k, {}).get("bpm") or 0.0) for k in keys])
    for i, k in enumerate(keys):
        c = cards.get(k)
        if not c or not c.get("audio_ok"):
            continue
        has_card[i] = True
        for f in _BASE_FEATURES:
            try:
                raw[f][i] = float(c.get(f) or 0.0)
            except (TypeError, ValueError):
                raw[f][i] = 0.0
    # лад (мажор=1) из БД
    raw["major"] = np.array([1.0 if mode_of.get(k, "").lower().startswith("maj")
                             else 0.0 for k in keys])
    for tgt in _BPM_FITS:
        raw[f"bpm_fit_{tgt}"] = np.exp(-(((bpm_arr - tgt) / 7.0) ** 2))
    zfeat = {f: _z_feature(raw, f) for f in raw}
    # у треков без карточки звуковые признаки обнуляем
    for f in zfeat:
        if f != "major":
            zfeat[f] = np.where(has_card, zfeat[f], 0.0)
    print(f"sound features ready {time.time()-t0:.1f}s; cards={int(has_card.sum())}",
          flush=True)

    # --- 3) MERT / CLAP ---
    mz = np.load(str(ROOT / "data" / "library_mert.npz"), allow_pickle=False)
    mert: dict[str, np.ndarray] = {}
    dim_m = 768
    for k, v in zip(mz["ids"], mz["vec"]):
        vv = np.asarray(v, np.float32)
        dim_m = len(vv)
        mert[_norm_key(k)] = vv / max(1e-9, float(np.linalg.norm(vv)))
    cz = np.load(str(ROOT / "data" / "vibe_audio.npz"), allow_pickle=False)
    clap: dict[str, np.ndarray] = {}
    dim_c = 512
    for k, v in zip(cz["keys"], cz["emb"]):
        vv = np.asarray(v, np.float32)
        dim_c = len(vv)
        clap[_norm_key(k)] = vv / max(1e-9, float(np.linalg.norm(vv)))
    M = np.zeros((n, dim_m), np.float32)
    C = np.zeros((n, dim_c), np.float32)
    has_m = np.zeros(n, bool)
    has_c = np.zeros(n, bool)
    for i, k in enumerate(keys):
        if k in mert:
            M[i] = mert[k]
            has_m[i] = True
        if k in clap:
            C[i] = clap[k]
            has_c[i] = True
    has_audio = has_m | has_c
    print(f"audio embeddings ready {time.time()-t0:.1f}s; "
          f"mert={int(has_m.sum())} clap={int(has_c.sum())}", flush=True)

    # --- 4) расчёт по фасетам ---
    scores = np.zeros((n, len(fids)), np.float32)
    evidence = np.zeros((n, len(fids)), np.float32)
    parts = np.zeros((n, len(fids), 4), np.float32)
    diag = {}
    for fi, fid in enumerate(fids):
        sp = vf.SPECS[fid]
        text_z = np.clip(zstd(sims[:, fi]), -3.0, 3.0)
        # лексика
        lex_pos = np.zeros(n, np.float64)
        lex_neg = np.zeros(n, np.float64)
        for pat, w in sp["lex"]:
            rx = re.compile(pat, flags=re.I | re.U)
            for i, k in enumerate(keys):
                if rx.search(docs.get(k, k)):
                    lex_pos[i] += float(w)
        for pat, w in (sp.get("lex_path") or []):
            rx = re.compile(pat, flags=re.I | re.U)
            for i, k in enumerate(keys):
                if rx.search(k):
                    lex_pos[i] += float(w)
        for pat, w in sp["anti"]:
            rx = re.compile(pat, flags=re.I | re.U)
            for i, k in enumerate(keys):
                if rx.search(docs.get(k, k)):
                    lex_neg[i] += float(w)
        lex_net = lex_pos - 0.7 * lex_neg
        # папки (мягкий приор)
        folder_b = np.zeros(n, np.float64)
        for pat, w, excl in sp["folder"]:
            rx = re.compile(pat, flags=re.I | re.U)
            ex = re.compile(excl, flags=re.I | re.U) if excl else None
            for i, k in enumerate(keys):
                if rx.search(k) and not (ex and ex.search(k)):
                    folder_b[i] += float(w)
        # звуковой профиль
        snd = sp["sound"]
        snd_score = np.zeros(n, np.float64)
        if snd:
            wsum = sum(abs(float(w)) for w in snd.values()) or 1.0
            for feat, w in snd.items():
                if feat in zfeat:
                    snd_score += float(w) * zfeat[feat]
            snd_score /= wsum
        sound_z = np.clip(zstd(snd_score), -3.0, 3.0) if snd else np.zeros(n)
        # гейты: лексический/языковой + звуковой (sgate)
        gate = sp.get("gate")
        ok_lex = np.ones(n, bool)
        if gate == "hard":
            ok_lex = (lex_pos >= float(sp.get("gate_min", 1.0)) - 1e-9) & \
                     (lex_net >= 0.45)
        elif gate == "ru":
            ok_lex = np.array([
                (lang_of.get(k, "") in ("ru", "uk", "be"))
                or _cyr(Path(str(db_rows.get(k, {}).get("path") or k)).stem)
                for k in keys
            ], bool)
        spass = np.ones(n, bool)
        sgate = sp.get("sgate") or []
        if sgate:
            spass &= has_card
            for feat, op, thr in sgate:
                if feat == "bpm":
                    vals = bpm_arr
                else:
                    vals = raw.get(feat, np.zeros(n))
                thr = float(thr)
                if op == ">=":
                    spass &= vals >= thr
                elif op == ">":
                    spass &= vals > thr
                elif op == "<=":
                    spass &= vals <= thr
                elif op == "<":
                    spass &= vals < thr
                elif op == "==":
                    spass &= vals == thr
        ok = ok_lex.copy()
        soft_sound = False
        if gate == "sound":
            if int(spass.sum()) >= 4:
                ok = spass & ok_lex
            else:
                soft_sound = True
                ok = np.ones(n, bool)
        elif sgate:
            ok &= spass
            if int(ok.sum()) < 4:
                ok = ok_lex.copy()
                soft_sound = True
        w = sp["weights"]
        pre = (float(w.get("text", 0.5)) * text_z
               + float(w.get("sound", 0.2)) * sound_z
               + float(w.get("lex", 0.35)) * lex_net
               + folder_b)
        # перенос вайба по звучанию
        audio_z = np.zeros(n)
        seed_pool = np.where(ok & has_audio)[0]
        if gate == "hard" and int(ok.sum()) < 4:
            seed_pool = np.where(has_audio)[0]
        if len(seed_pool) >= 4:
            order = seed_pool[np.argsort(-pre[seed_pool])[:SEED_K]]
            top_pre = float(np.max(pre[order]))
            ww = np.exp(np.clip((pre[order] - top_pre) / 1.2, -6.0, 0.0))
            ww = ww / max(1e-9, float(ww.sum()))
            pm = np.zeros(dim_m, np.float32)
            pc = np.zeros(dim_c, np.float32)
            for wi, idx in zip(ww, order):
                pm += float(wi) * M[idx]
                pc += float(wi) * C[idx]
            pm /= max(1e-9, float(np.linalg.norm(pm)))
            pc /= max(1e-9, float(np.linalg.norm(pc)))
            sim_a = np.zeros(n, np.float64)
            cnt = np.zeros(n, np.float64)
            sim_a += np.where(has_m, M @ pm, 0.0) * 0.60
            cnt += has_m * 0.60
            sim_a += np.where(has_c, C @ pc, 0.0) * 0.40
            cnt += has_c * 0.40
            sim_a = np.where(cnt > 0, sim_a / np.maximum(1e-9, cnt), 0.0)
            az = zstd(sim_a)
            audio_z = np.where(has_audio, np.clip(az, -3.0, 3.0), 0.0)
        raw_score = (float(w.get("text", 0.5)) * text_z
                     + float(w.get("audio", 0.3)) * audio_z
                     + float(w.get("sound", 0.2)) * sound_z
                     + float(w.get("lex", 0.35)) * lex_net
                     + folder_b)
        if soft_sound and sgate:
            raw_score = raw_score - 0.8 * np.where(spass, 0.0, 1.0)
        # стандартизуем по «прошедшим гейт» (или по всем, если гейта нет)
        base_mask = ok if int(ok.sum()) >= 8 else np.ones(n, bool)
        mu = float(raw_score[base_mask].mean())
        sd = float(raw_score[base_mask].std()) or 1.0
        z = (raw_score - mu) / sd
        if gate is not None and not soft_sound:
            z = np.where(ok, z, -2.4 + 0.08 * text_z)
        z = np.clip(z, -4.0, 4.0)
        scores[:, fi] = z.astype(np.float32)
        # evidence — только принятые гейтом лексические свидетельства
        # (для фасетов без гейта — чистый lex_net); удобно для банов/проверок
        ev_out = (np.clip(lex_net, -2.0, 4.0) if gate is None or soft_sound
                  else np.where(ok, np.clip(lex_net, 0.0, 4.0), 0.0))
        evidence[:, fi] = ev_out.astype(np.float32)
        parts[:, fi, 0] = text_z.astype(np.float32)
        parts[:, fi, 1] = audio_z.astype(np.float32)
        parts[:, fi, 2] = sound_z.astype(np.float32)
        parts[:, fi, 3] = np.clip(lex_net, -2.0, 4.0).astype(np.float32)
        per_ok = int(ok.sum()) if gate is not None else n
        diag[fid] = {"gate": gate, "eligible": per_ok,
                     "lex_pos_mean": round(float(lex_pos.mean()), 3)}
        print(f"[{fid:18s}] gate={str(gate):4s} ok={per_ok:3d}/{n} "
              f"lex_mean={float(lex_pos.mean()):.2f}", flush=True)

    from autodj.atomic_io import atomic_savez, atomic_write_text

    atomic_savez(
        vf.NPZ_PATH,
        keys=np.array(keys), facets=np.array(fids),
        scores=scores, facet_emb=qemb.astype(np.float32),
        evidence=evidence, parts=parts,
    )
    meta = {
        "generated": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "version": 2,
        "n_tracks": n, "n_facets": len(fids),
        "facets": [{
            "id": f, "name": vf.SPECS[f]["name"], "query": vf.SPECS[f]["query"],
            "gate": vf.SPECS[f]["gate"], **diag.get(f, {}),
        } for f in fids],
        "elapsed_s": round(time.time() - t0, 1),
    }
    atomic_write_text(vf.META_PATH,
                      json.dumps(meta, ensure_ascii=False, indent=1))
    print("saved", vf.NPZ_PATH, scores.shape, f"in {time.time()-t0:.1f}s",
          flush=True)
    # диагностика: топ-8 треков для ключевых фасетов
    for fid in ("winter_newyear", "summer_sea", "romance", "sadness",
                "club_techno", "russian_pop", "retro", "lounge_background",
                "kids", "slow_dance", "wedding", "dance_party", "rock",
                "chanson", "autumn_rain", "spring"):
        fi = fids.index(fid)
        order = np.argsort(-scores[:, fi])[:8]
        names = " | ".join(Path(keys[int(i)]).stem[:26] for i in order)
        print(f"  {fid:18s}: {names}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
