"""Автоматический майнинг дополнительных реальных переходов.

Берёт `data/raveform_transitions.jsonl` + `data/audio_manifest.jsonl`, отбирает
строки, где микс и оба трека уже скачаны, тайминги валидны, ключа ещё нет в
`pair_windows*`/clean-манифесте. Собирает клипы в `data/transition_cache_mined/`,
прогоняет те же сдвиги/QC `explained`, что `clean_transition_cache.py`, и
сохраняет:
  * `data/transition_cache_clean_mined.json` — только прошедшие QC (keep);
  * `data/mined_actions.jsonl` — полные метаданные для imitation-трейнера;
  * дозаполняет `data/imitation_env.npz` огибающими новых треков.

    python tools/mine_more_transitions.py
"""
from __future__ import annotations

import json
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from tools.build_transition_cache import MAX_SEC, SR, _read, _stretch  # noqa: E402
from tools.build_imitation_env import (  # noqa: E402
    HOP_SEC, NAMES, _mel_bands, track_features)
from tools.clean_transition_cache import (  # noqa: E402
    _sm, band_env, best_shifts, explained)

DATA = ROOT / "data"
OUT_DIR = DATA / "transition_cache_mined"
MIN_OV = 4.0
MAX_OV = 150.0
MIN_EXP = 0.60
MINE_EXP = 65


def already_keys() -> set:
    keys = set()
    for name in ("pair_windows.npz", "pair_windows_real.npz",
                 "pair_windows_unlock.npz", "pair_windows_readymix.npz",
                 "pair_windows_packs.npz", "pair_windows_332.npz"):
        p = DATA / name
        if p.exists():
            z = np.load(str(p), allow_pickle=False)
            for x in z["meta"]:
                m = json.loads(x)
                keys.add((str(m.get("mix_id")), str(m.get("track_a")),
                          str(m.get("track_b"))))
    for man in ("transition_cache_clean.json",
                "transition_cache_clean_mined.json"):
        p = DATA / man
        if p.exists():
            try:
                d = json.loads(p.read_text(encoding="utf-8"))
                for c in d.get("clips", []):
                    keys.add((str(c.get("mix_id")), str(c.get("track_a")),
                              str(c.get("track_b"))))
            except Exception:
                pass
    return keys


def valid_row(r: dict, mixes_dl: set, tracks_dl: set, ti: dict) -> bool:
    mi = str(r.get("mix_id") or "")
    a = str(r.get("track_a") or "")
    b = str(r.get("track_b") or "")
    if mi not in mixes_dl or a not in tracks_dl or b not in tracks_dl or a == b:
        return False
    try:
        dur_a_meta = float(r.get("duration_a") or 0)
        dur_b_meta = float(r.get("duration_b") or 0)
        da = float((ti.get(a) or {}).get("duration") or dur_a_meta)
        db = float((ti.get(b) or {}).get("duration") or dur_b_meta)
        apos = float(r.get("a_pos_at_b") or 0.0)
        bpos = float(r.get("b_in_pos") or 0.0)
        ov = float(r.get("overlap") or 0.0)
        bpm_a = float(r.get("bpm_a") or 0.0)
        bpm_b = float(r.get("bpm_b") or 0.0)
        mix_time = float(r.get("mix_time") or 0.0)
    except (TypeError, ValueError):
        return False
    if not (20.0 < da < 1200.0 and 20.0 < db < 1200.0):
        return False
    if not (MIN_OV <= ov <= MAX_OV):
        return False
    if apos < 1.0 or apos + min(ov, MAX_SEC) > da + 5.0:
        return False
    if bpos < 0.05 or bpos + min(ov, MAX_SEC) > db + 10.0:
        return False
    if not (40.0 < bpm_a < 220.0 and 40.0 < bpm_b < 220.0):
        return False
    if mix_time < 0.0:
        return False
    return True


def main() -> int:
    t0 = time.time()
    mixes_dl = {p.stem for p in (DATA / "mixes").glob("*.mp3")}
    tracks_dl = {p.stem for p in (DATA / "tracks").glob("*.mp3")}
    ti = json.loads((DATA / "track_index.json").read_text(encoding="utf-8"))
    seen = already_keys()
    cand = {}
    for fname in ("audio_manifest.jsonl", "raveform_transitions.jsonl",
                  "pair_transitions.jsonl"):
        p = DATA / fname
        if not p.exists():
            continue
        for line in p.read_text(encoding="utf-8", errors="replace").splitlines():
            if not line.strip():
                continue
            try:
                r = json.loads(line)
            except Exception:
                continue
            key = (str(r.get("mix_id")), str(r.get("track_a")),
                   str(r.get("track_b")))
            if key in seen or key in cand:
                continue
            if valid_row(r, mixes_dl, tracks_dl, ti):
                cand[key] = r
    print(f"new valid candidate transitions: {len(cand)} "
          f"(mixes={len({k[0] for k in cand})})", flush=True)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    clips, actions = [], []
    n_ok = 0
    for idx, (key, r) in enumerate(sorted(cand.items())):
        mix_id, ta, tb = key
        mix_p = DATA / "mixes" / f"{mix_id}.mp3"
        pa = DATA / "tracks" / f"{ta}.mp3"
        pb = DATA / "tracks" / f"{tb}.mp3"
        try:
            ov = min(MAX_SEC, float(r.get("overlap") or 0.0))
            if ov < MIN_OV:
                continue
            t0m = float(r.get("mix_time") or 0.0)
            bpm_mix = float(r.get("bpm_mix") or r.get("bpm_a") or 120.0)
            bpm_a = float(r.get("bpm_a") or bpm_mix)
            bpm_b = float(r.get("bpm_b") or bpm_mix)
            ra = bpm_mix / max(1.0, bpm_a)
            rb = bpm_mix / max(1.0, bpm_b)
            a = _stretch(_read(pa, float(r.get("a_pos_at_b") or 0.0),
                               ov * ra), int(ov * SR))
            b = _stretch(_read(pb, float(r.get("b_in_pos") or 0.0),
                               ov * rb), int(ov * SR))
            m = _read(mix_p, t0m, ov)
            n = min(a.size, b.size, m.size)
            if n < int(MIN_OV * SR):
                continue
            a, b, m = a[:n], b[:n], m[:n]
        except Exception as e:  # noqa: BLE001
            if idx < 5:
                print("read skip", key, type(e).__name__, e, flush=True)
            continue
        # QC выравнивания
        try:
            ea = _sm(band_env(a))
            eb = _sm(band_env(b))
            em = _sm(band_env(m))
            e0 = explained(ea, eb, em, 0, 0, MINE_EXP)
            e_best, da, db = best_shifts(ea, eb, em, MINE_EXP)
            if e_best < e0 + 0.02:
                da = db = 0
                e_best = e0
        except Exception:  # noqa: BLE001
            continue
        keep = bool(e_best >= MIN_EXP)
        fname = f"{idx:03d}.npz"
        dur_a = float(r.get("duration_a") or 0.0)
        dur_b = float(r.get("duration_b") or 0.0)
        if dur_a <= 0 or dur_b <= 0:
            dur_a = float((ti.get(ta) or {}).get("duration") or 0.0)
            dur_b = float((ti.get(tb) or {}).get("duration") or 0.0)
        apos = float(r.get("a_pos_at_b") or 0.0)
        bpos = float(r.get("b_in_pos") or 0.0)
        meta = {
            "mix_id": mix_id, "track_a": ta, "track_b": tb,
            "bpm_mix": bpm_mix, "bpm_a": bpm_a, "bpm_b": bpm_b,
            "overlap": float(r.get("overlap") or 0.0),
            "point_frac": round(apos / max(1.0, dur_a), 4),
            "entry_frac": round(bpos / max(1.0, dur_b), 4),
            "mix_time": t0m, "macro": "unknown",
        }
        np.savez_compressed(str(OUT_DIR / fname), a=a, b=b, m=m,
                            meta=np.array(json.dumps(meta, ensure_ascii=False)))
        clips.append({
            "file": fname, "orig_idx": idx, "mix_id": mix_id,
            "track_a": ta, "track_b": tb,
            "overlap": float(r.get("overlap") or 0.0), "dup": False,
            "exp0": round(float(e0), 4), "exp": round(float(e_best), 4),
            "shift_a": int(da), "shift_b": int(db), "keep": keep,
            "mined": True,
        })
        actions.append({
            **r, "mix_id": mix_id, "track_a": ta, "track_b": tb,
            "duration_a": dur_a, "duration_b": dur_b,
            "bpm_a": bpm_a, "bpm_b": bpm_b, "bpm_mix": bpm_mix,
            "a_pos_at_b": apos, "b_in_pos": bpos,
            "overlap": float(r.get("overlap") or 0.0),
            "macro": r.get("macro") or "unknown",
            "mined": True,
        })
        n_ok += 1
        if n_ok % 10 == 0:
            print(f"  clips {n_ok}/{len(cand)} keep={sum(1 for c in clips if c['keep'])} "
                  f"({time.time() - t0:.0f}s)", flush=True)

    kept = [c for c in clips if c["keep"]]
    print(f"built clips={len(clips)} keep(exp>={MIN_EXP})={len(kept)} "
          f"({time.time() - t0:.0f}s)", flush=True)
    (DATA / "transition_cache_clean_mined.json").write_text(json.dumps({
        "cache_dir": str(OUT_DIR.relative_to(ROOT)),
        "hop_samples": 1024, "sr": SR, "min_exp": MIN_EXP,
        "n_files": len(clips), "n_unique": len(clips),
        "n_keep": len(kept), "clips": clips,
    }, ensure_ascii=False, indent=1), encoding="utf-8")
    keep_keys = {(c["mix_id"], c["track_a"], c["track_b"]) for c in kept}
    with (DATA / "mined_actions.jsonl").open("w", encoding="utf-8") as f:
        for a in actions:
            if (a["mix_id"], a["track_a"], a["track_b"]) in keep_keys:
                f.write(json.dumps(a, ensure_ascii=False) + "\n")
    print("saved manifests", flush=True)

    # --- дозаполнить env для новых треков
    new_ids = set()
    for c in kept:
        new_ids.add(str(c["track_a"]))
        new_ids.add(str(c["track_b"]))
    env_p = DATA / "imitation_env.npz"
    z = np.load(str(env_p), allow_pickle=False)
    old_ids = [str(x) for x in z["ids"]]
    old_offs = np.asarray(z["offsets"])
    old_feats = np.asarray(z["feats"], np.float32)
    old_hop = float(np.asarray(z["hop"]).reshape(-1)[0])
    have = set(old_ids)
    need = sorted(new_ids - have)
    print(f"env: have {len(have)} tracks, need {len(need)} new", flush=True)
    mel_by_id = {}
    for line in (DATA / "mels_manifest.jsonl").read_text(
            encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            if r.get("kind") == "ds":
                mel_by_id[str(r["id"])] = r["key"]
    bands = _mel_bands()
    add_ids, add_feats = [], []
    for k, tid in enumerate(need, 1):
        key = mel_by_id.get(tid)
        if key is None or not (DATA / "mels" / f"{key}.npy").exists():
            continue
        try:
            f = track_features(tid, key, bands)
        except Exception:  # noqa: BLE001
            continue
        add_ids.append(tid)
        add_feats.append(f)
        if k % 25 == 0:
            print(f"  env {k}/{len(need)} ({time.time() - t0:.0f}s)", flush=True)
    if add_ids:
        all_ids = old_ids + add_ids
        chunks = [old_feats[i:j] for i, j in
                  zip(old_offs[:-1], old_offs[1:])] + add_feats
        feats = np.concatenate(chunks, 0)
        offs = np.zeros(len(chunks) + 1, np.int32)
        np.cumsum([len(x) for x in chunks], out=offs[1:])
        np.savez_compressed(str(env_p), ids=np.array(all_ids), offsets=offs,
                            feats=feats.astype(np.float32),
                            hop=np.array([old_hop], np.float32),
                            names=np.array(NAMES))
        print(f"env updated: +{len(add_ids)} tracks, total {len(all_ids)}, "
              f"feats {feats.shape}", flush=True)
    print(f"done ({time.time() - t0:.0f}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
