"""Sound card 2.0: объективный «паспорт звука» каждого трека библиотеки.

Данные:
- аудиофайл: integrated LUFS (pyloudnorm), peak dBFS, RMS, crest, динамика,
  клиппинг, формат;
- `data/library_env.npz` (508 треков): огибающие 0.255 с — энергия, low/mid/
  high, flux, вокал по стемам;
- `data/library_index.json` + `library.db`: BPM/ключ/сетка/энергия/вокал/
  секции.

Выход: `data/sound_cards.json` + `data/sound_cards_meta.json`.
Запуск: `.venv\\Scripts\\python.exe -X utf8 tools\\build_sound_cards.py --workers 4`
"""
from __future__ import annotations

import argparse
import json
import math
import sqlite3
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from autodj import paths  # noqa: E402

TARGET_LUFS = -12.0  # ориентир громкости для leveling под мастер


def _clamp(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, float(v)))


def scan_audio(task: tuple[int, str, str]) -> tuple[int, dict]:
    """LUFS/peak/динамика одного файла (тяжёлая часть, в потоках)."""
    tid, key, abs_path = task
    out = {
        "lufs": None, "peak_dbfs": None, "rms_dbfs": None,
        "crest_db": None, "dyn_db": None, "active_ratio": None,
        "clip_frac": None, "sr": None, "channels": None,
        "subtype": None, "audio_ok": False,
    }
    try:
        import soundfile as sf

        try:
            info = sf.info(abs_path)
            y, sr = sf.read(abs_path, dtype="float32", always_2d=True)
            subtype = str(info.subtype or "")
        except Exception:  # noqa: BLE001
            from autodj.audio import load_mono

            sr = 48000
            y = np.asarray(load_mono(abs_path, sr), np.float32).reshape(-1, 1)
            subtype = "ffmpeg"
        if y.size == 0 or sr <= 0:
            return tid, out
        peak = float(np.max(np.abs(y))) + 1e-12
        mono = y.mean(axis=1).astype(np.float64)
        rms = float(np.sqrt(np.mean(mono ** 2))) + 1e-12
        peak_db = 20.0 * math.log10(max(peak, 1e-9))
        rms_db = 20.0 * math.log10(max(rms, 1e-9))
        lufs = None
        try:
            import pyloudnorm as pyln

            meter = pyln.Meter(int(sr))
            if len(mono) / float(sr) >= 0.6:
                v = float(meter.integrated_loudness(y.astype(np.float64)))
                if math.isfinite(v) and v > -70.0:
                    lufs = v
        except Exception:  # noqa: BLE001
            lufs = None
        if lufs is None:
            lufs = rms_db - 0.7  # запасной ориентир
        # блочная громкость 0.5 с: динамика и активность
        blk = max(1, int(sr * 0.5))
        k = len(mono) // blk
        dyn_db = None
        active = None
        if k >= 4:
            b = np.sqrt(np.mean(
                mono[:k * blk].reshape(k, blk) ** 2, axis=1)) + 1e-9
            bdb = 20.0 * np.log10(b)
            good = bdb[bdb > -60.0]
            if good.size >= 2:
                dyn_db = float(np.percentile(good, 95) - np.percentile(good, 10))
            active = float(np.mean(bdb > -45.0))
        out.update({
            "lufs": round(lufs, 2),
            "peak_dbfs": round(peak_db, 2),
            "rms_dbfs": round(rms_db, 2),
            "crest_db": round(peak_db - rms_db, 2),
            "dyn_db": round(dyn_db, 2) if dyn_db is not None else None,
            "active_ratio": round(active, 3) if active is not None else None,
            "clip_frac": round(float(np.mean(np.abs(y) >= 0.999)), 6),
            "sr": int(sr), "channels": int(y.shape[1]),
            "subtype": subtype, "audio_ok": True,
        })
    except Exception as e:  # noqa: BLE001
        out["error"] = f"{type(e).__name__}: {e}"
    return tid, out


def env_summaries() -> dict[str, dict]:
    """Сводка огибающих library_env по id трека."""
    p = ROOT / "data" / "library_env.npz"
    if not p.exists():
        return {}
    z = np.load(str(p), allow_pickle=False)
    ids = [str(x) for x in z["ids"]]
    offs = np.asarray(z["offsets"], np.int64)
    feats = np.asarray(z["feats"], np.float32)
    hop = float(np.asarray(z["hop"]).reshape(-1)[0])
    out: dict[str, dict] = {}
    for i, tid in enumerate(ids):
        a, b = int(offs[i]), int(offs[i + 1])
        f = feats[a:b]
        if f.shape[0] < 8:
            continue
        e_all, e_low, e_mid, e_high = f[:, 0], f[:, 1], f[:, 2], f[:, 3]
        flux, voc = f[:, 4], f[:, 5]
        has_vocal = bool(f[:, 7].max() > 0.5)
        e_mean = float(np.mean(e_all)) + 1e-9
        # старт/пик/финиш по 15% длительности
        n = e_all.size
        k = max(1, n // 6)
        e_start = float(np.mean(e_all[:k]))
        e_end = float(np.mean(e_all[-k:]))
        e_peak = float(np.percentile(e_all, 95))
        # позиция пика по сглаженной энергии (окно ~4 с)
        win = max(1, int(round(4.0 / max(1e-3, hop))))
        if n > win * 2:
            sm = np.convolve(e_all, np.ones(win) / win, mode="same")
            peak_pos = float(np.argmax(sm)) / float(n)
        else:
            peak_pos = 0.5
        vocal_frac = float(np.mean(voc > 0.15)) if has_vocal else 0.0
        vocal_mean = float(np.mean(voc)) if has_vocal else 0.0
        vocal_p95 = float(np.percentile(voc, 95)) if has_vocal else 0.0
        out[tid] = {
            "has_env": True, "has_vocal": has_vocal,
            "env_frames": int(n),
            "env_e_mean": round(float(np.mean(e_all)), 4),
            "env_e_p10": round(float(np.percentile(e_all, 10)), 4),
            "env_e_p50": round(float(np.percentile(e_all, 50)), 4),
            "env_e_p90": round(float(np.percentile(e_all, 90)), 4),
            "env_e_start": round(e_start, 4),
            "env_e_peak": round(e_peak, 4),
            "env_e_end": round(e_end, 4),
            "env_peak_pos": round(_clamp(peak_pos, 0.0, 1.0), 3),
            "env_range": round(e_peak - float(np.percentile(e_all, 10)), 4),
            "low_share": round(float(np.mean(e_low)) / e_mean, 4),
            "mid_share": round(float(np.mean(e_mid)) / e_mean, 4),
            "high_share": round(float(np.mean(e_high)) / e_mean, 4),
            "flux_mean": round(float(np.mean(flux)), 4),
            "flux_p90": round(float(np.percentile(flux, 90)), 4),
            "vocal_frac": round(vocal_frac, 3),
            "vocal_mean": round(vocal_mean, 3),
            "vocal_p95": round(vocal_p95, 3),
        }
    return out


def _pulse_clarity(r: dict) -> float:
    """Насколько чётко читается ритм/сетка (0..1) по данным анализатора."""
    fit = _clamp(float(r.get("fit") or 0.0), 0.0, 1.0)
    conf = _clamp(float(r.get("bpm_conf") or 0.0), 0.0, 1.0)
    stab_ms = float(r.get("grid_stability_ms") or 80.0)
    stab = math.exp(-max(0.0, stab_ms) / 28.0)
    line = math.exp(-abs(math.log2(max(0.5, float(r.get("line_ratio") or 1.0)) / 8.0)) / 1.2)
    const = _clamp(float(r.get("grid_constant") or 0.0), 0.0, 1.0)
    return round(_clamp(0.28 * fit + 0.22 * conf + 0.25 * stab
                        + 0.15 * line + 0.10 * const, 0.0, 1.0), 4)


def _dance_proxy(r: dict, li: dict, env: dict) -> float:
    """Эвристика «танцевальности» по темпу/пульсу/басу/энергии (0..1).

    Это прозрачный прокси, а не обученная модель; позже заменяется/дополняется
    MERT-головами и фидбеком зала.
    """
    bpm = float(r.get("bpm") or 0.0)
    tempo_fit = math.exp(-((math.log2(max(1.0, bpm) / 118.0)) / 0.42) ** 2) if bpm > 0 else 0.0
    pulse = _pulse_clarity(r)
    low = _clamp(float(env.get("low_share") if env.get("has_env")
                       else li.get("low") or 0.0), 0.0, 1.5) / 1.5
    energy = _clamp(float(li.get("energy") if li.get("energy") is not None
                          else 0.0), 0.0, 1.0)
    flux = _clamp(float(env.get("flux_mean") or 0.0) / 0.08, 0.0, 1.0)
    return round(_clamp(0.32 * pulse + 0.22 * tempo_fit + 0.22 * low
                        + 0.16 * energy + 0.08 * flux, 0.0, 1.0), 4)


def _quality(r: dict, audio: dict) -> dict:
    flags = []
    peak = audio.get("peak_dbfs")
    clip = audio.get("clip_frac")
    if peak is not None and peak > -0.05:
        flags.append("hot_peak")
    if clip is not None and clip > 0.0005:
        flags.append("clipped")
    lufs = audio.get("lufs")
    if lufs is not None and lufs < -20.0:
        flags.append("quiet")
    if lufs is not None and lufs > -6.0:
        flags.append("very_loud")
    dyn = audio.get("dyn_db")
    if dyn is not None and dyn < 3.0:
        flags.append("overcompressed")
    has_stems = int(bool(r.get("_has_stems") or False))
    return {"flags": flags, "has_stems": has_stems}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--force-audio", action="store_true")
    args = ap.parse_args()
    t0 = time.time()

    conn = sqlite3.connect("file:library.db?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    rows = [dict(r) for r in conn.execute(
        "SELECT * FROM tracks WHERE error IS NULL AND kind='track' "
        "AND grid_ok=1 AND duration>45 ORDER BY id")]
    conn.close()
    if args.limit:
        rows = rows[:args.limit]
    idx_raw = json.loads((ROOT / "data" / "library_index.json").read_text(
        encoding="utf-8"))
    idx = {str(k).replace("\\", "/").lower(): v for k, v in idx_raw.items()}
    env_all = env_summaries()
    out_path = ROOT / "data" / "sound_cards.json"
    prev: dict = {}
    if out_path.exists() and not args.force_audio:
        try:
            prev = json.loads(out_path.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            prev = {}
    print(f"треков {len(rows)}, env {len(env_all)}, старых карточек {len(prev)}",
          flush=True)

    tasks = []
    for r in rows:
        key = str(r["path"]).replace("\\", "/").lower()
        old = prev.get(key) or {}
        if (old.get("audio_ok") and old.get("lufs") is not None
                and not args.force_audio
                and old.get("mtime") == r.get("mtime")):
            continue
        p = paths.to_abs(r["path"])
        if p.exists():
            tasks.append((int(r["id"]), key, str(p)))
    audio_by_key: dict[str, dict] = {
        k: {kk: v.get(kk) for kk in (
            "lufs", "peak_dbfs", "rms_dbfs", "crest_db", "dyn_db",
            "active_ratio", "clip_frac", "sr", "channels", "subtype",
            "audio_ok")}
        for k, v in prev.items() if v.get("audio_ok")}
    if tasks:
        print(f"аудио-скан {len(tasks)} файлов (workers={args.workers})…",
              flush=True)
        done = 0
        with ThreadPoolExecutor(max_workers=max(1, args.workers)) as ex:
            futs = [ex.submit(scan_audio, t) for t in tasks]
            for fut in as_completed(futs):
                tid, res = fut.result()
                done += 1
                # key по id
                for r in rows:
                    if int(r["id"]) == tid:
                        audio_by_key[str(r["path"]).replace("\\", "/").lower()] = res
                        break
                if done % 50 == 0 or done == len(tasks):
                    print(f"  {done}/{len(tasks)} ({time.time()-t0:.0f}s)",
                          flush=True)

    cards: dict[str, dict] = {}
    lufs_vals = []
    for r in rows:
        key = str(r["path"]).replace("\\", "/").lower()
        li = idx.get(key) or {}
        env = env_all.get(str(r["id"])) or {"has_env": False}
        audio = audio_by_key.get(key) or {"audio_ok": False}
        lufs = audio.get("lufs")
        gain_to_target = None
        if lufs is not None:
            gain_to_target = round(_clamp(TARGET_LUFS - float(lufs), -14.0, 14.0), 2)
            lufs_vals.append(float(lufs))
        card = {
            "id": r.get("id"), "path": str(r["path"]).replace("\\", "/"),
            "mtime": r.get("mtime"),
            "name": None, "artist": None,
            "bpm": r.get("bpm"), "camelot": r.get("camelot"),
            "key_conf": r.get("key_conf"), "duration": r.get("duration"),
            "bpm_conf": r.get("bpm_conf"), "fit": r.get("fit"),
            "grid_stability_ms": r.get("grid_stability_ms"),
            "has_stems": int(bool(li.get("has_stems") or 0)),
            "sections_json": r.get("sections_json"),
            "mix_in": r.get("mix_in"), "mix_out": r.get("mix_out"),
            "drop_at": r.get("drop_at"),
            # индекс/спектр (относительные)
            "energy_index": li.get("energy"),
            "vocal_index": li.get("vocal"),
            "low": li.get("low"), "mid": li.get("mid"), "high": li.get("high"),
            # громкость/формат (абсолютные)
            **{k: audio.get(k) for k in (
                "lufs", "peak_dbfs", "rms_dbfs", "crest_db", "dyn_db",
                "active_ratio", "clip_frac", "sr", "channels", "subtype",
                "audio_ok")},
            "gain_to_target_db": gain_to_target,
            # огибающие (env)
            **env,
            "pulse_clarity": _pulse_clarity(r),
            "dance_proxy": _dance_proxy(r, li, env),
        }
        card["quality"] = _quality(r, audio)
        cards[key] = card

    from autodj.atomic_io import atomic_write_text

    atomic_write_text(out_path, json.dumps(cards, ensure_ascii=False))
    lv = sorted(lufs_vals)
    meta = {
        "generated": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "n": len(cards), "n_env": sum(1 for c in cards.values() if c.get("has_env")),
        "n_audio": len(lufs_vals),
        "n_stems": sum(1 for c in cards.values() if c.get("has_stems")),
        "target_lufs": TARGET_LUFS,
        "lufs_median": round(lv[len(lv) // 2], 2) if lv else None,
        "lufs_p10": round(lv[int(len(lv) * 0.1)], 2) if lv else None,
        "lufs_p90": round(lv[int(len(lv) * 0.9)], 2) if lv else None,
        "flags": {f: sum(1 for c in cards.values()
                         if f in (c.get("quality") or {}).get("flags", []))
                  for f in ("hot_peak", "clipped", "quiet", "very_loud",
                            "overcompressed")},
        "elapsed_s": round(time.time() - t0, 1),
    }
    atomic_write_text(ROOT / "data" / "sound_cards_meta.json",
                      json.dumps(meta, ensure_ascii=False, indent=1))
    print("saved", out_path, len(cards), "cards", flush=True)
    print(json.dumps(meta, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
