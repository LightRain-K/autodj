"""Кэш log-mel для обучения аудио-энкодера.

Источники:
  * `data/tracks/*.mp3` (датасет, 1390 треков)
  * треки библиотеки из `library.db` (music/...)

Формат: `data/mels/<key>.npy` float16 (T, 80), sr=22050, n_fft=1024,
hop=256 (~86 кадров/с), значения примерно в [-1, 1] (dB/80).
Манифест: `data/mels_manifest.jsonl` (id, source, path, frames, seconds, split).

    python tools/build_mel_cache.py --workers 6
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

SR = 22050
N_FFT = 1024
HOP = 256
N_MELS = 80
OUT = ROOT / "data" / "mels"
MAN = ROOT / "data" / "mels_manifest.jsonl"


def _key(kind: str, ident: str) -> str:
    return hashlib.sha1(f"{kind}:{ident}".encode()).hexdigest()[:16]


def _split(kind: str, ident: str) -> str:
    h = int(hashlib.sha1(f"split:{kind}:{ident}".encode()).hexdigest()[:8], 16)
    return "val" if (h % 100) < 10 else "train"


def _one(job: tuple[str, str, str]) -> dict | None:
    kind, ident, path = job
    key = _key(kind, ident)
    out = OUT / f"{key}.npy"
    rec = {"key": key, "kind": kind, "id": ident, "path": path,
           "split": _split(kind, ident)}
    if out.exists() and out.stat().st_size > 2000:
        try:
            a = np.load(str(out), mmap_mode="r")
            rec["frames"] = int(a.shape[0])
            rec["seconds"] = round(float(a.shape[0] * HOP / SR), 2)
            return rec
        except Exception:  # noqa: BLE001
            pass
    try:
        import librosa
    except Exception as e:  # noqa: BLE001
        return {**rec, "error": f"librosa: {e}"}
    try:
        y, sr = librosa.load(path, sr=SR, mono=True)
        if y.size < SR * 4:
            return {**rec, "error": "too short"}
        S = librosa.feature.melspectrogram(
            y=y, sr=SR, n_fft=N_FFT, hop_length=HOP, n_mels=N_MELS,
            fmin=20.0, fmax=11000.0, power=2.0)
        db = librosa.power_to_db(S, ref=np.max, top_db=80.0)
        x = ((db + 80.0) / 80.0).astype(np.float16)  # ~[0,1]
        x = np.ascontiguousarray(x.T)  # (T, 80)
        OUT.mkdir(parents=True, exist_ok=True)
        np.save(str(out), x)
        rec["frames"] = int(x.shape[0])
        rec["seconds"] = round(float(x.shape[0] * HOP / SR), 2)
        return rec
    except Exception as e:  # noqa: BLE001
        return {**rec, "error": f"{type(e).__name__}: {str(e)[:120]}"}


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser("build_mel_cache")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--limit", type=int, default=0)
    args = p.parse_args(argv)
    OUT.mkdir(parents=True, exist_ok=True)
    jobs: list[tuple[str, str, str]] = []
    for f in sorted((ROOT / "data" / "tracks").glob("*.mp3")):
        jobs.append(("ds", f.stem, str(f)))
    for f in sorted((ROOT / "data" / "mixes").glob("*.mp3")):
        try:
            if f.stat().st_size > 500_000:
                jobs.append(("mix", f.stem, str(f)))
        except OSError:
            pass
    try:
        from autodj import db
        from autodj.paths import to_abs

        conn = db.connect(ROOT / "library.db")
        for r in conn.execute(
                "SELECT id, path FROM tracks WHERE kind='track' "
                "AND error IS NULL"):
            try:
                ap = to_abs(r["path"])
            except Exception:  # noqa: BLE001
                ap = Path(str(r["path"]))
            if ap.exists():
                jobs.append(("lib", str(r["id"]), str(ap)))
    except Exception as e:  # noqa: BLE001
        print(f"library: {type(e).__name__}: {e}")
    if args.limit:
        jobs = jobs[:args.limit]
    print(f"jobs={len(jobs)} -> {OUT}", flush=True)
    # манифест пересобираем, но готовые файлы не пересчитываем
    ok = fail = 0
    t0 = time.time()
    old = {}
    if MAN.exists():
        for line in MAN.open(encoding="utf-8"):
            try:
                r = json.loads(line)
                old[(r.get("key"))] = r
            except Exception:  # noqa: BLE001
                continue
    rows = {}
    with ProcessPoolExecutor(max_workers=max(1, args.workers)) as ex:
        futs = {ex.submit(_one, j): j for j in jobs}
        for i, fut in enumerate(as_completed(futs), 1):
            r = fut.result()
            if r is None:
                continue
            key = r.get("key")
            if r.get("error"):
                fail += 1
                if key in old:
                    rows[key] = old[key]
                continue
            ok += 1
            rows[key] = r
            if i % 25 == 0 or i == len(jobs):
                print(f"{i}/{len(jobs)} ok={ok} fail={fail} "
                      f"{time.time()-t0:.0f}s", flush=True)
    with MAN.open("w", encoding="utf-8") as f:
        for r in rows.values():
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    total_h = sum(float(r.get("seconds") or 0) for r in rows.values()) / 3600.0
    print(f"done ok={ok} fail={fail} unique={len(rows)} "
          f"hours={total_h:.1f} in {time.time()-t0:.0f}s -> {MAN}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
