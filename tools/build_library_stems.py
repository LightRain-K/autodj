"""Two-stem разметка библиотеки (vocals / no_vocals) для стемового сведения.

Складывает в `data/stems/lib/<track_id>/{vocals,no_vocals}.flac`.
Уже готовые пропускает, поэтому можно запускать сколько угодно раз.

    python tools/build_library_stems.py --limit 10
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from autodj import db  # noqa: E402

ROBOT = Path(r"C:\Users\pc\robot\.venv\Scripts\python.exe")
OUT = ROOT / "data" / "stems" / "lib"
SR = 44100


def _convert(src: Path, dst: Path) -> None:
    y, sr = sf.read(str(src), dtype="float32", always_2d=True)
    if sr != SR:
        import librosa

        y = np.stack([librosa.resample(y[:, c], orig_sr=sr, target_sr=SR)
                      for c in range(y.shape[1])], axis=1)
    tmp = dst.with_name(dst.name + ".tmp.flac")
    sf.write(str(tmp), y, SR, subtype="PCM_16")
    os.replace(str(tmp), str(dst))


def build(row: dict) -> tuple[bool, str]:
    tid = str(row["id"])
    dst = OUT / tid
    voc = dst / "vocals.flac"
    inst = dst / "no_vocals.flac"
    if voc.exists() and inst.exists():
        return True, "cached"
    src = ROOT / str(row["path"])
    if not src.exists():
        return False, "нет файла"
    dst.mkdir(parents=True, exist_ok=True)
    tmp = dst / "_tmp"
    if tmp.exists():
        shutil.rmtree(tmp, ignore_errors=True)
    t0 = time.time()
    r = subprocess.run(
        [str(ROBOT), "-m", "demucs", "-n", "htdemucs",
         "--two-stems=vocals", "-o", str(tmp), str(src)],
        capture_output=True, text=True, encoding="utf-8", errors="replace",
        timeout=1800)
    found = list(tmp.rglob("vocals.wav"))
    if r.returncode != 0 or not found:
        return False, (r.stderr or "no output")[-200:]
    base = found[0].parent
    _convert(base / "vocals.wav", voc)
    _convert(base / "no_vocals.wav", inst)
    shutil.rmtree(tmp, ignore_errors=True)
    return True, f"{time.time() - t0:.0f}s"


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser("build_library_stems")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--out", default=str(OUT))
    args = p.parse_args(argv)
    OUT.mkdir(parents=True, exist_ok=True)
    conn = db.connect("library.db")
    rows = [dict(r) for r in conn.execute(
        "SELECT * FROM tracks WHERE kind='track' AND duration>60 "
        "ORDER BY bpm")]
    manifest = OUT / "_manifest.jsonl"
    done = fail = 0
    with manifest.open("a", encoding="utf-8") as f:
        for i, row in enumerate(rows, 1):
            ok, note = build(row)
            if ok:
                done += 1
                f.write(json.dumps({"id": row["id"], "path": row["path"],
                                    "bpm": row.get("bpm"),
                                    "dur": row.get("duration")},
                                   ensure_ascii=False) + "\n")
                f.flush()
            else:
                fail += 1
            print(f"{i}/{len(rows)} {'ok' if ok else 'fail'} "
                  f"{str(row.get('path', ''))[-50:]} {note}", flush=True)
            if args.limit and done >= args.limit:
                break
    print(f"done ok={done} fail={fail}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
