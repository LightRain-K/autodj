"""Demucs-стемы для аудио-датасета.

Берёт `data/tracks/*.mp3`, считает 4 стема (vocals/drums/bass/other) в
`data/stems/<track_id>/`. Уже готовые пропускает. Demucs запускается из
`robot/.venv`, потому что в основном окружении его нет.

    python tools/build_stems.py --limit 20
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ROBOT = Path(r"C:\Users\pc\robot\.venv\Scripts\python.exe")
TRACKS = ROOT / "data" / "tracks"
STEMS = ROOT / "data" / "stems"
FAIL = STEMS / "_failed.jsonl"
NAMES = ("vocals", "drums", "bass", "other")


def _stem_root(out: Path, model: str, tid: str) -> Path:
    return out / model / tid if (out / model / tid).exists() else out / tid


def _done(tid: str, out: Path, model: str, ext: str = "flac") -> bool:
    base = out / model / tid
    if not base.exists():
        base = out / tid
    return all((base / f"{n}.{ext}").exists() for n in NAMES)


def _compress(base: Path, sr: int) -> bool:
    ff = shutil.which("ffmpeg")
    if not ff:
        return False
    ok = True
    for n in NAMES:
        wav = base / f"{n}.wav"
        flac = base / f"{n}.flac"
        if flac.exists():
            if wav.exists():
                wav.unlink(missing_ok=True)
            continue
        if not wav.exists():
            ok = False
            continue
        cmd = [ff, "-y", "-v", "error", "-i", str(wav),
               "-ac", "1", "-ar", str(sr), "-c:a", "flac", str(flac)]
        r = subprocess.run(cmd, capture_output=True)
        if r.returncode == 0 and flac.exists():
            wav.unlink(missing_ok=True)
        else:
            ok = False
    return ok


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser("build_stems")
    p.add_argument("--tracks", default=str(TRACKS))
    p.add_argument("--out", default=str(STEMS))
    p.add_argument("--model", default="htdemucs")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--timeout", type=int, default=1800)
    p.add_argument("--device", default="cuda")
    p.add_argument("--sample-rate", type=int, default=24000,
                   help="частота FLAC-стемов (24k достаточно для обучения)")
    p.add_argument("--keep-raw", action="store_true",
                   help="оставить WAV 44.1k вместо сжатия")
    p.add_argument("--batch", type=int, default=4,
                   help="сколько треков отдавать Demucs за один запуск")
    p.add_argument("--jobs", type=int, default=3,
                   help="параллельных джобов Demucs (GPU)")
    p.add_argument("--shifts", type=int, default=0,
                   help="random shifts; 0 = быстрее, для грубых стемов ок")
    p.add_argument("--overlap", type=float, default=0.1,
                   help="overlap сегментов; меньше = быстрее")
    args = p.parse_args(argv)

    tracks = Path(args.tracks)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    files = sorted(tracks.glob("*.mp3"))
    if args.limit:
        files = files[:args.limit]

    # уже посчитанные WAV → FLAC
    if not args.keep_raw:
        for f in files:
            base = out / args.model / f.stem
            if not base.exists():
                base = out / f.stem
            if base.exists():
                _compress(base, args.sample_rate)

    ext = "wav" if args.keep_raw else "flac"
    todo = [f for f in files if not _done(f.stem, out, args.model, ext)]
    print(f"tracks={len(files)} todo={len(todo)} model={args.model} ext={ext}",
          flush=True)
    done = failed = 0
    t0 = time.time()
    batch = max(1, args.batch)
    for i in range(0, len(todo), batch):
        group = todo[i:i + batch]
        cmd = [
            str(ROBOT), "-m", "demucs", "-n", args.model,
            "-d", args.device, "-j", str(max(1, args.jobs)),
            "--shifts", str(max(0, args.shifts)),
            "--overlap", str(max(0.0, min(0.9, args.overlap))),
            "-o", str(out),
            "--filename", "{track}/{stem}.{ext}",
        ] + [str(f) for f in group]
        try:
            res = subprocess.run(cmd, capture_output=True, text=True,
                                 encoding="utf-8", errors="replace",
                                 timeout=args.timeout * max(1, len(group)))
            err = "" if res.returncode == 0 else (res.stderr or "")[-800:]
            for f in group:
                base = out / args.model / f.stem
                if not base.exists():
                    base = out / f.stem
                ok = res.returncode == 0 and base.exists()
                if ok and not args.keep_raw:
                    ok = _compress(base, args.sample_rate)
                if ok:
                    done += 1
                else:
                    failed += 1
                    with FAIL.open("a", encoding="utf-8") as ff:
                        ff.write(json.dumps({"id": f.stem, "error": err},
                                            ensure_ascii=False) + "\n")
        except Exception as e:  # noqa: BLE001
            failed += len(group)
            with FAIL.open("a", encoding="utf-8") as ff:
                for f in group:
                    ff.write(json.dumps({"id": f.stem, "error": str(e)},
                                        ensure_ascii=False) + "\n")
        print(f"{min(i + batch, len(todo))}/{len(todo)} ok={done} fail={failed} "
              f"{time.time()-t0:.0f}s", flush=True)
    print(f"done ok={done} fail={failed}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
