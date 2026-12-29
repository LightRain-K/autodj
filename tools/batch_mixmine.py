"""Batch нарезка всех скачанных миксов через mixmine + Raveform.

Для каждого микса из data/mixes/*.mp3:
1. Использует Raveform выравнивание (не нужен треклист)
2. Нарезает клипы переходов (8 с до, 12 с после стыка)
3. Сохраняет JSONL с метаданными каждого перехода

Запуск:
    python tools/batch_mixmine.py

Результат:
    data/real_mixes_rf/<mix_id>.jsonl — переходы
    data/real_clips_rf/<clip>.flac — аудио-клипы
    data/real_windows_rf.npz — обновлённые MERT-окна
"""

import json
import subprocess
import sys
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MIXES_DIR = ROOT / "data" / "mixes"
RAVEFORM = ROOT / "raveform.zip"
OUT_DIR = ROOT / "data" / "real_mixes_rf"
CLIPS_DIR = ROOT / "data" / "real_clips_rf"
PYTHON = sys.executable


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    CLIPS_DIR.mkdir(parents=True, exist_ok=True)

    # Already processed
    done = set()
    if OUT_DIR.exists():
        for f in OUT_DIR.iterdir():
            if f.suffix == ".jsonl":
                done.add(f.stem)

    # Downloaded mixes
    downloaded = []
    for f in sorted(MIXES_DIR.iterdir()):
        if f.suffix == ".mp3":
            downloaded.append(f.stem)

    todo = [m for m in downloaded if m not in done]

    print(f"Downloaded: {len(downloaded)}")
    print(f"Already processed: {len(done)}")
    print(f"To process: {len(todo)}")
    print()

    total_transitions = 0
    total_clips = 0
    errors = []

    for i, mix_id in enumerate(todo, 1):
        mix_path = MIXES_DIR / f"{mix_id}.mp3"
        out_jsonl = OUT_DIR / f"{mix_id}.jsonl"
        clips_subdir = CLIPS_DIR / mix_id

        print(f"[{i}/{len(todo)}] {mix_id} ...", end=" ", flush=True)

        cmd = [
            PYTHON, "-m", "autodj", "mixmine",
            "--mix", str(mix_path),
            "--raveform", str(RAVEFORM),
            "--mix-id", mix_id,
            "--out", str(out_jsonl),
            "--clips", str(clips_subdir),
            "--before", "8",
            "--after", "12",
        ]

        try:
            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=300,  # 5 min per mix
            )

            if result.returncode == 0 and out_jsonl.exists():
                # Count transitions
                with open(out_jsonl, encoding="utf-8") as f:
                    transitions = sum(1 for line in f if line.strip())
                clips = len(list(clips_subdir.glob("*.flac"))) if clips_subdir.exists() else 0
                total_transitions += transitions
                total_clips += clips
                print(f"OK: {transitions} transitions, {clips} clips")
            else:
                err = (result.stderr or result.stdout or "")[-200:]
                print(f"FAILED: {err[:100]}")
                errors.append((mix_id, err))
        except subprocess.TimeoutExpired:
            print("TIMEOUT")
            errors.append((mix_id, "timeout"))
        except Exception as e:
            print(f"ERROR: {e}")
            errors.append((mix_id, str(e)))

    print()
    print(f"=" * 60)
    print(f"Total transitions: {total_transitions}")
    print(f"Total clips: {total_clips}")
    print(f"Errors: {len(errors)}")
    if errors:
        print("Failed mixes:")
        for mix_id, err in errors:
            print(f"  {mix_id}: {err[:80]}")

    # Update summary
    summary = {
        "processed": len(done) + len(todo),
        "new_transitions": total_transitions,
        "new_clips": total_clips,
        "errors": len(errors),
    }
    summary_path = ROOT / "data" / "batch_mixmine_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"Summary: {summary_path}")

    return 0 if not errors else 1


if __name__ == "__main__":
    sys.exit(main())
