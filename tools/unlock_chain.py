"""Цепочка после докачки треков: новые переходы из уже скачанных миксов.

1) собрать манифест новых переходов;
2) нарезать A/B-окна (MERT);
3) извлечь реальные кривые;
4) пересобрать transition_cache.

    python tools/unlock_chain.py
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable


def run(name: str, args: list[str]) -> bool:
    print(f"\n=== {name} ===", flush=True)
    r = subprocess.run([PY, "-X", "utf8", *args], cwd=ROOT)
    ok = r.returncode == 0
    print(f"=== {name}: {'ok' if ok else 'FAIL'}", flush=True)
    return ok


def count_lines(path: Path) -> int:
    if not path.exists():
        return 0
    with path.open(encoding="utf-8") as f:
        return sum(1 for line in f if line.strip())


def main() -> int:
    steps = [
        ("manifest", ["tools/rebuild_unlock_manifest.py"]),
        ("windows", ["tools/build_pair_windows.py",
                     "--transitions", "data/audio_manifest_unlock.jsonl",
                     "--out", "data/pair_windows_unlock.npz"]),
        ("infer", ["tools/infer_actions.py",
                   "--pairs", "data/pair_windows_unlock.npz",
                   "--append"]),
        ("cache", ["tools/build_transition_cache.py"]),
    ]
    for name, args in steps:
        if not run(name, args):
            return 1
    cache = ROOT / "data" / "transition_cache"
    clips = len(list(cache.glob("*.npz"))) if cache.exists() else 0
    summary = {
        "tracks": len(list((ROOT / "data" / "tracks").glob("*.mp3"))),
        "mixes": len(list((ROOT / "data" / "mixes").glob("*.mp3"))),
        "new_manifest": count_lines(ROOT / "data" / "audio_manifest_unlock.jsonl"),
        "actions": count_lines(ROOT / "data" / "action_trajectories.jsonl"),
        "cache_clips": clips,
    }
    out = ROOT / "data" / "unlock_summary.json"
    out.write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print("\n" + json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
