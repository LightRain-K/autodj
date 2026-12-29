"""Цепочка для «пакетов»: манифест -> окна -> кривые -> кэш.

    python tools/pack_chain.py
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


def count(path: Path) -> int:
    if not path.exists():
        return 0
    return sum(1 for x in path.read_text(encoding="utf-8").splitlines()
               if x.strip())


def main() -> int:
    steps = [
        ("manifest", ["tools/build_pack_manifest.py"]),
        ("windows", ["tools/build_pair_windows.py",
                     "--transitions", "data/audio_manifest_packs.jsonl",
                     "--out", "data/pair_windows_packs.npz"]),
        ("infer", ["tools/infer_actions.py",
                   "--pairs", "data/pair_windows_packs.npz", "--append"]),
        ("cache", ["tools/build_transition_cache.py"]),
    ]
    for name, args in steps:
        if not run(name, args):
            return 1
    summary = {
        "mixes": len(list((ROOT / "data" / "mixes").glob("*.mp3"))),
        "tracks": len(list((ROOT / "data" / "tracks").glob("*.mp3"))),
        "pack_manifest": count(ROOT / "data" / "audio_manifest_packs.jsonl"),
        "actions": count(ROOT / "data" / "action_trajectories.jsonl"),
        "cache_clips": len(list((ROOT / "data" / "transition_cache").glob(
            "*.npz"))),
    }
    print("\n" + json.dumps(summary, indent=1))
    (ROOT / "data" / "pack_summary.json").write_text(
        json.dumps(summary, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
