"""Собрать окна MERT заново по ВСЕМ реальным траекториям.

`pair_windows_unlock.npz` каждый прогон перезаписывался, поэтому старые
unlock-клипы теряли MERT-признаки и получали нули при сборке кэша.
Теперь окна строятся из полного `action_trajectories.jsonl`.

    python tools/rebuild_windows_all.py
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable
DROP = {"actions", "macro", "confidence", "why"}


def main() -> int:
    rows = [json.loads(x) for x in (ROOT / "data" / "action_trajectories.jsonl")
            .read_text(encoding="utf-8").splitlines() if x.strip()]
    seen, out = set(), []
    for r in rows:
        k = (str(r.get("mix_id")), str(r.get("track_a")),
             str(r.get("track_b")))
        if k in seen:
            continue
        seen.add(k)
        out.append({kk: vv for kk, vv in r.items() if kk not in DROP})
    man = ROOT / "data" / "audio_manifest_allreal.jsonl"
    with man.open("w", encoding="utf-8") as f:
        for r in out:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"trajectories={len(rows)} unique={len(out)} -> {man}")
    cmd = [PY, "-X", "utf8", "tools/build_pair_windows.py",
           "--transitions", str(man),
           "--out", "data/pair_windows_unlock.npz"]
    r = subprocess.run(cmd, cwd=ROOT)
    if r.returncode != 0:
        return r.returncode
    r = subprocess.run([PY, "-X", "utf8", "tools/build_transition_cache.py"],
                       cwd=ROOT)
    return r.returncode


if __name__ == "__main__":
    raise SystemExit(main())
