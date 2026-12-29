"""Ночной pipeline: данные → действия → модели → отчёт.

Останавливается сам, ничего не удаляет и не трогает exe/library.db.
Каждый этап логируется; при ошибке идёт дальше, если есть данные.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = str(ROOT / ".venv" / "Scripts" / "python.exe")
REPORT = ROOT / "data" / "OVERNIGHT_REPORT.md"
LOG = ROOT / "data" / "overnight.log"


def free_gb() -> float:
    return shutil.disk_usage(ROOT).free / 1e9


def run(name: str, args: list[str], timeout: int) -> dict:
    t0 = time.time()
    line = f"\n=== {name} ===\n$ {' '.join(args)}\n"
    print(line, flush=True)
    try:
        r = subprocess.run(args, cwd=str(ROOT), timeout=timeout)
        ok = r.returncode == 0
        err = "" if ok else f"exit {r.returncode}"
    except Exception as e:  # noqa: BLE001
        ok, err = False, f"{type(e).__name__}: {e}"
    dt = time.time() - t0
    print(f"--- {name}: {'ok' if ok else 'fail'} {dt:.0f}s {err}",
          flush=True)
    return {"name": name, "ok": ok, "seconds": round(dt), "error": err}


def status() -> dict:
    try:
        r = subprocess.run([PY, "tools/data_status.py"], cwd=str(ROOT),
                           capture_output=True, text=True, encoding="utf-8")
        return json.loads(r.stdout)
    except Exception:
        return {}


def main() -> int:
    stages: list[dict] = []
    t0 = time.time()
    log = LOG.open("w", encoding="utf-8")

    def _run(name: str, args: list[str], timeout: int):
        stages.append(run(name, args, timeout))
        log.write(json.dumps(stages[-1], ensure_ascii=False) + "\n")
        log.flush()

    # 1. стемы — только если есть место
    if free_gb() > 12:
        _run("stems", [PY, "-X", "utf8", "tools/build_stems.py",
                       "--limit", "1000", "--batch", "4", "--jobs", "3"],
             4 * 3600)
    else:
        stages.append({"name": "stems", "ok": False,
                       "error": "low disk", "seconds": 0})

    # 2. пары и pair model
    _run("pairs", [PY, "-X", "utf8", "tools/build_pair_windows.py"],
         2 * 3600)
    _run("pair_model", [PY, "-X", "utf8", "tools/train_pair_model.py"],
         1800)

    # 3. миксы для action inference
    if free_gb() > 8:
        _run("pair_mixes", [PY, "-X", "utf8", "tools/download_pair_mixes.py",
                            "--limit", "12", "--source", "html_audio"],
             4 * 3600)

    # 4. действия
    _run("infer_actions", [PY, "-X", "utf8", "tools/infer_actions.py",
                           "--append"], 3 * 3600)
    _run("calibrate_actions", [PY, "-X", "utf8",
                               "tools/calibrate_actions.py", "--identity"],
         600)

    # 5. control policy pretrain/fine-tune
    _run("control_policy", [PY, "-X", "utf8",
                            "tools/train_control_policy.py",
                            "--epochs", "60"], 2 * 3600)

    st = status()
    lines = [
        "# Overnight report",
        "",
        f"- started: {time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(t0))}",
        f"- finished: {time.strftime('%Y-%m-%d %H:%M:%S')}",
        f"- elapsed: {round((time.time()-t0)/60)} min",
        "",
        "## Stages",
    ]
    for s in stages:
        lines.append(f"- **{s['name']}**: {'ok' if s['ok'] else 'FAIL'}"
                     f" — {s['seconds']} s {s.get('error') or ''}")
    lines += ["", "## Data", "```json",
              json.dumps(st, ensure_ascii=False, indent=1), "```", ""]
    REPORT.write_text("\n".join(lines), encoding="utf-8")
    log.close()
    print(f"report: {REPORT}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
