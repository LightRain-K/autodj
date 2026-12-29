"""Фоновый прогон текстов по всей библиотеке: ASR → LLM-правка/описание.

Запуск (detached):
  .venv\\Scripts\\python.exe -X utf8 tools\\run_lyrics_all.py
Лог: data/lyrics_build.log;маркер завершения: data/lyrics_build.done.
ASR использует GPU (faster-whisper large-v3-turbo), затем LM Studio (12B)
правит ослышки и делает краткое описание. Повторный запуск доделывает
недостающее.
"""
from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LOG = ROOT / "data" / "lyrics_build.log"
DONE = ROOT / "data" / "lyrics_build.done"
PY = sys.executable


def log(msg: str) -> None:
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(time.strftime("%Y-%m-%d %H:%M:%S ") + msg + "\n")
    print(msg, flush=True)


def run(args: list[str]) -> int:
    log("RUN " + " ".join(args))
    t0 = time.time()
    with open(LOG, "a", encoding="utf-8") as f:
        p = subprocess.run([PY, "-X", "utf8", *args], cwd=str(ROOT),
                           stdout=f, stderr=subprocess.STDOUT)
    log(f"END rc={p.returncode} {time.time() - t0:.0f}s")
    return p.returncode


def main() -> int:
    LOG.parent.mkdir(parents=True, exist_ok=True)
    try:
        DONE.unlink()
    except OSError:
        pass
    rc1 = run(["tools/build_lyrics.py", "--all", "--stage", "asr", "--no-lm"])
    log("ASR stage finished; starting LLM refinement + summaries")
    rc2 = run(["tools/build_lyrics.py", "--all", "--stage", "summary"])
    DONE.write_text(time.strftime("%Y-%m-%d %H:%M:%S") +
                    f" asr_rc={rc1} summary_rc={rc2}\n", encoding="utf-8")
    log(f"ALL DONE asr_rc={rc1} summary_rc={rc2}")
    return 0 if (rc1 == 0 and rc2 == 0) else 1


if __name__ == "__main__":
    raise SystemExit(main())
