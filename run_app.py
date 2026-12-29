"""Точка входа для сборки .exe (и обычного запуска)."""

from __future__ import annotations

import os
import sys
from pathlib import Path


def _arg(name: str, default: str | None = None):
    args = sys.argv[1:]
    if name in args:
        i = args.index(name)
        if i + 1 < len(args):
            return args[i + 1]
    return default


def main() -> int:
    if getattr(sys, "frozen", False):
        os.chdir(Path(sys.executable).resolve().parent)
        try:
            import faulthandler

            log = open("autodj_error.log", "a", encoding="utf-8")
            sys.stdout = log
            sys.stderr = log
            faulthandler.enable(log)
        except Exception:
            pass
    from autodj.desktop.ui import main as run

    return run(
        db_path=_arg("--db", "library.db") or "library.db",
        screenshot=_arg("--screenshot"),
        tab=_arg("--tab", "queue") or "queue",
    )


if __name__ == "__main__":
    raise SystemExit(main())
