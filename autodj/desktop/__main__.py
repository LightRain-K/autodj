"""Запуск десктопного приложения."""

from __future__ import annotations

import sys


def _arg(name: str, default: str | None = None):
    args = sys.argv[1:]
    if name in args:
        i = args.index(name)
        if i + 1 < len(args):
            return args[i + 1]
    return default


if __name__ == "__main__":
    from .ui import main

    raise SystemExit(main(
        db_path=_arg("--db", "library.db") or "library.db",
        screenshot=_arg("--screenshot"),
        tab=_arg("--tab", "queue") or "queue",
    ))
