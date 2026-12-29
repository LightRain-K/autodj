r"""Переносимые пути: музыка относительно папки приложения.

В базе храним `music/Artist/track.mp3`, а не `C:\...\music\...`.
При переносе папки на другой ПК достаточно положить музыку рядом с exe.
Старые абсолютные пути тоже работают: если файла нет, ищем хвост после
`music/` и по имени файла.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path


def _lexical_abs(path: str | Path) -> Path:
    """Абсолютный путь без раскрытия symlink/junction (важно для music/_auto)."""
    return Path(os.path.abspath(str(path)))


def app_dir() -> Path:
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent.parent


def to_abs(path: str | Path) -> Path:
    p = Path(path)
    if not p.is_absolute():
        return app_dir() / p
    if p.exists():
        return p
    # библиотека переехала: ищем по хвосту после music/ или по имени
    parts = p.parts
    if "music" in parts:
        tail = Path(*parts[parts.index("music") + 1:])
        cand = app_dir() / "music" / tail
        if cand.exists():
            return cand
    for base in (app_dir() / "music", app_dir()):
        cand = base / p.name
        if cand.exists():
            return cand
    return p


def to_rel(path: str | Path) -> str:
    p = Path(path)
    if not p.is_absolute():
        return str(p).replace("\\", "/")
    # не используем p.resolve(): junction music/_auto -> D:\... должен
    # оставаться относительным путём music/_auto/... в БД
    real = _lexical_abs(p)
    for base in (app_dir(), app_dir() / "music"):
        try:
            return str(real.relative_to(_lexical_abs(base))).replace("\\", "/")
        except ValueError:
            continue
    # путь мог прийти уже после .resolve() (junction music → D:\...):
    # возвращаем его обратно в переносимый вид music/...
    try:
        rm = (app_dir() / "music").resolve()
        rel = real.relative_to(rm)
        parts = rel.parts
        if parts and parts[0].lower() == "music":
            return str(rel).replace("\\", "/")
        return ("music/" + str(rel).replace("\\", "/")).lstrip("/")
    except ValueError:
        pass
    return str(p)


def music_dir() -> Path:
    return app_dir() / "music"
