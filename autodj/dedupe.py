"""Дедупликация треков для планировщика (одна песня в разных папках/написаниях).

`data/duplicate_groups.json` строится `tools/build_duplicate_groups.py` по
названию (с транслитерацией) + BPM/длительности. Если группа есть — треки
считаются одной записью и не попадают в один сет дважды.
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GROUPS_PATH = ROOT / "data" / "duplicate_groups.json"

_CACHE: dict = {"mtime": None, "map": {}}


def norm_key(row) -> str:
    if isinstance(row, dict):
        p = row.get("path") or row.get("key") or ""
    else:
        p = row
    return str(p or "").replace("\\", "/").lower()


def load_groups() -> dict[str, str]:
    try:
        mt = GROUPS_PATH.stat().st_mtime if GROUPS_PATH.exists() else None
    except OSError:
        mt = None
    if mt is None:
        return {}
    if _CACHE.get("mtime") != mt:
        try:
            raw = json.loads(GROUPS_PATH.read_text(encoding="utf-8"))
            _CACHE["map"] = ({str(k).replace("\\", "/").lower(): str(v)
                              for k, v in raw.items()} if isinstance(raw, dict)
                             else {})
        except Exception:  # noqa: BLE001
            _CACHE["map"] = {}
        _CACHE["mtime"] = mt
    return _CACHE["map"]


def group_key(row) -> str:
    """Ключ уникальности трека: группа дублей или имя файла."""
    k = norm_key(row)
    g = load_groups().get(k)
    if g:
        return "g:" + g
    p = Path(str((row or {}).get("path") if isinstance(row, dict) else row or ""))
    return "n:" + p.name.lower()
