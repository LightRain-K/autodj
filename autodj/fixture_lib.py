"""Импорт профилей приборов из внешних файлов.

Поддерживаем:
- QLC+ `.qxf` (XML) — самый распространённый формат бюджетных приборов;
- Open Fixture Library `.json` (OFL) — `availableChannels` + `modes`;
- наш собственный простой JSON: {"name": ..., "channels": ["r","g","b",...]}.

Задача — превратить чужие названия каналов в наши роли, чтобы движок писал
значения в правильные адреса.
"""

from __future__ import annotations

import json
import re
import xml.etree.ElementTree as ET
from pathlib import Path

# роль -> как её могут называть в файлах приборов
ROLE_ALIASES: dict[str, list[str]] = {
    "dimmer": ["dimmer", "intensity", "master", "dim", "brightness", "dimmer 1"],
    "r": ["red", "r", "red 1"],
    "g": ["green", "g", "green 1"],
    "b": ["blue", "b", "blue 1"],
    "w": ["white", "w", "white 1", "warm white", "cool white"],
    "amber": ["amber", "a"],
    "uv": ["uv", "ultraviolet"],
    "strobe": ["strobe", "shutter", "strobe frequency"],
    "rate": ["rate", "strobe rate"],
    "pan": ["pan", "pan coarse", "pan 1"],
    "pan_fine": ["pan fine", "pan-fine", "pan fine 1", "pan (fine)"],
    "tilt": ["tilt", "tilt coarse", "tilt 1"],
    "tilt_fine": ["tilt fine", "tilt-fine", "tilt fine 1", "tilt (fine)"],
    "gobo": ["gobo", "gobo wheel", "gobo 1", "gobo wheel 1"],
    "gobo_rot": ["gobo rotation", "gobo rot", "gobo rotate"],
    "prism": ["prism", "prism 1"],
    "color": ["color", "colour", "color wheel", "colour wheel", "color 1"],
    "zoom": ["zoom", "beam angle"],
    "focus": ["focus"],
    "speed": ["speed", "movement speed", "pan/tilt speed", "pan tilt speed",
              "pt speed"],
    "macro": ["macro", "function", "effect"],
    "program": ["program", "auto program", "sound"],
    "auto": ["auto", "automode", "automatic"],
}

# порядок важен: более длинные/точные названия проверяем раньше
_LOOKUP: list[tuple[str, str]] = []
for role, names in ROLE_ALIASES.items():
    for n in names:
        _LOOKUP.append((n.strip().lower(), role))
_LOOKUP.sort(key=lambda p: len(p[0]), reverse=True)


def role_of(name: str, group: str = "") -> str:
    """Название канала прибора -> наша роль."""
    s = re.sub(r"\s+", " ", str(name or "")).strip().lower()
    s = s.replace("_", " ")
    if not s:
        return "extra"
    g = str(group or "").strip().lower()
    # «Pan fine» важнее «Pan»
    if "(fine)" in s or "fine" in s:
        if "pan" in s:
            return "pan_fine"
        if "tilt" in s:
            return "tilt_fine"
    for alias, role in _LOOKUP:
        if s == alias:
            return role
    for alias, role in _LOOKUP:
        if alias in s:
            return role
    # по группе QLC
    if g in ("intensity", "dimmer"):
        return "dimmer"
    if g in ("colour", "color"):
        return "color"
    if g in ("gobo",):
        return "gobo"
    if g in ("prism",):
        return "prism"
    if g in ("speed",):
        return "speed"
    if g in ("position", "pan/tilt"):
        return "extra"
    return "extra"


class ImportedProfile:
    def __init__(self, name: str, mode: str, channels: list[str],
                 source: str = ""):
        self.name = name
        self.mode = mode
        self.channels = channels
        self.source = source

    @property
    def full_name(self) -> str:
        return f"{self.name} · {self.mode}" if self.mode else self.name

    def __repr__(self) -> str:
        return f"<{self.full_name}: {len(self.channels)}ch>"


def _local(tag: str) -> str:
    return str(tag).split("}")[-1]


def _children(parent, name: str):
    return [c for c in list(parent) if _local(c.tag) == name]


def _text(parent, name: str) -> str:
    for c in _children(parent, name):
        return (c.text or "").strip()
    return ""


def load_qxf(path: str | Path) -> list[ImportedProfile]:
    """QLC+ Fixture Definition (namespace не важен)."""
    path = Path(path)
    root = ET.fromstring(path.read_text(encoding="utf-8", errors="replace"))
    if _local(root.tag) != "FixtureDefinition":
        for el in root.iter():
            if _local(el.tag) == "FixtureDefinition":
                root = el
                break
    manuf = _text(root, "Manufacturer")
    model = _text(root, "Model") or path.stem
    title = f"{manuf} {model}".strip()

    groups: dict[str, str] = {}
    for ch in _children(root, "Channel"):
        nm = ch.get("Name") or ""
        groups[nm] = _text(ch, "Group")

    modes: list[ImportedProfile] = []
    for mode in _children(root, "Mode"):
        mname = (mode.get("Name") or "").strip()
        roles: list[str] = []
        for ch in _children(mode, "Channel"):
            nm = (ch.text or "").strip()
            roles.append(role_of(nm, groups.get(nm, "")))
        if roles:
            modes.append(ImportedProfile(title, mname, roles, "qxf"))
    if not modes:
        roles = [role_of(n, g) for n, g in groups.items()]
        if roles:
            modes.append(ImportedProfile(title, "", roles, "qxf"))
    return modes


def _ofl_channels(d: dict) -> list[str]:
    out = []
    for item in d.get("channels") or []:
        if isinstance(item, str):
            out.append(item)
        elif isinstance(item, dict):
            out.append(item.get("insert") or item.get("name") or "")
    return out


def load_ofl(path: str | Path) -> list[ImportedProfile]:
    """Open Fixture Library JSON (упрощённо)."""
    path = Path(path)
    data = json.loads(path.read_text(encoding="utf-8", errors="replace"))
    name = str(data.get("name") or path.stem)
    avail = data.get("availableChannels") or {}
    out: list[ImportedProfile] = []
    for mode in data.get("modes") or []:
        chans = _ofl_channels(mode)
        roles = [role_of(c, "") for c in chans]
        if roles:
            out.append(ImportedProfile(name, str(mode.get("name") or ""),
                                       roles, "ofl"))
    if not out and avail:
        roles = [role_of(n, "") for n in avail.keys()]
        out.append(ImportedProfile(name, "", roles, "ofl"))
    return out


def load_simple(path: str | Path) -> list[ImportedProfile]:
    data = json.loads(Path(path).read_text(encoding="utf-8",
                                           errors="replace"))
    if isinstance(data, dict) and "channels" in data:
        chans = data["channels"]
        return [ImportedProfile(str(data.get("name") or Path(path).stem),
                                str(data.get("mode") or ""),
                                [role_of(c) for c in chans], "json")]
    return []


def load_profile_file(path: str | Path) -> list[ImportedProfile]:
    """Определяет формат по расширению/содержимому."""
    path = Path(path)
    suffix = path.suffix.lower()
    text = path.read_text(encoding="utf-8", errors="replace")[:4096]
    if suffix in (".qxf", ".xml") or text.lstrip().startswith(
            ("<", "<?xml")):
        return load_qxf(path)
    try:
        if "\"availableChannels\"" in text or "\"modes\"" in text:
            return load_ofl(path)
        return load_simple(path)
    except Exception:  # noqa: BLE001
        return []
