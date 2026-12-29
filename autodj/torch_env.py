"""Поиск torch: своё окружение или соседнее, без повторной установки.

На этой машине тяжёлый torch/transformers уже лежит в `robot/.venv`.
Дублировать 2.6 ГБ в `autodj/.venv` бессмысленно, поэтому при отсутствии
пакета добавляем путь к соседнему `site-packages` в конец `sys.path`.
Свои пакеты autodj имеют приоритет; из соседнего берутся только недостающие.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path


def _candidates() -> list[Path]:
    out: list[Path] = []
    env = os.environ.get("AUTODJ_TORCH_PATH")
    if env:
        out.append(Path(env))
    home = Path.home()
    out.append(home / "robot" / ".venv" / "Lib" / "site-packages")
    here = Path(__file__).resolve().parents[2]
    out.append(here / "robot" / ".venv" / "Lib" / "site-packages")
    out.append(here / "runtime" / "site-packages")
    try:
        from .paths import app_dir

        app = Path(app_dir())
        out.append(app / "runtime" / "site-packages")
        out.append(app / "models" / "runtime" / "site-packages")
    except Exception:  # noqa: BLE001
        pass
    out.append(Path("D:/AutoDJModels/runtime/site-packages"))
    return out


def ensure_torch():
    try:
        import torch

        return torch
    except ImportError:
        pass

    for path in _candidates():
        if not (path / "torch" / "__init__.py").exists():
            continue
        if str(path) not in sys.path:
            sys.path.append(str(path))
        try:
            import torch

            return torch
        except ImportError:
            continue
    raise RuntimeError(
        "для эмбеддингов/ranker нужен torch: установи его или укажи "
        "AUTODJ_TORCH_PATH на site-packages соседнего окружения"
    )
