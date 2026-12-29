"""Атомарная запись небольших артефактов (json/npz/joblib) на Windows.

Пишем во временный файл в той же папке и подменяем через os.replace с
небольшими повторами (антивирус/читатель могут кратко держать файл).
"""
from __future__ import annotations

from contextlib import contextmanager
import os
import tempfile
import time
from pathlib import Path
from typing import Callable, Iterator


def _replace(tmp: Path, path: Path) -> None:
    for i in range(10):
        try:
            os.replace(str(tmp), str(path))
            return
        except PermissionError:
            if i >= 9:
                raise
            time.sleep(0.15 * (i + 1))


def atomic_bytes(path: str | Path, data: bytes) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=p.name + ".", suffix=".tmp",
                               dir=str(p.parent))
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
            f.flush()
            try:
                os.fsync(f.fileno())
            except OSError:
                pass
        _replace(Path(tmp), p)
    finally:
        try:
            if os.path.exists(tmp):
                os.remove(tmp)
        except OSError:
            pass


def atomic_write_text(path: str | Path, text: str, encoding: str = "utf-8") -> None:
    atomic_bytes(path, str(text).encode(encoding))


def atomic_write(path: str | Path, writer: Callable[[str], None]) -> None:
    """Записать файл через writer(tmp_path) и атомарно подменить."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=p.name + ".", suffix=".tmp",
                               dir=str(p.parent))
    os.close(fd)
    try:
        writer(tmp)
        _replace(Path(tmp), p)
    finally:
        try:
            if os.path.exists(tmp):
                os.remove(tmp)
        except OSError:
            pass


def atomic_savez(path: str | Path, **arrays) -> None:
    import numpy as np

    def _w(tmp: str) -> None:
        with open(tmp, "wb") as f:
            np.savez_compressed(f, **arrays)

    atomic_write(path, _w)


def atomic_joblib_dump(obj, path: str | Path) -> None:
    import joblib

    atomic_write(path, lambda tmp: joblib.dump(obj, tmp))


@contextmanager
def index_lock(data_dir: str | Path, timeout: float = 120.0,
               stale: float = 900.0) -> Iterator[None]:
    """Межпроцессный lock для пересборки общих индексов (npz/json/joblib)."""
    d = Path(data_dir)
    d.mkdir(parents=True, exist_ok=True)
    lf = d / ".index_build.lock"
    t0 = time.time()
    fd = None
    while time.time() - t0 < float(timeout):
        try:
            fd = os.open(str(lf), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.write(fd, f"{os.getpid()} {time.time():.0f}".encode())
            break
        except FileExistsError:
            try:
                if time.time() - lf.stat().st_mtime > float(stale):
                    lf.unlink(missing_ok=True)
                    continue
            except OSError:
                pass
            time.sleep(0.25)
        except OSError:
            break
    try:
        yield
    finally:
        if fd is not None:
            try:
                os.close(fd)
            except OSError:
                pass
            try:
                lf.unlink(missing_ok=True)
            except OSError:
                pass
