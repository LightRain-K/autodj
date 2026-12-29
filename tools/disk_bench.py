"""Замер скорости диска без кэша Windows (FILE_FLAG_NO_BUFFERING).

    python tools/disk_bench.py D:\\AI\\_bench.bin C:\\Temp\\_bench.bin
"""

from __future__ import annotations

import ctypes
import ctypes.wintypes as wt
import os
import random
import time

k32 = ctypes.windll.kernel32
GENERIC_READ = 0x80000000
GENERIC_WRITE = 0x40000000
OPEN_ALWAYS = 4
FILE_SHARE_READ = 1
FILE_FLAG_NO_BUFFERING = 0x20000000
FILE_FLAG_SEQUENTIAL_SCAN = 0x08000000
MEM_COMMIT = 0x1000
MEM_RESERVE = 0x2000
PAGE_READWRITE = 0x04
INVALID = ctypes.c_void_p(-1).value
BLK = 4 * 1024 * 1024
SECTOR = 4096


def _open(path: str, access: int, flags: int):
    k32.CreateFileW.restype = wt.HANDLE
    h = k32.CreateFileW(path, access, FILE_SHARE_READ, None, OPEN_ALWAYS,
                        flags, None)
    if h == INVALID or h is None:
        raise OSError(f"CreateFile failed {path}: {ctypes.GetLastError()}")
    return h


def _buf(n: int):
    k32.VirtualAlloc.restype = ctypes.c_void_p
    p = k32.VirtualAlloc(None, n, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE)
    if not p:
        raise MemoryError("VirtualAlloc")
    return p


def _write(path: str, mb: int) -> float:
    h = _open(path, GENERIC_WRITE, 0)
    p = _buf(BLK)
    ctypes.memset(p, 7, BLK)
    got = wt.DWORD(0)
    t0 = time.time()
    for _ in range(mb * 1024 * 1024 // BLK):
        if not k32.WriteFile(h, ctypes.c_void_p(p), BLK,
                             ctypes.byref(got), None):
            raise OSError("WriteFile")
    k32.FlushFileBuffers(h)
    dt = time.time() - t0
    k32.CloseHandle(h)
    return mb / dt


def _read_seq(path: str) -> float:
    size = os.path.getsize(path)
    h = _open(path, GENERIC_READ, FILE_FLAG_NO_BUFFERING
              | FILE_FLAG_SEQUENTIAL_SCAN)
    p = _buf(BLK)
    got = wt.DWORD(0)
    left = size
    t0 = time.time()
    while left > 0:
        want = min(BLK, left)
        if not k32.ReadFile(h, ctypes.c_void_p(p), want,
                            ctypes.byref(got), None):
            break
        left -= got.value
    dt = time.time() - t0
    k32.CloseHandle(h)
    return (size / 1e6) / dt


def _read_rand(path: str, n: int = 1000) -> tuple[float, float]:
    size = os.path.getsize(path)
    h = _open(path, GENERIC_READ, FILE_FLAG_NO_BUFFERING)
    p = _buf(65536)
    got = wt.DWORD(0)
    t0 = time.time()
    for _ in range(n):
        off = random.randrange(0, max(1, size - 65536) // SECTOR) * SECTOR
        k32.SetFilePointerEx(h, ctypes.c_longlong(off), None, 0)
        k32.ReadFile(h, ctypes.c_void_p(p), 65536, ctypes.byref(got), None)
    dt = time.time() - t0
    k32.CloseHandle(h)
    return n / dt, (n * 65536 / 1e6) / dt


def main() -> int:
    for path in ("D:/AI/_bench.bin", "C:/Users/pc/AppData/Local/Temp/_bench.bin"):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        w = _write(path, 256)
        r = _read_seq(path)
        iops, mbps = _read_rand(path)
        print(f"{path[0]}: write {w:6.1f} MB/s | read (no cache) {r:7.1f}"
              f" MB/s | random 64K {iops:6.0f} IOPS / {mbps:5.1f} MB/s")
        try:
            os.remove(path)
        except OSError:
            pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
