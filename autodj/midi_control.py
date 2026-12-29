"""Ввод MIDI без внешних библиотек — через Windows winmm.

Поддерживает любой USB-MIDI контроллер (APC mini, Launchpad, X-Touch…),
который виден системе как MIDI-вход. Работает только чтение (кнопки,
фейдеры); подсветка на контроллере пока не управляется.

Если позже появится `mido`, его можно подключить вместо winmm — интерфейс
`MidiInput` одинаковый.
"""

from __future__ import annotations

import ctypes
import threading
from ctypes import wintypes

CALLBACK_FUNCTION = 0x00030000
MIM_DATA = 0x3C3


class _MIDIINCAPSW(ctypes.Structure):
    _fields_ = [
        ("wMid", wintypes.WORD),
        ("wPid", wintypes.WORD),
        ("vDriverVersion", wintypes.UINT),
        ("szPname", wintypes.WCHAR * 32),
        ("dwSupport", wintypes.DWORD),
    ]


_WINMM = None


def _winmm():
    global _WINMM
    if _WINMM is None:
        try:
            lib = ctypes.WinDLL("winmm")
            lib.midiInGetNumDevs.restype = wintypes.UINT
            lib.midiInGetDevCapsW.argtypes = [
                wintypes.UINT, ctypes.POINTER(_MIDIINCAPSW), wintypes.UINT]
            lib.midiInOpen.argtypes = [
                ctypes.POINTER(wintypes.HANDLE), wintypes.UINT,
                ctypes.c_void_p, ctypes.c_size_t, wintypes.DWORD]
            lib.midiInStart.argtypes = [wintypes.HANDLE]
            lib.midiInStop.argtypes = [wintypes.HANDLE]
            lib.midiInClose.argtypes = [wintypes.HANDLE]
            _WINMM = lib
        except Exception:  # noqa: BLE001
            _WINMM = False
    return _WINMM


def list_devices() -> list[str]:
    lib = _winmm()
    if not lib:
        return []
    out: list[str] = []
    try:
        n = int(lib.midiInGetNumDevs())
        for i in range(n):
            caps = _MIDIINCAPSW()
            if lib.midiInGetDevCapsW(i, ctypes.byref(caps),
                                     ctypes.sizeof(caps)) == 0:
                out.append(str(caps.szPname).strip() or f"MIDI {i}")
    except Exception:  # noqa: BLE001
        return out
    return out


# подпись колбэка winmm
_CB_TYPE = ctypes.WINFUNCTYPE(
    None, wintypes.HANDLE, wintypes.UINT,
    ctypes.c_size_t, ctypes.c_size_t, ctypes.c_size_t)


class MidiInput:
    """Открывает MIDI-вход и зовёт on_message(status, d1, d2)."""

    def __init__(self, on_message):
        self._cb_user = on_message
        self._handle = None
        self._cb = None
        self._lock = threading.Lock()
        self.error = ""
        self.device = ""

    def open(self, index: int) -> str | None:
        self.close()
        lib = _winmm()
        if not lib:
            self.error = "winmm недоступен"
            return self.error

        def proc(_h, msg, _inst, p1, _p2):
            if (int(msg) & 0xFFFF) != MIM_DATA:
                return
            value = int(p1)
            status = value & 0xFF
            d1 = (value >> 8) & 0xFF
            d2 = (value >> 16) & 0xFF
            try:
                self._cb_user(status, d1, d2)
            except Exception:  # noqa: BLE001
                pass

        try:
            self._cb = _CB_TYPE(proc)
            handle = wintypes.HANDLE()
            rc = lib.midiInOpen(ctypes.byref(handle), int(index),
                                ctypes.cast(self._cb, ctypes.c_void_p),
                                0, CALLBACK_FUNCTION)
            if rc != 0:
                self.error = f"midiInOpen: код {rc}"
                return self.error
            self._handle = handle
            rc = lib.midiInStart(handle)
            if rc != 0:
                self.error = f"midiInStart: код {rc}"
                self.close()
                return self.error
            names = list_devices()
            self.device = names[int(index)] if 0 <= int(index) < len(names) else ""
            self.error = ""
            return None
        except Exception as exc:  # noqa: BLE001
            self.error = f"{type(exc).__name__}: {exc}"
            self.close()
            return self.error

    def close(self) -> None:
        lib = _winmm()
        if lib and self._handle is not None:
            try:
                lib.midiInStop(self._handle)
            except Exception:  # noqa: BLE001
                pass
            try:
                lib.midiInClose(self._handle)
            except Exception:  # noqa: BLE001
                pass
        self._handle = None
        self._cb = None


# ---------------------------------------------------------------- разбор
def parse(status: int, d1: int, d2: int) -> tuple[str, int, int]:
    """-> ('pad_on'|'pad_off'|'cc', номер, значение)."""
    kind = int(status) & 0xF0
    if kind == 0x90:
        return ("pad_on" if d2 > 0 else "pad_off", int(d1), int(d2))
    if kind == 0x80:
        return ("pad_off", int(d1), int(d2))
    if kind == 0xB0:
        return ("cc", int(d1), int(d2))
    return ("other", int(d1), int(d2))


# раскладки популярных контроллеров (только чтение)
DEFAULT_PADS = {
    # APC mini: 8x8 пэдов идут нотами 0..63 слева-направо, снизу вверх
    "apc": list(range(0, 64)),
    # Launchpad: 8x8, ноты 11..88
    "launchpad": [11 + (r * 10) + c for r in range(8) for c in range(8)],
}


def default_layout(name: str) -> list[int] | None:
    n = (name or "").lower()
    if "apc" in n:
        return DEFAULT_PADS["apc"]
    if "launchpad" in n:
        return DEFAULT_PADS["launchpad"]
    return None
