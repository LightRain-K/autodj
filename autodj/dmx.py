"""Выход DMX: Enttec Open DMX (Ярило Open DMX) и Art-Net.

Ярило Open DMX — функциональный аналог Enttec Open DMX: FTDI, 250000 бод,
8N2, кадр = break + 0x00 (start code) + 512 байт.

Open DMX не имеет обратной связи и буферизует сам: отправляем кадр, драйвер
выдаёт его в линию. 513 байт на 250 кбод — это ~20 мс, поэтому выше ~45 Гц
не поднять, 30 Гц — рабочий режим.
"""

from __future__ import annotations

import math
import os
import threading
import time

# На Windows стандартный таймер сна ~15.6 мс: break 120 мкс и кадры 30 Гц
# превращаются в дёрганые 20+ мс. Поднимаем разрешение таймера на время
# работы DMX (счётчик, чтобы несколько отправителей не выключили его друг
# другу).
_TIMER_LK = threading.Lock()
_TIMER_REFS = 0
_TIMER_HELD = False


def begin_timer_resolution() -> None:
    global _TIMER_REFS, _TIMER_HELD
    if os.name != "nt":
        return
    with _TIMER_LK:
        if _TIMER_REFS == 0:
            try:
                import ctypes

                ctypes.windll.winmm.timeBeginPeriod(1)
                _TIMER_HELD = True
            except Exception:  # noqa: BLE001
                _TIMER_HELD = False
        _TIMER_REFS += 1


def end_timer_resolution() -> None:
    global _TIMER_REFS, _TIMER_HELD
    if os.name != "nt":
        return
    with _TIMER_LK:
        if _TIMER_REFS <= 0:
            return
        _TIMER_REFS -= 1
        if _TIMER_REFS == 0 and _TIMER_HELD:
            try:
                import ctypes

                ctypes.windll.winmm.timeEndPeriod(1)
            except Exception:  # noqa: BLE001
                pass
            _TIMER_HELD = False


def _dmx_bytes(channels) -> bytes:
    """512 байт без исключений на NaN/inf/мусоре (битый канал -> 0)."""
    out = bytearray(512)
    try:
        vals = list(channels)[:512]
    except TypeError:
        vals = []
    for i, c in enumerate(vals):
        try:
            v = float(c)
        except (TypeError, ValueError):
            v = 0.0
        if not math.isfinite(v):
            v = 0.0
        if v < 0.0:
            v = 0.0
        elif v > 255.0:
            v = 255.0
        out[i] = int(v)
    return bytes(out)


class OpenDmxSender:
    def __init__(self, port: str, fps: int = 30):
        import serial

        self.port = port
        self.ser = serial.Serial(
            port=port,
            baudrate=250000,
            bytesize=serial.EIGHTBITS,
            parity=serial.PARITY_NONE,
            stopbits=serial.STOPBITS_TWO,
            timeout=0,
            write_timeout=0.5,
        )
        self.frame = bytearray(513)   # [0] = start code
        self.fps = max(20, min(44, int(fps or 30)))
        self.errors = 0
        self.last_error = ""
        self._closed = False
        begin_timer_resolution()
        self._timer_held = True

    def send(self, channels) -> bool:
        if self._closed:
            self.errors += 1
            self.last_error = "порт закрыт"
            return False
        data = _dmx_bytes(channels)
        # важно: не менять длину кадра (было укорочение при коротком входе)
        self.frame[1:] = data
        try:
            # break >= 88 мкс, затем MAB >= 8 мкс, затем start code + 512
            self.ser.break_condition = True
            time.sleep(0.00012)
            self.ser.break_condition = False
            time.sleep(0.00002)
            n = self.ser.write(self.frame)
            if n is not None and int(n) != len(self.frame):
                raise OSError(
                    f"записано {int(n)} из {len(self.frame)} байт")
            self.last_error = ""
            return True
        except Exception as exc:  # noqa: BLE001
            self.errors += 1
            self.last_error = f"{type(exc).__name__}: {exc}"
            try:
                self.ser.reset_output_buffer()
            except Exception:  # noqa: BLE001
                pass
            return False

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            self.ser.close()
        except Exception:  # noqa: BLE001
            pass
        if getattr(self, "_timer_held", False):
            self._timer_held = False
            end_timer_resolution()


def list_ports() -> list[tuple[str, str]]:
    try:
        from serial.tools import list_ports as lp

        return [(p.device, p.description or "") for p in lp.comports()]
    except Exception:  # noqa: BLE001
        return []


def create_sender(cfg: dict) -> tuple[object | None, str]:
    """По конфигу show.json выбирает бэкенд вывода.

    Возвращает (sender, error). Если выбран OpenDMX и порт не открылся,
    error объясняет причину — UI обязан её показать, а не молча сказать
    «выход: нет».
    """
    dmx = cfg.get("dmx") or {}
    if not isinstance(dmx, dict):
        dmx = {}
    backend = str(dmx.get("backend") or "none").strip().lower()
    if backend in ("", "none"):
        return None, ""
    if backend in ("opendmx", "enttec", "yarilo"):
        port = str(dmx.get("port") or "").strip()
        if not port:
            return None, "OpenDMX: не указан COM-порт"
        try:
            fps = int(dmx.get("fps", 30) or 30)
        except (TypeError, ValueError):
            fps = 30
        try:
            return OpenDmxSender(port, fps), ""
        except Exception as exc:  # noqa: BLE001
            return None, f"OpenDMX {port}: {type(exc).__name__}: {exc}"
    return None, f"неизвестный выход DMX: {backend}"


def make_sender(cfg: dict):
    """Совместимость: только отправитель (ошибку см. в create_sender)."""
    return create_sender(cfg)[0]
