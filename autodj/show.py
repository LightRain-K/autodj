"""Слой шоу: музыкальные события -> свет (DMX/Art-Net) и видео (футажи).

Аудио-движок — источник истины. Он шлёт события: бит, такт, фраза, переход,
дроп, секция, тональность. Свет на них подписывается и не гадает.

Свет считается в `lights.LightEngine` (профили приборов, патч, сцены,
привязка к биту и тональности), здесь — приём событий, тикер 30 Гц и
отправка Art-Net/OpenDMX.
"""

from __future__ import annotations

import json
import os
import socket
import struct
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .dmx import begin_timer_resolution, end_timer_resolution
from .lights import (
    PROFILES, Fixture, FixtureState, LightEngine, Sequence, default_fixtures,
)

CONFIG_NAME = "show.json"

DEFAULT_CONFIG = {
    "artnet": {"enabled": False, "host": "192.168.1.100", "universe": 0},
    "dmx": {"backend": "none", "port": "", "fps": 30},
    "video": {"enabled": False, "clips_dir": "media", "on_transition": True},
    "fixtures": [
        {"name": "par-1", "profile": "par_rgb_strobe", "address": 1, "x": 0.12, "y": 0.78},
        {"name": "par-2", "profile": "par_rgb_strobe", "address": 7, "x": 0.37, "y": 0.78},
        {"name": "par-3", "profile": "par_rgb_strobe", "address": 13, "x": 0.62, "y": 0.78},
        {"name": "par-4", "profile": "par_rgb_strobe", "address": 19, "x": 0.87, "y": 0.78},
        {"name": "spot-5", "profile": "moving_head", "address": 25, "x": 0.5, "y": 0.3},
    ],
}


@dataclass
class ShowEvent:
    type: str
    t: float = 0.0
    data: dict = field(default_factory=dict)


class ArtNetSender:
    """Art-Net ArtDMX: 512 каналов по UDP на порт 6454."""

    def __init__(self, host: str, universe: int = 0):
        self.host = str(host or "").strip()
        try:
            self.universe = int(universe) & 0x7FFF
        except (TypeError, ValueError):
            self.universe = 0
        self.seq = 0
        self.errors = 0
        self.last_error = ""
        self.open_error = ""
        self._closed = False
        self.sock = None
        self.addr = None
        if not self.host:
            self.open_error = "не указан host"
        else:
            ip = self._resolve(self.host)
            if not ip:
                self.open_error = f"не удалось разрешить host {self.host}"
            else:
                self.addr = (ip, 6454)
        try:
            self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        except OSError as exc:
            self.open_error = f"socket: {exc}"
            self.sock = None

    @staticmethod
    def _resolve(host: str) -> str:
        """Резолвим хост один раз, а не 30 раз в секунду."""
        try:
            return socket.gethostbyname(str(host))
        except OSError:
            return ""

    def send(self, channels) -> bool:
        if self._closed:
            self.errors += 1
            self.last_error = "сокет закрыт"
            return False
        if self.sock is None or self.addr is None:
            self.errors += 1
            self.last_error = self.open_error or "Art-Net не настроен"
            return False
        try:
            data = np.asarray(channels, dtype=np.float32).reshape(-1)[:512]
        except (TypeError, ValueError):
            self.errors += 1
            self.last_error = "нечисловые каналы"
            return False
        if data.size < 512:
            data = np.pad(data, (0, 512 - data.size))
        data = np.nan_to_num(data, nan=0.0, posinf=0.0, neginf=0.0)
        payload = np.clip(data, 0, 255).astype(np.uint8).tobytes()
        # Art-Net: sequence 1..255, 0 = отключить переупорядочивание.
        self.seq = self.seq % 255 + 1
        # Заголовок: SubUni (мл. байт адреса порта) и Net (ст. байт) —
        # это ровно little-endian запись 15-битного Port-Address.
        packet = (
            b"Art-Net\x00"
            + struct.pack("<H", 0x5000)
            + bytes([0, 14, self.seq, 0])
            + struct.pack("<H", self.universe)
            + struct.pack(">H", len(payload))
            + payload
        )
        try:
            self.sock.sendto(packet, self.addr)
            self.last_error = ""
            return True
        except OSError as exc:
            self.errors += 1
            self.last_error = str(exc)
            return False

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            if self.sock is not None:
                self.sock.close()
        except Exception:  # noqa: BLE001
            pass
        self.sock = None


class ShowController:
    def __init__(self, config_path: str | Path = CONFIG_NAME):
        self.path = Path(config_path)
        self.recovered = False
        self.load_problem = ""
        self.cfg = self._load()
        self.engine = LightEngine(self._fixtures(), bpm=121.0)
        self.engine.sequences = self._load_sequences()
        self.simulate = False  # True — не отправлять в DMX, только показывать
        self.warnings: list[str] = []
        self.last_event: ShowEvent | None = None
        self.counts: dict[str, int] = {}
        self._lock = threading.Lock()
        self._io_lock = threading.RLock()
        self._write_lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.last_frame_ts = 0.0
        self.last_error = ""
        self.output_error = ""
        self.output_errors = 0
        self.save_error = ""
        self.sender = None
        self._artnet_senders: dict[int, ArtNetSender] = {}
        self.backend = "none"
        sender, senders, backend, oerr = self._build_output()
        self.sender = sender
        self._artnet_senders = senders
        self.backend = backend
        self.output_error = oerr
        self._collect_warnings()

    # ------------------------------------------------------------- конфиг
    def _load(self) -> dict:
        cfg = json.loads(json.dumps(DEFAULT_CONFIG))
        if self.path.exists():
            data = None
            broken = False
            try:
                data = json.loads(self.path.read_text(encoding="utf-8"))
                if not isinstance(data, dict):
                    data, broken = None, True
            except Exception:  # noqa: BLE001
                data, broken = None, True
            if data is None and broken:
                # битый файл — пробуем резервную копию
                bak = self.path.with_suffix(self.path.suffix + ".bak")
                if bak.exists():
                    try:
                        data = json.loads(bak.read_text(encoding="utf-8"))
                        if isinstance(data, dict):
                            self.recovered = True
                        else:
                            data = None
                    except Exception:  # noqa: BLE001
                        data = None
                if data is None:
                    self.load_problem = (
                        "show.json повреждён, резервной копии нет — "
                        "загружены значения по умолчанию")
            if isinstance(data, dict):
                for k, v in data.items():
                    if v is None:
                        continue
                    if k in ("artnet", "dmx", "video"):
                        if isinstance(v, dict) and isinstance(cfg.get(k), dict):
                            cfg[k].update(v)
                    elif k in ("fixtures", "sequences"):
                        if isinstance(v, list):
                            cfg[k] = v
                    elif k in ("groups", "palettes", "pads", "profiles",
                               "midi", "room"):
                        if isinstance(v, dict):
                            cfg[k] = v
                    else:
                        cfg[k] = v
        self._sanitize_cfg(cfg)
        return cfg

    @staticmethod
    def _sanitize_cfg(cfg: dict) -> None:
        for section in ("artnet", "dmx", "video"):
            default = DEFAULT_CONFIG[section]
            val = cfg.get(section)
            if not isinstance(val, dict):
                val = json.loads(json.dumps(default))
                cfg[section] = val
            for k, dv in default.items():
                val.setdefault(k, dv)
        art = cfg["artnet"]
        try:
            art["universe"] = max(
                0, min(32767, int(float(art.get("universe", 0) or 0))))
        except (TypeError, ValueError):
            art["universe"] = 0
        art["enabled"] = bool(art.get("enabled"))
        art["host"] = str(art.get("host") or "").strip()
        dmx = cfg["dmx"]
        dmx["backend"] = str(dmx.get("backend") or "none").strip().lower()
        dmx["port"] = str(dmx.get("port") or "").strip()
        try:
            dmx["fps"] = max(20, min(44, int(float(dmx.get("fps", 30) or 30))))
        except (TypeError, ValueError):
            dmx["fps"] = 30
        video = cfg["video"]
        video["enabled"] = bool(video.get("enabled"))
        video["on_transition"] = bool(video.get("on_transition", True))
        video["clips_dir"] = str(video.get("clips_dir") or "media")
        if not isinstance(cfg.get("fixtures"), list):
            cfg["fixtures"] = json.loads(json.dumps(DEFAULT_CONFIG["fixtures"]))
        if not isinstance(cfg.get("sequences"), list):
            cfg["sequences"] = []
        for key in ("groups", "palettes", "pads", "profiles", "midi"):
            if not isinstance(cfg.get(key), dict):
                cfg.pop(key, None)
        if not isinstance(cfg.get("room"), dict):
            cfg.pop("room", None)

    def _profile_channels(self, name: str) -> list[str] | None:
        raw = self.cfg.get("profiles")
        if not isinstance(raw, dict):
            return None
        val = raw.get(name)
        if isinstance(val, list):
            return [str(c) for c in val] or None
        if isinstance(val, dict):
            ch = val.get("channels")
            if isinstance(ch, list):
                return [str(c) for c in ch] or None
        return None

    def _fixtures(self) -> list[Fixture]:
        raw = self.cfg.get("fixtures")
        if not isinstance(raw, list):
            raw = []
        out: list[Fixture] = []
        seen: set[str] = set()
        for item in raw:
            if not isinstance(item, dict):
                continue
            try:
                f = Fixture.from_dict(item)
            except Exception:  # noqa: BLE001
                # битый прибор не должен ронять приложение
                continue
            # одинаковые имена ломают states/overrides — разводим их
            base = f.name
            n = 2
            while f.name in seen:
                f.name = f"{base}-{n}"
                n += 1
            seen.add(f.name)
            if not f.channels_override and f.profile not in PROFILES:
                ch = self._profile_channels(f.profile)
                if ch:
                    f.channels_override = ch
            out.append(f)
        return out or default_fixtures()

    # ------------------------------------------------------------- выход
    def _build_output(self):
        from .dmx import create_sender

        acfg = self.cfg.get("artnet") if isinstance(
            self.cfg.get("artnet"), dict) else {}
        dcfg = self.cfg.get("dmx") if isinstance(
            self.cfg.get("dmx"), dict) else {}
        requested = str(dcfg.get("backend") or "none").strip().lower()
        sender, err = create_sender(self.cfg)
        senders: dict[int, ArtNetSender] = {}
        backend = "none"
        oerr = ""
        if sender is not None:
            backend = "opendmx"
        elif err:
            # бэкенд выбран, но не открылся — показываем это в статусе
            backend = ("opendmx"
                       if requested in ("opendmx", "enttec", "yarilo")
                       else "none")
            oerr = err
        elif acfg.get("enabled"):
            backend = "artnet"
            host = str(acfg.get("host") or "").strip()
            try:
                base = int(float(acfg.get("universe", 0) or 0))
            except (TypeError, ValueError):
                base = 0
            if not host:
                oerr = "Art-Net: не указан host"
            else:
                for u in (1, 2, 3, 4):
                    try:
                        s = ArtNetSender(host, base + u - 1)
                    except Exception as exc:  # noqa: BLE001
                        oerr = f"Art-Net: {type(exc).__name__}: {exc}"
                        break
                    senders[u] = s
                    if not oerr and getattr(s, "open_error", ""):
                        oerr = f"Art-Net: {s.open_error}"
        return sender, senders, backend, oerr

    def reload_output(self) -> str:
        """Пересоздать выход DMX после смены настроек. Возвращает ошибку."""
        with self._io_lock:
            old = list(self._artnet_senders.values())
            if self.sender is not None:
                old.append(self.sender)
            for s in old:
                try:
                    s.close()
                except Exception:  # noqa: BLE001
                    pass
            sender, senders, backend, oerr = self._build_output()
            with self._lock:
                self.sender = sender
                self._artnet_senders = senders
                self.backend = backend
                self.output_error = oerr
                self.output_errors = 0
                self.last_frame_ts = 0.0
            self._collect_warnings()
            return oerr

    def groups(self) -> dict[str, list[str]]:
        raw = self.cfg.get("groups")
        if not isinstance(raw, dict):
            return {}
        out: dict[str, list[str]] = {}
        for k, v in raw.items():
            if isinstance(v, list):
                out[str(k)] = [str(x) for x in v]
        return out

    def save_groups(self, groups: dict) -> None:
        self.push_undo()
        self.cfg["groups"] = {str(k): list(v) for k, v in groups.items()}
        self._write()

    def palettes(self) -> dict[str, dict]:
        raw = self.cfg.get("palettes")
        if not isinstance(raw, dict):
            return {}
        return {str(k): v for k, v in raw.items() if isinstance(v, dict)}

    def save_palettes(self, palettes: dict) -> None:
        self.push_undo()
        self.cfg["palettes"] = {str(k): dict(v) for k, v in palettes.items()}
        self._write()

    def pads(self) -> dict[str, list]:
        raw = self.cfg.get("pads")
        if not isinstance(raw, dict):
            return {}
        out: dict[str, list] = {}
        for k, v in raw.items():
            if isinstance(v, list):
                out[str(k)] = list(v)
        return out

    def save_pads(self, pads: dict) -> None:
        self.push_undo()
        self.cfg["pads"] = {str(k): list(v) for k, v in pads.items()}
        self._write()

    def midi(self) -> dict:
        raw = self.cfg.get("midi")
        if not isinstance(raw, dict):
            return {"device": "", "enabled": False, "bindings": {}}
        bindings = raw.get("bindings")
        return {
            "device": str(raw.get("device") or ""),
            "enabled": bool(raw.get("enabled", False)),
            "bindings": bindings if isinstance(bindings, dict) else {},
        }

    def save_midi(self, data: dict) -> None:
        self.cfg["midi"] = {
            "device": str(data.get("device") or ""),
            "enabled": bool(data.get("enabled", False)),
            "bindings": dict(data.get("bindings") or {}),
        }
        self._write()

    def _collect_warnings(self) -> None:
        """Предупреждения, которые нельзя молча проглотить."""
        warns: list[str] = []
        if self.recovered:
            warns.append("show.json повреждён — загружена резервная копия .bak")
        elif self.load_problem:
            warns.append(self.load_problem)
        lk = getattr(self.engine, "_lk", None)
        if lk is not None:
            lk.acquire()
        try:
            fixtures = list(self.engine.fixtures)
            backend = str((self.cfg.get("dmx") or {}).get(
                "backend") or "none").lower()
            if backend in ("opendmx", "enttec", "yarilo"):
                multi = [f.name for f in fixtures
                         if int(getattr(f, "universe", 1) or 1) != 1]
                if multi:
                    warns.append(
                        "OpenDMX умеет только линию 1, а на других линиях: "
                        + ", ".join(multi[:6]))
            art = self.cfg.get("artnet") or {}
            if isinstance(art, dict) and art.get("enabled"):
                try:
                    base = int(float(art.get("universe", 0) or 0))
                except (TypeError, ValueError):
                    base = 0
                if base + 3 > 32767:
                    warns.append("Art-Net: база юниверса выходит за 32767")
            for f in fixtures:
                if f.profile not in PROFILES and not f.channels_override:
                    warns.append(
                        f"{f.name}: профиль «{f.profile}» не найден — "
                        "только dimmer")
                end = int(f.address) - 1 + len(f.channels)
                if end > 512:
                    warns.append(
                        f"{f.name}: каналы выходят за 512 (адрес {f.address})")
                uni = int(getattr(f, "universe", 1) or 1)
                if not (1 <= uni <= 4):
                    warns.append(f"{f.name}: линия {uni} вне 1..4")
            # пересечения адресов внутри линии
            used: dict[tuple[int, int], str] = {}
            for f in fixtures:
                uni = int(getattr(f, "universe", 1) or 1)
                for i in range(len(f.channels)):
                    key = (uni, int(f.address) + i)
                    if key in used and used[key] != f.name:
                        warns.append(
                            f"адрес {key[1]} линии {key[0]} занят: "
                            f"{used[key]} и {f.name}")
                        break
                    used[key] = f.name
        finally:
            if lk is not None:
                lk.release()
        self.warnings = warns

    def save_positions(self) -> None:
        self.push_undo()
        self.cfg["fixtures"] = [f.to_dict() for f in self.engine.fixtures]
        self._write()

    def _load_sequences(self) -> dict[str, Sequence]:
        out: dict[str, Sequence] = {}
        for raw in self.cfg.get("sequences") or []:
            try:
                seq = Sequence.from_dict(raw)
            except Exception:  # noqa: BLE001
                continue
            if seq.steps:
                out[seq.name] = seq
        return out

    def save_sequences(self) -> None:
        self.push_undo()
        self.cfg["sequences"] = [s.to_dict() for s in
                                 self.engine.sequences.values()]
        self._write()

    # ---------------------------------------------------------------- отмена
    def push_undo(self) -> None:
        """Снимок состояния перед изменением — для Ctrl+Z."""
        try:
            snap = json.dumps(self.cfg, ensure_ascii=False, sort_keys=True)
        except Exception:  # noqa: BLE001
            return
        if not hasattr(self, "_undo"):
            self._undo = []
        if self._undo and self._undo[-1] == snap:
            return
        self._undo.append(snap)
        if len(self._undo) > 40:
            self._undo.pop(0)

    def can_undo(self) -> bool:
        return bool(getattr(self, "_undo", None))

    def undo(self) -> bool:
        stack = getattr(self, "_undo", None)
        if not stack:
            return False
        old_out = (
            json.dumps(self.cfg.get("artnet"), ensure_ascii=False, sort_keys=True),
            json.dumps(self.cfg.get("dmx"), ensure_ascii=False, sort_keys=True),
        )
        snap = stack.pop()
        try:
            new_cfg = json.loads(snap)
        except Exception:  # noqa: BLE001
            return False
        if not isinstance(new_cfg, dict):
            return False
        self._sanitize_cfg(new_cfg)
        self.cfg = new_cfg
        lk = getattr(self.engine, "_lk", None)
        if lk is not None:
            lk.acquire()
        try:
            self.engine.fixtures = self._fixtures()
            for f in self.engine.fixtures:
                if f.name not in self.engine.states:
                    self.engine.states[f.name] = FixtureState()
            for name in list(self.engine.states.keys()):
                if self.engine.fixture_by_name(name) is None:
                    self.engine.states.pop(name, None)
            self.engine.sequences = self._load_sequences()
            self.engine.seq = None
            self.engine.seq_progress = 0.0
            self.engine._seq_beat_acc = 0.0
            self.engine._cue_fade = None
        finally:
            if lk is not None:
                lk.release()
        new_out = (
            json.dumps(self.cfg.get("artnet"), ensure_ascii=False, sort_keys=True),
            json.dumps(self.cfg.get("dmx"), ensure_ascii=False, sort_keys=True),
        )
        if new_out != old_out:
            try:
                self.reload_output()
            except Exception:  # noqa: BLE001
                pass
        self._write(backup=False)
        return True

    def _write(self, backup: bool = True) -> None:
        self._write_lock.acquire()
        try:
            if backup and self.path.exists():
                bak = self.path.with_suffix(self.path.suffix + ".bak")
                try:
                    bak.write_bytes(self.path.read_bytes())
                except OSError:
                    pass
            text = json.dumps(self.cfg, ensure_ascii=False, indent=2)
            # атомарно: сначала во временный файл, потом замена
            tmp = self.path.with_suffix(self.path.suffix + ".tmp")
            tmp.write_text(text, encoding="utf-8")
            os.replace(tmp, self.path)
            self.save_error = ""
            try:
                self._collect_warnings()
            except Exception:  # noqa: BLE001
                pass
        except Exception as exc:  # noqa: BLE001
            self.save_error = f"{type(exc).__name__}: {exc}"
        finally:
            self._write_lock.release()

    # -------------------------------------------------------------- события
    def handle(self, ev: ShowEvent) -> None:
        with self._lock:
            self.last_event = ev
            self.counts[ev.type] = self.counts.get(ev.type, 0) + 1
            self.engine.on_event(ev)

    # -------------------------------------------------------------- вывод
    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="dmx-output",
                                        daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        t = self._thread
        if t is not None and t is not threading.current_thread():
            try:
                t.join(timeout=2.0)
            except RuntimeError:
                pass
        # безопасный выход: гасим линию, чтобы не оставить последний кадр
        with self._io_lock:
            with self._lock:
                senders = dict(self._artnet_senders)
                sender = self.sender
            zeros = np.zeros(512, dtype=np.uint8)
            try:
                if senders:
                    for s in senders.values():
                        s.send(zeros)
                elif sender is not None:
                    sender.send(zeros)
            except Exception:  # noqa: BLE001
                pass
            for s in list(senders.values()) + ([sender] if sender is not None else []):
                try:
                    s.close()
                except Exception:  # noqa: BLE001
                    pass
            with self._lock:
                self._artnet_senders = {}
                self.sender = None

    def _run(self) -> None:
        begin_timer_resolution()
        try:
            self._run_loop()
        finally:
            end_timer_resolution()

    def _run_loop(self) -> None:
        try:
            fps = int((self.cfg.get("dmx") or {}).get("fps") or 30)
        except (TypeError, ValueError):
            fps = 30
        period = 1.0 / max(20, min(44, fps))
        next_t = time.perf_counter()
        while not self._stop.is_set():
            try:
                # сеть/COM — только под _io_lock; состояние шоу — под _lock.
                # UI (describe/handle) не ждёт serial-кадр 22 мс.
                with self._io_lock:
                    with self._lock:
                        self.engine.render()
                        universes = {u: arr.copy()
                                     for u, arr in self.engine.universes.items()}
                        simulate = bool(self.simulate)
                        sender = None if simulate else self.sender
                        senders = ({} if simulate
                                   else dict(self._artnet_senders))
                    send_attempted = False
                    ok = True
                    err_msg = ""
                    err_delta = 0
                    if senders:
                        send_attempted = True
                        for u, arr in universes.items():
                            s = senders.get(u)
                            if s is None:
                                continue
                            before = int(getattr(s, "errors", 0) or 0)
                            res = s.send(arr)
                            after = int(getattr(s, "errors", 0) or 0)
                            if after > before:
                                err_delta += after - before
                                err_msg = str(getattr(s, "last_error", "")
                                              or err_msg)
                            if res is False:
                                ok = False
                    elif sender is not None:
                        send_attempted = True
                        uni = universes.get(1)
                        if uni is None:
                            uni = np.zeros(512, dtype=np.uint8)
                        before = int(getattr(sender, "errors", 0) or 0)
                        res = sender.send(uni)
                        after = int(getattr(sender, "errors", 0) or 0)
                        if after > before:
                            err_delta += after - before
                            err_msg = str(getattr(sender, "last_error", "") or "")
                        if res is False:
                            ok = False
                    if send_attempted:
                        if err_delta or err_msg:
                            self.output_errors += max(1, err_delta)
                            if err_msg:
                                self.output_error = err_msg
                        if ok and not simulate:
                            self.last_frame_ts = time.time()
                    self.last_error = ""
            except Exception as exc:  # noqa: BLE001
                self.last_error = f"{type(exc).__name__}: {exc}"
                # не даём потоку умереть и «залипнуть» на последнем кадре
                try:
                    with self._lock:
                        for arr in self.engine.universes.values():
                            arr.fill(0)
                except Exception:  # noqa: BLE001
                    pass
            # точный ритм без накопления дрейфа
            next_t += period
            delay = next_t - time.perf_counter()
            if delay > 0:
                time.sleep(delay)
            else:
                next_t = time.perf_counter()

    def output_alive(self, limit: float = 1.0) -> bool:
        return (time.time() - getattr(self, "last_frame_ts", 0.0)) < limit

    def describe(self) -> dict:
        with self._lock:
            snap = self.engine.snapshot()
            counts = dict(self.counts)
            output_error = self.output_error
            output_errors = self.output_errors
            simulate = bool(self.simulate)
            warnings = list(self.warnings)
            recovered = bool(self.recovered)
        return {
            "artnet": {
                "enabled": self.backend == "artnet",
                "host": self.cfg["artnet"]["host"],
                "universe": self.cfg["artnet"]["universe"],
            },
            "dmx": {"backend": self.backend,
                    "port": self.cfg.get("dmx", {}).get("port", "")},
            "video": self.cfg["video"],
            "counts": counts,
            "output_error": output_error,
            "output_errors": output_errors,
            "simulate": simulate,
            "warnings": warnings,
            "recovered": recovered,
            **snap,
        }

    def lights(self) -> dict:
        with self._lock:
            return self.engine.snapshot()
