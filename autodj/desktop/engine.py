"""Аудио-движок в реальном времени: два дека, EQ, фильтр, кроссфейдер.

sounddevice отдаёт блоки по 1024 сэмпла (~23 мс). В колбэке только чтение
с интерполяцией, биквады и сложение — без выделения памяти на горячем пути.

EQ — RBJ-биквады в формате SOS, считаются на C через scipy.signal.sosfilt.
Перестройка коэффициентов идёт по флагу dirty, чтобы не менять их из UI-потока
прямо во время обработки.
"""

from __future__ import annotations

import math
import os
import queue
import subprocess
import threading
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import sosfilt

SR = 44100
BLOCK = 2048  # увеличен для USB-карт (Behringer и т.п.); было 1024
TARGET_RMS = 0.09
LIMIT_CEILING = 0.89  # ≈ −1 dB (true-peak цель внешнего аудита)
_DEBUG = bool(os.environ.get("AUTODJ_DEBUG"))


def _name_sig(name) -> str:
    s = str(name or "").lower().strip()
    if "(" in s:
        s = s[s.find("(") + 1:]
        if ")" in s:
            s = s[:s.rfind(")")]
    return " ".join(s.replace("2.8.40", " ").split())


def pick_output_device(preferred=None,
                       preferred_name: str = "") -> tuple[int | None, int]:
    """Лучший выход: WASAPI → WDM-KS → DirectSound → MME.

    По имени находим устройство заново: индексы меняются, когда появляется
    HDMI/USB/BT, и сохранённый номер может указать на чужой выход.
    """
    import sounddevice as sd

    try:
        devs = list(sd.query_devices())
        apis = list(sd.query_hostapis())
    except Exception:
        return preferred, SR

    if preferred is not None:
        # сначала пробуем найти по имени: индексы устройств «плывут»
        want_name = _name_sig(preferred_name)
        if want_name:
            matches = [i for i, d in enumerate(devs)
                       if want_name in _name_sig(d.get("name"))
                       or _name_sig(d.get("name")) in want_name]
            if matches:
                ranks_local = {"wasapi": 0, "wdm-ks": 1, "wdm/ks": 1,
                               "directsound": 2, "mme": 3}

                def _rank(i: int) -> int:
                    host = str(apis[devs[i]["hostapi"]]["name"]).lower()
                    for key, val in ranks_local.items():
                        if key in host:
                            return val
                    return 4

                best = min(matches, key=_rank)
                d = devs[best]
                sr = int(round(float(d.get("default_samplerate") or SR)))
                return int(best), max(8000, sr)
        try:
            d = devs[int(preferred)]
            sr = int(round(float(d.get("default_samplerate") or SR)))
            return int(preferred), max(8000, sr)
        except (IndexError, TypeError, ValueError):
            return preferred, SR

    outs = [i for i, d in enumerate(devs)
            if int(d.get("max_output_channels") or 0) >= 2]
    if not outs:
        return None, SR

    try:
        default = sd.query_devices(kind="output")
        want = _name_sig(default.get("name"))
        default_name = str(default.get("name") or "")
    except Exception:
        want, default_name = "", ""

    ranks = {"wasapi": 0, "wdm-ks": 1, "wdm/ks": 1,
             "directsound": 2, "mme": 3}

    def api_rank(i: int) -> int:
        host = str(apis[devs[i]["hostapi"]]["name"]).lower()
        for key, val in ranks.items():
            if key in host:
                return val
        return 4

    def same_name(i: int) -> bool:
        if not want:
            return False
        s = _name_sig(devs[i].get("name"))
        return bool(s) and (want in s or s in want)

    if want:
        matched = [i for i in outs if same_name(i)]
        if not matched:
            # не угадываем чужое устройство — лучше оставить системное
            return None, SR
        outs = matched
    else:
        bad = ("cable", "vb-audio", "nvidia", "tv", "spdif",
               "primary", "переназнач", "virtual")
        clean = [i for i in outs
                 if not any(b in str(devs[i].get("name") or "").lower()
                            for b in bad)]
        if clean:
            outs = clean

    # качество хост-API, потом ровно 2 канала, потом меньший индекс
    best = min(outs, key=lambda i: (
        api_rank(i),
        0 if int(devs[i].get("max_output_channels") or 0) == 2 else 1,
        i,
    ))
    d = devs[best]
    sr = int(round(float(d.get("default_samplerate") or SR)))
    return int(best), max(8000, sr)


def output_description(device, sr: int) -> str:
    import sounddevice as sd

    try:
        d = (sd.query_devices(int(device)) if device is not None
             else sd.query_devices(kind="output"))
        host = str(sd.query_hostapis(d["hostapi"])["name"])
        name = str(d.get("name") or "")
        return f"{host} · {name} · {int(sr)} Гц"
    except Exception:
        return f"{int(sr)} Гц"


# ---------------------------------------------------------------- биквады


def _sos(b, a) -> np.ndarray:
    b = np.asarray(b, dtype=np.float64)
    a = np.asarray(a, dtype=np.float64)
    a0 = a[0] if abs(a[0]) > 1e-12 else 1.0
    # scipy требует, чтобы a0 был ровно 1
    return np.array(
        [[b[0] / a0, b[1] / a0, b[2] / a0, 1.0, a[1] / a0, a[2] / a0]],
        dtype=np.float64,
    )


def _low_shelf(fc: float, gain_db: float, sr: int) -> np.ndarray:
    if abs(gain_db) < 0.01:
        return _sos([1, 0, 0], [1, 0, 0])
    A = 10 ** (gain_db / 40.0)
    w0 = 2 * math.pi * fc / sr
    cw, sw = math.cos(w0), math.sin(w0)
    alpha = sw / 2 * math.sqrt((A + 1 / A) * (1 / 1 - 1) + 2)
    b0 = A * ((A + 1) - (A - 1) * cw + 2 * math.sqrt(A) * alpha)
    b1 = 2 * A * ((A - 1) - (A + 1) * cw)
    b2 = A * ((A + 1) - (A - 1) * cw - 2 * math.sqrt(A) * alpha)
    a0 = (A + 1) + (A - 1) * cw + 2 * math.sqrt(A) * alpha
    a1 = -2 * ((A - 1) + (A + 1) * cw)
    a2 = (A + 1) + (A - 1) * cw - 2 * math.sqrt(A) * alpha
    return _sos([b0, b1, b2], [a0, a1, a2])


def _high_shelf(fc: float, gain_db: float, sr: int) -> np.ndarray:
    if abs(gain_db) < 0.01:
        return _sos([1, 0, 0], [1, 0, 0])
    A = 10 ** (gain_db / 40.0)
    w0 = 2 * math.pi * fc / sr
    cw, sw = math.cos(w0), math.sin(w0)
    alpha = sw / 2 * math.sqrt((A + 1 / A) * (1 / 1 - 1) + 2)
    b0 = A * ((A + 1) + (A - 1) * cw + 2 * math.sqrt(A) * alpha)
    b1 = -2 * A * ((A - 1) + (A + 1) * cw)
    b2 = A * ((A + 1) + (A - 1) * cw - 2 * math.sqrt(A) * alpha)
    a0 = (A + 1) - (A - 1) * cw + 2 * math.sqrt(A) * alpha
    a1 = 2 * ((A - 1) - (A + 1) * cw)
    a2 = (A + 1) - (A - 1) * cw - 2 * math.sqrt(A) * alpha
    return _sos([b0, b1, b2], [a0, a1, a2])


def _peaking(fc: float, gain_db: float, q: float, sr: int) -> np.ndarray:
    if abs(gain_db) < 0.01:
        return _sos([1, 0, 0], [1, 0, 0])
    A = 10 ** (gain_db / 40.0)
    w0 = 2 * math.pi * fc / sr
    cw, sw = math.cos(w0), math.sin(w0)
    alpha = sw / (2 * q)
    return _sos(
        [1 + alpha * A, -2 * cw, 1 - alpha * A],
        [1 + alpha / A, -2 * cw, 1 - alpha / A],
    )


def _lowpass(fc: float, q: float, sr: int) -> np.ndarray:
    fc = max(40.0, min(fc, sr / 2 - 100))
    w0 = 2 * math.pi * fc / sr
    cw, sw = math.cos(w0), math.sin(w0)
    alpha = sw / (2 * q)
    return _sos(
        [(1 - cw) / 2, 1 - cw, (1 - cw) / 2],
        [1 + alpha, -2 * cw, 1 - alpha],
    )


def _resample(y: np.ndarray, sr_from: int, sr_to: int) -> np.ndarray:
    try:
        import soxr

        # soxr ждёт (frames, channels), а не (channels, frames)
        out = soxr.resample(np.ascontiguousarray(y), sr_from, sr_to,
                            quality="VHQ")
        return np.ascontiguousarray(out, dtype=np.float32)
    except ImportError:
        from math import gcd

        from scipy.signal import resample_poly

        g = gcd(int(sr_from), int(sr_to))
        return resample_poly(y, sr_to // g, sr_from // g, axis=0).astype(np.float32)


def _normalize(y: np.ndarray, target: float = TARGET_RMS) -> np.ndarray:
    mono = y.mean(axis=1)
    hop = 2048
    n = mono.size // hop
    if n < 4:
        return y
    rms = np.sqrt(np.mean(mono[: n * hop].reshape(n, hop) ** 2, axis=1))
    ref = float(np.percentile(rms, 90))
    if ref < 1e-6:
        return y
    y = (y * (target / ref)).astype(np.float32)
    peak = float(np.max(np.abs(y)))
    if peak > 0.98:
        y *= 0.98 / peak
    return y


def _finish_audio(y: np.ndarray, sr: int, name: str = "") -> np.ndarray:
    """Санитизация + ресемплинг + проверка длины/обрезанности."""
    from ..audio import ensure_not_truncated

    if y.ndim == 1:
        y = np.stack([y, y], axis=1)
    if y.shape[1] == 1:
        y = np.repeat(y, 2, axis=1)
    elif y.shape[1] > 2:
        y = y[:, :2]
    if y.shape[0] < sr // 2:
        raise RuntimeError(f"файл слишком короткий: {name}")
    return np.ascontiguousarray(y, dtype=np.float32)


def _decode_ffmpeg_stereo(path, sr: int) -> np.ndarray:
    from ..audio import _ffmpeg_exe

    exe = _ffmpeg_exe()
    if not exe:
        raise RuntimeError(f"не читается {Path(path).name}, и ffmpeg не найден")
    try:
        proc = subprocess.run(
            [exe, "-nostdin", "-v", "error", "-err_detect", "ignore_err",
             "-i", str(path), "-f", "f32le", "-ac", "2", "-ar", str(sr), "-"],
            capture_output=True, timeout=180,
        )
    except subprocess.TimeoutExpired as e:
        raise RuntimeError(f"не читается {Path(path).name}: таймаут декодирования") from e
    if proc.returncode != 0 or len(proc.stdout) < 4096:
        raise RuntimeError(f"не читается {Path(path).name}")
    y = np.frombuffer(proc.stdout, dtype="<f4")
    if y.size % 2:
        y = y[:-1]
    return y.reshape(-1, 2)


def load_audio(path: str, sr: int = SR) -> np.ndarray:
    """Декодирует трек в стерео float32; битые mp3 читает через ffmpeg."""
    from ..audio import ensure_not_truncated, expected_duration
    from ..paths import to_abs

    path_p = str(to_abs(path))
    y = None
    file_sr = sr
    try:
        y, file_sr = sf.read(str(path_p), dtype="float32", always_2d=True)
    except Exception:  # noqa: BLE001
        y = None
    if y is not None:
        # soundfile иногда молча обрывается на битом mp3/NaN — сверяем длину
        # с контейнером и в этом случае читаем через ffmpeg
        exp = expected_duration(path_p)
        if exp and exp > 1.0 and y.shape[0] / float(file_sr) < exp * 0.97 - 0.5:
            y = None
        elif y.size and not np.all(np.isfinite(y)):
            y = None
    if y is None or y.shape[0] == 0:
        y, file_sr = _decode_ffmpeg_stereo(path_p, sr), sr

    if y.ndim == 1:
        y = np.stack([y, y], axis=1)
    if y.shape[1] == 1:
        y = np.repeat(y, 2, axis=1)
    elif y.shape[1] > 2:
        y = y[:, :2]
    if not np.all(np.isfinite(y)):
        y = np.nan_to_num(y, nan=0.0, posinf=1.0, neginf=-1.0)
    if file_sr != sr:
        y = _resample(y, file_sr, sr)
        if not np.all(np.isfinite(y)):
            y = np.nan_to_num(y, nan=0.0, posinf=1.0, neginf=-1.0)
    if y.shape[0] < sr // 2:
        raise RuntimeError(f"файл слишком короткий: {Path(path_p).name}")
    try:
        ensure_not_truncated(path_p, y.shape[0] / float(sr))
    except RuntimeError as e:
        raise RuntimeError(f"{Path(path_p).name}: {e}") from e
    except Exception:  # noqa: BLE001
        pass
    return np.ascontiguousarray(_normalize(y), dtype=np.float32)


# ---------------------------------------------------------------- дек


def _locked(fn):
    import functools

    @functools.wraps(fn)
    def wrap(self, *a, **k):
        with self._lock:
            return fn(self, *a, **k)
    return wrap


class Deck:
    def __init__(self, sr: int = SR):
        self.sr = sr
        self._lock = threading.RLock()
        self._data: tuple = (None, 0)
        self.buf: np.ndarray | None = None
        self.n = 0
        self.pos = 0.0
        self.rate = 1.0
        self.playing = False
        self.gain = 1.0
        self.auto_gain = 1.0
        self.norm_gain = 1.0
        self.channel = 1.0
        self.loop = None
        self.gate = None
        self.keylock = True
        self._st_tail = None
        self._st_pos = 0.0
        self._st_out = np.zeros((0, 2), dtype=np.float32)
        self._st_rate = 1.0
        self._st_on = False
        self._st_win = np.hanning(2048).astype(np.float32)[:, None]
        self.eq = [0.0, 0.0, 0.0]
        self.filter = 0.0
        self.meta: dict | None = None
        self.dirty = True
        self._sos: np.ndarray | None = None
        self._zi: np.ndarray | None = None
        self._eq_smooth = [0.0, 0.0, 0.0]
        self._filter_smooth = 0.0
        self._ctrl = 0
        self.pending: dict | None = None
        self.fade_in = 0
        self._fade_total = 0
        self._stop_rem = 0
        self._stop_len = 1
        self.echo_mix = 0.0
        self.echo_fb = 0.45
        self._hist: np.ndarray | None = None
        # стемы (вокал/инструментал) для vocal-safe переходов
        self.st_voc: np.ndarray | None = None
        self.st_inst: np.ndarray | None = None
        self.st_on = False
        self.st_v = 1.0
        self.st_i = 1.0

    # буфер и длина меняются одним кортежем — аудио-поток не увидит
    # «новый буфер со старой длиной»
    @property
    def buf(self):
        return self._data[0]

    @buf.setter
    def buf(self, y) -> None:
        self._data = (y, 0 if y is None else int(y.shape[0]))

    @property
    def n(self) -> int:
        return self._data[1]

    @n.setter
    def n(self, v) -> None:
        self._data = (self._data[0], int(v))

    @_locked
    def set_stems(self, voc: np.ndarray | None,
                  inst: np.ndarray | None) -> None:
        """Включает стем-режим: выход = вокал*st_v + инструментал*st_i."""
        def _clean(a, sr):
            if a is None:
                return None
            arr = np.asarray(a, dtype=np.float32)
            if arr.ndim == 1:
                arr = np.stack([arr, arr], axis=1)
            if arr.shape[1] == 1:
                arr = np.repeat(arr, 2, axis=1)
            elif arr.shape[1] > 2:
                arr = arr[:, :2]
            arr = np.nan_to_num(arr, nan=0.0, posinf=1.0, neginf=-1.0)
            return np.ascontiguousarray(arr, dtype=np.float32)

        v = _clean(voc, self.sr)
        i = _clean(inst, self.sr)
        if v is None or i is None or v.shape[0] == 0 or i.shape[0] == 0:
            self.reset_stems()
            return
        n = min(v.shape[0], i.shape[0])
        # несоответствие длины/каналов ломает рендер (DC/NaN) — лучше без стемов
        if self.buf is not None:
            bn = int(self.buf.shape[0])
            if abs(n - bn) > int(0.5 * self.sr):
                self.reset_stems()
                return
        v = v[:n]
        i = i[:n]
        # приводим сумму стемов к громкости исходного буфера: иначе дека
        # звучит громче/тише и упирается в лимитер
        if self.buf is not None:
            m = min(n, int(self.buf.shape[0]))
            ref = float(np.sqrt(np.mean(self.buf[:m] ** 2)) + 1e-9)
            cur = float(np.sqrt(np.mean((v[:m] + i[:m]) ** 2)) + 1e-9)
            k = max(0.05, min(20.0, ref / cur))
            v = v * k
            i = i * k
        self.st_voc = v
        self.st_inst = i
        self.st_on = True
        self.st_v = 1.0
        self.st_i = 1.0

    @_locked
    def reset_stems(self) -> None:
        self.st_voc = self.st_inst = None
        self.st_on = False
        self.st_v = self.st_i = 1.0

    @_locked
    def reset_fx(self) -> None:
        """Сбросить переходные эффекты деки (фильтр/EQ/эхо) перед новым треком."""
        self.eq = [0.0, 0.0, 0.0]
        self.filter = 0.0
        self._eq_smooth = [0.0, 0.0, 0.0]
        self._filter_smooth = 0.0
        self.echo_mix = 0.0
        self.echo_fb = 0.45
        self._zi = None
        self.dirty = True

    def _filter_hz(self) -> float:
        return 20000.0 * (120.0 / 20000.0) ** self.filter

    def _rebuild(self) -> None:
        sr = self.sr
        sos = np.vstack([
            _low_shelf(220.0, self._eq_smooth[0], sr),
            _peaking(1100.0, self._eq_smooth[1], 0.8, sr),
            _high_shelf(4800.0, self._eq_smooth[2], sr),
            _lowpass(20000.0 * (120.0 / 20000.0) ** self._filter_smooth,
                     0.7, sr),
        ])
        self._sos = sos
        if self._zi is None or self._zi.shape[0] != sos.shape[0]:
            self._zi = np.zeros((sos.shape[0], 2, 2))

    def _smooth_params(self) -> None:
        changed = False
        a = 0.30
        for i in range(3):
            d = self.eq[i] - self._eq_smooth[i]
            if abs(d) > 1e-3:
                self._eq_smooth[i] += d * a
                if abs(self.eq[i] - self._eq_smooth[i]) < 0.02:
                    self._eq_smooth[i] = self.eq[i]
                changed = True
        d = self.filter - self._filter_smooth
        if abs(d) > 1e-4:
            self._filter_smooth += d * a
            if abs(self.filter - self._filter_smooth) < 0.002:
                self._filter_smooth = self.filter
            changed = True
        if changed:
            self.dirty = True

    def _st_reset(self) -> None:
        self._st_tail = None
        self._st_pos = float(self.pos)
        self._st_out = np.zeros((0, 2), dtype=np.float32)
        self._st_rate = float(self.rate)

    def _keylock_on(self) -> bool:
        # keylock работает и в лупах (roll не должен менять тон);
        # в стем-режиме отключаем: WSOLA по сумме стемов даёт артефакты
        return (self.keylock and abs(self.rate - 1.0) > 1e-4
                and self.buf is not None and not self.st_on and (
                    self.loop is None
                    or (self.loop[1] - self.loop[0]) >= 2048))

    def _st_frame(self):
        """Один кадр WSOLA: 1024 выходных сэмпла без смены тона."""
        buf, n = self._data
        hs = 1024
        size = 2048
        search = 192
        loop = self.loop if (self.loop and self.loop[1] - self.loop[0] >= size) \
            else None
        start = int(round(self._st_pos))
        if loop is not None:
            ls, le = loop
            start = int(ls + (start - ls) % (le - ls))
        if buf is None or start + size >= n:
            return None
        if self._st_tail is None:
            self._st_tail = np.zeros((hs, 2), dtype=np.float32)
            self._st_pos = float(start)

        lo = max(0, start - search)
        hi = min(n - size, start + search)
        if loop is not None:
            ls, le = loop
            lo = max(lo, int(ls))
            hi = min(hi, int(le) - size)
            if hi < lo:
                hi = lo
        if hi <= lo:
            chosen = max(0, min(start, n - size))
        else:
            region = buf[lo:hi + hs].mean(axis=1)
            from numpy.lib.stride_tricks import sliding_window_view
            if region.shape[0] < hs:
                chosen = start
            else:
                wins = sliding_window_view(region, hs)[::2]
                prev = self._st_tail.mean(axis=1)
                norm = np.linalg.norm(prev) + 1e-6
                scores = wins @ prev / (
                    np.linalg.norm(wins, axis=1) + 1e-6) / norm
                chosen = lo + int(np.argmax(scores)) * 2
        chosen = max(0, min(chosen, n - size))
        seg = buf[chosen:chosen + size] * self._st_win
        out = seg[:hs] + self._st_tail
        self._st_tail = seg[hs:]
        self._st_pos += hs * self.rate
        if loop is not None:
            ls, le = loop
            self._st_pos = float(ls + (self._st_pos - ls) % (le - ls))
        return out

    def _st_stretch(self, frames: int):
        dr = abs(self._st_rate - self.rate)
        if dr > 1e-4:
            if dr > 0.05:
                # сильный скачок (sync/смена трека) — сброс допустим
                self._st_reset()
            else:
                # подталкивание/подстройка темпа: без сброса, иначе щелчки
                self._st_rate = float(self.rate)
        while self._st_out.shape[0] < frames:
            blk = self._st_frame()
            if blk is None:
                break
            self._st_out = np.concatenate([self._st_out, blk], axis=0)
        if self._st_out.shape[0] == 0:
            return None
        out = self._st_out[:frames]
        self._st_out = self._st_out[frames:]
        if out.shape[0] < frames:
            # конец буфера в keylock-режиме: мягкий fade-out вместо
            # ступеньки в нули (щелчок на конце трека)
            avail = out.shape[0]
            nf = min(int(0.012 * self.sr), avail)
            if nf > 1:
                out = out.copy()
                out[-nf:] *= np.linspace(1.0, 0.0, nf,
                                         dtype=np.float32)[:, None]
            pad = np.zeros((frames - avail, 2), dtype=np.float32)
            out = np.concatenate([out, pad], axis=0)
        return out

    @_locked
    def render(self, frames: int) -> np.ndarray | None:
        buf, n = self._data
        if not self.playing or buf is None or n < 2:
            return None
        start_pos = self.pos

        if self._keylock_on():
            if not self._st_on:
                self._st_reset()
                self._st_on = True
            out = self._st_stretch(frames)
            if out is None:
                self.playing = False
                return None
            self.pos = self._st_pos - self._st_out.shape[0] * self.rate
            if self.loop and self.loop[1] > self.loop[0] + 8:
                ls, le = self.loop
                self.pos = ls + (self.pos - ls) % (le - ls)
            self.pos = max(0.0, min(self.pos, n - 1.0))
            if self.loop is None and self._st_pos >= n - 2:
                self.playing = False
        else:
            if self._st_on:
                self._st_on = False
                self._st_tail = None
                self._st_out = np.zeros((0, 2), dtype=np.float32)
            start = self.pos
            idx = start + np.arange(frames, dtype=np.float64) * self.rate
            if self.loop:
                ls, le = self.loop
                if le > ls + 8:
                    idx = ls + np.mod(idx - ls, le - ls)
            if idx[0] >= n - 1:
                self.playing = False
                return None
            idx = np.minimum(idx, n - 1.001)
            i0 = idx.astype(np.int64)
            frac = (idx - i0).astype(np.float32)[:, None]
            m_st = 0
            if self.st_on and self.st_voc is not None and self.st_inst is not None:
                m_st = min(n, self.st_voc.shape[0], self.st_inst.shape[0])
            if m_st >= 2 and int(i0[-1]) < m_st - 1:
                v = self.st_voc
                ins = self.st_inst
                m = m_st
                out = ((v[i0] * (1.0 - frac) + v[i0 + 1] * frac) * self.st_v
                       + (ins[i0] * (1.0 - frac) + ins[i0 + 1] * frac)
                       * self.st_i)
            else:
                out = buf[i0] * (1.0 - frac) + buf[i0 + 1] * frac
            # мягкий fade-out в самом конце буфера: не удерживаем последний
            # сэмпл (DC) и не даём ступеньку в тишину
            if not self.loop:
                dist = (n - 1.0) - idx
                nf = max(1.0, float(int(0.012 * self.sr)))
                env = np.clip(dist / nf, 0.0, 1.0).astype(np.float32)
                out = out * env[:, None]
            self.pos = float(idx[-1] + self.rate)
            if self.loop:
                ls, le = self.loop
                if le > ls + 8 and self.pos >= le:
                    self.pos = ls + (self.pos - ls) % (le - ls)
            if self.pos >= n - 1:
                self.playing = False

        # мягкая склейка лупа: короткий фейд на стыке, иначе щелчок
        if self.loop and out.shape[0] > 0:
            ls, le = self.loop
            length = le - ls
            if length > 16:
                fade = min(int(0.004 * self.sr), int(length / 4))
                if fade >= 4:
                    ph = (start_pos + (np.arange(out.shape[0]) + 0.5)
                          * self.rate - ls) % length
                    env = np.minimum(1.0, ph / fade)
                    env = np.minimum(env, (length - ph) / fade)
                    out *= np.clip(env, 0.0, 1.0).astype(np.float32)[:, None]

        self._ctrl += 1
        if self._ctrl % 2 == 0:
            self._smooth_params()
        if self.dirty:
            self._rebuild()
            self.dirty = False

        if self._sos is not None and self._zi is not None:
            out, self._zi = sosfilt(self._sos, out, axis=0, zi=self._zi)

        if self._hist is not None and self._hist.shape[0] > 0:
            d = self._hist.shape[0]
            n_out = out.shape[0]
            if n_out <= d:
                delayed = self._hist[:n_out].copy()
                if self.echo_mix > 0:
                    self._hist = np.concatenate(
                        [self._hist[n_out:],
                         out + delayed * self.echo_fb], axis=0)
                    out = out + delayed * self.echo_mix
                else:
                    self._hist = np.concatenate(
                        [self._hist[n_out:], out], axis=0)
            else:
                # блок длиннее линии задержки (редко): повторяем историю
                reps = int(np.ceil(n_out / max(1, d)))
                full = np.tile(self._hist, (reps + 1, 1))
                delayed = full[:n_out]
                if self.echo_mix > 0:
                    out = out + delayed * self.echo_mix
                self._hist = (out + delayed * self.echo_fb)[-d:]

        # рубка (гейт) на хвосте уходящего
        if self.gate is not None:
            g0, g1, period = self.gate
            # фаза считается по началу блока, а не после сдвига pos
            t0 = (self.pos - out.shape[0] * self.rate) / self.sr
            t = t0 + np.arange(out.shape[0]) * self.rate / self.sr
            # фаза сдвинута так, чтобы в точке перехода гейт был ОТКРЫТ,
            # иначе последние 50–100 мс уходящего трека — тишина
            phase = np.mod((t - g0) / max(1e-3, period) + 0.25, 1.0)
            mask = 0.05 + 0.95 * np.clip(np.sin(2 * np.pi * phase) * 10.0,
                                         0.0, 1.0)
            out *= mask.astype(np.float32)[:, None]
            if t0 > g1:
                self.gate = None

        # после перемотки — короткий фейд, чтобы не щёлкало; огибающая
        # идёт НЕПРЕРЫВНО через блоки (раньше linspace(0..1) на каждый
        # 256-сэмпловый блок давал щелчки на границах блоков)
        if self.fade_in > 0:
            nf = min(out.shape[0], int(self.fade_in))
            if nf > 0:
                total = int(getattr(self, "_fade_total", 0) or 0)
                if self.fade_in > total:
                    total = int(self.fade_in)
                self._fade_total = total
                start_lvl = 1.0 - float(self.fade_in) / float(max(1, total))
                idx = np.arange(nf, dtype=np.float32) + 1.0
                env = start_lvl + idx / float(max(1, total))
                out[:nf] *= env[:, None]
                self.fade_in -= nf
                if self.fade_in <= 0:
                    self.fade_in = 0
                    self._fade_total = 0
        if self._stop_rem > 0:
            nf = min(out.shape[0], int(self._stop_rem))
            if nf > 0:
                idx = np.arange(nf, dtype=np.float32)
                env = ((float(self._stop_rem) - idx)
                       / float(max(1, self._stop_len)))
                out[:nf] *= np.clip(env, 0.0, 1.0).astype(np.float32)[:, None]
                self._stop_rem -= nf
            if self._stop_rem <= 0:
                self._stop_rem = 0
                # остаток блока после конца затухания — тишина, а не
                # воспроизведение на полной громкости (был щелчок/всплеск)
                if 0 <= nf < out.shape[0]:
                    out[nf:] = 0.0
                self.playing = False

        return (out * self.gain * self.auto_gain * self.norm_gain).astype(np.float32)

    def load(self, path: str, meta: dict | None = None, sr: int | None = None) -> None:
        sr = sr or self.sr
        self.set_buffer(load_audio(path, sr), meta=meta)

    @_locked
    def set_buffer(self, y: np.ndarray, meta: dict | None = None) -> None:
        """Применяет уже готовый буфер (в т.ч. загруженный в фоне)."""
        arr = np.asarray(y, dtype=np.float32)
        if arr.ndim == 1:
            arr = np.stack([arr, arr], axis=1)
        if arr.shape[1] == 1:
            arr = np.repeat(arr, 2, axis=1)
        elif arr.shape[1] > 2:
            arr = arr[:, :2]
        if not np.all(np.isfinite(arr)):
            arr = np.nan_to_num(arr, nan=0.0, posinf=1.0, neginf=-1.0)
        self.buf = np.ascontiguousarray(arr, dtype=np.float32)
        self.n = self.buf.shape[0]
        self.pos = 0.0
        self.playing = False
        self.rate = 1.0
        self.auto_gain = 1.0
        self.meta = meta
        self._zi = None
        self.dirty = True
        self.pending = None
        self.fade_in = 0
        self._fade_total = 0
        self._stop_rem = 0
        self.loop = None
        self.gate = None
        self.reset_stems()
        self._st_on = False
        self._st_reset()
        self.reset_fx()
        rms = float(np.sqrt(np.mean(self.buf ** 2))) + 1e-12
        peak = float(np.max(np.abs(self.buf))) + 1e-12
        # громкость выравниваем по RMS, но не в ущерб запасу до клиппинга;
        # почти тишину/шум не разгоняем до громкого шипения (cap 50x).
        if rms < 1e-5 or peak < 1e-4:
            self.norm_gain = 1.0
        else:
            self.norm_gain = float(max(0.1, min(0.14 / rms, 0.9 / peak, 50.0)))
        bpm = float((meta or {}).get("bpm") or 120.0)
        delay = max(0.05, 60.0 / bpm / 2.0)
        self._hist = np.zeros((int(delay * self.sr), 2), dtype=np.float32)

    @_locked
    def fade_stop(self, seconds: float = 0.015) -> None:
        """Короткий fade-out при паузе вместо ступеньки/щелчка."""
        if not self.playing:
            return
        n = max(2, int(float(seconds) * self.sr))
        self._stop_rem = n
        self._stop_len = n

    def seconds(self) -> float:
        return self.pos / self.sr

    def duration(self) -> float:
        return self.n / self.sr

    @_locked
    def seek(self, t: float) -> None:
        """t — в секундах."""
        t = max(0.0, min(t, self.duration() - 0.02))
        self.pos = t * self.sr
        self.reset_fx()
        self._st_reset()
        self._st_on = False
        if self._hist is not None:
            self._hist[:] = 0.0    # не тащим эхо из прошлого места
        self.fade_in = int(0.02 * self.sr)
        self._stop_rem = 0
        self.loop = None
        self.gate = None


# ---------------------------------------------------------------- микшер


class Sampler:
    """Пэды для вставок и фанфар: несколько голосов поверх микса."""

    def __init__(self, sr: int = SR, voices: int = 4):
        self.sr = sr
        self.voices: list[dict | None] = [None] * voices
        self._next = 0

    def load(self, path: str) -> np.ndarray:
        return load_audio(path, self.sr)

    def trigger(self, buf: np.ndarray | None) -> None:
        if buf is None or buf.shape[0] == 0:
            return
        idx = None
        for i, v in enumerate(self.voices):
            if v is None:
                idx = i
                break
        if idx is None:
            idx = self._next % len(self.voices)
            self._next += 1
        # пады тише микса и с короткими фейдами, чтобы не щёлкали
        seg = np.array(buf, dtype=np.float32, copy=True) * 0.22
        fade = min(int(0.006 * self.sr), max(1, seg.shape[0] // 4))
        if fade > 1:
            ramp = np.linspace(0.0, 1.0, fade, dtype=np.float32)[:, None]
            seg[:fade] *= ramp
            seg[-fade:] *= ramp[::-1]
        self.voices[idx] = {"buf": seg, "pos": 0}

    def render(self, frames: int) -> np.ndarray | None:
        if not any(v is not None for v in self.voices):
            return None
        out = np.zeros((frames, 2), dtype=np.float32)
        for i, v in enumerate(self.voices):
            if v is None:
                continue
            b = v["buf"]
            p = v["pos"]
            n = min(frames, b.shape[0] - p)
            if n > 0:
                out[:n] += b[p:p + n]
                v["pos"] += n
            if v["pos"] >= b.shape[0] - 1:
                self.voices[i] = None
        return out


class Mic:
    """Вход микрофона: SPSC-кольцо с выравниванием заполнения.

    Пишет только поток входа, читает только колбэк выхода — без локов.
    Если часы устройства уплыли, лишнее старое отбрасывается, недостающее
    добивается тишиной (без повторов и щелчков).
    """

    def __init__(self, sr: int = SR, blocksize: int = BLOCK):
        self.sr = sr
        self.blocksize = blocksize
        self.stream = None
        self.gain = 1.0
        self.duck = True
        self.level = 0.0
        self._ring = np.zeros((max(int(2 * self.sr), 8192), 2),
                              dtype=np.float32)
        self._w = 0          # всего записано
        self._r = 0          # всего прочитано
        self._target = max(2 * int(blocksize), int(0.02 * self.sr))
        self.underruns = 0
        self.overflows = 0

    def start(self, device=None) -> str | None:
        import sounddevice as sd

        try:
            self.stream = sd.InputStream(
                channels=1, samplerate=self.sr, blocksize=self.blocksize,
                dtype="float32", device=device, callback=self._cb,
            )
            self.stream.start()
            return None
        except Exception as e:  # noqa: BLE001
            self.stream = None
            return str(e)

    def close(self) -> None:
        if self.stream is not None:
            try:
                self.stream.stop()
                self.stream.close()
            except Exception:  # noqa: BLE001
                pass
            self.stream = None

    def _cb(self, indata, frames, time_info, status):  # noqa: ANN001
        if status:
            self.overflows += 1
        n = int(frames)
        if n <= 0:
            return
        x = indata[:, 0]
        size = self._ring.shape[0]
        idx = (self._w + np.arange(n)) % size
        self._ring[idx, 0] = x[:n]
        self._ring[idx, 1] = x[:n]
        self._w += n
        self.level = float(np.sqrt(np.mean(x[:n] ** 2)))

    def read(self, frames: int) -> np.ndarray:
        n = int(frames)
        size = self._ring.shape[0]
        avail = self._w - self._r
        if avail > self._target + n:
            # вход убежал — отбрасываем старый запас, а не копим задержку
            self._r += avail - (self._target + n)
            avail = self._target + n
        out = np.zeros((n, 2), dtype=np.float32)
        if avail <= 0:
            self.underruns += 1
            self.level *= 0.9
            return out
        m = min(n, avail)
        idx = (self._r + np.arange(m)) % size
        out[:m] = self._ring[idx]
        self._r += m
        if m < n:
            self.underruns += 1
        return out


class Recorder:
    """Запись сета в отдельном потоке — в колбэке только очередь."""

    def __init__(self, path, sr: int, channels: int = 2):
        import soundfile as sf

        self.path = str(path)
        self.file = sf.SoundFile(str(path), mode="w", samplerate=sr,
                                 channels=channels, subtype="PCM_16")
        self.q: queue.Queue = queue.Queue(maxsize=512)
        self.error = ""
        self.dropped = 0
        self.samples = 0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True,
                                        name="autodj-rec")
        self._thread.start()

    def write(self, block) -> None:
        if self.error:
            return
        try:
            self.q.put_nowait(block)
        except queue.Full:
            self.dropped += 1

    def _run(self) -> None:
        while True:
            try:
                blk = self.q.get(timeout=0.25)
            except queue.Empty:
                if self._stop.is_set():
                    break
                continue
            if blk is None:
                break
            try:
                self.file.write(blk)
                self.samples += int(blk.shape[0])
            except Exception as exc:  # noqa: BLE001
                self.error = f"{type(exc).__name__}: {exc}"
                break

    def close(self) -> None:
        self._stop.set()
        try:
            self.q.put_nowait(None)
        except queue.Full:
            pass
        try:
            self._thread.join(timeout=3.0)
        except Exception:  # noqa: BLE001
            pass
        # дописываем всё, что осталось в очереди
        while True:
            try:
                blk = self.q.get_nowait()
            except queue.Empty:
                break
            if blk is None:
                continue
            try:
                self.file.write(blk)
                self.samples += int(blk.shape[0])
            except Exception:  # noqa: BLE001
                break
        try:
            self.file.close()
        except Exception:  # noqa: BLE001
            pass


class Mixer:
    def __init__(self, sr: int = SR, blocksize: int = BLOCK):
        self.sr = sr
        # Python-движку нужен запас: 512 сэмплов часто даёт underrun
        self.blocksize = max(1024, int(blocksize))
        self.A = Deck(sr)
        self.B = Deck(sr)
        self.sampler = Sampler(sr)
        self.mic = Mic(sr, blocksize)
        self.xruns = 0
        self._duck = 1.0
        self.xfade = 0.5
        self.master = 0.9
        self.stream = None
        self.error: str | None = None
        self.exclusive = False
        self.samples = 0
        self._fades: list[dict] = []
        self._filter_ramps: list[dict] = []
        self._rec = None
        self._rec_path: str | None = None
        self.peak = 0.0
        self.clip = 0
        self.limiter_hits = 0
        self.clip_until = 0
        self._la_buf: np.ndarray | None = None
        self._la_len = max(1, int(0.005 * self.sr))
        self.pre_peak = 0.0
        self._lim = 1.0
        self._lim_prev = 1.0
        self.lock = threading.RLock()
        self._lock = self.lock
        self._duck_hold = 0
        self._ramps: list[dict] = []
        self._stems: list[dict] = []
        self._rates: list[dict] = []
        self._snaps: list[dict] = []
        self._loops: list[dict] = []
        self._gates: list[dict] = []
        self.preview: dict | None = None

    def start_record(self, path) -> None:
        self.stop_record()
        self._rec = Recorder(path, self.sr, channels=2)
        self._rec_path = str(path)

    def stop_record(self) -> None:
        rec = self._rec
        self._rec = None
        if rec is not None:
            try:
                rec.close()
            except Exception:  # noqa: BLE001
                pass

    def preview_start(self, buf: np.ndarray, start: float = 0.0,
                      seconds: float = 8.0) -> None:
        """Прослушка без загрузки в деку: короткий кусок поверх микса."""
        if buf is None or buf.size == 0:
            return
        sr = self.sr
        p0 = int(max(0.0, float(start)) * sr)
        n = int(max(0.4, float(seconds)) * sr)
        seg = np.array(buf[p0:p0 + n], dtype=np.float32, copy=True)
        if seg.size == 0:
            return
        fade = min(int(0.025 * sr), max(1, seg.shape[0] // 3))
        if fade > 1:
            ramp = np.linspace(0.0, 1.0, fade, dtype=np.float32)[:, None]
            seg[:fade] *= ramp
            seg[-fade:] *= ramp[::-1]
        self.preview = {"buf": seg, "pos": 0}

    def preview_stop(self) -> None:
        self.preview = None

    @_locked
    def schedule_start(self, which: str, at_seconds: float,
                       pos_seconds: float, rate: float) -> None:
        deck = self.A if which == "A" else self.B
        deck.pending = {
            "at": int(at_seconds * self.sr),
            "pos": int(pos_seconds * self.sr),
            "rate": float(rate),
        }

    @_locked
    def schedule_fade(self, at_seconds: float, target: float,
                      seconds: float, replace: bool = True) -> None:
        # replace=True (старое поведение): новый фейд отменяет прежние.
        # Сегментные фейды архетипов передают replace=False для продолжения.
        if replace:
            self._fades.clear()
        self._fades.append({
            "at": int(at_seconds * self.sr),
            "dur": max(1, int(seconds * self.sr)),
            "from": None,
            "to": float(target),
        })

    @_locked
    def schedule_snap(self, at_seconds: float, value: float) -> None:
        """Мгновенно поставить кроссфейдер в значение в момент at."""
        self._snaps.append({
            "at": int(at_seconds * self.sr),
            "to": float(value),
        })

    def set_stems(self, which: str, voc, inst) -> None:
        deck = self.A if which == "A" else self.B
        deck.set_stems(voc, inst)

    def schedule_stem(self, which: str, at_seconds: float, seconds: float,
                      v0: float, v1: float, i0: float, i1: float) -> None:
        """Рэмп гейнов вокала/инструментала внутри деки."""
        self._stems.append({
            "which": which,
            "at": int(at_seconds * self.sr),
            "dur": max(1, int(seconds * self.sr)),
            "v0": float(v0), "v1": float(v1),
            "i0": float(i0), "i1": float(i1),
        })

    @_locked
    def schedule_auto_gain(self, which: str, at_seconds: float,
                           seconds: float, v0: float, v1: float) -> None:
        """Авто-трим громкости деки (не путать с ручным GAIN)."""
        self._ramps.append({
            "kind": "auto", "which": which,
            "at": int(at_seconds * self.sr),
            "dur": max(1, int(seconds * self.sr)),
            "v0": float(v0), "v1": float(v1),
        })

    @_locked
    def schedule_rate(self, which: str, at_seconds: float, seconds: float,
                      r0: float, r1: float) -> None:
        """Плавный возврат скорости деки (например, к 1.0 после перехода)."""
        self._rates.append({
            "which": which,
            "at": int(at_seconds * self.sr),
            "dur": max(1, int(seconds * self.sr)),
            "r0": float(r0), "r1": float(r1),
        })

    @_locked
    def cancel_deck(self, which: str) -> None:
        """Сбрасывает всё, что было запланировано для этой деки.

        Нужно при загрузке нового трека: иначе старые рэмпы скорости/EQ/стемов
        срабатывают уже на новом буфере — трек «перескакивает» и ускоряется.
        """
        self._ramps = [r for r in self._ramps if r.get("which") != which]
        self._stems = [r for r in self._stems if r.get("which") != which]
        self._rates = [r for r in self._rates if r.get("which") != which]
        self._loops = [e for e in self._loops if e.get("which") != which]
        self._gates = [g for g in self._gates if g.get("which") != which]
        self._filter_ramps = [r for r in self._filter_ramps
                              if r.get("which") != which]
        deck = self.A if which == "A" else self.B
        deck.loop = None
        deck.gate = None
        deck.pending = None
        deck.st_v = 1.0
        deck.st_i = 1.0
        deck.rate = 1.0
        deck.auto_gain = 1.0
        deck._st_on = False
        deck._st_reset()
        deck.reset_fx()

    @_locked
    def fade_active(self) -> bool:
        return bool(self._fades)

    def _clear_ramp_lists(self) -> None:
        self._filter_ramps.clear()
        self._ramps.clear()
        self._stems.clear()
        self._rates.clear()
        self._snaps.clear()
        self._loops.clear()
        self._gates.clear()
        for deck in (self.A, self.B):
            deck.loop = None
            deck.gate = None
            deck.pending = None

    @_locked
    def cancel_pending(self) -> bool:
        """Отменяет ещё не начавшийся переход (например, после перемотки)."""
        with self.lock:
            if self._fades and self.samples < self._fades[0]["at"]:
                self._fades.clear()
                self._clear_ramp_lists()
                for deck in (self.A, self.B):
                    deck.reset_fx()
                    deck._st_on = False
                    deck._st_reset()
                return True
            return False

    @_locked
    def cancel_fade(self) -> bool:
        """Отменяет запланированный ИЛИ уже идущий фейд/переход."""
        with self.lock:
            had = bool(self._fades)
            self._fades.clear()
            self._clear_ramp_lists()
            for deck in (self.A, self.B):
                deck.reset_fx()
                deck._st_on = False
                deck._st_reset()
            return had

    @_locked
    def reset_transport(self) -> None:
        """Полный сброс переходных планов/эффектов перед ручным стартом/стопом."""
        with self.lock:
            self._fades.clear()
            self._la_buf = None
            self._clear_ramp_lists()
            for deck in (self.A, self.B):
                deck.loop = None
                deck.gate = None
                deck.pending = None
                deck._st_on = False
                deck._st_reset()
                deck.reset_fx()

    @_locked
    def schedule_filter(self, which: str, at_seconds: float,
                        seconds: float, f0: float, f1: float) -> None:
        """Плавный свип фильтра у деки (для filter-перехода)."""
        self._filter_ramps.append({
            "which": which,
            "at": int(at_seconds * self.sr),
            "dur": max(1, int(seconds * self.sr)),
            "f0": float(f0),
            "f1": float(f1),
        })

    @_locked
    def schedule_eq(self, which: str, at_seconds: float, seconds: float,
                    band: int, v0: float, v1: float) -> None:
        self._ramps.append({
            "kind": "eq", "which": which, "band": int(band),
            "at": int(at_seconds * self.sr),
            "dur": max(1, int(seconds * self.sr)),
            "v0": float(v0), "v1": float(v1),
        })

    @_locked
    def schedule_channel(self, which: str, at_seconds: float,
                         seconds: float, v0: float, v1: float) -> None:
        """Независимая огибающая канала деки (0..1.5)."""
        self._ramps.append({
            "kind": "gain", "which": which,
            "at": int(at_seconds * self.sr),
            "dur": max(1, int(seconds * self.sr)),
            "v0": float(v0), "v1": float(v1),
        })

    @_locked
    def schedule_echo(self, which: str, at_seconds: float, seconds: float,
                      mix0: float, mix1: float,
                      fb: float = 0.45) -> None:
        self._ramps.append({
            "kind": "echo", "which": which,
            "at": int(at_seconds * self.sr),
            "dur": max(1, int(seconds * self.sr)),
            "v0": float(mix0), "v1": float(mix1), "fb": float(fb),
        })

    @_locked
    def schedule_loop(self, which: str, at_seconds: float,
                      end_seconds: float, length_seconds: float) -> None:
        self._loops.append({
            "which": which,
            "at": int(at_seconds * self.sr),
            "end": int(end_seconds * self.sr),
            "len": max(16, int(length_seconds * self.sr)),
            "on": False,
        })

    @_locked
    def schedule_gate(self, which: str, start_seconds: float,
                      length_seconds: float, period_seconds: float) -> None:
        self._gates.append({
            "which": which,
            "at": int(start_seconds * self.sr),
            "end": int((start_seconds + length_seconds) * self.sr),
            "len": max(0.05, float(length_seconds)),
            "period": max(0.01, float(period_seconds)),
            "on": False,
        })

    @_locked
    def clear_ramps(self) -> None:
        with self.lock:
            self._ramps.clear()
            self._stems.clear()
            # _rates НЕ чистим: возврат к оригинальному темпу — часть
            # воспроизведения, а не эффект перехода
            self._loops.clear()
            self._gates.clear()
            self._filter_ramps.clear()
            for deck in (self.A, self.B):
                deck.loop = None
                deck.gate = None
                deck.reset_fx()

    @_locked
    def gains(self) -> tuple[float, float]:
        # equal-power кроссфейд (cos/sin): ga²+gb²=1, без провала −3 дБ
        # в центре для некоррелированных треков; от перегруза страхует лимитер
        x = max(0.0, min(1.0, float(self.xfade)))
        return (math.cos(x * math.pi / 2), math.cos((1.0 - x) * math.pi / 2))

    def callback(self, outdata, frames, time_info, status):  # noqa: ANN001
        """Аудио-колбэк: любая ошибка не должна убивать поток.

        Внутри обрабатываем мелкими кусками (256 сэмплов ≈ 5.8 мс), чтобы
        старты, фейды и снапы попадали точнее, чем на границу блока.
        """
        try:
            with self.lock:
                done = 0
                while done < frames:
                    m = min(256, int(frames) - done)
                    self._callback(outdata[done:done + m], m, None,
                                   status if done == 0 else None)
                    done += m
        except Exception:  # noqa: BLE001
            try:
                outdata.fill(0)
            except Exception:  # noqa: BLE001
                pass

    def _callback(self, outdata, frames, time_info, status):  # noqa: ANN001
        if status:
            self.xruns += 1
        for deck in (self.A, self.B):
            p = deck.pending
            if p is not None and self.samples >= p["at"]:
                deck.pos = float(p["pos"])
                deck.rate = p["rate"]
                deck.playing = True
                deck.eq = [0.0, 0.0, 0.0]
                deck.filter = 0.0
                deck._eq_smooth = [0.0, 0.0, 0.0]
                deck._filter_smooth = 0.0
                deck.echo_mix = 0.0
                deck.dirty = True
                deck._zi = None
                deck._st_on = False
                deck._st_reset()
                deck.fade_in = int(0.02 * self.sr)
                deck.pending = None

        for e in list(self._loops):
            deck = self.A if e["which"] == "A" else self.B
            if not e["on"] and self.samples >= e["at"]:
                deck.loop = (deck.pos, deck.pos + e["len"])
                e["on"] = True
            if e["on"] and self.samples >= e["end"]:
                deck.loop = None
                self._loops = [x for x in self._loops if x is not e]

        for g in list(self._gates):
            deck = self.A if g["which"] == "A" else self.B
            if not g["on"] and self.samples >= g["at"]:
                pos_s = deck.pos / self.sr
                deck.gate = (pos_s, pos_s + g["len"], g["period"])
                g["on"] = True
            if g["on"] and self.samples >= g["end"]:
                deck.gate = None
                self._gates = [x for x in self._gates if x is not g]

        for s in list(self._snaps):
            if self.samples >= s["at"]:
                self.xfade = s["to"]
                self._snaps = [x for x in self._snaps if x is not s]

        for f in list(self._fades):
            if self.samples >= f["at"]:
                if f.get("from") is None:
                    f["from"] = self.xfade
                k = min(1.0, (self.samples - f["at"]) / f["dur"])
                self.xfade = f["from"] + (f["to"] - f["from"]) * k
                if k >= 1.0:
                    self._fades.remove(f)

        for fr in list(self._filter_ramps):
            if self.samples < fr["at"]:
                continue
            k = min(1.0, (self.samples - fr["at"]) / fr["dur"])
            deck = self.A if fr["which"] == "A" else self.B
            deck.filter = fr["f0"] + (fr["f1"] - fr["f0"]) * k
            deck.dirty = True
            if k >= 1.0:
                self._filter_ramps = [x for x in self._filter_ramps
                                      if x is not fr]

        for r in list(self._ramps):
            if self.samples < r["at"]:
                continue
            k = min(1.0, (self.samples - r["at"]) / r["dur"])
            deck = self.A if r["which"] == "A" else self.B
            if r["kind"] == "gain":
                deck.channel = r["v0"] + (r["v1"] - r["v0"]) * k
            elif r["kind"] == "auto":
                deck.auto_gain = r["v0"] + (r["v1"] - r["v0"]) * k
            elif r["kind"] == "eq":
                deck.eq[r["band"]] = r["v0"] + (r["v1"] - r["v0"]) * k
                deck.dirty = True
            elif r["kind"] == "echo":
                deck.echo_mix = r["v0"] + (r["v1"] - r["v0"]) * k
                deck.echo_fb = r.get("fb", deck.echo_fb)
            if k >= 1.0:
                self._ramps = [x for x in self._ramps if x is not r]

        for r in list(self._stems):
            if self.samples < r["at"]:
                continue
            k = min(1.0, (self.samples - r["at"]) / r["dur"])
            deck = self.A if r["which"] == "A" else self.B
            deck.st_v = r["v0"] + (r["v1"] - r["v0"]) * k
            deck.st_i = r["i0"] + (r["i1"] - r["i0"]) * k
            if k >= 1.0:
                self._stems = [x for x in self._stems if x is not r]

        for r in list(self._rates):
            if self.samples < r["at"]:
                continue
            k = min(1.0, (self.samples - r["at"]) / r["dur"])
            deck = self.A if r["which"] == "A" else self.B
            deck.rate = r["r0"] + (r["r1"] - r["r0"]) * k
            if k >= 1.0:
                self._rates = [x for x in self._rates if x is not r]

        if _DEBUG and self.samples % int(2 * self.sr) < frames:
            try:
                with open("data/rate_debug.log", "a", encoding="utf-8") as f:
                    f.write(
                        f"{self.samples / self.sr:8.1f}s "
                        f"A={self.A.rate:.4f} B={self.B.rate:.4f} "
                        f"Apos={self.A.pos / self.sr:7.1f} "
                        f"Bpos={self.B.pos / self.sr:7.1f} "
                        f"st={int(self.A.st_on)}{int(self.B.st_on)} "
                        f"x={self.xfade:.2f} master={self.master_bpm}\n")
            except OSError:
                pass

        a = self.A.render(frames)
        b = self.B.render(frames)
        ga, gb = self.gains()
        # дакинг музыки под микрофон — с удержанием, чтобы не «дышал»
        duck = 1.0
        if self.mic.stream is not None and self.mic.duck:
            if self.mic.level > 0.05:
                self._duck_hold = self.samples + int(0.4 * self.sr)
            target = 0.35 if self.samples < self._duck_hold else 1.0
            rate = 0.12 if target < self._duck else 0.03
            self._duck += (target - self._duck) * rate
            duck = self._duck
        out = np.zeros((frames, 2), dtype=np.float32)
        if a is not None:
            out += a * (ga * self.A.channel)
        if b is not None:
            out += b * (gb * self.B.channel)
        out *= duck
        if self.mic.stream is not None:
            out += self.mic.read(frames) * self.mic.gain
        samp = self.sampler.render(frames)
        if samp is not None:
            out += samp
        pv = self.preview
        if pv is not None:
            pb = pv["buf"]
            p = int(pv["pos"])
            nn = min(frames, pb.shape[0] - p)
            if nn > 0:
                out[:nn] += pb[p:p + nn] * 0.85
                pv["pos"] = p + nn
            if pv["pos"] >= pb.shape[0] - 1:
                self.preview = None
        # мастер — после всех источников, иначе пады/микрофон его обходят
        out *= self.master
        if not np.all(np.isfinite(out)):
            out = np.nan_to_num(out, nan=0.0, posinf=1.0, neginf=-1.0)
        # look-ahead: выход задержан на _la_len сэмплов (~5 мс); пик
        # считаем по объединённому окну (буфер + текущий блок), поэтому
        # gain атаки успевает прийти к целевому значению до пика и
        # применяется рампой внутри блока, а не ступенькой.
        la = self._la_len
        if self._la_buf is None or self._la_buf.shape[0] != la:
            self._la_buf = np.zeros((la, 2), dtype=np.float32)
        combined = np.vstack([self._la_buf, out])
        delayed = combined[:out.shape[0]].copy()
        self._la_buf = combined[out.shape[0]:].copy()
        peak_la = float(np.max(np.abs(combined))) if combined.size else 0.0
        self.pre_peak = peak_la
        out = delayed
        if peak_la > LIMIT_CEILING:
            target = LIMIT_CEILING / peak_la
            if target < self._lim:
                self.limiter_hits += 1
            self.clip_until = self.samples + int(1.5 * self.sr)
            g0 = self._lim_prev
            if out.shape[0] > 1:
                ramp = np.linspace(g0, target, out.shape[0],
                                   dtype=np.float32)[:, None]
                out *= ramp
            else:
                out *= target
            self._lim = target
        else:
            # плавное восстановление после атаки
            self._lim += (1.0 - self._lim) * 0.06
            g0 = self._lim_prev
            if abs(g0 - self._lim) > 1e-4 and out.shape[0] > 1:
                ramp = np.linspace(g0, self._lim, out.shape[0],
                                   dtype=np.float32)[:, None]
                out *= ramp
            else:
                out *= self._lim
        # численная страховка: пик не должен превысить потолок
        post = float(np.max(np.abs(out))) if out.size else 0.0
        if post > LIMIT_CEILING:
            k = LIMIT_CEILING / post
            out *= k
            self._lim *= k
        self._lim_prev = self._lim
        np.clip(out, -1.0, 1.0, out=out)
        outdata[:] = out
        pk = float(np.max(np.abs(out))) if out.size else 0.0
        self.peak = max(pk, self.peak * 0.86)
        if pk >= 0.999:
            # реальный клип на выходе (лимитер обычно не даёт ему случиться)
            self.clip += 1
            self.clip_until = self.samples + int(1.5 * self.sr)
        if self._rec is not None:
            try:
                self._rec.write(out)
            except Exception:  # noqa: BLE001
                self._rec = None
        self.samples += frames

    def start(self, device=None, exclusive: bool = False) -> None:
        import sounddevice as sd

        extra = None
        if exclusive:
            try:
                info = (sd.query_devices(device) if device is not None
                        else sd.query_devices(kind="output"))
                host = sd.query_hostapis(info["hostapi"])["name"]
                if "WASAPI" in host.upper():
                    extra = sd.WasapiSettings(exclusive=True)
            except Exception:
                extra = None
        try:
            self.stream = sd.OutputStream(
                channels=2, samplerate=self.sr, blocksize=self.blocksize,
                dtype="float32", callback=self.callback, device=device,
                extra_settings=extra,
            )
            self.stream.start()
            self.error = None
            self.exclusive = exclusive and extra is not None
        except Exception as e:  # noqa: BLE001
            self.error = str(e)
            self.stream = None
            # эксклюзивный режим не завёлся — пробуем обычный
            if extra is not None:
                try:
                    self.stream = sd.OutputStream(
                        channels=2, samplerate=self.sr,
                        blocksize=self.blocksize,
                        dtype="float32", callback=self.callback, device=device,
                    )
                    self.stream.start()
                    self.error = None
                    self.exclusive = False
                except Exception as e2:  # noqa: BLE001
                    self.error = str(e2)
                    self.stream = None

    def restart_stream(self, device=None, exclusive: bool | None = None,
                       blocksize: int | None = None):
        if exclusive is None:
            exclusive = getattr(self, "exclusive", False)
        if blocksize is not None:
            self.blocksize = blocksize
            self.mic.blocksize = blocksize
        old = self.stream
        self.stream = None
        if old is not None:
            try:
                old.stop()
                old.close()
            except Exception:
                pass
        self.start(device, exclusive)
        return self.error

    def stop(self) -> None:
        self.mic.close()
        if self.stream is not None:
            try:
                self.stream.stop()
                self.stream.close()
            except Exception:
                pass
            self.stream = None

    def start_mic(self, device=None) -> str | None:
        self.mic.close()
        if device is None:
            return None
        return self.mic.start(device)

    def load(self, which: str, path: str, meta: dict | None = None) -> None:
        deck = self.A if which == "A" else self.B
        deck.load(path, meta=meta, sr=self.sr)


def peaks_bands_of(path: str, n: int = 1600, sr: int = 11025) -> list:
    """Пики и энергия трёх полос на столбец: (min, max, low, mid, high).

    Низ = бас (синий), середина = тело (циан), верх = тарелки (белый).
    Считается одним векторизованным FFT, без scipy и без циклов по сэмплам.
    """
    from ..audio import load_mono

    y = load_mono(path, sr)
    if y.size == 0:
        return []
    step = max(1, y.size // n)
    m = max(1, y.size // step)
    yy = np.asarray(y[:m * step], dtype=np.float32).reshape(m, step)
    win = np.hanning(step).astype(np.float32)
    spec = np.abs(np.fft.rfft(yy * win[None, :], axis=1)) ** 2
    freqs = np.fft.rfftfreq(step, 1.0 / sr)
    bands = (
        freqs < 180.0,
        (freqs >= 180.0) & (freqs < 2000.0),
        freqs >= 2000.0,
    )
    energy = []
    for mask in bands:
        e = spec[:, mask].mean(axis=1) if mask.any() else np.zeros(m, np.float32)
        ref = float(np.percentile(e, 95)) if e.size else 0.0
        if ref <= 1e-12:
            ref = 1.0
        energy.append(np.clip(e / ref, 0.0, 1.0))
    lo, mid, hi = energy
    out = []
    for i in range(m):
        seg = yy[i]
        out.append((float(seg.min()), float(seg.max()),
                    float(lo[i]), float(mid[i]), float(hi[i])))
    return out


def peaks_of(path: str, n: int = 1400, sr: int = 11025) -> list:
    from ..audio import load_mono

    y = load_mono(path, sr)
    step = max(1, y.size // n)
    out = []
    for i in range(n):
        seg = y[i * step:(i + 1) * step]
        if seg.size:
            out.append((float(seg.min()), float(seg.max())))
        else:
            out.append((0.0, 0.0))
    return out
