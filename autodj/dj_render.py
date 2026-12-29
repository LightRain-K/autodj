"""Differentiable spectral mixer для обучения DJ-policy.

Это не генератор аудио. Это быстрый и дифференцируемый аналог `live.py`:
канальные фейдеры, 3-полосный EQ, кроссфейдер, A/B. Через него градиент от
аудио-критика течёт в параметры действий.

Пока поддерживаются mixer.channel, eq.low/mid/high, mixer.crossfader,
filter.lpf/hpf (приближённо). Остальные инструменты добавляются по мере
надобности.
"""

from __future__ import annotations

import numpy as np

from .torch_env import ensure_torch

torch = ensure_torch()
nn = torch.nn


class SpectralMixer(nn.Module):
    def __init__(self, sr: int = 44100, n_fft: int = 2048,
                 hop: int = 512):
        super().__init__()
        self.sr = int(sr)
        self.n_fft = int(n_fft)
        self.hop = int(hop)
        freqs = torch.linspace(0.0, self.sr / 2.0, self.n_fft // 2 + 1)
        self.register_buffer(
            "masks",
            torch.stack([
                (freqs < 200.0).float(),
                ((freqs >= 200.0) & (freqs < 2000.0)).float(),
                (freqs >= 2000.0).float(),
            ]),
        )
        self.register_buffer("window", torch.hann_window(self.n_fft))

    def _stft(self, y: torch.Tensor) -> torch.Tensor:
        return torch.stft(y, self.n_fft, self.hop,
                          window=self.window, center=True,
                          return_complex=True)

    def forward(self, a: torch.Tensor, b: torch.Tensor,
                gain_a: torch.Tensor, gain_b: torch.Tensor,
                eq_a_db: torch.Tensor, eq_b_db: torch.Tensor) -> torch.Tensor:
        """
        a,b: (channels, samples)
        gain_a/gain_b: (frames,)
        eq_a_db/eq_b_db: (3, frames) в dB
        """
        if a.dim() == 1:
            a = a.unsqueeze(0)
        if b.dim() == 1:
            b = b.unsqueeze(0)
        outs = []
        for ch in range(min(a.shape[0], b.shape[0])):
            A = self._stft(a[ch])
            B = self._stft(b[ch])
            T = min(A.shape[1], B.shape[1], gain_a.shape[0],
                    gain_b.shape[0], eq_a_db.shape[1], eq_b_db.shape[1])
            A, B = A[:, :T], B[:, :T]
            ga = gain_a[:T].clamp(0.0, 2.0)
            gb = gain_b[:T].clamp(0.0, 2.0)
            ea = torch.pow(10.0, eq_a_db[:, :T].clamp(-24.0, 12.0) / 20.0)
            eb = torch.pow(10.0, eq_b_db[:, :T].clamp(-24.0, 12.0) / 20.0)
            # (F,T) = sum_b mask_b(f) * eq_b(t)
            wa = self.masks.transpose(0, 1) @ ea
            wb = self.masks.transpose(0, 1) @ eb
            spec = A * wa * ga.unsqueeze(0) + B * wb * gb.unsqueeze(0)
            out = torch.istft(spec, self.n_fft, self.hop,
                              window=self.window, center=True,
                              length=a.shape[1])
            outs.append(out)
        return torch.stack(outs, dim=0)


def _frame_count(n_samples: int, hop: int) -> int:
    return n_samples // hop + 1


def _default_curves(n: int):
    ga = np.ones(n, np.float32)
    gb = np.ones(n, np.float32)
    ea = np.zeros((3, n), np.float32)
    eb = np.zeros((3, n), np.float32)
    return ga, gb, ea, eb


def _apply_action(curves, action: dict, bpm: float, n: int,
                  hop: int, sr: int) -> None:
    ga, gb, ea, eb = curves
    tool = str(action.get("tool") or "")
    target = str(action.get("target") or "A")
    p = action.get("params") or {}
    bar_s = 4 * 60.0 / max(1.0, bpm)
    t0 = float(action.get("at_bar") or 0.0) * bar_s
    dur = float(action.get("duration_bars") or 0.0) * bar_s
    i0 = int(max(0, min(n - 1, t0 * sr / hop)))
    i1 = int(max(i0 + 1, min(n, (t0 + max(dur, 0.01)) * sr / hop)))

    def ramp(arr, value):
        if i1 - i0 <= 1:
            arr[i0] = float(value)
        else:
            arr[i0:i1] = np.linspace(arr[max(0, i0 - 1)], float(value),
                                     i1 - i0, dtype=np.float32)

    if tool == "mixer.channel":
        v = float(p.get("value", 1.0))
        if target == "A":
            ramp(ga, v)
        elif target == "B":
            ramp(gb, v)
        else:
            ramp(ga, v)
            ramp(gb, v)
    elif tool == "mixer.crossfader":
        v = float(p.get("value", 0.5))
        ramp(ga, 1.0 - v)
        ramp(gb, v)
    elif tool.startswith("eq."):
        band = {"low": 0, "mid": 1, "high": 2}.get(tool.split(".")[-1])
        if band is None:
            return
        db = float(p.get("db", 0.0))
        arr = ea if target == "A" else eb if target == "B" else None
        if arr is not None:
            if i1 - i0 <= 1:
                arr[band, i0] = db
            else:
                arr[band, i0:i1] = np.linspace(
                    arr[band, max(0, i0 - 1)], db, i1 - i0,
                    dtype=np.float32)
    elif tool in ("filter.lpf", "filter.hpf"):
        cutoff = float(p.get("cutoff", 1.0))
        # приближение: LPF режет верх, HPF режет низ
        band = 2 if tool.endswith("lpf") else 0
        db = -24.0 * (1.0 - cutoff) if band == 2 else -24.0 * cutoff
        arr = ea if target == "A" else eb if target == "B" else None
        if arr is not None:
            if i1 - i0 <= 1:
                arr[band, i0] = db
            else:
                arr[band, i0:i1] = np.linspace(
                    arr[band, max(0, i0 - 1)], db, i1 - i0,
                    dtype=np.float32)


def curves_from_actions(actions: list[dict], bpm: float,
                        n_samples: int, hop: int = 512,
                        sr: int = 44100):
    n = _frame_count(n_samples, hop)
    curves = _default_curves(n)
    ga, gb, ea, eb = curves
    bar_s = 4 * 60.0 / max(1.0, bpm)
    ga_ev: list[tuple[int, float]] = []
    gb_ev: list[tuple[int, float]] = []
    eq_ev: dict[tuple[str, int], list[tuple[int, float]]] = {}
    other: list[dict] = []
    for a in sorted(actions, key=lambda x: float(x.get("at_bar") or 0.0)):
        tool = str(a.get("tool") or "")
        target = str(a.get("target") or "A")
        p = a.get("params") or {}
        t0 = float(a.get("at_bar") or 0.0) * bar_s
        i0 = int(max(0, min(n - 1, t0 * sr / hop)))
        if tool == "mixer.channel":
            v = float(p.get("value", 1.0))
            if target == "A":
                ga_ev.append((i0, v))
            elif target == "B":
                gb_ev.append((i0, v))
            else:
                ga_ev.append((i0, v))
                gb_ev.append((i0, v))
        elif tool == "mixer.crossfader":
            v = float(p.get("value", 0.5))
            ga_ev.append((i0, 1.0 - v))
            gb_ev.append((i0, v))
        elif tool.startswith("eq."):
            band = {"low": 0, "mid": 1, "high": 2}.get(tool.split(".")[-1])
            if band is not None:
                db = float(p.get("db", 0.0))
                eq_ev.setdefault((target, band), []).append((i0, db))
        else:
            other.append(a)

    def _steps(arr, ev):
        if not ev:
            return
        ev = sorted(ev, key=lambda x: x[0])
        for k, (i, v) in enumerate(ev):
            j = ev[k + 1][0] if k + 1 < len(ev) else n
            if j <= i:
                j = min(n, i + 1)
            arr[i:j] = float(v)

    _steps(ga, ga_ev)
    _steps(gb, gb_ev)
    for (target, band), ev in eq_ev.items():
        arr = ea if target == "A" else eb if target == "B" else None
        if arr is not None:
            _steps(arr[band], ev)
    for a in other:
        _apply_action(curves, a, bpm, n, hop, sr)
    return tuple(torch.tensor(x) for x in curves)


def render_actions(a: np.ndarray, b: np.ndarray, actions: list[dict],
                   bpm: float = 120.0, sr: int = 44100,
                   n_fft: int = 2048, hop: int = 512) -> np.ndarray:
    """Рендер действий в аудио (channels, samples)."""
    n = min(a.shape[-1], b.shape[-1])
    a_t = torch.tensor(np.asarray(a[..., :n], np.float32))
    b_t = torch.tensor(np.asarray(b[..., :n], np.float32))
    ga, gb, ea, eb = curves_from_actions(actions, bpm, n, hop, sr)
    mixer = SpectralMixer(sr=sr, n_fft=n_fft, hop=hop)
    with torch.no_grad():
        out = mixer(a_t, b_t, ga, gb, ea, eb)
    return out.cpu().numpy().astype(np.float32)
