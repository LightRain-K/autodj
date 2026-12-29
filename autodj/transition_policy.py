"""Планировщик перехода: кандидаты → критик + seamlessness → лучший.

Кандидаты: выученная глобальная кривая, макро-архетипы из реальных
переходов, equal-power. Критик оценивает реалистичность, seamlessness —
физические дефекты. На вход подаются уже выровненные A/B (n сэмплов).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from autodj.seamlessness import metrics as seam_metrics
from autodj.transition_plan import curves as param_curves
from autodj.transition_plan import load_params

SR = 44100
N_MEL = 64
N_FFT = 2048
MEL_HOP = 1024
CROP = 256


def logmel(y: np.ndarray) -> np.ndarray:
    import librosa

    y = np.asarray(y, np.float32)
    y = y / (float(np.sqrt(np.mean(y ** 2))) + 1e-9)
    S = librosa.feature.melspectrogram(
        y=y, sr=SR, n_fft=N_FFT, hop_length=MEL_HOP, n_mels=N_MEL,
        fmin=20, fmax=16000, power=1.0)
    return np.log1p(S).astype(np.float32)


def curves_from_plan(plan: np.ndarray, nf: int) -> tuple[np.ndarray, ...]:
    q = plan.shape[1]
    x = np.linspace(0, q - 1, nf)
    i0 = np.floor(x).astype(int).clip(0, q - 2)
    f = (x - i0)[None, :]
    c = plan[:, i0] * (1 - f) + plan[:, i0 + 1] * f
    return c[0], c[1], c[2:5], c[5:8]


def equalpower_plan(q: int = 24) -> np.ndarray:
    t = np.linspace(0, 1, q)
    ga = np.cos(t * np.pi / 2)
    gb = np.sin(t * np.pi / 2)
    swap = np.tanh((t - 0.5) * 8)
    ea = np.stack([-12 * (0.5 + 0.5 * swap), np.zeros(q), np.zeros(q)])
    eb = np.stack([-12 * (0.5 - 0.5 * swap), np.zeros(q), np.zeros(q)])
    return np.stack([ga, gb, ea[0], ea[1], ea[2], eb[0], eb[1], eb[2]])


def param_plan(q: int = 24, params: list[float] | None = None) -> np.ndarray:
    ga, gb, ea, eb = param_curves(params or load_params(), q)
    return np.stack([ga, gb, ea[0], ea[1], ea[2], eb[0], eb[1], eb[2]])


def load_archetypes(path: str | Path = "data/archetypes.json") -> dict:
    p = Path(path)
    if not p.exists():
        return {}
    d = json.loads(p.read_text(encoding="utf-8"))
    out = {}
    cents, weights = [], []
    for c in d.get("centroids", []):
        cv = np.asarray(c["curve"], np.float32)
        out[f"arch_{c['id']}_{c['name']}"] = cv
        cents.append(cv)
        weights.append(max(1, int(c.get("n") or 1)))
    if cents:
        w = np.asarray(weights, np.float32)[:, None, None]
        out["mean_real"] = (np.stack(cents) * w).sum(0) / w.sum()
    return out


class CriticScorer:
    def __init__(self, checkpoint: str | Path = "data/critic.pt",
                 device=None):
        from autodj.torch_env import ensure_torch

        self.torch = ensure_torch()
        self.device = device or self.torch.device(
            "cuda" if self.torch.cuda.is_available() else "cpu")
        self.model = None
        p = Path(checkpoint)
        if not p.exists():
            return
        from autodj.critic import Critic

        ck = self.torch.load(str(p), map_location=self.device,
                             weights_only=False)
        m = Critic().to(self.device)
        m.load_state_dict(ck["state"])
        m.eval()
        self.model = m

    def score(self, y: np.ndarray) -> float:
        if self.model is None:
            return 0.5
        torch = self.torch
        m = logmel(y)
        if m.shape[1] > CROP:
            s = (m.shape[1] - CROP) // 2
            m = m[:, s:s + CROP]
        elif m.shape[1] < CROP:
            m = np.pad(m, ((0, 0), (0, CROP - m.shape[1])))
        m = (m - m.mean()) / (m.std() + 1e-6)
        x = torch.tensor(m, device=self.device).unsqueeze(0).unsqueeze(0)
        with torch.no_grad():
            return float(torch.sigmoid(self.model(x)).item())


def candidates(archetypes: dict | None = None) -> dict[str, np.ndarray]:
    out = {"learned": param_plan(), "equalpower": equalpower_plan()}
    for k, v in (archetypes or {}).items():
        out[k] = v
    return out


def plan(a: np.ndarray, b: np.ndarray, bpm: float,
         scorer: CriticScorer | None = None,
         archetypes: dict | None = None,
         weights: tuple[float, float] = (1.0, 1.0)) -> list[dict]:
    """Рендерит кандидатов и возвращает ранжированный список."""
    from autodj.dj_render import SpectralMixer, torch

    dev = scorer.device if scorer is not None else torch.device("cpu")
    mixer = SpectralMixer(sr=SR).to(dev)
    n = min(len(a), len(b))
    if n < SR:
        raise ValueError("слишком короткий переход")
    at = torch.tensor(a[:n], device=dev).unsqueeze(0)
    bt = torch.tensor(b[:n], device=dev).unsqueeze(0)
    nf = n // 512 + 1
    results = []
    for name, cv in candidates(archetypes).items():
        ga, gb, ea, eb = curves_from_plan(cv, nf)
        with torch.no_grad():
            out = mixer(at, bt,
                        torch.tensor(ga, device=dev),
                        torch.tensor(gb, device=dev),
                        torch.tensor(ea, device=dev, dtype=torch.float32),
                        torch.tensor(eb, device=dev, dtype=torch.float32))
        y = out[0].detach().cpu().numpy()
        real = scorer.score(y) if scorer is not None else 0.5
        sm = seam_metrics(y, a[:n], b[:n])
        total = weights[0] * real + weights[1] * sm["score"]
        results.append({"name": name, "critic": round(real, 4),
                        "seam": sm["score"], "total": round(total, 4),
                        "seam_detail": sm})
    results.sort(key=lambda x: -x["total"])
    return results
