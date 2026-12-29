"""Структура трека: секции, их энергия и метки.

Попса меняет аккорд почти каждый такт, поэтому хрома как признак границ
не годится — она даёт границу на каждом такте. Границы секций определяются
тембром и энергетикой (включились барабаны, вошёл вокал, ушёл бас), а не
гармонией.

Метод: beat-synchronous MFCC + энергия -> матрица самоподобия ->
checkerboard-новизна с окном в 4 такта -> пики -> привязка к даунбитам.

Важно: бит 0 в BeatGrid — даунбит, поэтому индексы, кратные размеру такта,
всегда являются началами тактов.
"""

from __future__ import annotations

import librosa
import numpy as np

from .beats import HOP, BeatGrid

KERNEL_BEATS = 16        # 4 такта в каждую сторону
MIN_SECTION_BEATS = 32   # 8 тактов — минимальная осмысленная секция в попсе
N_MFCC = 20
# Структура попсы и танцевальной музыки кратна 8 тактам. Границы ищем
# только на этой сетке — иначе аккордовая новизна режет трек каждый такт.
SECTION_STEP_BARS = 8
REL_THRESHOLD = 0.18


def _beat_agg(feat: np.ndarray, beat_frames: np.ndarray) -> np.ndarray:
    n = beat_frames.size
    out = np.zeros((feat.shape[0], n), dtype=np.float32)
    last = feat.shape[1]
    for i in range(n):
        a = int(np.clip(beat_frames[i], 0, last - 1))
        b = int(beat_frames[i + 1]) if i + 1 < n else last
        b = int(np.clip(max(b, a + 1), a + 1, last))
        out[:, i] = feat[:, a:b].mean(axis=1)
    return out


def _checkerboard(ssm: np.ndarray, k: int = KERNEL_BEATS) -> np.ndarray:
    """Новизна по checkerboard-ядру.

    Ядро положительно на диагональных квадрантах (внутри блока) и
    отрицательно на перекрёстных. На границе двух однородных, но разных
    секций внутри блоков похожесть высокая, а между блоками — низкая,
    поэтому отклик максимален именно на границе.
    """
    n = ssm.shape[0]
    nov = np.zeros(n, dtype=np.float64)
    for i in range(n):
        a0, a1 = max(0, i - k), i
        b0, b1 = i, min(n, i + k)
        if a1 - a0 < 3 or b1 - b0 < 3:
            continue
        aa = ssm[a0:a1, a0:a1].mean()
        bb = ssm[b0:b1, b0:b1].mean()
        ab = ssm[a0:a1, b0:b1].mean()
        ba = ssm[b0:b1, a0:a1].mean()
        nov[i] = (aa + bb) - (ab + ba)
    return nov


def beat_energy(y: np.ndarray, sr: int, grid: BeatGrid) -> np.ndarray:
    rms = librosa.feature.rms(y=y, hop_length=HOP)[0]
    frames = np.clip(
        np.round(grid.beat_times * sr / HOP).astype(np.int64), 0, rms.size - 1
    )
    return _beat_agg(rms[None, :], frames)[0].astype(np.float64)


def _label_section(i: int, n: int, energy: float, gmed: float, gmax: float,
                   energies: list[float] | None = None) -> str:
    """Метки по энергии, без угадывания «припев/куплет».

    По звуку надёжно различить куплет и припев нельзя (для этого нужен
    вокал), а ошибочная метка хуже честной: «high» и «mid» не врут.

    Интро/аутро определяются относительно остальных секций, а не относительно
    медианы: медиана скачет от того, сколько секций нашлось.
    """
    others = [e for j, e in enumerate(energies or []) if j != i]
    ref = max(others) if others else gmax
    if i == 0 and energy < 0.75 * ref:
        return "intro"
    if i == n - 1 and energy < 0.75 * ref:
        return "outro"
    if energy < 0.60 * gmed:
        return "breakdown"
    if energy >= 0.90 * gmax:
        return "high"
    return "mid"


def detect_sections(
    y: np.ndarray, sr: int, grid: BeatGrid
) -> tuple[list[dict], np.ndarray]:
    ts = grid.time_signature
    n = grid.n_beats
    energy = beat_energy(y, sr, grid)

    def whole_track() -> tuple[list[dict], np.ndarray]:
        return [{
            "start_beat": 0, "end_beat": n, "bars": n // ts,
            "label": "track", "energy": float(np.mean(energy)),
            "start": float(grid.beat_times[0]),
            "end": float(grid.beat_times[min(n - 1, grid.beat_times.size - 1)]),
        }], energy

    if n < 2 * MIN_SECTION_BEATS:
        return whole_track()

    frames = np.clip(
        np.round(grid.beat_times * sr / HOP).astype(np.int64), 0, None
    )

    mel = librosa.feature.melspectrogram(
        y=y, sr=sr, hop_length=HOP, n_mels=96, fmax=sr / 2.0
    )
    logmel = librosa.power_to_db(mel, ref=np.max)
    mfcc = librosa.feature.mfcc(S=logmel, n_mfcc=N_MFCC)

    m = _beat_agg(mfcc, frames)
    e = _beat_agg(librosa.feature.rms(y=y, hop_length=HOP), frames)

    feats = np.vstack([
        librosa.util.normalize(m, axis=1),
        librosa.util.normalize(e, axis=1) * 0.5,
    ])

    x = np.ascontiguousarray(feats.T)
    xn = x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-9)
    ssm = xn @ xn.T

    nov = _checkerboard(ssm)
    denom = float(np.max(np.abs(nov)))
    if denom < 1e-9:
        return whole_track()
    nov = nov / denom

    # Структура кратна 8 тактам, поэтому границы ищем только на 8-тактовой
    # сетке: это убирает ложные границы на каждом аккорде.
    step = ts * SECTION_STEP_BARS
    if n < 2 * step:
        return whole_track()

    cands = list(range(step, n - step + 1, step))
    if not cands:
        return whole_track()

    scores = np.array([
        float(np.max(nov[max(0, c - ts):min(n, c + ts + 1)])) for c in cands
    ])
    smax = float(scores.max())
    if smax < 1e-9:
        return whole_track()
    rel = scores / smax

    bounds = {0, n}
    for i, c in enumerate(cands):
        if rel[i] < REL_THRESHOLD:
            continue
        # граница должна быть локальным максимумом среди соседних кандидатов,
        # иначе каждый 8-такт станет отдельной секцией
        if i > 0 and rel[i] < rel[i - 1] - 1e-9:
            continue
        if i + 1 < len(cands) and rel[i] < rel[i + 1] - 1e-9:
            continue
        bounds.add(int(c))
    bounds = sorted(bounds)

    spans = list(zip(bounds[:-1], bounds[1:]))
    energies = [float(np.mean(energy[a:b])) for a, b in spans]
    # медиана и максимум считаются по секциям, а не по битам: иначе пики
    # внутри припева задирают порог и припев перестаёт им быть
    gmed = float(np.median(energies)) + 1e-9
    gmax = float(np.max(energies)) + 1e-9

    sections: list[dict] = []
    for i, (a, b) in enumerate(spans):
        e_mean = energies[i]
        sections.append({
            "start_beat": int(a),
            "end_beat": int(b),
            "bars": int((b - a) // ts),
            "label": _label_section(i, len(spans), e_mean, gmed, gmax, energies),
            "energy": round(e_mean, 5),
            "start": float(grid.beat_times[a]),
            "end": float(grid.beat_times[min(b, n - 1)]),
        })

    return sections, energy
