"""Битгрид и даунбиты.

Ключевая идея: для сведения нужна не "примерная" сетка, а точная.

Работает так:

1. биты находятся библиотечным трекером (librosa) — он устойчив к пропускам;
2. период уточняется по медиане интервалов, фаза — по круговому среднему,
   затем идёт тонкий перебор периода;
3. остаток = стабильность сетки.

Важно: НЕЛЬЗЯ подгонять линию по паре (индекс бита, время). Если трекер
пропустил бит в брейкдауне, все последующие индексы съезжают на единицу, и
линия начинает "компромиссить" — темп уезжает на ~1 BPM, а стабильность
раздувается до 50 мс. Поэтому период берётся из медианы интервалов, а
остатки считаются до ближайшей линии сетки, без индексов.

Даунбиты ищутся по низкочастотной энергии + хроматической новизне.
Окна усреднения центрированы: детектор онсетов запаздывает на 10-40 мс.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import librosa
import numpy as np

HOP = 256
N_FFT = 2048
BPM_MIN = 70.0
BPM_MAX = 190.0

# порог, ниже которого сетку считаем ненадёжной (фанфары, эмбиент, подложки)
# Дрожание меряем в долях доли: 10% доли — это заметно, но современная
# танцевальная музыка с плотной перкуссией держится в 3-8%.
STABILITY_OK_FRAC = 0.10
STABILITY_OK_MS = 60.0       # абсолютный потолок (для медленных треков)
FIT_OK = 0.50
# линии сетки должны быть не слабее «между линиями», иначе фаза перевёрнута
LINE_RATIO_MIN = 0.9
# такой контраст «линия / середина» сам по себе доказывает, что сетка стоит
# на сильной бочке (даже если прочие удары размазаны)
STRONG_PHASE_RATIO = 5.0
# темп сетки не должен расходиться с трекером больше 2%
TEMPO_ERR_MAX = 0.02


@dataclass
class BeatGrid:
    bpm: float
    offset: float                 # время первого даунбита, сек
    beat_times: np.ndarray        # начиная с даунбита, шаг ровный
    downbeats: np.ndarray         # beat_times[::ts]
    time_signature: int = 4
    stability_ms: float = 0.0
    fit_ratio: float = 0.0
    fit_bass: float = 0.0        # fit по низкочастотным ударам
    stab_bass: float = 0.0       # дрожание по низкочастотным ударам
    line_ratio: float = 1.0      # энергия на линиях / между линиями
    tempo_err: float = 0.0       # |log2(темп трекера / темп сетки)| без октавы
    constant: bool = True
    raw_beats: np.ndarray = field(default_factory=lambda: np.zeros(0))

    @property
    def n_beats(self) -> int:
        return int(self.beat_times.size)

    @property
    def beat_ms(self) -> float:
        return 60000.0 / self.bpm if self.bpm > 0 else 0.0

    @property
    def confidence(self) -> float:
        beat = self.beat_ms or 500.0
        stab = max(0.0, 1.0 - self.stability_ms / (0.25 * beat))
        phase = float(np.clip(self.line_ratio / 2.0, 0.0, 1.0))
        return float(np.clip(0.4 * stab + 0.4 * self.fit_ratio
                             + 0.2 * phase, 0.0, 1.0))

    @property
    def rhythmic(self) -> bool:
        """Есть ли вообще ритм, который можно сводить."""
        beat = self.beat_ms
        tol = min(STABILITY_OK_MS, STABILITY_OK_FRAC * beat) if beat else 0.0
        # либо удары держат плотную решётку, либо фаза подтверждена сильным
        # контрастом «на бочке» (низкочастотные удары бывают редкими,
        # например длинный сабовый бас — тогда дрожание по ним не помеха)
        tight = (self.fit_ratio >= FIT_OK and self.stability_ms <= tol)
        low = (self.fit_bass >= FIT_OK and self.stab_bass <= tol)
        strong_phase = self.line_ratio >= STRONG_PHASE_RATIO
        return ((tight or low or strong_phase)
                and self.line_ratio >= LINE_RATIO_MIN
                and self.tempo_err <= TEMPO_ERR_MAX
                and BPM_MIN <= self.bpm < BPM_MAX)

    def to_dict(self) -> dict:
        return {
            "bpm": round(self.bpm, 3),
            "offset": round(self.offset, 4),
            "time_signature": self.time_signature,
            "stability_ms": round(self.stability_ms, 2),
            "fit_ratio": round(self.fit_ratio, 3),
            "line_ratio": round(self.line_ratio, 3),
            "tempo_err": round(self.tempo_err, 4),
            "constant": self.constant,
            "confidence": round(self.confidence, 3),
            "rhythmic": self.rhythmic,
            "n_beats": self.n_beats,
            "n_bars": self.n_beats // self.time_signature,
        }


# ---------------------------------------------------------------- онсеты


def onset_envelope(y: np.ndarray, sr: int) -> np.ndarray:
    return librosa.onset.onset_strength(
        y=y, sr=sr, hop_length=HOP, n_fft=N_FFT, aggregate=np.median
    ).astype(np.float32)


def _tempo(oenv: np.ndarray, sr: int) -> float:
    try:
        t = librosa.feature.tempo(
            onset_envelope=oenv, sr=sr, hop_length=HOP, aggregate=np.median
        )
    except AttributeError:
        t = librosa.beat.tempo(
            onset_envelope=oenv, sr=sr, hop_length=HOP, aggregate=np.median
        )
    return float(np.atleast_1d(t)[0])


def _normalize_bpm(bpm: float) -> float:
    if not np.isfinite(bpm) or bpm <= 0:
        return 120.0
    while bpm < BPM_MIN:
        bpm *= 2.0
    while bpm >= BPM_MAX:
        bpm /= 2.0
    return bpm


# ---------------------------------------------------------------- подгонка сетки


def _circular_mean_fraction(x: np.ndarray, w: np.ndarray | None = None) -> float:
    """Средняя дробная часть массива чисел (в долях периода)."""
    ang = 2.0 * np.pi * (x - np.floor(x))
    v = np.exp(1j * ang) if w is None else w * np.exp(1j * ang)
    return float(np.angle(np.mean(v)) / (2.0 * np.pi))


def _residual_mad(t: np.ndarray, period: float, off: float) -> float:
    frac = t / period
    d = frac - off
    d = d - np.round(d)
    resid = d * period
    med = float(np.median(resid))
    return float(np.median(np.abs(resid - med))) * 1.4826


def _refine_detected(oenv: np.ndarray, beats: np.ndarray,
                     win: int = 3) -> tuple[np.ndarray, np.ndarray]:
    """Уточняет целые кадры битов до подкадра по локальному пику онсетов.

    Без этого медиана интервалов квантуется кадром (на 124 BPM это 42.0
    вместо 41.68 кадра) и темп уезжает почти на 1 BPM.
    """
    peaks = np.empty(beats.size, dtype=np.float64)
    amps = np.zeros(beats.size, dtype=np.float64)
    for i, b in enumerate(beats):
        c = int(round(float(b)))
        lo = max(0, c - win)
        hi = min(oenv.size, c + win + 1)
        if hi <= lo:
            peaks[i] = float(b)
            continue
        k = lo + int(np.argmax(oenv[lo:hi]))
        amps[i] = float(oenv[k])
        shift = 0.0
        if 0 < k < oenv.size - 1:
            a, b2, c2 = float(oenv[k - 1]), float(oenv[k]), float(oenv[k + 1])
            den = a - 2.0 * b2 + c2
            if abs(den) > 1e-9:
                shift = float(np.clip(0.5 * (a - c2) / den, -1.0, 1.0))
        peaks[i] = k + shift
    return peaks, amps


def _fit_constant_grid(
    beats: np.ndarray, weights: np.ndarray | None = None,
    period_guess: float | None = None,
) -> tuple[float, float, float]:
    """Оценка (период, фаза, разброс) постоянной сетки по найденным битам.

    Устойчиво к пропущенным и лишним битам: используются интервалы и
    расстояния до ближайшей линии, а не порядковые номера.
    """
    t = np.asarray(beats, dtype=np.float64)
    t = t[np.isfinite(t)]
    if t.size < 8:
        raise ValueError("слишком мало битов")

    if period_guess is None:
        diffs = np.diff(t)
        diffs = diffs[diffs > 0]
        if diffs.size == 0:
            raise ValueError("не удалось оценить период")
        period_guess = float(np.median(diffs))

        # отбрасываем интервалы-аутсайдеры (пропуски, двойные срабатывания)
        good = diffs[(diffs > 0.6 * period_guess) & (diffs < 1.6 * period_guess)]
        if good.size >= 8:
            period_guess = float(np.median(good))

    best_p = period_guess
    best_off = 0.0
    best_mad = np.inf
    # ±1.5%: квантование кадром даёт до ~1% ошибки, уже поиск упрётся
    for p in np.linspace(period_guess * 0.985, period_guess * 1.015, 241):
        off = _circular_mean_fraction(t / p, weights)
        mad = _residual_mad(t, p, off)
        if mad < best_mad:
            best_mad, best_p, best_off = mad, float(p), float(off)

    best_off = float(best_off % 1.0)
    return best_p, best_off, float(best_mad)


# ---------------------------------------------------------------- запасной путь


def _sample_at(oenv: np.ndarray, idx: np.ndarray) -> np.ndarray:
    ok = (idx >= 0) & (idx < oenv.size - 1)
    i0 = np.clip(idx.astype(np.int64), 0, oenv.size - 2)
    frac = idx - i0
    vals = oenv[i0] * (1.0 - frac) + oenv[i0 + 1] * frac
    return np.where(ok, vals, 0.0), ok


def _search_grid(oenv: np.ndarray, period0: float,
                 n_beats: int) -> tuple[float, float, float]:
    periods = period0 * np.linspace(0.97, 1.03, 61)
    offsets = np.linspace(0.0, period0, 49, endpoint=False)
    ar = np.arange(n_beats, dtype=np.float64)
    best = (-1.0, period0, 0.0)
    for p in periods:
        idx = offsets[:, None] + p * ar[None, :]
        vals, ok = _sample_at(oenv, idx)
        scores = vals.sum(axis=1) / np.maximum(ok.sum(axis=1), 1)
        j = int(np.argmax(scores))
        if scores[j] > best[0]:
            best = (float(scores[j]), float(p), float(offsets[j]))
    return best


def _refine(oenv: np.ndarray, period: float, offset: float,
            n_beats: int, win_frames: int = 8) -> np.ndarray:
    pred = offset + period * np.arange(n_beats)
    peaks = np.empty(n_beats, dtype=np.float64)
    for i, t in enumerate(pred):
        c = int(round(t))
        lo = max(0, c - win_frames)
        hi = min(oenv.size, c + win_frames + 1)
        if hi <= lo:
            peaks[i] = t
            continue
        k = lo + int(np.argmax(oenv[lo:hi]))
        shift = 0.0
        if 0 < k < oenv.size - 1:
            a, b, c2 = float(oenv[k - 1]), float(oenv[k]), float(oenv[k + 1])
            den = a - 2.0 * b + c2
            if abs(den) > 1e-9:
                shift = float(np.clip(0.5 * (a - c2) / den, -1.0, 1.0))
        peaks[i] = k + shift
    return peaks


# ---------------------------------------------------------------- метрики


def _lag_ac(x: np.ndarray, lag: float) -> float:
    lag = int(round(lag))
    if lag <= 0 or lag >= x.size - 2:
        return 0.0
    a, b = x[:-lag], x[lag:]
    if a.std() < 1e-9 or b.std() < 1e-9:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def _time_signature(oenv: np.ndarray, period: float) -> int:
    """Только 4/4 или 3/4, и то с большим запасом.

    Подавляющая часть танцевальной музыки — 4/4. Ошибиться в размере хуже,
    чем не заметить редкий 3/4, поэтому порог намеренно жёсткий.
    """
    ac4 = _lag_ac(oenv, 4.0 * period)
    ac3 = _lag_ac(oenv, 3.0 * period)
    if ac3 > 0.35 and ac3 > 1.35 * max(ac4, 0.05):
        return 3
    return 4


def _beat_scores(feat: np.ndarray, beat_frames: np.ndarray, period: float,
                 pre: float = 0.15, post: float = 0.55) -> np.ndarray:
    """Среднее признака в окне вокруг бита.

    Окно захватывает бит с запасом назад: детектор онсетов запаздывает, и
    при окне [бит, следующий бит) транзиент начала такта попадал бы в
    предыдущее окно, уводя даунбит на соседнюю долю.
    """
    pre_f = int(round(pre * period))
    post_f = int(round(post * period))
    n = beat_frames.size
    out = np.zeros(n, dtype=np.float64)
    for i in range(n):
        c = int(beat_frames[i])
        a = max(0, c - pre_f)
        b = min(feat.size, c + post_f)
        out[i] = float(np.mean(feat[a:max(b, a + 1)]))
    return out


def _z(v: np.ndarray) -> np.ndarray:
    s = float(np.std(v))
    if s < 1e-9:
        return np.zeros_like(v)
    return (v - float(np.mean(v))) / s


def _downbeat_phase(y: np.ndarray, sr: int, beat_frames: np.ndarray,
                    ts: int, period: float) -> int:
    S = np.abs(librosa.stft(y, n_fft=N_FFT, hop_length=HOP))
    freqs = librosa.fft_frequencies(sr=sr, n_fft=N_FFT)
    band = (freqs >= 20.0) & (freqs <= 150.0)
    low = S[band].sum(axis=0) if band.any() else S.sum(axis=0)

    chroma = librosa.feature.chroma_stft(S=S, sr=sr, hop_length=HOP)
    novelty = np.abs(np.diff(chroma, axis=1)).sum(axis=0)
    novelty = np.concatenate([[0.0], novelty])[: low.size]

    low_b = _beat_scores(low, beat_frames, period)
    nov_b = _beat_scores(novelty, beat_frames, period)
    score = _z(low_b) + _z(nov_b)

    best_p, best_s = 0, -np.inf
    for p in range(ts):
        sl = score[p::ts]
        if sl.size == 0:
            continue
        s = float(np.mean(sl))
        if s > best_s:
            best_p, best_s = p, s
    return best_p


# ---------------------------------------------------------------- API


def _grid_energy(oenv: np.ndarray, period: float, off: float,
                 shift: float = 0.0, parity: int | None = None) -> float:
    """Устойчивая энергия онсетов на линиях сетки (не среднее по тишине)."""
    if period <= 0 or oenv.size < 8:
        return 0.0
    k0 = int(np.ceil(-off))
    k1 = int(np.floor((oenv.size - 1) / period - off))
    if k1 <= k0:
        return 0.0
    k = np.arange(k0, k1 + 1)
    if parity is not None:
        k = k[k % 2 == parity]
    if k.size == 0:
        return 0.0
    idx = np.round((off + shift + k) * period).astype(np.int64)
    idx = idx[(idx >= 0) & (idx < oenv.size)]
    if idx.size < 4:
        return 0.0
    v = oenv[idx].astype(np.float64)
    thr = np.percentile(v, 35)
    sel = v[v >= thr]
    return float(np.mean(sel)) if sel.size else float(np.mean(v))


def bass_onset(y: np.ndarray, sr: int) -> np.ndarray:
    """Онсеты только по низу (<160 Гц) — бочка, а не хэты."""
    S = np.abs(librosa.stft(y, n_fft=N_FFT, hop_length=HOP))
    freqs = librosa.fft_frequencies(sr=sr, n_fft=N_FFT)
    low = S[freqs < 160.0].sum(axis=0)
    flux = np.diff(low, prepend=low[:1])
    flux = np.maximum(flux, 0.0)
    peak = float(flux.max()) if flux.size else 0.0
    if peak > 1e-9:
        flux = flux / peak
    return flux.astype(np.float32)


def _refine_phase(oenv: np.ndarray, period: float, off: float, sr: int,
                  window_frac: float = 0.5,
                  step_frac: float = 1.0 / 128.0) -> float:
    """Ставит фазу сетки на самый сильный онсет в пределах полубита.

    Ищем по НИЗКИМ онсетам (бочка), иначе сетка садится на хэты и уезжает
    на пол-доли. Смещение с штрафом: при равной энергии остаёмся ближе к
    исходной фазе.
    """
    if period <= 0 or oenv.size < 32:
        return off
    if float(np.max(oenv)) < 1e-6:
        return off
    best_off, best = off, -1.0
    n_steps = int(round(window_frac / step_frac))
    for i in range(-n_steps, n_steps + 1):
        d = i * step_frac
        e = _grid_energy(oenv, period, off + d)
        # лёгкий штраф за большой сдвиг
        score = e * (1.0 - 0.12 * min(1.0, abs(d) / max(1e-6, window_frac)))
        if score > best + 1e-9:
            best, best_off = score, off + d
    return best_off


def _detect_beats(oenv: np.ndarray, sr: int) -> np.ndarray:
    try:
        _t, beats = librosa.beat.beat_track(
            onset_envelope=oenv, sr=sr, hop_length=HOP, units="frames"
        )
        beats = np.asarray(beats, dtype=np.float64)
    except Exception:
        beats = np.zeros(0)

    if beats.size >= 16:
        return beats

    # запасной путь, если трекер совсем не справился
    bpm0 = _normalize_bpm(_tempo(oenv, sr))
    period0 = 60.0 / bpm0 * sr / HOP
    n = max(8, int(oenv.size / period0))
    _s, period, offset = _search_grid(oenv, period0, n)
    return _refine(oenv, period, offset, n)


def analyze_beats(y: np.ndarray, sr: int) -> BeatGrid:
    oenv = onset_envelope(y, sr)
    if oenv.size < 64:
        raise ValueError("трек слишком короткий для анализа")

    beats = _detect_beats(oenv, sr)
    peaks, amps = _refine_detected(oenv, beats)

    # низкочастотные онсеты для фазы и октавы: бочка надёжнее хэтов
    try:
        bass = bass_onset(y, sr)
    except Exception:  # noqa: BLE001
        bass = oenv
    phase_env = bass if float(np.max(bass)) > 0.05 else oenv

    # Подгоняем сетку только по самым громким ударам. В брейкдаунах и на
    # падах биты ставятся не по сетке (их просто нет), и они раздувают
    # разброс: трек с идеальной сеткой получал ±70 мс.
    sel = None
    for q in (75.0, 50.0, 0.0):
        thr = np.percentile(amps, q) if q > 0 else -np.inf
        m = amps >= thr
        if int(m.sum()) >= 24:
            sel = m
            break
    if sel is None:
        sel = np.ones_like(amps, dtype=bool)

    use = peaks[sel]
    fit_amps = amps[sel]

    # Период оцениваем по ВСЕМ битам: набор только громких ударов на попсе
    # оказывается в 2-4 раза реже (это кики, а не все доли), и темп
    # уполовинивается. Фаза и разброс считаются по ударам.
    diffs = np.diff(peaks)
    diffs = diffs[diffs > 0]
    period_guess = float(np.median(diffs)) if diffs.size else None

    period, off, _mad = _fit_constant_grid(use, weights=fit_amps,
                                           period_guess=period_guess)

    def _fit_score(p: float, o: float) -> float:
        frac = use / p - o
        d = frac - np.round(frac)
        return float(np.mean(np.abs(d * p) * HOP / sr < 0.025))

    fit = _fit_score(period, off)

    # сначала ставим фазу на низкие онсеты, чтобы октавные проверки не
    # принимали хэты за бочку
    off = _refine_phase(phase_env, period, off, sr)
    fit = _fit_score(period, off)
    bpm_now = 60.0 * sr / (HOP * period)

    # --- октава темпа: смотрим, есть ли сильные удары МЕЖДУ линиями сетки.
    # Если да — период вдвое длиннее реального (частый случай 174 -> 87).
    line_e = _grid_energy(phase_env, period, off)
    mid_e = _grid_energy(phase_env, period, off, shift=0.5)
    if (bpm_now < 110.0 and line_e > 0.0
            and mid_e > 0.55 * line_e
            and BPM_MIN <= bpm_now * 2.0 <= 185.0):
        p2 = period / 2.0
        off2 = _circular_mean_fraction(use / p2, fit_amps) % 1.0
        fit2 = _fit_score(p2, off2)
        if fit2 >= 0.55 * fit:
            period, off, fit = p2, off2, fit2
            bpm_now *= 2.0

    # --- обратный случай: сетка вдвое быстрее реального темпа.
    # Тогда каждая вторая линия заметно слабее.
    even_e = _grid_energy(phase_env, period, off, parity=0)
    odd_e = _grid_energy(phase_env, period, off, parity=1)
    if (even_e > 0.0 and odd_e < 0.45 * even_e
            and bpm_now / 2.0 >= BPM_MIN):
        period *= 2.0
        bpm_now /= 2.0
        fit = _fit_score(period, off)

    bpm = 60.0 * sr / (HOP * period)
    while bpm >= BPM_MAX:
        bpm /= 2.0
        period *= 2.0
    while bpm < BPM_MIN:
        bpm *= 2.0
        period /= 2.0

    # метрики считаем по значимым битам: в брейкдауне и аутро пик онсетов — шум
    frac = use / period - off
    d = frac - np.round(frac)
    # Центрируем фазу по медиане остатка, но только по онсетам у линий:
    # половина рисунка может стоять на восьмых (между линиями), и медиана
    # по всем утащила бы сетку на полдоли.
    near = np.abs(d) <= 0.25
    if int(near.sum()) >= 8:
        off = float((off + float(np.median(d[near]))) % 1.0)

    # Затем уточняем фазу по НИЗКИМ онсетам (бочка): детектор запаздывает,
    # а сетка по хэтам уезжает на пол-доли.
    off = _refine_phase(phase_env, period, off, sr)
    # низкочастотный flux поднимается на кадр раньше удара — сдвигаем на кадр
    off = float((off + 1.0 / max(1e-9, period)) % 1.0)

    # Если между линиями энергии БОЛЬШЕ, чем на линиях, сетка перевёрнута на
    # полдоли — ставим её на сильную долю, а не отбрасываем трек.
    line_e = _grid_energy(phase_env, period, off)
    mid_e = _grid_energy(phase_env, period, off, shift=0.5)
    if mid_e > line_e * 1.05:
        off = float((off + 0.5) % 1.0)
        line_e, mid_e = mid_e, line_e

    # --- метрика сетки -----------------------------------------------------
    # Два независимых свидетельства того, что сетка годная, и достаточно
    # любого:
    #   (A) биты трекера держат ровную решётку (постоянный сдвиг не в счёт:
    #       трекер любит стоять на синкопе — сдвиг вычитаем);
    #   (B) низкочастотные удары (бочка/бас) сидят на линиях (по ним и стоит
    #       фаза — редкий длинный бас даёт мало ударов, зато метких);
    #   (C) контраст «линия / середина» очень высокий.
    frac = use / period - off
    d = frac - np.round(frac)
    w = fit_amps.astype(np.float64)
    w = w / (w.sum() + 1e-12)
    bias = 0.0
    if d.size:
        order = np.argsort(d)
        cw = np.cumsum(w[order])
        bias = float(d[order][min(int(np.searchsorted(cw, 0.5)), d.size - 1)])
        if bias > 0.25:
            bias -= 1.0
        elif bias < -0.25:
            bias += 1.0
    dd = d - bias
    ds = dd - 0.5 * np.round(2.0 * dd)
    off_s = np.abs(ds) * period * HOP / sr
    fit_ratio = float(np.sum(w[off_s < 0.025]))
    stability_ms = 0.0
    if off_s.size:
        order = np.argsort(off_s)
        cw = np.cumsum(w[order])
        j = min(int(np.searchsorted(cw, 0.5)), off_s.size - 1)
        stability_ms = float(off_s[order][j]) * 1000.0 * 1.4826

    from librosa.util import peak_pick

    pk = np.zeros(0, dtype=int)
    thr = float(np.percentile(phase_env, 85))
    if thr > 1e-9:
        pk = peak_pick(phase_env, pre_max=3, post_max=3, pre_avg=10,
                       post_avg=10, delta=thr * 0.25,
                       wait=max(1, int(period / 8)))
        pk = pk[phase_env[pk] >= thr]
    fit_bass = 0.0
    stab_bass = 0.0
    if pk.size >= 4:
        db_ = pk / period - off
        wb = phase_env[pk].astype(np.float64)
        wb = wb / (wb.sum() + 1e-12)
        dsb = db_ - 0.5 * np.round(2.0 * db_)
        off_b = np.abs(dsb) * period * HOP / sr
        fit_bass = float(np.sum(wb[off_b < 0.025]))
        order = np.argsort(off_b)
        cw = np.cumsum(wb[order])
        j = min(int(np.searchsorted(cw, 0.5)), off_b.size - 1)
        stab_bass = float(off_b[order][j]) * 1000.0 * 1.4826

    line_ratio = float(line_e / mid_e) if mid_e > 1e-9 else (
        1.0 if line_e > 1e-9 else 0.0)

    # Независимая проверка темпа: наклон прямой «номер удара → время» по
    # всему треку (медиана разностей квантуется кадром, а МНК — нет).
    # Октава (вдвое быстрее/медленнее) допустима, а вот 2% ошибки — нет.
    tempo_err = 0.0
    if beats.size >= 12 and bpm > 1.0:
        idx = np.arange(beats.size, dtype=np.float64)
        keep = np.ones(beats.size, dtype=bool)
        slope = 0.0
        for _ in range(2):
            if int(keep.sum()) < 8:
                break
            slope, _icpt = np.polyfit(idx[keep], beats[keep], 1)
            resid = beats - (slope * idx + _icpt)
            keep = np.abs(resid) <= 0.5 * period
        if int(keep.sum()) >= 8 and abs(slope) > 1e-6:
            ref = 60.0 * sr / (HOP * abs(float(slope)))
            octave = float(np.log2(ref / bpm))
            tempo_err = abs(octave - round(octave))

    ts = _time_signature(oenv, period)
    dur = y.size / sr

    k0 = int(np.ceil(-off))
    k_end = int(np.floor((oenv.size - 1) / period - off))
    if k_end <= k0:
        raise ValueError("не удалось построить сетку")

    frames = (off + np.arange(k0, k_end + 1, dtype=np.float64)) * period
    beat_times = frames * HOP / sr
    beat_times = beat_times[beat_times < dur - 0.02]

    if beat_times.size < ts + 2:
        raise ValueError("не удалось построить сетку")

    for _ in range(2):
        bf = np.clip(np.round(beat_times * sr / HOP).astype(np.int64),
                     0, oenv.size - 1)
        phase = _downbeat_phase(y, sr, bf, ts, period)
        if phase == 0:
            break
        beat_times = beat_times[phase:]

    beat_times = beat_times[: (beat_times.size // ts) * ts]

    return BeatGrid(
        bpm=bpm,
        offset=float(beat_times[0]),
        beat_times=beat_times,
        downbeats=beat_times[::ts],
        time_signature=ts,
        stability_ms=stability_ms,
        fit_ratio=fit_ratio,
        fit_bass=fit_bass,
        stab_bass=stab_bass,
        line_ratio=line_ratio,
        tempo_err=tempo_err,
        constant=stability_ms <= 20.0,
        raw_beats=beats,
    )
