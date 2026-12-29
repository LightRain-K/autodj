"""Световой движок: приборы, патч, сцены, привязка к музыке.

Идея: свет не «крутит программу», а живёт по тем же событиям, что и звук.
Бит — пульс, такт — шаг, фраза — смена сцены, дроп — вспышка, смена трека —
плавный переход цвета по тональности.

Приборы описываются профилями (набор каналов) и патчем (адрес в линии DMX).
Всё считается в 512-канальном юниверсе, отправка — Art-Net.

Без железа это тоже работает: движок считает юниверс, его можно посмотреть
через /api/lights или вывести в консоль.
"""

from __future__ import annotations

import colorsys
import json
import math
import threading
import time
from dataclasses import dataclass, field

import numpy as np

PROFILES: dict[str, list[str]] = {
    "dimmer": ["dimmer"],
    "strobe": ["dimmer", "rate"],
    "par_rgb": ["dimmer", "r", "g", "b"],
    "par_rgbw": ["dimmer", "r", "g", "b", "w"],
    "par_rgb_strobe": ["dimmer", "r", "g", "b", "strobe", "auto"],
    # типовые реальные раскладки
    "par_3ch": ["r", "g", "b"],
    "par_4ch": ["r", "g", "b", "w"],
    "par_6ch": ["dimmer", "r", "g", "b", "w", "strobe"],
    "par_8ch": ["dimmer", "r", "g", "b", "w", "strobe", "auto", "speed"],
    "dj_par_7ch": ["dimmer", "r", "g", "b", "w", "strobe", "auto"],
    "moving_head": ["pan", "pan_fine", "tilt", "tilt_fine",
                    "dimmer", "r", "g", "b", "strobe"],
    "moving_head_9ch": ["pan", "tilt", "dimmer", "r", "g", "b",
                        "strobe", "gobo", "speed"],
    "moving_head_16ch": ["pan", "pan_fine", "tilt", "tilt_fine", "speed",
                         "dimmer", "r", "g", "b", "w", "color", "gobo",
                         "gobo_rot", "prism", "focus", "strobe"],
    "dimmer_24ch": ["dimmer"] * 24,
}

# роли каналов — из них собирается свой профиль прибора
CHANNEL_ROLES: list[str] = [
    "dimmer", "r", "g", "b", "w", "amber", "uv", "strobe", "auto",
    "pan", "pan_fine", "tilt", "tilt_fine",
    "zoom", "focus", "gobo", "gobo_rot", "prism", "color",
    "speed", "macro", "program", "rate", "extra",
]


def palette_for(camelot: str | None) -> tuple[float, float]:
    """Тональность -> оттенок. Колесо Camelot = колесо цвета.

    12A..12B дают 12 секторов по 30 градусов: треки в соседних тональностях
    светятся соседними цветами, переход по колесу виден и в свете.
    """
    if not camelot or len(camelot) < 2:
        return 0.58, 0.75
    try:
        num = int(camelot[:-1])
    except ValueError:
        return 0.58, 0.75
    hue = ((num - 1) % 12) / 12.0
    sat = 0.85 if camelot[-1].upper() == "A" else 0.6
    return hue, sat


@dataclass
class Fixture:
    name: str
    profile: str
    address: int          # 1-based, как в DMX
    invert: bool = False
    x: float = 0.5        # положение: лево-право, 0..1
    y: float = 0.5        # вертикаль на схеме (совместимость)
    z: float = 0.4        # глубина сцены: 0 — у занавеса, 1 — у края
    h: float = 1.0        # высота: 1 — ферма, 0 — пол (напольный прибор)
    # свой набор каналов: если задан — используется вместо профиля
    channels_override: list[str] | None = None
    universe: int = 1      # линия DMX (1..4)

    @property
    def channels(self) -> list[str]:
        if self.channels_override:
            return list(self.channels_override)
        return PROFILES.get(self.profile, ["dimmer"])

    @property
    def is_floor(self) -> bool:
        return self.h < 0.5

    @property
    def can_move(self) -> bool:
        ch = self.channels
        return "pan" in ch or "tilt" in ch

    def to_dict(self) -> dict:
        out = {"name": self.name, "profile": self.profile,
               "address": int(self.address), "invert": bool(self.invert),
               "x": round(self.x, 4), "y": round(self.y, 4),
               "z": round(self.z, 4), "h": round(self.h, 4),
               "universe": int(self.universe)}
        if self.channels_override:
            out["channels"] = list(self.channels_override)
        return out

    @staticmethod
    def from_dict(d: dict) -> "Fixture":
        _d = dict(d or {})
        y = _fin(_d.get("y"), 0.5)
        profile = str(_d.get("profile") or "par_rgb")
        h_raw = _d.get("h")
        if h_raw is None:
            h = None
        else:
            h = _fin(h_raw, 0.5)
        if h is None or (abs(h - 0.5) < 1e-6 and abs(y - 0.5) < 1e-6):
            # старые файлы: y вниз = пол; «по центру без высоты» — по профилю
            h = max(0.0, min(1.0, 1.0 - y))
            if abs(y - 0.5) < 1e-6:
                h = 0.95 if profile == "moving_head" else 0.18
        ch = _d.get("channels")
        channels = [str(c) for c in ch] if isinstance(ch, list) and ch else None
        try:
            address = int(float(_d.get("address") or 1))
        except (TypeError, ValueError):
            address = 1
        try:
            universe = int(float(_d.get("universe") or 1))
        except (TypeError, ValueError):
            universe = 1
        return Fixture(
            name=str(_d.get("name") or "fx"),
            profile=profile,
            address=max(1, address),
            invert=bool(_d.get("invert", False)),
            x=max(0.0, min(1.0, _fin(_d.get("x"), 0.5))),
            y=max(0.0, min(1.0, y)),
            z=max(0.0, min(1.0, _fin(_d.get("z"), 0.4))),
            h=max(0.0, min(1.0, _fin(h, 0.2))),
            channels_override=channels,
            universe=max(1, universe),
        )


@dataclass
class Scene:
    name: str
    hue: float
    sat: float = 0.8
    val: float = 1.0
    strobe: float = 0.0
    movement: float = 0.0     # амплитуда качания голов


SCENES = {
    "warm":   Scene("warm", 0.07, 0.85, 0.9, 0.0, 0.25),
    "cool":   Scene("cool", 0.58, 0.75, 0.9, 0.0, 0.35),
    "drive":  Scene("drive", 0.75, 0.85, 1.0, 0.0, 0.6),
    "build":  Scene("build", 0.12, 0.9, 1.0, 0.3, 0.5),
    "peak":   Scene("peak", 0.02, 0.95, 1.0, 0.6, 0.45),
    "red":    Scene("red", 0.0, 1.0, 1.0, 0.0, 0.4),
    "blue":   Scene("blue", 0.62, 1.0, 1.0, 0.0, 0.4),
    "white":  Scene("white", 0.0, 0.0, 1.0, 0.0, 0.2),
    "black":  Scene("black", 0.0, 0.0, 0.0, 0.0, 0.0),
}

PRESETS = list(SCENES.keys())


@dataclass
class FixtureState:
    """Состояние отдельного прибора: свой цвет и яркость."""
    hue: float = 0.58
    sat: float = 0.75
    val: float = 0.85
    strobe: float = 0.0
    pan: float = 0.5      # 0..1
    tilt: float = 0.5     # 0..1


@dataclass
class SeqStep:
    """Один шаг секвенции: цвет, яркость, строб, качание."""
    hue: float = 0.58
    sat: float = 0.8
    val: float = 0.9
    strobe: float = 0.0
    movement: float = 0.0

    def to_dict(self) -> dict:
        return {"hue": round(self.hue, 4), "sat": round(self.sat, 4),
                "val": round(self.val, 4), "strobe": round(self.strobe, 4),
                "movement": round(self.movement, 4)}

    @staticmethod
    def from_dict(d: dict) -> "SeqStep":
        _d = dict(d or {})
        return SeqStep(
            hue=_fin(_d.get("hue"), 0.58) % 1.0,
            sat=max(0.0, min(1.0, _fin(_d.get("sat"), 0.8))),
            val=max(0.0, min(1.0, _fin(_d.get("val"), 0.9))),
            strobe=max(0.0, min(1.0, _fin(_d.get("strobe"), 0.0))),
            movement=max(0.0, min(1.0, _fin(_d.get("movement"), 0.0))),
        )


@dataclass
class Sequence:
    """Секвенция: шаги + как их играть.

    mode: `beat` — шаг меняется по ударам (от аудио-движка, не от анализа),
          `time` — шаг меняется по секундам.
    transition: `cut` — резко, `fade` — плавно перетекает в следующий шаг.
    stagger: 0..1 — насколько волной разносить шаги по приборам.
    """
    name: str
    steps: list[SeqStep] = field(default_factory=list)
    mode: str = "beat"          # beat | time
    transition: str = "cut"     # cut | fade
    step_beats: float = 4.0     # длина шага в битах (mode=beat)
    step_seconds: float = 2.0   # длина шага в секундах (mode=time)
    stagger: float = 0.0        # волна по приборам
    direction: str = "forward"  # forward | reverse | bounce | random

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "mode": self.mode,
            "transition": self.transition,
            "step_beats": self.step_beats,
            "step_seconds": self.step_seconds,
            "stagger": self.stagger,
            "direction": self.direction,
            "steps": [s.to_dict() for s in self.steps],
        }

    @staticmethod
    def from_dict(d: dict) -> "Sequence":
        _d = dict(d or {})
        name = str(_d.get("name") or "seq")
        steps = [SeqStep.from_dict(s) for s in (_d.get("steps") or [])]
        return Sequence(
            name=name,
            steps=steps,
            mode=str(_d.get("mode") or "beat"),
            transition=str(_d.get("transition") or "cut"),
            step_beats=float(_d.get("step_beats") or 4.0),
            step_seconds=float(_d.get("step_seconds") or 2.0),
            stagger=float(_d.get("stagger") or 0.0),
            direction=str(_d.get("direction") or "forward"),
        )


def _mix_hue(a: float, b: float, t: float) -> float:
    """Кратчайший путь по цветовому кругу."""
    d = (b - a + 0.5) % 1.0 - 0.5
    return (a + d * t) % 1.0


def _fin(v, default: float = 0.0) -> float:
    """Безопасное число: NaN/inf -> default (обычно 0, то есть в темноту)."""
    try:
        f = float(v)
    except (TypeError, ValueError):
        return default
    return f if math.isfinite(f) else default


# ------------------------------------------------------------------ ключи
def cue_label(cue: dict) -> dict:
    """JSON-метка ключа: look (снимок всех приборов), hold/follow/cut."""
    if not isinstance(cue, dict):
        return {}
    raw = cue.get("label")
    if isinstance(raw, dict):
        return dict(raw)
    if not raw:
        return {}
    try:
        data = json.loads(str(raw))
    except Exception:  # noqa: BLE001
        return {}
    return data if isinstance(data, dict) else {}


def _clamp01(v, default: float = 0.0) -> float:
    return max(0.0, min(1.0, _fin(v, default)))


def _norm_fixture_vals(vals: dict, base: dict | None = None) -> dict:
    """Один прибор снимка: все параметры, недостающие — из base."""
    b = base if isinstance(base, dict) else {}
    bh = _fin(b.get("hue", 0.58), 0.58)
    return {
        "hue": _fin(vals.get("hue", bh), bh) % 1.0,
        "sat": _clamp01(vals.get("sat", b.get("sat", 0.75)),
                        _clamp01(b.get("sat", 0.75), 0.75)),
        "val": _clamp01(vals.get("val", b.get("val", 0.85)),
                        _clamp01(b.get("val", 0.85), 0.85)),
        "strobe": _clamp01(vals.get("strobe", b.get("strobe", 0.0)),
                           _clamp01(b.get("strobe", 0.0), 0.0)),
        "pan": _clamp01(vals.get("pan", b.get("pan", 0.5)),
                        _clamp01(b.get("pan", 0.5), 0.5)),
        "tilt": _clamp01(vals.get("tilt", b.get("tilt", 0.5)),
                         _clamp01(b.get("tilt", 0.5), 0.5)),
    }


def mix_looks(a: dict, b: dict, t: float) -> dict:
    """Линейная интерполяция снимков всех приборов (hue — по кругу)."""
    k = _clamp01(t)
    out: dict = {}
    names = list(dict.fromkeys(list((a or {}).keys())
                               + list((b or {}).keys())))
    for name in names:
        va = (a or {}).get(name)
        vb = (b or {}).get(name)
        if not isinstance(va, dict):
            va = vb
        if not isinstance(vb, dict):
            vb = va
        if not isinstance(va, dict):
            continue
        va = _norm_fixture_vals(va)
        vb = _norm_fixture_vals(vb, va)
        row = {"hue": _mix_hue(va["hue"], vb["hue"], k) % 1.0}
        for key in ("sat", "val", "strobe", "pan", "tilt"):
            row[key] = va[key] + (vb[key] - va[key]) * k
        out[name] = row
    return out


def beat_index(pos: float, bpm: float, grid_offset: float = 0.0) -> int:
    """Номер доли относительно сетки трека (может быть < 0 до первой доли).

    `grid_offset` — время первой сильной доли (как хранится в базе).
    Свет и таймлайн должны считать доли одной функцией, иначе на треках,
    где сетка начинается не с нуля, пульс и секвенции уезжают на секунды.
    """
    b = _fin(bpm, 120.0)
    if b <= 1.0:
        b = 120.0
    beat_len = 60.0 / b
    return int(math.floor((_fin(pos) - _fin(grid_offset)) / beat_len))


# ------------------------------------------------------------------ эффекты
def make_rainbow(steps: int = 12, sat: float = 1.0, val: float = 1.0,
                 name: str = "радуга") -> Sequence:
    """Плавная смена цветов по кругу."""
    n = max(3, int(steps))
    return Sequence(
        name=name,
        steps=[SeqStep(hue=i / n, sat=sat, val=val) for i in range(n)],
        mode="beat", transition="fade", step_beats=4.0, stagger=0.0,
    )


def make_chase(color_a: tuple[float, float, float] = (0.0, 1.0, 1.0),
               color_b: tuple[float, float, float] = (0.0, 0.0, 0.0),
               name: str = "чейс") -> Sequence:
    """Бегущая волна: приборы зажигаются по очереди (через stagger)."""
    return Sequence(
        name=name,
        steps=[
            SeqStep(hue=color_a[0], sat=color_a[1], val=color_a[2]),
            SeqStep(hue=color_b[0], sat=color_b[1], val=color_b[2]),
        ],
        mode="beat", transition="cut", step_beats=1.0, stagger=1.0,
    )


def make_strobe(hue: float = 0.0, sat: float = 1.0, val: float = 1.0,
                name: str = "строб") -> Sequence:
    """Жёсткий строб одним шагом."""
    return Sequence(
        name=name,
        steps=[SeqStep(hue=hue, sat=sat, val=val, strobe=1.0)],
        mode="beat", transition="cut", step_beats=4.0, stagger=0.0,
    )


def make_fill(hue: float = 0.58, sat: float = 1.0, name: str = "наполнение") -> Sequence:
    """Наполнение: приборы добавляются один за другим, потом гаснут."""
    steps = []
    for i in range(4):
        steps.append(SeqStep(hue=hue, sat=sat, val=1.0 if i < 3 else 0.0))
    return Sequence(name=name, steps=steps, mode="beat",
                    transition="fade", step_beats=2.0, stagger=0.0)


def make_meteor(hue: float = 0.6, sat: float = 1.0, name: str = "метеор") -> Sequence:
    """Метеор: яркая голова + затухающий хвост по приборам."""
    return Sequence(
        name=name,
        steps=[
            SeqStep(hue=hue, sat=sat, val=1.0),
            SeqStep(hue=hue, sat=sat * 0.8, val=0.55),
            SeqStep(hue=hue, sat=sat * 0.5, val=0.22),
            SeqStep(hue=hue, sat=sat * 0.2, val=0.0),
        ],
        mode="beat", transition="cut", step_beats=1.0, stagger=1.0,
    )


EFFECT_BUILDERS = {
    "радуга": make_rainbow,
    "чейс": make_chase,
    "строб": make_strobe,
    "наполнение": make_fill,
    "метеор": make_meteor,
}


class LightEngine:
    def __init__(self, fixtures: list[Fixture], bpm: float = 121.0):
        self.fixtures = fixtures
        self.bpm = bpm
        self.universes: dict[int, np.ndarray] = {
            1: np.zeros(512, dtype=np.uint8)}
        self.universe = self.universes[1]   # совместимость: линия 1
        self.pulse = 0.0          # затухающий удар
        self.flash = 0.0          # вспышка на дроп
        self.phase = 0.0          # фаза движения, 0..1 на бит
        self.bar = 0
        self.beat = 0
        self.scene = SCENES["cool"]
        self.hue = 0.58
        self.sat = 0.75
        self.cued = False
        self.states: dict[str, FixtureState] = {
            f.name: FixtureState() for f in fixtures
        }
        # ---- секвенсор ----
        self.sequences: dict[str, Sequence] = {}
        self.seq: Sequence | None = None
        self.seq_index = 0
        self.seq_progress = 0.0   # 0..1 внутри текущего шага
        self._seq_beat_acc = 0.0
        self._seq_dir = 1
        self._last_beat_mono = 0.0
        self._seq_auto_running = False
        # ---- общий выход ----
        self.master = 1.0          # мастер-яркость 0..1
        self.blackout = False      # полное затемнение
        self.strobe_master = 0.0   # общий строб 0..1
        # ручной режим: пока включён, ключи и секвенции не перебивают приборы
        self.manual = False
        self._cue_fade: dict | None = None
        # ручное управление конкретными каналами: {(имя, канал): 0..1}
        self.overrides: dict[tuple[str, str], float] = {}
        # движение голов
        self.move_mode = "none"    # none|swing|circle|figure8|sweep
        self.move_speed = 1.0
        # все изменения состояния идут под этим замком (UI <-> поток DMX)
        self._lk = threading.RLock()
        self._last = time.monotonic()
        # аварийный «тест: всё 100%» — перекрывает сцену/ключ/blackout на 1.2 с
        self.test_full = False

    # ------------------------------------------------------------ секвенции
    def play_sequence(self, name: str, from_start: bool = True) -> bool:
        seq = self.sequences.get(name)
        if seq is None or not seq.steps:
            return False
        with self._lk:
            switching = seq is not self.seq
            self.seq = seq
            self.manual = False
            if (from_start or switching
                    or not (0 <= self.seq_index < len(seq.steps))):
                self.seq_index = 0
                self.seq_progress = 0.0
                self._seq_beat_acc = 0.0
                self._seq_dir = 1
            self._cue_fade = None
        return True

    def stop_sequence(self) -> None:
        with self._lk:
            self.seq = None
            self.seq_progress = 0.0
            self._seq_beat_acc = 0.0
            self._seq_auto_running = False

    def sequence_active(self) -> bool:
        return self.seq is not None

    def step_sequence(self, delta: int = 1) -> None:
        """Ручной шаг вперёд/назад (кнопки ⏮ ⏭)."""
        with self._lk:
            if self.seq is None or not self.seq.steps:
                return
            n = len(self.seq.steps)
            self.seq_index = (self.seq_index + int(delta)) % n
            self.seq_progress = 0.0
            self._seq_beat_acc = 0.0

    def _seq_state(self, index: int) -> tuple[float, float, float, float]:
        """Цвет/яркость/строб прибора с учётом фазы, stagger и перехода."""
        seq = self.seq
        if seq is None or not seq.steps:
            st = self.states.get(self.fixtures[index].name) or FixtureState()
            return st.hue, st.sat, st.val, st.strobe
        n = len(seq.steps)
        prog = self.seq_progress
        if seq.stagger > 0.0 and n > 1:
            prog = (prog + index / max(1, len(self.fixtures)) * seq.stagger) % 1.0

        i0 = self.seq_index % n
        i1 = (i0 + 1) % n
        s0 = seq.steps[i0]
        s1 = seq.steps[i1]

        if seq.transition == "fade":
            t = prog
            hue = _mix_hue(s0.hue, s1.hue, t)
            sat = s0.sat + (s1.sat - s0.sat) * t
            val = s0.val + (s1.val - s0.val) * t
            strobe = s0.strobe + (s1.strobe - s0.strobe) * t
        else:
            # резко: шаг держится до конца, но «волна» сдвигает шаг по приборам
            if seq.stagger > 0.0 and n > 1:
                off = int(round(index / max(1, len(self.fixtures))
                                * seq.stagger * n))
                s0 = seq.steps[(i0 + off) % n]
            hue, sat, val, strobe = s0.hue, s0.sat, s0.val, s0.strobe
        return hue, sat, val, strobe

    def statement_placeholder(self) -> None:
        pass

    def _seq_next_index(self) -> None:
        """Следующий шаг с учётом направления."""
        seq = self.seq
        if seq is None or not seq.steps:
            return
        n = len(seq.steps)
        d = (seq.direction or "forward").lower()
        if n <= 1:
            self.seq_index = 0
            return
        if d == "reverse":
            self.seq_index = (self.seq_index - 1) % n
        elif d == "random":
            import random
            self.seq_index = (self.seq_index + random.randint(1, n - 1)) % n
        elif d == "bounce":
            nxt = self.seq_index + self._seq_dir
            if nxt >= n or nxt < 0:
                self._seq_dir = -self._seq_dir
                nxt = self.seq_index + self._seq_dir
            self.seq_index = max(0, min(n - 1, nxt))
        else:
            self.seq_index = (self.seq_index + 1) % n

    def _advance_seq(self, dt: float) -> None:
        seq = self.seq
        if seq is None or not seq.steps:
            return
        if seq.mode == "time":
            period = max(0.05, float(seq.step_seconds))
            self.seq_progress += dt / period
            while self.seq_progress >= 1.0:
                self.seq_progress -= 1.0
                self._seq_next_index()
        else:
            # по битам: индекс двигают удары, а прогресс тянем плавно,
            # иначе плавные переходы «замирают» между битами
            bpm = max(1.0, _fin(self.bpm, 121.0))
            beat = 60.0 / bpm
            period = max(0.05, beat * max(1.0, float(seq.step_beats)))
            now = time.monotonic()
            recent_beat = (self._last_beat_mono > 0.0
                           and now - self._last_beat_mono <= max(0.25, 1.6 * beat))
            if recent_beat:
                # идут живые удары деки — шаг переключает _on_event(beat)
                self._seq_auto_running = False
                self.seq_progress = min(1.0, self.seq_progress + dt / period)
            else:
                # музыка не играет (или ▶ нажат без трека) — секвенция
                # всё равно идёт в темпе движка, а не «замирает» на шаге 1
                self._seq_auto_running = True
                self.seq_progress += dt / period
                while self.seq_progress >= 1.0:
                    self.seq_progress -= 1.0
                    self._seq_next_index()


    # -------------------------------------------------------------- события
    def on_event(self, ev) -> None:
        with self._lk:
            self._on_event(ev)

    def _on_event(self, ev) -> None:
        if ev.type == "beat":
            self.pulse = 1.0
            try:
                self.beat = int(ev.data.get("beat", 0))
                bar = int(ev.data.get("bar", 0))
            except (TypeError, ValueError):
                self.beat, bar = 0, 0
            self._last_beat_mono = time.monotonic()
            # секвенция в режиме «по битам» шагает от удара движка
            seq = self.seq
            if seq is not None and seq.steps and seq.mode == "beat":
                if self._seq_auto_running:
                    # до этого секвенция шла сама — подхватываем с текущего
                    # шага, не накапливая старую фазу
                    self._seq_auto_running = False
                    self._seq_beat_acc = 0.0
                    self.seq_progress = 0.0
                self._seq_beat_acc += 1.0
                step_len = max(1.0, float(seq.step_beats))
                while self._seq_beat_acc >= step_len:
                    self._seq_beat_acc -= step_len
                    self._seq_next_index()
                self.seq_progress = self._seq_beat_acc / step_len
            if bar > self.bar:
                self.bar = bar
                # смена сцены на границах 8 тактов (не на самом первом такте:
                # до первой сильной доли bar может быть отрицательным)
                if (bar > 0 and bar % 8 == 0
                        and not self.cued and self.seq is None):
                    self._next_scene()
            elif bar < self.bar:
                # перемотка назад — сцену не крутим
                self.bar = bar
        elif ev.type == "drop":
            self.flash = 1.0
            # ручной режим (пэд/ключ) важнее авто-вспышки на дропе
            if not self.manual:
                self._apply_scene(SCENES["peak"])
        elif ev.type == "transition.start":
            self.hue = palette_for(ev.data.get("camelot"))[0]
            self.sat = palette_for(ev.data.get("camelot"))[1]
        elif ev.type == "track.load":
            # не перекрашиваем зал при загрузке трека — это пугает на площадке
            h, s = palette_for(ev.data.get("camelot"))
            self.hue, self.sat = h, s
            self.cued = False
            self._cue_fade = None
            self.stop_sequence()
        elif ev.type == "bpm":
            bpm = _fin(ev.data.get("bpm"), self.bpm)
            if 20.0 <= bpm <= 400.0:
                self.bpm = bpm

    def _apply_scene(self, sc: Scene) -> None:
        self.scene = sc
        self.hue = sc.hue
        self.sat = sc.sat
        for st in self.states.values():
            st.hue, st.sat, st.val = sc.hue, sc.sat, sc.val
            st.strobe = sc.strobe

    # ------------------------------------------------------------ луки
    def capture_look(self) -> dict:
        """Снимок всех приборов: цвет, яркость, строб, pan/tilt."""
        with self._lk:
            out = {}
            for name, st in self.states.items():
                out[name] = {"hue": round(st.hue, 4), "sat": round(st.sat, 4),
                             "val": round(st.val, 4),
                             "strobe": round(st.strobe, 4),
                             "pan": round(st.pan, 4),
                             "tilt": round(st.tilt, 4)}
            return out

    def _write_look(self, look: dict) -> None:
        """Записать значения снимка в состояния приборов (вызывать под _lk)."""
        for name, vals in (look or {}).items():
            st = self.states.get(name)
            if st is None or not isinstance(vals, dict):
                continue
            st.hue = _fin(vals.get("hue", st.hue), st.hue) % 1.0
            st.sat = _clamp01(vals.get("sat", st.sat), st.sat)
            st.val = _clamp01(vals.get("val", st.val), st.val)
            st.strobe = _clamp01(vals.get("strobe", st.strobe), st.strobe)
            st.pan = _clamp01(vals.get("pan", st.pan), st.pan)
            st.tilt = _clamp01(vals.get("tilt", st.tilt), st.tilt)

    def apply_look(self, look: dict, fade: float = 0.0,
                   manual: bool = False) -> None:
        """Поставить снимок приборов (ключ = точка с параметрами)."""
        if not isinstance(look, dict) or not look:
            return
        with self._lk:
            prev = {name: (st.hue, st.sat, st.val, st.strobe, st.pan, st.tilt)
                    for name, st in self.states.items()}
            self._write_look(look)
            dur = _fin(fade, 0.0)
            if dur > 0.02:
                self._cue_fade = {"t0": time.monotonic(), "dur": dur,
                                  "prev": prev}
            else:
                self._cue_fade = None
            self.cued = True
            self.manual = bool(manual)
            self.stop_sequence()

    def resolve_cue_look(self, cue: dict) -> dict:
        """Полный снимок ключа: сохранённый look, иначе сцена (старые ключи)."""
        if not isinstance(cue, dict):
            return {}
        data = cue_label(cue)
        raw = data.get("look")
        if isinstance(raw, dict) and raw:
            with self._lk:
                base = self.capture_look()
                for name, vals in raw.items():
                    if name in base and isinstance(vals, dict):
                        base[name] = _norm_fixture_vals(vals, base[name])
                return base
        # совместимость со старыми ключами-сценами без снимка
        preset = str(cue.get("preset") or "")
        sc = SCENES.get(preset)
        if sc is None:
            return {}
        with self._lk:
            out = {}
            for name, st in self.states.items():
                out[name] = _norm_fixture_vals({
                    "hue": sc.hue, "sat": sc.sat, "val": sc.val,
                    "strobe": sc.strobe, "pan": st.pan, "tilt": st.tilt,
                })
            return out

    def timeline_schedule(self, cues: list | None) -> list[tuple[float, dict]]:
        """Времена срабатывания ключей с учётом hold/follow."""
        ordered = [c for c in (cues or []) if isinstance(c, dict)]
        ordered.sort(key=lambda c: _fin(c.get("t"), 0.0))
        sched: list[tuple[float, dict]] = []
        for i, c in enumerate(ordered):
            t = _fin(c.get("t"), 0.0)
            if i > 0:
                prev = ordered[i - 1]
                pd = cue_label(prev)
                hold = max(0.0, _fin(pd.get("hold"), 0.0))
                if pd.get("follow") and hold > 0:
                    t = _fin(prev.get("t"), 0.0) + hold
                t = max(t, sched[-1][0])
            sched.append((float(t), c))
        return sched

    def timeline_look(self, cues: list | None, pos: float) -> dict | None:
        """Состояние ключей на позиции pos: интерполяция между соседними.

        Время срабатывания учитывает hold/follow; до первого ключа держится
        первый, после последнего — последний. Ключ с cut=True («резко»)
        не интерполируется: стоит предыдущее состояние до его момента.
        """
        sched = self.timeline_schedule(cues)
        if not sched:
            return None
        keys: list[tuple[float, dict, bool]] = []
        with self._lk:
            for t, c in sched:
                look = self.resolve_cue_look(c)
                if look:
                    keys.append((float(t), look,
                                 bool(cue_label(c).get("cut"))))
        if not keys:
            return None
        p = _fin(pos, 0.0)
        if p <= keys[0][0]:
            return keys[0][1]
        if p >= keys[-1][0]:
            return keys[-1][1]
        for i in range(len(keys) - 1):
            t0, l0, _ = keys[i]
            t1, l1, cut1 = keys[i + 1]
            if p <= t0:
                return l0
            if p >= t1:
                continue
            if cut1:
                return l0
            span = t1 - t0
            k = 1.0 if span <= 1e-9 else (p - t0) / span
            return mix_looks(l0, l1, k)
        return keys[-1][1]

    def apply_keyframe(self, look: dict, manual: bool = False) -> bool:
        """Применить готовый кадр (без временного фейда) и включить ключи."""
        if not isinstance(look, dict) or not look:
            return False
        with self._lk:
            self._write_look(look)
            self._cue_fade = None
            self.cued = True
            self.manual = bool(manual)
            if self.seq is not None:
                self.stop_sequence()
            return True

    def apply_timeline(self, cues: list | None, pos: float,
                       manual: bool = False, only_auto: bool = True
                       ) -> dict | None:
        """Применить интерполированное состояние ключей в точке pos."""
        with self._lk:
            if only_auto and self.manual:
                return None
            look = self.timeline_look(cues, pos)
            if not look:
                return None
            self._write_look(look)
            self._cue_fade = None
            self.cued = True
            self.manual = bool(manual)
            if self.seq is not None:
                self.stop_sequence()
            return look

    def apply_scene(self, name: str, fade: float = 0.0,
                    manual: bool = False) -> bool:
        """Поставить сцену по имени (публичный способ, в т.ч. для пэдов)."""
        sc = SCENES.get(name)
        if sc is None:
            return False
        with self._lk:
            prev = {n: (st.hue, st.sat, st.val, st.strobe, st.pan, st.tilt)
                    for n, st in self.states.items()}
            self._apply_scene(sc)
            dur = _fin(fade, 0.0)
            if dur > 0.02:
                self._cue_fade = {"t0": time.monotonic(), "dur": dur,
                                  "prev": prev}
            else:
                self._cue_fade = None
            self.cued = True
            self.manual = bool(manual)
            self.stop_sequence()
        return True

    def apply_cue(self, preset: str, fade: float = 0.0,
                  look: dict | None = None) -> None:
        """Свет-ключ на треке: снимок приборов, сцена или секвенция.

        look — полный снимок (приоритет), потом сцена, потом секвенция.
        """
        if look:
            self.apply_look(look, fade=fade)
            return
        if preset in self.sequences:
            if self.play_sequence(preset):
                self.cued = True
            return
        sc = SCENES.get(preset)
        if sc is None:
            return
        prev = {name: (st.hue, st.sat, st.val, st.strobe, st.pan, st.tilt)
                for name, st in self.states.items()}
        self._apply_scene(sc)
        dur = _fin(fade, 0.0)
        if dur > 0.02:
            self._cue_fade = {"t0": time.monotonic(), "dur": dur,
                              "prev": prev}
        else:
            self._cue_fade = None
        self.cued = True
        self.manual = False
        self.stop_sequence()

    def set_fixture(self, name: str, **kw) -> None:
        st = self.states.get(name)
        if st is None:
            return
        with self._lk:
            # ручная правка выключает секвенцию — иначе непонятно, кто главный
            if self.seq is not None:
                self.seq = None
                self.seq_progress = 0.0
                self._seq_beat_acc = 0.0
            self.manual = True
            # ручное значение должно примениться сразу, а не доигрывать фейд
            self._cue_fade = None
            for k, v in kw.items():
                if not hasattr(st, k):
                    continue
                cur = getattr(st, k)
                val = _fin(v, cur)
                if k == "hue":
                    val = val % 1.0
                elif k in ("sat", "val", "strobe", "pan", "tilt"):
                    val = max(0.0, min(1.0, val))
                setattr(st, k, val)

    def _next_scene(self) -> None:
        order = ["cool", "drive", "warm", "build"]
        names = [n for n in order if n != self.scene.name]
        self._apply_scene(SCENES[names[(self.bar // 8) % len(names)]])

    # -------------------------------------------------------------- отрисовка
    def _hsv_rgb(self, hue: float, sat: float, val: float) -> tuple[int, int, int]:
        r, g, b = colorsys.hsv_to_rgb(_fin(hue) % 1.0,
                                      max(0.0, min(1.0, _fin(sat))),
                                      max(0.0, min(1.0, _fin(val))))
        return int(r * 255), int(g * 255), int(b * 255)

    def _set(self, f: Fixture, ch: str, value: float) -> None:
        """Пишет значение во ВСЕ каналы с этой ролью (dimmer_24ch и т.п.)."""
        chans = f.channels
        if ch not in chans:
            return
        u = int(getattr(f, "universe", 1) or 1)
        arr = self.universes.get(u)
        if arr is None:
            arr = np.zeros(512, dtype=np.uint8)
            self.universes[u] = arr
        v = max(0.0, min(1.0, _fin(value)))
        if f.invert:
            v = 1.0 - v
        byte = int(round(v * 255))
        base = f.address - 1
        for i, role in enumerate(chans):
            if role != ch:
                continue
            idx = base + i
            if 0 <= idx < 512:
                arr[idx] = byte

    def render(self, dt: float | None = None) -> np.ndarray:
        """Отрисовка кадра под замком, чтобы UI не менял состояние в процессе."""
        with self._lk:
            return self._render(dt)

    def _render(self, dt: float | None = None) -> np.ndarray:
        now = time.monotonic()
        dt = (now - self._last) if dt is None else dt
        self._last = now
        dt = max(0.0, min(_fin(dt, 0.0), 0.2))

        # затухания и фаза
        self.pulse *= math.exp(-dt * 7.0)
        self.flash *= math.exp(-dt * 9.0)
        beats_per_sec = max(0.1, _fin(self.bpm, 121.0) / 60.0)
        self.phase = (self.phase + dt * beats_per_sec) % 1.0

        # секвенция в режиме «по времени»
        if self.seq is not None:
            self._advance_seq(dt)

        for arr in self.universes.values():
            arr.fill(0)

        # «тест: всё 100%» — белый на полной яркости поверх сцены/ключа/
        # секвенции/blackout, ничего в состоянии шоу не меняя
        if self.test_full:
            for f in self.fixtures:
                st = self.states.get(f.name) or FixtureState()
                self._render_fixture(f, 1.0, 255, 255, 255, self.scene,
                                     0.0, 0.0, strobe=0.0,
                                     pan=st.pan, tilt=st.tilt)
            return self.universe

        # blackout — полный ноль в линию, приборы не трогаем
        if self.blackout:
            return self.universe
        # плавный переход между ключами
        fade_k = 1.0
        cf = self._cue_fade
        if cf is not None:
            fade_k = min(1.0, (now - cf["t0"]) / max(0.02, cf["dur"]))
            if fade_k >= 1.0:
                self._cue_fade = None

        sc = self.scene
        swing = math.sin(self.phase * 2 * math.pi)
        strobe_rate = 0.5 + 0.5 * math.sin(now * 6.0)

        fixtures = list(self.fixtures)
        states = dict(self.states)
        for idx, f in enumerate(fixtures):
            st = states.get(f.name) or FixtureState()
            pan_use, tilt_use = st.pan, st.tilt
            if self.seq is not None:
                hue, sat, val, strobe = self._seq_state(idx)
            else:
                hue, sat, val, strobe = st.hue, st.sat, st.val, st.strobe
                if cf is not None:
                    prev = cf["prev"].get(f.name)
                    if prev is not None:
                        hue = _mix_hue(prev[0], hue, fade_k)
                        sat = prev[1] + (sat - prev[1]) * fade_k
                        val = prev[2] + (val - prev[2]) * fade_k
                        strobe = prev[3] + (strobe - prev[3]) * fade_k
                        if len(prev) >= 6:
                            # не пишем промежуточное значение обратно в st —
                            # иначе цель перехода теряется
                            pan_use = prev[4] + (pan_use - prev[4]) * fade_k
                            tilt_use = prev[5] + (tilt_use - prev[5]) * fade_k

            # общий строб
            if self.strobe_master > 0.01:
                strobe = max(strobe, self.strobe_master)

            base = val * (0.35 + 0.65 * self.pulse) + 0.2 * self.flash
            intensity = max(0.0, min(1.0, _fin(base)))
            intensity *= max(0.0, min(1.0, _fin(self.master, 1.0)))
            r, g, b = self._hsv_rgb(hue, sat, 1.0)
            # двигаются только приборы, у которых есть pan/tilt
            if getattr(f, "can_move", False) and self.move_mode != "none":
                pan, tilt = self._move_state(st)
                st.pan, st.tilt = pan, tilt
            else:
                pan, tilt = pan_use, tilt_use
            self._render_fixture(f, intensity, r, g, b, sc, swing, strobe_rate,
                                 strobe=strobe, pan=pan, tilt=tilt)

        # ручные переопределения каналов — поверх всего
        if self.overrides:
            by_name = {f.name: f for f in fixtures}
            for (fname, ch), v in list(self.overrides.items()):
                f = by_name.get(fname)
                if f is not None:
                    self._set(f, ch, _fin(v))
        return self.universe

    def _move_state(self, st: FixtureState) -> tuple[float, float]:
        """Pan/tilt голов: автоматическое движение или ручное значение."""
        mode = (self.move_mode or "none").lower()
        if mode == "none":
            return st.pan, st.tilt
        ph = self.phase * 2 * math.pi * max(0.05, float(self.move_speed))
        if mode == "circle":
            return (0.5 + 0.35 * math.cos(ph), 0.5 + 0.25 * math.sin(ph))
        if mode == "figure8":
            return (0.5 + 0.35 * math.sin(ph), 0.5 + 0.25 * math.sin(2 * ph))
        if mode == "sweep":
            return (0.5 + 0.42 * math.sin(ph * 0.5), 0.5)
        # swing
        return (0.5 + 0.40 * math.sin(ph), 0.5 + 0.22 * math.cos(ph))

    def _render_fixture(self, f: Fixture, intensity: float, r: int, g: int, b: int,
                        sc: Scene, swing: float, strobe_rate: float,
                        strobe: float = 0.0,
                        pan: float = 0.5, tilt: float = 0.5) -> None:
        """Пишет в линию любые каналы прибора — по его составу."""
        ch = f.channels
        # 16-битная точность pan/tilt, если прибор её умеет
        pan = max(0.0, min(1.0, pan))
        tilt = max(0.0, min(1.0, tilt))
        pan16 = int(round(pan * 65535))
        tilt16 = int(round(tilt * 65535))
        has_dimmer = "dimmer" in ch
        if has_dimmer:
            self._set(f, "dimmer", intensity)
        # Если есть отдельный dimmer-канал (мастер яркости), цвет пишем на
        # полную — иначе яркость умножается дважды (свет почти гаснет).
        # Если dimmer-канала нет, яркость несёт сам RGB/W.
        cscale = 1.0 if has_dimmer else intensity
        if "w" in ch:
            # белый вынимаем из RGB только у RGBW-приборов; у RGB-прибора
            # sat=0 (белый) иначе превратился бы в чёрный (rgb=0, а w нет)
            wf = min(r, g, b)
            r0, g0, b0, w0 = r - wf, g - wf, b - wf, wf
        else:
            r0, g0, b0, w0 = r, g, b, 0
        for role, raw in (("r", r0), ("g", g0), ("b", b0), ("w", w0)):
            if role in ch:
                self._set(f, role, raw / 255.0 * cscale)
        if "strobe" in ch:
            sv = max(strobe, 1.0 if (not self.test_full and self.flash > 0.6)
                     else 0.0)
            self._set(f, "strobe", sv)
        if "rate" in ch:
            self._set(f, "rate", max(0.0, strobe) * strobe_rate)
        if "auto" in ch:
            self._set(f, "auto", 0.0)
        # голова
        if "pan" in ch:
            self._set(f, "pan", (pan16 >> 8) / 255.0)
        if "pan_fine" in ch:
            self._set(f, "pan_fine", (pan16 & 0xFF) / 255.0)
        if "tilt" in ch:
            self._set(f, "tilt", (tilt16 >> 8) / 255.0)
        if "tilt_fine" in ch:
            self._set(f, "tilt_fine", (tilt16 & 0xFF) / 255.0)
        # прочее — нейтрально, чтобы прибор не «залипал» на прошлом значении
        for role, val in (("color", 0.0), ("gobo", 0.0), ("gobo_rot", 0.5),
                          ("prism", 0.0), ("zoom", 0.5), ("focus", 0.5),
                          ("speed", 0.5), ("macro", 0.0), ("program", 0.0),
                          ("amber", 0.0), ("uv", 0.0), ("extra", 0.0)):
            if role in ch:
                self._set(f, role, val)

    # -------------------------------------------------------------- каналы
    def fixture_by_name(self, name: str):
        for f in self.fixtures:
            if f.name == name:
                return f
        return None

    def channel_value(self, fixture_name: str, ch: str) -> int:
        f = self.fixture_by_name(fixture_name)
        if f is None or ch not in f.channels:
            return 0
        idx = f.address - 1 + f.channels.index(ch)
        if not (0 <= idx < 512):
            return 0
        arr = self.universes.get(int(getattr(f, "universe", 1) or 1))
        if arr is None:
            return 0
        return int(arr[idx])

    def set_override(self, fixture_name: str, ch: str, value01: float) -> None:
        with self._lk:
            self.overrides[(fixture_name, ch)] = max(0.0, min(1.0, _fin(value01)))

    def clear_overrides(self, fixture_name: str | None = None) -> None:
        with self._lk:
            if fixture_name is None:
                self.overrides.clear()
            else:
                for k in [k for k in self.overrides if k[0] == fixture_name]:
                    self.overrides.pop(k, None)

    # -------------------------------------------------------------- инфо
    def snapshot(self) -> dict:
        seq = self.seq
        return {
            "bpm": round(self.bpm, 1),
            "bar": self.bar,
            "scene": self.scene.name,
            "hue": round(self.hue, 3),
            "pulse": round(self.pulse, 3),
            "flash": round(self.flash, 3),
            "master": round(self.master, 3),
            "blackout": bool(self.blackout),
            "manual": bool(self.manual),
            "test_full": bool(self.test_full),
            "strobe_master": round(self.strobe_master, 3),
            "sequence": {
                "name": seq.name if seq else "",
                "index": self.seq_index if seq else -1,
                "steps": len(seq.steps) if seq else 0,
                "mode": seq.mode if seq else "",
                "transition": seq.transition if seq else "",
                "progress": round(self.seq_progress, 3) if seq else 0.0,
            },
            "fixtures": [
                {"name": f.name, "profile": f.profile, "address": f.address,
                 "x": round(f.x, 3), "z": round(f.z, 3), "h": round(f.h, 3),
                 "channels": f.channels}
                for f in self.fixtures
            ],
            "states": {
                name: {"hue": round(st.hue, 3), "sat": round(st.sat, 3),
                       "val": round(st.val, 3), "strobe": round(st.strobe, 3)}
                for name, st in self.states.items()
            },
            "universe": [int(v) for v in self.universe],
        }


def default_fixtures() -> list[Fixture]:
    # 4 напольных PAR по бокам/спереди + голова на ферме
    return [
        Fixture("par-1", "par_rgb_strobe", 1, x=0.10, y=0.72, z=0.75, h=0.20),
        Fixture("par-2", "par_rgb_strobe", 7, x=0.33, y=0.72, z=0.62, h=0.20),
        Fixture("par-3", "par_rgb_strobe", 13, x=0.67, y=0.72, z=0.62, h=0.20),
        Fixture("par-4", "par_rgb_strobe", 19, x=0.90, y=0.72, z=0.75, h=0.20),
        Fixture("spot-5", "moving_head", 25, x=0.50, y=0.20, z=0.30, h=1.00),
    ]
