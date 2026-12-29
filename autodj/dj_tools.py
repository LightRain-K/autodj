"""DJ tool/action schema: единый язык для политики и DSP-рендерера.

Модель не «генерирует переход». Она выдаёт последовательность действий
инструментами: фейдеры, EQ, фильтр, FX, лупы, стемы, сэмплер, макро.
`live.py` (или дифференцируемый микшер) исполняет их с точностью до сэмпла.

Формат одного действия:

    {
      "at_bar": 64.0,
      "tool": "filter_a",
      "target": "A",
      "params": {"cutoff": 0.35, "resonance": 0.2},
      "duration_bars": 4.0,
      "curve": "exponential",
      "quantize": "1/4"
    }
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

# ---------------------------------------------------------------- реестр


def _p(lo: float | None = None, hi: float | None = None,
       default: float | None = None, unit: str = "") -> dict:
    return {"min": lo, "max": hi, "default": default, "unit": unit}


TARGETS = ("A", "B", "MASTER", "BOTH")

# category -> tool -> описание
TOOLS: dict[str, dict[str, Any]] = {
    # ------------------------------------------------------------ транспорт
    "transport.play": {
        "category": "transport", "targets": ("A", "B"),
        "params": {"fade_in": _p(0.0, 8.0, 0.02, "s")},
        "desc": "запустить деку",
    },
    "transport.pause": {
        "category": "transport", "targets": ("A", "B"),
        "params": {"fade_out": _p(0.0, 8.0, 0.02, "s")},
        "desc": "пауза деки",
    },
    "transport.cue": {
        "category": "transport", "targets": ("A", "B"),
        "params": {"position": _p(0.0, None, 0.0, "s")},
        "desc": "перейти в cue/точку",
    },
    "transport.sync": {
        "category": "transport", "targets": ("A", "B"),
        "params": {"phase": _p(0.0, 1.0, 1.0)},
        "desc": "выровнять BPM и фазу",
    },
    "transport.rate": {
        "category": "transport", "targets": ("A", "B"),
        "params": {"rate": _p(-0.5, 0.5, 0.0, "x")},
        "desc": "изменить темп",
    },
    "transport.keylock": {
        "category": "transport", "targets": ("A", "B"),
        "params": {"on": _p(0.0, 1.0, 1.0)},
        "desc": "сохранять тональность",
    },
    "transport.key_shift": {
        "category": "transport", "targets": ("A", "B"),
        "params": {"semitones": _p(-12, 12, 0, "st")},
        "desc": "сдвиг тональности",
    },
    "transport.reverse": {
        "category": "transport", "targets": ("A", "B"),
        "params": {"on": _p(0.0, 1.0, 1.0)},
        "desc": "реверс",
    },
    "transport.scratch": {
        "category": "transport", "targets": ("A", "B"),
        "params": {"speed": _p(-4.0, 4.0, 1.0, "x"),
                   "length": _p(0.05, 2.0, 0.25, "s")},
        "desc": "скретч",
    },
    "transport.backspin": {
        "category": "transport", "targets": ("A", "B"),
        "params": {"length": _p(0.2, 4.0, 1.0, "s"),
                   "curve": _p(0.0, 1.0, 0.5)},
        "desc": "бэкспин",
    },
    "transport.tape_stop": {
        "category": "transport", "targets": ("A", "B"),
        "params": {"length": _p(0.2, 4.0, 0.6, "s"),
                   "curve": _p(0.0, 1.0, 0.5)},
        "desc": "tape stop",
    },

    # ------------------------------------------------------------- микшер
    "mixer.crossfader": {
        "category": "mixer", "targets": ("MASTER",),
        "params": {"value": _p(0.0, 1.0, 0.5),
                   "curve": _p(0.0, 1.0, 0.5)},
        "desc": "кроссфейдер",
    },
    "mixer.channel": {
        "category": "mixer", "targets": ("A", "B"),
        "params": {"value": _p(0.0, 1.0, 1.0)},
        "desc": "канальный фейдер",
    },
    "mixer.trim": {
        "category": "mixer", "targets": ("A", "B"),
        "params": {"db": _p(-24.0, 12.0, 0.0, "dB")},
        "desc": "гейн канала",
    },
    "mixer.master": {
        "category": "mixer", "targets": ("MASTER",),
        "params": {"value": _p(0.0, 1.0, 0.9)},
        "desc": "мастер",
    },
    "mixer.cue_mix": {
        "category": "mixer", "targets": ("MASTER",),
        "params": {"value": _p(0.0, 1.0, 0.0)},
        "desc": "баланс cue/мастер",
    },

    # ---------------------------------------------------------------- EQ
    "eq.low": {
        "category": "eq", "targets": ("A", "B"),
        "params": {"db": _p(-24.0, 12.0, 0.0, "dB"),
                   "kill": _p(0.0, 1.0, 0.0)},
        "desc": "низ",
    },
    "eq.mid": {
        "category": "eq", "targets": ("A", "B"),
        "params": {"db": _p(-24.0, 12.0, 0.0, "dB"),
                   "kill": _p(0.0, 1.0, 0.0)},
        "desc": "середина",
    },
    "eq.high": {
        "category": "eq", "targets": ("A", "B"),
        "params": {"db": _p(-24.0, 12.0, 0.0, "dB"),
                   "kill": _p(0.0, 1.0, 0.0)},
        "desc": "верх",
    },
    "eq.isolator": {
        "category": "eq", "targets": ("A", "B"),
        "params": {"low": _p(0.0, 1.0, 1.0),
                   "mid": _p(0.0, 1.0, 1.0),
                   "high": _p(0.0, 1.0, 1.0)},
        "desc": "трёхполосный изолятор",
    },

    # ------------------------------------------------------------ фильтры
    "filter.lpf": {
        "category": "filter", "targets": ("A", "B"),
        "params": {"cutoff": _p(0.0, 1.0, 1.0),
                   "resonance": _p(0.0, 1.0, 0.2)},
        "desc": "low-pass",
    },
    "filter.hpf": {
        "category": "filter", "targets": ("A", "B"),
        "params": {"cutoff": _p(0.0, 1.0, 0.0),
                   "resonance": _p(0.0, 1.0, 0.2)},
        "desc": "high-pass",
    },
    "filter.comb": {
        "category": "filter", "targets": ("A", "B"),
        "params": {"freq": _p(0.0, 1.0, 0.5),
                   "feedback": _p(0.0, 0.95, 0.3)},
        "desc": "comb-фильтр",
    },
    "filter.formant": {
        "category": "filter", "targets": ("A", "B"),
        "params": {"vowel": _p(0.0, 1.0, 0.5),
                   "morph": _p(0.0, 1.0, 0.0)},
        "desc": "formant-фильтр",
    },

    # ---------------------------------------------------------------- FX
    "fx.echo": {
        "category": "fx", "targets": ("A", "B"),
        "params": {"time": _p(0.01, 2.0, 0.25, "s"),
                   "feedback": _p(0.0, 0.95, 0.45),
                   "mix": _p(0.0, 1.0, 0.4),
                   "pingpong": _p(0.0, 1.0, 0.0)},
        "desc": "эхо/дилей",
    },
    "fx.reverb": {
        "category": "fx", "targets": ("A", "B"),
        "params": {"size": _p(0.0, 1.0, 0.5),
                   "decay": _p(0.0, 1.0, 0.5),
                   "mix": _p(0.0, 1.0, 0.3)},
        "desc": "реверб",
    },
    "fx.flanger": {
        "category": "fx", "targets": ("A", "B"),
        "params": {"rate": _p(0.01, 10.0, 0.5, "Hz"),
                   "depth": _p(0.0, 1.0, 0.5),
                   "feedback": _p(0.0, 0.95, 0.3)},
        "desc": "флангер",
    },
    "fx.phaser": {
        "category": "fx", "targets": ("A", "B"),
        "params": {"rate": _p(0.01, 10.0, 0.3, "Hz"),
                   "depth": _p(0.0, 1.0, 0.5),
                   "feedback": _p(0.0, 0.95, 0.2)},
        "desc": "фейзер",
    },
    "fx.chorus": {
        "category": "fx", "targets": ("A", "B"),
        "params": {"rate": _p(0.01, 10.0, 0.5, "Hz"),
                   "depth": _p(0.0, 1.0, 0.3),
                   "mix": _p(0.0, 1.0, 0.4)},
        "desc": "хорус",
    },
    "fx.beat_repeat": {
        "category": "fx", "targets": ("A", "B"),
        "params": {"length": _p(0.03125, 2.0, 0.25, "beats"),
                   "grid": _p(0.0, 1.0, 0.5),
                   "chance": _p(0.0, 1.0, 1.0)},
        "desc": "beat repeat / roll",
    },
    "fx.gate": {
        "category": "fx", "targets": ("A", "B"),
        "params": {"rate": _p(0.25, 32.0, 4.0, "Hz"),
                   "depth": _p(0.0, 1.0, 1.0)},
        "desc": "гейт",
    },
    "fx.stutter": {
        "category": "fx", "targets": ("A", "B"),
        "params": {"rate": _p(0.25, 32.0, 8.0, "Hz"),
                   "length": _p(0.01, 0.5, 0.06, "s")},
        "desc": "статтер",
    },
    "fx.slicer": {
        "category": "fx", "targets": ("A", "B"),
        "params": {"pattern": _p(0.0, 1.0, 0.5),
                   "mix": _p(0.0, 1.0, 0.7)},
        "desc": "slicer",
    },
    "fx.crush": {
        "category": "fx", "targets": ("A", "B"),
        "params": {"bits": _p(4.0, 16.0, 8.0),
                   "rate": _p(0.05, 1.0, 0.5)},
        "desc": "bitcrush",
    },
    "fx.tremolo": {
        "category": "fx", "targets": ("A", "B"),
        "params": {"rate": _p(0.1, 20.0, 4.0, "Hz"),
                   "depth": _p(0.0, 1.0, 0.5)},
        "desc": "тремоло",
    },
    "fx.autopan": {
        "category": "fx", "targets": ("A", "B"),
        "params": {"rate": _p(0.01, 10.0, 0.25, "Hz"),
                   "depth": _p(0.0, 1.0, 0.5)},
        "desc": "автопан",
    },
    "fx.ringmod": {
        "category": "fx", "targets": ("A", "B"),
        "params": {"freq": _p(1.0, 5000.0, 200.0, "Hz"),
                   "mix": _p(0.0, 1.0, 0.5)},
        "desc": "ring modulation",
    },
    "fx.distortion": {
        "category": "fx", "targets": ("A", "B"),
        "params": {"drive": _p(0.0, 1.0, 0.3),
                   "tone": _p(0.0, 1.0, 0.5)},
        "desc": "дисторшн/сатурация",
    },
    "fx.sidechain": {
        "category": "fx", "targets": ("A", "B"),
        "params": {"depth": _p(0.0, 1.0, 0.5),
                   "rate": _p(0.25, 8.0, 2.0, "Hz")},
        "desc": "сайдчейн",
    },
    "fx.freeze": {
        "category": "fx", "targets": ("A", "B"),
        "params": {"on": _p(0.0, 1.0, 1.0),
                   "type": _p(0.0, 1.0, 0.5)},
        "desc": "freeze реверба/дилея",
    },
    "fx.resonator": {
        "category": "fx", "targets": ("A", "B"),
        "params": {"freq": _p(20.0, 5000.0, 440.0, "Hz"),
                   "decay": _p(0.0, 1.0, 0.5),
                   "mix": _p(0.0, 1.0, 0.4)},
        "desc": "резонатор",
    },
    "fx.freqshift": {
        "category": "fx", "targets": ("A", "B"),
        "params": {"shift": _p(-500.0, 500.0, 20.0, "Hz"),
                   "mix": _p(0.0, 1.0, 0.4)},
        "desc": "frequency shifter",
    },
    "fx.pitchshift": {
        "category": "fx", "targets": ("A", "B"),
        "params": {"semitones": _p(-24, 24, 0, "st"),
                   "mix": _p(0.0, 1.0, 0.4)},
        "desc": "pitch shifter",
    },
    "fx.granular": {
        "category": "fx", "targets": ("A", "B"),
        "params": {"size": _p(0.01, 0.5, 0.1, "s"),
                   "density": _p(0.1, 50.0, 10.0, "Hz"),
                   "mix": _p(0.0, 1.0, 0.5)},
        "desc": "гранулярный freeze",
    },

    # -------------------------------------------------------------- лупы
    "loop.in": {
        "category": "loop", "targets": ("A", "B"),
        "params": {"length": _p(0.125, 16.0, 4.0, "beats")},
        "desc": "включить луп",
    },
    "loop.out": {
        "category": "loop", "targets": ("A", "B"),
        "params": {},
        "desc": "выключить луп",
    },
    "loop.half": {
        "category": "loop", "targets": ("A", "B"),
        "params": {},
        "desc": "половина лупа",
    },
    "loop.double": {
        "category": "loop", "targets": ("A", "B"),
        "params": {},
        "desc": "двойной луп",
    },
    "loop.roll": {
        "category": "loop", "targets": ("A", "B"),
        "params": {"length": _p(0.03125, 2.0, 0.25, "beats")},
        "desc": "ролл",
    },
    "loop.slip": {
        "category": "loop", "targets": ("A", "B"),
        "params": {"on": _p(0.0, 1.0, 1.0)},
        "desc": "slip loop",
    },

    # ------------------------------------------------------------- стемы
    "stem.vocal": {
        "category": "stem", "targets": ("A", "B"),
        "params": {"gain": _p(0.0, 1.0, 1.0)},
        "desc": "вокал",
    },
    "stem.drums": {
        "category": "stem", "targets": ("A", "B"),
        "params": {"gain": _p(0.0, 1.0, 1.0)},
        "desc": "барабаны",
    },
    "stem.bass": {
        "category": "stem", "targets": ("A", "B"),
        "params": {"gain": _p(0.0, 1.0, 1.0)},
        "desc": "бас",
    },
    "stem.other": {
        "category": "stem", "targets": ("A", "B"),
        "params": {"gain": _p(0.0, 1.0, 1.0)},
        "desc": "остальное",
    },
    "stem.swap_vocal": {
        "category": "stem", "targets": ("A", "B"),
        "params": {"duration_bars": _p(0.25, 32.0, 8.0, "bars")},
        "desc": "своп вокала",
    },
    "stem.swap_bass": {
        "category": "stem", "targets": ("A", "B"),
        "params": {"duration_bars": _p(0.25, 32.0, 8.0, "bars")},
        "desc": "своп баса",
    },
    "stem.acapella": {
        "category": "stem", "targets": ("A", "B"),
        "params": {"gain": _p(0.0, 1.0, 1.0)},
        "desc": "акапелла",
    },

    # ------------------------------------------------------------ сэмплер
    "sampler.one_shot": {
        "category": "sampler", "targets": ("MASTER",),
        "params": {"slot": _p(0, 7, 0), "gain": _p(0.0, 1.0, 0.8),
                   "pan": _p(-1.0, 1.0, 0.0)},
        "desc": "ван-шот",
    },
    "sampler.loop": {
        "category": "sampler", "targets": ("MASTER",),
        "params": {"slot": _p(0, 7, 0), "gain": _p(0.0, 1.0, 0.8)},
        "desc": "сэмплерный луп",
    },
    "sampler.acapella": {
        "category": "sampler", "targets": ("MASTER",),
        "params": {"slot": _p(0, 7, 0), "gain": _p(0.0, 1.0, 0.8)},
        "desc": "акапелла из сэмплера",
    },
    "sampler.fx_hit": {
        "category": "sampler", "targets": ("MASTER",),
        "params": {"slot": _p(0, 7, 0), "gain": _p(0.0, 1.0, 0.8)},
        "desc": "FX-хит",
    },

    # ------------------------------------------------------------- макро
    "macro.bass_swap": {
        "category": "macro", "targets": ("A", "B"),
        "params": {"duration_bars": _p(0.5, 32.0, 8.0, "bars")},
        "desc": "бас-своп",
    },
    "macro.filter_out": {
        "category": "macro", "targets": ("A",),
        "params": {"duration_bars": _p(0.25, 32.0, 4.0, "bars"),
                   "type": _p(0.0, 1.0, 0.0)},
        "desc": "вывести фильтром",
    },
    "macro.echo_out": {
        "category": "macro", "targets": ("A",),
        "params": {"duration_bars": _p(0.25, 16.0, 2.0, "bars")},
        "desc": "эхо-выход",
    },
    "macro.loop_cut": {
        "category": "macro", "targets": ("A",),
        "params": {"loop_beats": _p(0.25, 8.0, 1.0, "beats")},
        "desc": "луп + рубка",
    },
    "macro.start_at_drop": {
        "category": "macro", "targets": ("B",),
        "params": {"quantize": _p(0.25, 16.0, 4.0, "bars")},
        "desc": "вход B с дропа",
    },
    "macro.vocal_over": {
        "category": "macro", "targets": ("A", "B"),
        "params": {"duration_bars": _p(1.0, 32.0, 8.0, "bars")},
        "desc": "акапелла B поверх A",
    },
    "macro.drum_loop": {
        "category": "macro", "targets": ("A",),
        "params": {"loop_beats": _p(0.5, 8.0, 2.0, "beats")},
        "desc": "drum-луп",
    },
    "macro.double_drop": {
        "category": "macro", "targets": ("A", "B"),
        "params": {"quantize": _p(0.25, 16.0, 4.0, "bars")},
        "desc": "двойной дроп",
    },
    "macro.backspin": {
        "category": "macro", "targets": ("A",),
        "params": {"length": _p(0.2, 4.0, 1.0, "s")},
        "desc": "бэкспин",
    },
    "macro.tape_stop": {
        "category": "macro", "targets": ("A",),
        "params": {"length": _p(0.2, 4.0, 0.6, "s")},
        "desc": "tape stop",
    },
    "macro.filter_in": {
        "category": "macro", "targets": ("B",),
        "params": {"duration_bars": _p(0.25, 16.0, 4.0, "bars")},
        "desc": "B входит через фильтр",
    },
    "macro.build_up": {
        "category": "macro", "targets": ("A", "B"),
        "params": {"duration_bars": _p(1.0, 32.0, 8.0, "bars")},
        "desc": "райзер + фильтр + снятие",
    },
    "macro.breakdown_blend": {
        "category": "macro", "targets": ("A", "B"),
        "params": {"duration_bars": _p(1.0, 64.0, 16.0, "bars")},
        "desc": "длинный бленд в брейкдауне",
    },
}

CURVES = ("linear", "exponential", "logarithmic", "s_curve", "hold")
QUANTIZE = ("1/32", "1/16", "1/8", "1/4", "1/2", "1", "2", "4", "8", "16",
            "bar", "phrase")


def tool_names(category: str | None = None) -> list[str]:
    if category is None:
        return sorted(TOOLS)
    return sorted(k for k, v in TOOLS.items() if v["category"] == category)


def default_params(tool: str) -> dict:
    spec = TOOLS.get(tool)
    if not spec:
        return {}
    out = {}
    for name, p in spec.get("params", {}).items():
        if p.get("default") is not None:
            out[name] = p["default"]
        elif p.get("min") is not None:
            out[name] = p["min"]
    return out


def clamp(tool: str, params: dict) -> dict:
    spec = TOOLS.get(tool, {}).get("params", {})
    out = dict(params)
    for name, p in spec.items():
        if name not in out:
            continue
        try:
            v = float(out[name])
        except (TypeError, ValueError):
            continue
        if p.get("min") is not None:
            v = max(float(p["min"]), v)
        if p.get("max") is not None:
            v = min(float(p["max"]), v)
        out[name] = v
    return out


@dataclass
class Action:
    at_bar: float
    tool: str
    target: str = "A"
    params: dict = field(default_factory=dict)
    duration_bars: float = 0.0
    curve: str = "linear"
    quantize: str = "1/4"

    def validate(self) -> list[str]:
        errs: list[str] = []
        spec = TOOLS.get(self.tool)
        if spec is None:
            return [f"unknown tool: {self.tool}"]
        if self.target not in spec.get("targets", TARGETS):
            errs.append(f"{self.tool}: bad target {self.target}")
        if self.curve not in CURVES:
            errs.append(f"{self.tool}: bad curve {self.curve}")
        if self.quantize not in QUANTIZE:
            errs.append(f"{self.tool}: bad quantize {self.quantize}")
        if self.at_bar < 0:
            errs.append(f"{self.tool}: at_bar < 0")
        if self.duration_bars < 0:
            errs.append(f"{self.tool}: duration_bars < 0")
        for name, p in spec.get("params", {}).items():
            if name not in self.params:
                continue
            try:
                v = float(self.params[name])
            except (TypeError, ValueError):
                errs.append(f"{self.tool}.{name}: not a number")
                continue
            if p.get("min") is not None and v < float(p["min"]):
                errs.append(f"{self.tool}.{name}: {v} < {p['min']}")
            if p.get("max") is not None and v > float(p["max"]):
                errs.append(f"{self.tool}.{name}: {v} > {p['max']}")
        return errs

    def to_dict(self) -> dict:
        return {
            "at_bar": self.at_bar,
            "tool": self.tool,
            "target": self.target,
            "params": self.params,
            "duration_bars": self.duration_bars,
            "curve": self.curve,
            "quantize": self.quantize,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "Action":
        return cls(
            at_bar=float(d.get("at_bar") or 0.0),
            tool=str(d.get("tool") or ""),
            target=str(d.get("target") or "A"),
            params=dict(d.get("params") or {}),
            duration_bars=float(d.get("duration_bars") or 0.0),
            curve=str(d.get("curve") or "linear"),
            quantize=str(d.get("quantize") or "1/4"),
        )


@dataclass
class ActionSequence:
    actions: list[Action] = field(default_factory=list)
    macro: str = ""

    def validate(self) -> list[str]:
        errs: list[str] = []
        for a in self.actions:
            errs.extend(a.validate())
        return errs

    def sorted(self) -> "ActionSequence":
        return ActionSequence(
            sorted(self.actions, key=lambda a: a.at_bar), self.macro)

    def to_dict(self) -> dict:
        return {"macro": self.macro,
                "actions": [a.to_dict() for a in self.actions]}

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, indent=1)

    @classmethod
    def from_dict(cls, d: dict) -> "ActionSequence":
        return cls([Action.from_dict(x) for x in d.get("actions") or []],
                   str(d.get("macro") or ""))

    @classmethod
    def load(cls, path: str | Path) -> "ActionSequence":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


# ---------------------------------------------------------------- макро


def expand_macro(name: str, at_bar: float = 0.0,
                 duration_bars: float = 8.0,
                 params: dict | None = None) -> ActionSequence:
    """Разворачивает макро в базовые действия. Это стартовый набор."""
    p = dict(params or {})
    dur = float(p.get("duration_bars", duration_bars) or duration_bars)
    a: list[Action] = []

    if name == "bass_swap":
        a = [
            Action(at_bar, "eq.low", "A", {"db": -24.0}, dur),
            Action(at_bar, "eq.low", "B", {"db": -24.0}, 0.0),
            Action(at_bar, "eq.low", "B", {"db": 0.0}, max(1.0, dur * 0.5)),
        ]
    elif name == "filter_out":
        a = [Action(at_bar, "filter.lpf", "A",
                    {"cutoff": 1.0, "resonance": 0.2}, 0.0),
             Action(at_bar + 0.01, "filter.lpf", "A",
                    {"cutoff": 0.05, "resonance": 0.2}, dur)]
    elif name == "filter_in":
        a = [Action(at_bar, "filter.hpf", "B",
                    {"cutoff": 0.4, "resonance": 0.2}, 0.0),
             Action(at_bar + 0.01, "filter.hpf", "B",
                    {"cutoff": 0.0, "resonance": 0.2}, dur)]
    elif name == "echo_out":
        a = [Action(at_bar, "fx.echo", "A",
                    {"time": 0.25, "feedback": 0.55, "mix": 0.0}, 0.0),
             Action(at_bar + 0.01, "fx.echo", "A",
                    {"time": 0.25, "feedback": 0.55, "mix": 0.5}, dur),
             Action(at_bar + dur, "mixer.channel", "A", {"value": 0.0}, 0.1)]
    elif name == "loop_cut":
        beats = float(p.get("loop_beats", 1.0))
        a = [Action(at_bar, "loop.in", "A", {"length": beats}, 0.0),
             Action(at_bar + dur, "mixer.channel", "A", {"value": 0.0}, 0.05)]
    elif name == "drum_loop":
        beats = float(p.get("loop_beats", 2.0))
        a = [Action(at_bar, "stem.vocal", "A", {"gain": 0.0}, 0.05),
             Action(at_bar, "stem.bass", "A", {"gain": 0.0}, 0.05),
             Action(at_bar, "loop.in", "A", {"length": beats}, 0.0)]
    elif name == "vocal_over":
        a = [Action(at_bar, "stem.vocal", "A", {"gain": 0.0}, 0.1),
             Action(at_bar, "stem.vocal", "B", {"gain": 0.0}, 0.0),
             Action(at_bar + 0.01, "stem.vocal", "B", {"gain": 1.0}, 0.1)]
    elif name == "start_at_drop":
        a = [Action(at_bar, "transport.play", "B", {"fade_in": 0.02}, 0.0)]
    elif name == "double_drop":
        a = [Action(at_bar, "transport.play", "B", {"fade_in": 0.02}, 0.0),
             Action(at_bar, "mixer.crossfader", "MASTER", {"value": 0.5}, 0.05)]
    elif name == "backspin":
        a = [Action(at_bar, "transport.backspin", "A",
                    {"length": float(p.get("length", 1.0))}, 0.0)]
    elif name == "tape_stop":
        a = [Action(at_bar, "transport.tape_stop", "A",
                    {"length": float(p.get("length", 0.6))}, 0.0)]
    elif name == "build_up":
        a = [Action(at_bar, "filter.hpf", "A",
                    {"cutoff": 0.0, "resonance": 0.2}, 0.0),
             Action(at_bar + 0.01, "filter.hpf", "A",
                    {"cutoff": 0.6, "resonance": 0.2}, dur),
             Action(at_bar + dur, "mixer.channel", "B", {"value": 1.0}, 0.05)]
    elif name == "breakdown_blend":
        a = [Action(at_bar, "mixer.crossfader", "MASTER", {"value": 0.5}, dur),
             Action(at_bar, "eq.low", "B", {"db": -24.0}, 0.0),
             Action(at_bar + dur * 0.5, "eq.low", "B", {"db": 0.0}, dur * 0.5)]
    else:
        # неизвестное макро — одно действие-заглушка
        a = [Action(at_bar, name if name in TOOLS else "mixer.channel",
                    "A", p, dur)]
    return ActionSequence(a, name).sorted()


def describe_tools(category: str | None = None) -> str:
    lines = []
    for name in tool_names(category):
        spec = TOOLS[name]
        params = ", ".join(
            f"{k}[{v.get('min')}..{v.get('max')}]" for k, v in
            spec.get("params", {}).items())
        lines.append(f"- {name}: {spec.get('desc')} ({params})")
    return "\n".join(lines)


def schema() -> dict:
    return {
        "targets": list(TARGETS),
        "curves": list(CURVES),
        "quantize": list(QUANTIZE),
        "tools": TOOLS,
    }


def main(argv: list[str] | None = None) -> int:
    import argparse

    p = argparse.ArgumentParser("dj_tools")
    p.add_argument("--schema", default="data/dj_tools_schema.json")
    p.add_argument("--macro", default="")
    args = p.parse_args(argv)
    Path(args.schema).parent.mkdir(parents=True, exist_ok=True)
    Path(args.schema).write_text(
        json.dumps(schema(), ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"schema: {args.schema} ({len(TOOLS)} tools)")
    if args.macro:
        seq = expand_macro(args.macro)
        print(seq.to_json())
        errs = seq.validate()
        print("errors:", errs or "none")
    return 0


__all__ = [
    "TOOLS", "CURVES", "QUANTIZE", "TARGETS", "Action", "ActionSequence",
    "tool_names", "default_params", "clamp", "expand_macro", "describe_tools",
    "schema",
]


if __name__ == "__main__":
    raise SystemExit(main())

