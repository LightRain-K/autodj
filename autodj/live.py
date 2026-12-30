"""Планирование и запуск перехода на живом микшере.

Одна функция для приложения и для рендера клипов оценки: рецепт один и тот
же, поэтому оценка соответствует тому, что реально играет движок.
"""

from __future__ import annotations

import json
import math
import os

import numpy as np

from .transition import decide, section_at


def _deck_duration(deck) -> float:
    try:
        if getattr(deck, "buf", None) is not None:
            return float(deck.duration())
    except Exception:  # noqa: BLE001
        pass
    try:
        return float(deck.duration())
    except Exception:  # noqa: BLE001
        return 0.0


def _deck_seconds(deck, sr: float) -> float:
    try:
        return float(deck.seconds())
    except Exception:  # noqa: BLE001
        pass
    try:
        return float(getattr(deck, "pos", 0.0)) / max(1.0, float(sr))
    except Exception:  # noqa: BLE001
        return 0.0


def _entry_pos(b_meta: dict, entry: str, bar_b: float) -> float:
    mix_in = float(b_meta.get("mix_in") or 0.0)
    drop = float(b_meta.get("drop_at") or b_meta.get("drop") or 0.0)
    if entry in ("mix_in", "intro_end", ""):
        return mix_in
    if entry == "drop":
        return drop if drop > 0.0 else mix_in
    if entry == "mix_in+4":
        return mix_in + 4.0 * bar_b
    if entry == "mix_in+8":
        return mix_in + 8.0 * bar_b
    if entry == "mix_in+16":
        return mix_in + 16.0 * bar_b
    if entry in ("high", "breakdown", "outro"):
        try:
            sections = json.loads(b_meta.get("sections_json") or "[]")
        except Exception:
            sections = []
        for s in sections:
            if str(s.get("label") or "") == entry:
                return float(s.get("start") or 0.0)
        return drop if drop > 0.0 else mix_in
    return mix_in


def schedule_anchor_transition(mixer, a_meta: dict, b_meta: dict,
                               joint: dict, which: str = "A",
                               at_seconds: float | None = None) -> dict:
    """Ставит переход по Anchor Alignment с независимыми кривыми.

    joint: point, start_b, bars, archetype, target_b.
    В отличие от schedule_transition не сводит всё к одному кроссфейдеру:
    A и B получают свои gain-огибающие, а низ B входит прибранным.
    """
    from .archetypes import choose_archetype, curve

    if not a_meta or not b_meta or not joint:
        return {}
    a_deck = mixer.A if which == "A" else mixer.B
    b_which = "B" if which == "A" else "A"
    b_deck = mixer.B if which == "A" else mixer.A
    bpm_a = float(a_meta.get("bpm") or 120.0) * max(0.01, a_deck.rate)
    bpm_b = float(b_meta.get("bpm") or 120.0)
    raw = bpm_a / bpm_b if bpm_b > 0 else 1.0
    stems_on = bool(getattr(a_deck, "st_on", False)
                    or getattr(b_deck, "st_on", False))
    # keylock доступен (не стемы и не выключен пользователем): точная
    # синхронизация до ±5%; иначе питч слышен — клампим ±2.5%, а расхождение
    # бочек за длинный фейд не даём копиться выбором короткого перехода выше.
    keylock_ok = bool(getattr(b_deck, "keylock", True)) and not stems_on
    if os.environ.get("AUTODJ_NO_STRETCH"):
        rate_b = 1.0
    elif abs(raw - 1.0) <= 0.05:
        rate_b = raw if keylock_ok else min(1.025, max(0.975, raw))
    else:
        rate_b = 1.0
    now = mixer.samples / mixer.sr
    bar = 4 * 60.0 / max(1.0, bpm_a)
    bars = max(2, int(joint.get("bars") or 8))
    fade = max(0.3, bars * bar)
    point = float(joint.get("point") or 0.0)
    at_out = float(at_seconds if at_seconds is not None else point)
    at_out = max(at_out, now + 0.03)
    from .align_fix import fix_timing

    fixed = fix_timing(a_meta, b_meta, point,
                       float(joint.get("start_b") or 0.0),
                       at_seconds, bpm_a, bpm_b,
                       rate_a=max(0.01, a_deck.rate), now=now)
    point = fixed["point"]
    at_out = fixed["at_out"]
    start_b = fixed["start_b"]
    # если переданное время старта не совпадает с позицией A (например,
    # аварийный переход у конца трека/старый joint) — доверяем фактическим
    # часам деки, иначе A обрывается посреди фейда
    dur_a_now = _deck_duration(a_deck)
    if at_seconds is not None and dur_a_now > 0:
        pred_pos = _deck_seconds(a_deck, mixer.sr) + max(0.0, at_out - now) * max(0.01, a_deck.rate)
        pred_pos = max(0.0, min(pred_pos, max(0.0, dur_a_now - 0.05)))
        if abs(pred_pos - point) > 1.0:
            point = pred_pos
    # фактическая длительность B из буфера важнее устаревшей меты
    dur_b_real = _deck_duration(b_deck) if getattr(b_deck, "buf", None) is not None else 0.0
    dur_b_meta = float(b_meta.get("duration") or 0.0)
    dur_b = max(dur_b_real, dur_b_meta) if dur_b_real > 0 else dur_b_meta
    if dur_b > 0:
        start_b = min(start_b, max(0.0, dur_b - 2.0))
    # фейд не может быть длиннее остатка A или B — иначе обрыв/тишина
    rem_a = max(0.0, (dur_a_now - point) / max(0.01, a_deck.rate)) \
        if dur_a_now > 0 else 1e9
    rem_b = max(0.0, (dur_b - start_b) / max(0.01, rate_b)) \
        if dur_b > 0 else 1e9
    max_fade = max(0.25, min(rem_a, rem_b) * 0.92)
    if fade > max_fade:
        fade = max_fade
    arch = str(joint.get("archetype") or choose_archetype(
        bars, float(joint.get("vocal") or 0.0), 0, 0.0))
    # гармония по окнам перехода: при реальном (а не «выбранном из 12»)
    # конфликте ключей прячем стык фильтром
    key_sim = None
    try:
        from .harmony import chroma, compat

        ba = getattr(a_deck, "buf", None)
        bb = getattr(b_deck, "buf", None)
        if ba is not None and bb is not None:
            ca = chroma(ba, mixer.sr, point, min(fade, 8.0))
            cb = chroma(bb, mixer.sr, start_b, min(fade, 8.0))
            res = compat(ca, cb, rate_b)
            key_sim = res[0] if res else None
    except Exception:  # noqa: BLE001
        key_sim = None
    if (key_sim is not None and key_sim < 0.5
            and arch in ("smooth_bass_swap", "vocal_safe_short")):
        arch = "filter_blend"
    vocal_swap = bool(joint.get("vocal_swap")) and hasattr(
        mixer, "schedule_stem")
    if vocal_swap:
        # A: вокал уходит в первой половине перехода
        mixer.schedule_stem(which, at_out + 0.08 * fade,
                            max(0.2, 0.44 * fade), 1.0, 0.0, 1.0, 1.0)
        # B: вокал входит во второй
        mixer.schedule_stem(b_which, at_out + 0.48 * fade,
                            max(0.2, 0.44 * fade), 0.0, 1.0, 1.0, 1.0)
        # бас-своп: низ A уходит, низ B входит позже
        mixer.schedule_eq(which, at_out + 0.05 * fade,
                          max(0.2, 0.30 * fade), 0, 0.0, -14.0)
        mixer.schedule_eq(b_which, at_out + 0.01, max(0.3, 0.85 * fade),
                          0, -14.0, 0.0)

    # авто-матчинг громкости: сравниваем окна переходов ОТСЮДА, «относительно
    # тела» каждого трека. Иначе тихое интро B тянется до уровня громкого
    # припева A, и его собственный дроп потом бьёт на +3 дБ.
    lvl = 1.0
    try:
        def _buf(deck):
            buf = getattr(deck, "buf", None)
            if buf is None or len(buf) == 0:
                return None
            seg = np.asarray(buf, np.float32)
            if seg.ndim > 1:
                seg = seg.mean(axis=1)
            return seg

        def _win_rms(seg, t0: float, dur: float) -> float:
            a = max(0, int(t0 * mixer.sr))
            b = min(seg.size, int((t0 + dur) * mixer.sr))
            if b - a < int(0.2 * mixer.sr):
                return 0.0
            return float(np.sqrt(np.mean(seg[a:b] ** 2)) + 1e-9)

        def _body_rms(seg) -> float:
            win = max(1, int(0.5 * mixer.sr))
            n = seg.size // win
            if n < 8:
                return float(np.sqrt(np.mean(seg ** 2)) + 1e-9)
            frames = np.sqrt(np.mean(seg[: n * win].reshape(n, win) ** 2,
                                     axis=1))
            return float(np.percentile(frames, 90) + 1e-9)

        sa = _buf(a_deck)
        sb = _buf(b_deck)
        if sa is not None and sb is not None:
            ba_r, bb_r = _body_rms(sa), _body_rms(sb)
            ra = _win_rms(sa, point, fade) / ba_r
            rb = _win_rms(sb, start_b, fade) / bb_r
            if ra > 1e-3 and rb > 1e-3:
                lvl = float(min(1.20, max(0.85, ra / rb)))
    except Exception:  # noqa: BLE001
        lvl = 1.0
    if abs(lvl - 1.0) > 0.03 and hasattr(mixer, "schedule_auto_gain"):
        mixer.schedule_auto_gain(b_which, at_out + 0.01,
                                 min(1.5, max(0.2, 0.25 * fade)), 1.0, lvl)

    mixer.schedule_start(b_which, at_out + 0.01, start_b, rate_b)
    # после перехода возвращаем деку к оригинальному темпу, иначе скорость
    # копится от трека к треку (1.03 -> 1.06 -> 1.09 ...)
    if abs(rate_b - 1.0) > 0.005 and hasattr(mixer, "schedule_rate"):
        mixer.schedule_rate(b_which, at_out + fade + 0.2, 4.0, rate_b, 1.0)
    # Сначала гарантируем кроссфейдер на текущей деке, потом плавно ведём
    # на новую. Иначе B стартует, но остаётся в нуле.
    current_x = 0.0 if which == "A" else 1.0
    if hasattr(mixer, "schedule_snap"):
        mixer.schedule_snap(at_out + 0.005, current_x)
    q = 7
    ga, gb, ea, eb = curve(arch, q)
    opt = joint.get("opt_eq") or {}
    if opt.get("a") is not None and opt.get("b") is not None:
        ea = np.minimum(np.asarray(opt["a"], np.float64), 0.0)
        eb = np.minimum(np.asarray(opt["b"], np.float64), 0.0)
        if ea.ndim == 2 and ea.shape[1] >= 2:
            q = int(min(ea.shape[1], eb.shape[1]))
            ea, eb = ea[:, :q], eb[:, :q]
        if vocal_swap and ea.ndim == 2 and ea.shape[0] >= 3:
            # стемы уже развели вокалы; глубокие mid/high-срезы оптимизатора
            # (они были ради вокального конфликта) сделают переход «пустым»
            ea = ea.copy()
            eb = eb.copy()
            ea[1:] = np.maximum(ea[1:], -6.0)
            eb[1:] = np.maximum(eb[1:], -6.0)
    seg = fade / max(1, q - 1)
    for i in range(q - 1):
        t = at_out + i * seg
        for band in range(3):
            if vocal_swap and band == 0:
                continue
            a0, a1 = float(ea[band, i]), float(ea[band, i + 1])
            b0, b1 = float(eb[band, i]), float(eb[band, i + 1])
            if abs(a0) + abs(a1) > 0.2:
                mixer.schedule_eq(which, t, seg, band, a0, a1)
            if abs(b0) + abs(b1) > 0.2:
                mixer.schedule_eq(b_which, t, seg, band, b0, b1)
    # Форма кроссфейда — по кривым архетипа ga/gb (сегментные фейды
    # фейдера; раньше ga/gb вычислялись и выбрасывались, работал общий
    # линейный кроссфейдер). Для equal-power архетипов acos/asin дают
    # одну и ту же позицию; у echo_drop_cut берём среднее двух оценок.
    _seg_ok = True
    for i in range(1, q):
        ga_i = float(min(1.0, max(0.0, ga[i])))
        gb_i = float(min(1.0, max(0.0, gb[i])))
        if which == "A":
            xi = 0.5 * (math.acos(ga_i) + math.asin(gb_i)) / (math.pi / 2)
        else:
            xi = 0.5 * (math.asin(ga_i) + math.acos(gb_i)) / (math.pi / 2)
        if i == q - 1:
            xi = 1.0 if which == "A" else 0.0
        if _seg_ok:
            try:
                mixer.schedule_fade(at_out + 0.01 + (i - 1) * seg,
                                    float(xi), seg, replace=(i == 1))
                continue
            except TypeError:
                _seg_ok = False  # фейковый/старый миксер без replace=
        mixer.schedule_fade(at_out + 0.01,
                            1.0 if which == "A" else 0.0, fade)
        break
    if arch == "filter_blend":
        mixer.schedule_filter(which, at_out, fade, 0.0, 0.95)
        mixer.schedule_filter(b_which, at_out, fade, 0.95, 0.0)
    elif arch == "echo_drop_cut" and hasattr(mixer, "schedule_echo"):
        # эхо поднимается и возвращается в 0 до конца фейда
        mixer.schedule_echo(which, at_out, fade * 0.42, 0.0, 0.6, 0.45)
        mixer.schedule_echo(which, at_out + fade * 0.52,
                            max(0.12, fade * 0.44), 0.6, 0.0, 0.45)
    fx = joint.get("fx")
    if fx == "filter_a" and arch != "filter_blend":
        start = at_out + fade * 0.5
        mixer.schedule_filter(which, start, fade * 0.5, 0.0, 0.8)
    elif fx == "echo_a" and hasattr(mixer, "schedule_echo"):
        start = max(at_out, at_out + fade - 0.6)
        mixer.schedule_echo(which, start, 0.30, 0.0, 0.55, 0.45)
        mixer.schedule_echo(which, start + 0.30, 0.30, 0.55, 0.0, 0.45)
    # каналы не трогаем: ими управляет пользователь, кроссфейдер сам
    # доводит переход до нужной деки.
    mixer.schedule_filter(b_which, at_out + fade, 0.15, 0.0, 0.0)
    return {
        "style": f"anchor_{arch}",
        "anchor": True,
        "archetype": arch,
        "vocal_swap": vocal_swap,
        "point": round(point, 3),
        "start_b": round(start_b, 3),
        "target_b": joint.get("target_b"),
        "bars": bars,
        "at": at_out,
        "fade": round(fade, 3),
        "pos_b": round(start_b, 3),
        "rate_b": rate_b,
        "lvl": round(lvl, 3),
        "key_sim": (round(float(key_sim), 3) if key_sim is not None else None),
        "which": which,
        "vocal": joint.get("vocal"),
        "bass": joint.get("bass"),
        "cost": joint.get("cost"),
    }


def schedule_transition(mixer, a_meta: dict, b_meta: dict, point: float,
                        at_seconds: float | None = None,
                        xfade_bars: int = 8, which: str = "A",
                        variant: int = 0, entry: str | None = None) -> dict:
    """Ставит в очередь переход и возвращает рецепт с таймингами."""
    if not a_meta or not b_meta:
        return {}
    a_deck = mixer.A if which == "A" else mixer.B
    b_which = "B" if which == "A" else "A"
    b_deck = mixer.B if which == "A" else mixer.A

    bpm_a = float(a_meta.get("bpm") or 120.0) * max(0.01, a_deck.rate)
    bpm_b = float(b_meta.get("bpm") or 120.0)
    raw = bpm_a / bpm_b if bpm_b > 0 else 1.0
    dev = abs(raw - 1.0)

    now = mixer.samples / mixer.sr
    at_out = float(at_seconds if at_seconds is not None else point)
    at_out = max(at_out, now + 0.03)
    bar = 4 * 60.0 / max(1.0, bpm_a)
    # at_out — это время микшера, а point — позиция внутри трека A.
    # Хвост считаем по позиции трека и переводим в реальные секунды:
    # при rate != 1 трек закончится раньше/позже, чем его длительность.
    tail_track = (max(2.0, _deck_duration(a_deck) - max(0.0, float(point)))
                  if _deck_duration(a_deck) > 0 else 1e9)
    tail = max(2.0, tail_track / max(0.01, a_deck.rate))

    recipe = decide(a_meta, b_meta, point, xfade_bars, variant)
    if entry:
        recipe["entry"] = entry

    bar_b = 4 * 60.0 / max(1.0, bpm_b)
    entry_name = entry or str(recipe.get("start") or "mix_in")
    pos_b = _entry_pos(b_meta, entry_name, bar_b)
    # раньше любой вход < 1 c обнулялся — это сбивало фазу на пол-бита;
    # обнуляем только совсем нулевой старт, остальное выравниваем по такту
    if pos_b < 0.02:
        pos_b = 0.0
    # вход B — на ближайший такт (доля), а не на отдельный бит:
    # иначе B въезжает на 2/3/4-ю долю и «не туда» по груву
    if pos_b > 0.0:
        off_b = float(b_meta.get("grid_offset") or 0.0)
        if bar_b > 0.1:
            pos_b = max(0.0, off_b + round((pos_b - off_b) / bar_b) * bar_b)
    dur_b_real = _deck_duration(b_deck) if getattr(b_deck, "buf", None) is not None else 0.0
    dur_b_meta = float(b_meta.get("duration") or 0.0)
    dur_b = dur_b_real if dur_b_real > 0 else dur_b_meta
    if dur_b > 0:
        pos_b = min(pos_b, max(0.0, dur_b - 1.0))
    # со стемами keylock недоступен (питч слышен) — ограничиваем ±2.5%
    stems_active = bool(getattr(a_deck, "st_on", False)
                        or getattr(b_deck, "st_on", False))
    if stems_active:
        rate_b = min(1.025, max(0.975, raw))
    else:
        rate_b = raw if dev <= 0.05 else 1.0

    if recipe.get("cut"):
        fade_len = 0.25
    else:
        fade_len = max(0.2, recipe.get("fade_bars", 8) * bar)
        # 8 тактов на 74 BPM — это 26 секунд: слишком долго и «мутно».
        # Ограничиваем фейд по времени, но оставляем целые такты.
        if fade_len > 16.0:
            whole = math.floor(16.0 / max(0.1, bar))
            if whole >= 1:
                fade_len = whole * bar
        if fade_len > tail * 0.95:
            # не обрываем фейд в середине такта — округляем к целым тактам
            whole = math.floor(max(0.0, tail * 0.95) / bar) * bar
            fade_len = max(0.2, min(fade_len, whole))
    if dur_b > 0:
        # B должен успеть отыграть фейд и ещё немного после него; если
        # запрошенный вход слишком поздний — сдвигаем вход раньше
        fade_len = min(fade_len, max(0.2, (dur_b - 1.5) * 0.9))
        max_start = max(0.0, dur_b - fade_len - 1.5)
        if pos_b > max_start:
            pos_b = max_start
        rem_b = max(0.0, (dur_b - pos_b) / max(0.01, rate_b))
        fade_len = min(fade_len, max(0.2, rem_b * 0.95))

    mixer.schedule_start(b_which, at_out, pos_b, rate_b)

    f_a = recipe.get("filter_a")
    if f_a:
        mixer.schedule_filter(which, at_out, fade_len,
                              float(f_a[0]), float(f_a[1]))
    f_b = recipe.get("filter_b")
    if f_b:
        mixer.schedule_filter(b_which, at_out, fade_len,
                              float(f_b[0]), float(f_b[1]))
    if recipe.get("low_cut_a"):
        # своп баса — БЫСТРО и в середине фейда (музыкальная граница),
        # а не долгое ослабление с самого начала: иначе суммарный бас
        # проваливается на несколько дБ в середине перехода
        mixer.schedule_eq(which, at_out + fade_len * 0.45,
                          max(0.2, fade_len * 0.35), 0, 0.0, -24.0)
    echo = recipe.get("echo")
    if echo:
        mix, fb, lead_bars = echo
        lead = max(0.2, float(lead_bars) * bar)
        echo_at = max(now + 0.02, at_out - lead)
        total_echo = max(0.2, at_out - echo_at) + fade_len
        # эхо поднимается и обязательно возвращается в 0 к концу фейда
        up = max(0.12, total_echo * 0.42)
        mixer.schedule_echo(which, echo_at, up, 0.0, float(mix), float(fb))
        mixer.schedule_echo(which, echo_at + up,
                            max(0.12, total_echo - up),
                            float(mix), 0.0, float(fb))
    if recipe.get("roll"):
        beat = 60.0 / max(1.0, bpm_a)
        loop_at = max(now + 0.05, at_out - 2.0 * beat)
        mixer.schedule_loop(which, loop_at, at_out, beat)
    if recipe.get("chop"):
        beat = 60.0 / max(1.0, bpm_a)
        gate_at = max(now + 0.05, at_out - 2.0 * beat)
        mixer.schedule_gate(which, gate_at, 2.0 * beat, beat / 2.0)

    target_fade = 1.0 if which == "A" else 0.0
    mixer.schedule_fade(at_out, target_fade, fade_len)

    return {
        **recipe,
        "at": at_out,
        "point": round(float(point), 3),
        "fade": round(fade_len, 3),
        "pos_b": round(pos_b, 3),
        "rate_b": round(rate_b, 5),
        "which": which,
        "variant": int(variant),
    }
