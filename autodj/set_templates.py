"""Базовые шаблоны миксов/сетов и фазовый планировщик.

Шаблон = фазы (роль(и), доля треков, энергетическая дуга, BPM-коридор).
Роли берутся из смысловых папок (autodj.roles); общие/системные треки
не отсекаются по папке. Небольшое пересечение ролей разрешено (overlap)
с большим штрафом — только если энергия/вайб/совместимость реально лучше.

Фазы планируются последовательно: каждая следующая стартует от последнего
трека предыдущей (общий exclude), поэтому стык фаз совместим так же, как
внутри фазы; повторы треков между фазами исключены.
"""
from __future__ import annotations

from . import compat
from .roles import ROLE_LABELS, role_map_for_rows


def _ph(label: str, role, share: float, start: float, peak: float,
        peak_pos: float, end: float, bpm_min: int, bpm_max: int,
        **extra) -> dict:
    roles = [role] if isinstance(role, str) else list(role)
    d = {"label": label, "roles": roles, "share": float(share),
         "arc": {"start": float(start), "peak": float(peak),
                 "peak_pos": float(peak_pos), "end": float(end)},
         "bpm_min": int(bpm_min), "bpm_max": int(bpm_max)}
    d.update(extra)
    return d


TEMPLATES: dict[str, dict] = {
    "lounge_fon": {
        "name": "Фон / лаунж", "desc": "Тихое ненавязчивое сопровождение, разговоры",
        "overlap": 0.05,
        "phases": [_ph("Фон", ("preparty", "main"), 1.0, 0.1, 0.35, 0.5, 0.2, 78, 118)],
    },
    "welcome_preparty": {
        "name": "Welcome / Препати", "desc": "Спокойный вход, гости собираются",
        "overlap": 0.08,
        "phases": [_ph("Препати", "preparty", 1.0, 0.15, 0.45, 0.65, 0.4, 86, 118)],
    },
    "build_up": {
        "name": "Разогрев (нарастающий)", "desc": "От лёгкого к бодрому танцполу",
        "overlap": 0.10,
        "phases": [_ph("Разогрев", "preparty", 1.0, 0.2, 0.65, 0.75, 0.55, 92, 124)],
    },
    "base_prime": {
        "name": "Основа / прайм-тайм", "desc": "Основной танцпол-блок",
        "overlap": 0.10,
        "phases": [_ph("Основа", "main", 1.0, 0.35, 0.85, 0.6, 0.5, 112, 142)],
    },
    "russian_pop_disco": {
        "name": "Русская попса и диско", "desc": "Танцевальная русская попса/диско",
        "overlap": 0.10,
        "phases": [_ph("Попса/диско", "main", 1.0, 0.35, 0.85, 0.6, 0.55, 112, 142)],
    },
    "club_peak": {
        "name": "Клубный пик (электроника)", "desc": "Плотный танцпол, высокий темп",
        "overlap": 0.10,
        "phases": [_ph("Клубный пик", "main", 1.0, 0.45, 0.95, 0.55, 0.65, 120, 150)],
    },
    "corporate": {
        "name": "Корпоратив", "desc": "Позитивно, танцевально, без тяжёлого",
        "overlap": 0.10,
        "phases": [_ph("Корпоратив", "main", 1.0, 0.35, 0.82, 0.6, 0.55, 108, 138)],
    },
    "wedding_dance": {
        "name": "Свадебный танцпол", "desc": "Танцы на свадьбе",
        "overlap": 0.10,
        "phases": [_ph("Танцпол", "main", 1.0, 0.35, 0.85, 0.6, 0.55, 108, 138)],
    },
    "kids": {
        "name": "Детский праздник", "desc": "Весёлые быстрые детские/тематические",
        "overlap": 0.15,
        "phases": [_ph("Детский", ("main", "thematic"), 1.0, 0.4, 0.8, 0.5, 0.6, 100, 138)],
    },
    "new_year": {
        "name": "Новый год", "desc": "Праздничное настроение и тематические",
        "overlap": 0.15,
        "phases": [_ph("Новогодний", "thematic", 1.0, 0.35, 0.85, 0.55, 0.55, 104, 140)],
    },
    "hits2000": {
        "name": "Хиты 2000-х / ретро", "desc": "Ностальгические хиты",
        "overlap": 0.10,
        "phases": [_ph("Ретро", "main", 1.0, 0.4, 0.85, 0.6, 0.55, 112, 140)],
    },
    "postparty_spad": {
        "name": "Постпати / спад", "desc": "После пика, спокойнее",
        "overlap": 0.15,
        "phases": [_ph("Постпати", ("postparty", "main"), 1.0, 0.6, 0.4, 0.25, 0.25, 92, 124)],
    },
    "slow_close": {
        "name": "Медляки / закрытие", "desc": "Лиричное закрытие вечера",
        "overlap": 0.10,
        "phases": [_ph("Медляки", "postparty", 1.0, 0.45, 0.35, 0.4, 0.2, 78, 112)],
    },
    "lounge_final": {
        "name": "Лаунж-финал", "desc": "Спокойное завершение, лёгкий фон",
        "overlap": 0.10,
        "phases": [_ph("Финал", ("postparty", "main"), 1.0, 0.35, 0.3, 0.4, 0.2, 78, 110)],
    },
    "full_evening": {
        "name": "Полный вечер (3 фазы)", "desc": "Препати → Основа → Постпати",
        "overlap": 0.10,
        "phases": [
            _ph("Препати", "preparty", 0.25, 0.15, 0.55, 0.65, 0.6, 88, 120),
            _ph("Основа", "main", 0.55, 0.55, 0.90, 0.55, 0.65, 112, 145),
            _ph("Постпати", "postparty", 0.20, 0.60, 0.40, 0.25, 0.2, 88, 122),
        ],
    },
    "corporate_3": {
        "name": "Корпоратив (3 фазы)", "desc": "Спокойный старт → танцпол → финал",
        "overlap": 0.10,
        "phases": [
            _ph("Препати", "preparty", 0.25, 0.2, 0.55, 0.65, 0.55, 90, 120),
            _ph("Танцпол", "main", 0.55, 0.55, 0.88, 0.55, 0.6, 110, 142),
            _ph("Постпати", "postparty", 0.20, 0.55, 0.38, 0.25, 0.2, 86, 120),
        ],
    },
    "wedding_full": {
        "name": "Свадьба (4 фазы)", "desc": "Встреча → банкет → танцпол → финал",
        "overlap": 0.12,
        "phases": [
            _ph("Встреча", ("preparty", "main"), 0.20, 0.15, 0.4, 0.6, 0.45, 85, 115),
            _ph("Банкет", "main", 0.35, 0.35, 0.75, 0.55, 0.65, 105, 135),
            _ph("Танцпол", "main", 0.30, 0.65, 0.92, 0.5, 0.6, 112, 145),
            _ph("Финал", "postparty", 0.15, 0.5, 0.35, 0.3, 0.2, 82, 115),
        ],
    },
    "club_night": {
        "name": "Клубная ночь (3 фазы)", "desc": "Разогрев → пик → after",
        "overlap": 0.10,
        "phases": [
            _ph("Разогрев", "preparty", 0.20, 0.25, 0.65, 0.7, 0.65, 105, 130),
            _ph("Пик", "main", 0.55, 0.55, 0.95, 0.5, 0.75, 122, 152),
            _ph("After", "postparty", 0.25, 0.65, 0.45, 0.25, 0.25, 95, 128),
        ],
    },
    "karaoke_evening": {
        "name": "Караоке-вечер", "desc": "Знакомые песни (караоке-режим позже)",
        "overlap": 0.15,
        "phases": [
            _ph("Разогрев", ("main", "postparty"), 0.45, 0.3, 0.65, 0.6, 0.55, 95, 135),
            _ph("Хиты", "main", 0.55, 0.55, 0.82, 0.55, 0.65, 110, 140),
        ],
    },
}

# --- тематическая семантика шаблонов (bge) ---------------------------------
# theme_query — смысловой запрос темы; theme_strict:
#   >=0.6 — строгая тема (совпадение темы сильно важно, иначе штраф),
#   0.15..0.5 — мягкий приоритет, 0 — без тематического бонуса.
_THEME_META = {
    "lounge_fon": (
        "спокойная фоновая музыка, лаунж, мягкий инструментал, уютный вечер, "
        "разговоры, ненавязчивый фон", 0.25),
    "welcome_preparty": (
        "спокойное начало вечера, тёплая встреча гостей, лёгкая ненавязчивая "
        "музыка, уютная атмосфера", 0.25),
    "build_up": (
        "разогрев вечеринки, энергия постепенно растёт, бодрая танцевальная "
        "попса, хорошее настроение", 0.20),
    "base_prime": (
        "танцевальная попса, энергичные хиты, праздничное настроение, "
        "весёлая вечеринка", 0.20),
    "russian_pop_disco": (
        "русская попса 90-х и 2000-х, диско, танцевальные хиты, весёлая "
        "вечеринка, знакомые песни", 0.40),
    "club_peak": (
        "клубная электроника, техно, мощный бас, танцевальный драйв, "
        "без вокала, ночной клуб", 0.35),
    "corporate": (
        "корпоратив, праздничный вечер, русская попса и диско, знакомые хиты, "
        "позитив, танцы", 0.20),
    "wedding_dance": (
        "свадьба, любовь, семья, праздничные танцевальные хиты, радость, "
        "танцы для всех", 0.20),
    "kids": (
        "детские весёлые песни, детский праздник, мультфильмы, зверята, "
        "школа, дружба, утренник, игрушки, радость", 0.25),
    "new_year": (
        "Новый год, новогодняя ночь, ёлка, Дед Мороз, Снегурочка, снежинки, "
        "мандарины, подарки, праздничное настроение, чудеса, зимние каникулы, "
        "Christmas, Happy New Year", 0.95),
    "hits2000": (
        "хиты 2000-х, ностальгия по нулевым, популярная попса и танцевальная "
        "музыка 2000-х", 0.40),
    "postparty_spad": (
        "спокойная музыка после танцпола, лёгкий расслабленный вечер, мягкая "
        "попса, передышка", 0.10),
    "slow_close": (
        "медленные лирические песни о любви, романтика, прощание, нежные "
        "медляки, вечер для двоих", 0.35),
    "lounge_final": (
        "тихий лаунж в финале, спокойное завершение вечера, мягкий "
        "инструментал, гости расходятся", 0.30),
    "corporate_3": (
        "корпоратив, русская попса и диско, праздничный вечер, знакомые хиты",
        0.15),
    "wedding_full": (
        "свадьба, встреча гостей, банкет, любовь, семья, танцы, медляки", 0.15),
    "club_night": (
        "клубная ночь, электроника, техно, танцевальный пик, afterparty, "
        "мощный бас", 0.30),
    "karaoke_evening": (
        "караоке, знакомые песни, которые все знают и подпевают, популярные "
        "хиты", 0.35),
}
for _k, (_q, _s) in _THEME_META.items():
    if _k in TEMPLATES:
        TEMPLATES[_k]["theme_query"] = _q
        TEMPLATES[_k]["theme_strict"] = float(_s)
# что явно не должно попадать в строгую тему (семантический антагонист)
THEME_AVOID = {
    "new_year": "день рождения, торт, свечи, юбилей, поздравления с днём "
                "рождения, взрослые отношения, расставание",
}
for _k, _a in THEME_AVOID.items():
    if _k in TEMPLATES:
        TEMPLATES[_k]["theme_avoid"] = _a
# для строгой темы — обязательное смысловое свидетельство в названии/тексте
# (чтобы bge не притащил «Get up» или «День рождения» под Новый год)
_THEME_REGEX = {
    "new_year": (r"новогод|нов(?:ый|ого|ом|ому)\s+год|с\s+новым\s+годом|"
                 r"рождеств|ёлк|елк|дед\s*мороз|снегур|снежинк|снег|снеж|"
                 r"январ|зимн|зима|зиму|вьюг|метел|christmas|xmas|"
                 r"happy\s+new\s+year|jingle|santa|new\s+year"),
}
for _k, _rx in _THEME_REGEX.items():
    if _k in TEMPLATES:
        TEMPLATES[_k]["theme_regex"] = _rx

DEFAULT_TEMPLATE = "base_prime"


def template_list() -> list[tuple[str, str, str]]:
    return [(k, v["name"], v.get("desc", "")) for k, v in TEMPLATES.items()]


def phase_counts(template: dict, n_tracks: int) -> list[int]:
    n = max(1, int(n_tracks))
    phases = template["phases"]
    shares = [max(0.0, float(p.get("share", 0.0))) for p in phases]
    total = sum(shares) or 1.0
    raw = [n * s / total for s in shares]
    counts = [max(1, int(x)) if n >= len(phases) else int(round(x))
              for x in raw]
    # распределяем остаток
    diff = n - sum(counts)
    if diff > 0:
        order = sorted(range(len(counts)), key=lambda i: -(raw[i] - int(raw[i])))
        for j in range(diff):
            counts[order[j % len(counts)]] += 1
    elif diff < 0:
        for _ in range(-diff):
            i = max(range(len(counts)), key=lambda j: counts[j])
            if counts[i] > 1:
                counts[i] -= 1
    return counts


def _phase_bonus(rows: list[dict], phase: dict, planner) -> dict[str, float]:
    lo, hi = float(phase.get("bpm_min") or 0), float(phase.get("bpm_max") or 999)
    out: dict[str, float] = {}
    for r in rows:
        try:
            bpm = float(r.get("bpm") or 0.0)
        except (TypeError, ValueError):
            bpm = 0.0
        b = 0.0
        if bpm > 0:
            b = 0.35 if (lo - 2.0) <= bpm <= (hi + 2.0) else -0.9
        out[planner._track_key(r)] = b
    return out


def plan_template(conn, template_key: str, n_tracks: int = 12,
                  target_bpm: float | None = None, shuffle: bool = True,
                  extra_bonus: dict[str, float] | None = None,
                  **kwargs) -> tuple[float, list[dict], dict]:
    """Собирает сет по шаблону: фазы с ролями, дугами и BPM-коридорами."""
    from . import planner

    key = template_key if template_key in TEMPLATES else DEFAULT_TEMPLATE
    tmpl = TEMPLATES[key]
    rows = planner._rows(conn)
    if not rows:
        return float(target_bpm or 120.0), [], {"template": key, "phases": []}
    role_of = role_map_for_rows(rows, key_fn=planner._track_key)
    counts = phase_counts(tmpl, max(1, int(n_tracks)))
    overlap = max(0.0, float(tmpl.get("overlap", 0.10)))
    theme_strict = float(tmpl.get("theme_strict") or 0.0)
    theme_bonus: dict[str, float] = {}
    theme_exclude: set[str] = set()
    if tmpl.get("theme_query"):
        try:
            from .theme_semantics import theme_bonus_map

            theme_bonus = theme_bonus_map(key, rows)
            if theme_strict >= 0.6 and theme_bonus:
                strong = {kk for kk, vv in theme_bonus.items()
                          if float(vv) >= 1.0}
                if strong:
                    theme_exclude = {planner._track_key(r) for r in rows
                                     if planner._track_key(r) not in strong}
        except Exception:  # noqa: BLE001
            theme_bonus = {}
            theme_exclude = set()
    try:
        from .vibe_facets import facet_bonus_map

        for kk, vv in facet_bonus_map(key, rows=rows).items():
            theme_bonus[kk] = float(max(-2.5, min(2.5,
                float(theme_bonus.get(kk, 0.0)) + float(vv))))
    except Exception:  # noqa: BLE001
        pass
    used_paths: set[str] = set()
    out: list[dict] = []
    last_row = None
    first_bpm = float(target_bpm or 0.0)
    phase_info = []
    for phase, k in zip(tmpl["phases"], counts):
        if k <= 0:
            continue
        bonus = _phase_bonus(rows, phase, planner)
        if theme_bonus:
            for bk, bv in theme_bonus.items():
                bonus[bk] = float(max(-2.5, min(2.5,
                    float(bonus.get(bk, 0.0)) + float(bv))))
        if extra_bonus:
            for bk in list(bonus.keys()):
                bonus[bk] = float(max(-2.5, min(2.5,
                    bonus[bk] + float(extra_bonus.get(bk, 0.0)))))
        try:
            from .vibe_facets import TEMPLATE_ANCHORS, template_pool

            anch = TEMPLATE_ANCHORS.get(key)
            anchor_pool = (template_pool(key, rows,
                                         n_tracks=max(1, int(n_tracks)))
                           if anch and not extra_bonus else None)
        except Exception:  # noqa: BLE001
            anch = None
            anchor_pool = None
        p_kwargs = dict(kwargs)
        p_ex = set(p_kwargs.get("exclude") or set()) | set(theme_exclude)
        if anchor_pool:
            p_ex |= {planner._track_key(r) for r in rows
                     if planner._track_key(r) not in anchor_pool}
        if anch and "role_penalty" not in p_kwargs:
            p_kwargs["role_penalty"] = 0.30
        max_off = (max(1, int(k)) if (anch or theme_strict >= 0.6)
                   else max(0, int(k * overlap)))
        roles = set(phase.get("roles") or [])
        # для второй+ фазы стартуем от последнего трека (он не входит в out)
        if last_row is not None:
            p_kwargs["seed"] = last_row.get("id", last_row.get("path"))
            p_kwargs["exclude"] = p_ex | set(used_paths)
            n_req = k + 1
        else:
            if p_ex:
                p_kwargs["exclude"] = p_ex
            n_req = k
        target, planned = planner.plan_set(
            conn, n_tracks=n_req, target_bpm=target_bpm,
            shuffle=(False if theme_strict >= 0.6 else shuffle),
            arc=dict(phase["arc"]),
            track_bonus=bonus, role_of=role_of, allow_roles=roles,
            max_offrole=max_off, **p_kwargs)
        new = planned[1:] if last_row is not None else planned
        if not new:
            break
        if not out:
            first_bpm = float(target)
        for r in new:
            rr = dict(r)
            rr["phase"] = str(phase.get("label") or ROLE_LABELS.get(
                (phase.get("roles") or ["main"])[0], ""))
            rr["phase_role"] = (phase.get("roles") or [""])[0]
            out.append(rr)
            used_paths.add(planner._track_key(r))
        last_row = new[-1]
        phase_info.append({
            "label": phase.get("label"), "roles": list(roles),
            "planned": len(new), "target": k,
        })
    lv = {"green": 0, "yellow": 0, "red": 0}
    for a, b in zip(out, out[1:]):
        lv[compat.transition_compat(a, b)["level"]] += 1
    info = {"template": key, "name": tmpl["name"], "desc": tmpl.get("desc", ""),
            "phases": phase_info, "compat": lv, "n_tracks": len(out),
            "overlap": overlap}
    return float(first_bpm or target_bpm or 120.0), out, info
