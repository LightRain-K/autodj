"""Планировщик сета и точки перехода (оригинальный API приложения).

Восстановлен после конфликта имён: ML-планировщик теперь живёт в
`autodj/transition_policy.py`, а этот модуль обслуживает UI/server/cli.
"""

from __future__ import annotations

import json
import math
import random

import numpy as np

from . import compat, dedupe

_SAME = {"A": "A", "B": "B"}


def _camelot_parts(value) -> tuple[int, str] | None:
    s = str(value or "").strip().upper()
    if len(s) < 2:
        return None
    try:
        n = int(s[:-1])
    except ValueError:
        return None
    letter = s[-1]
    if letter not in ("A", "B") or not (1 <= n <= 12):
        return None
    return n, letter


def _wheel_dist(a: int, b: int) -> int:
    d = abs(a - b)
    return min(d, 12 - d)


def key_score(a, b) -> float:
    """Совместимость ключей 0..1 по колесу Camelot."""
    pa, pb = _camelot_parts(a), _camelot_parts(b)
    if pa is None or pb is None:
        return 0.5
    (na, la), (nb, lb) = pa, pb
    d = _wheel_dist(na, nb)
    if d == 0 and la == lb:
        return 1.0
    if d == 0 and la != lb:
        return 0.9
    if la == lb:
        return max(0.1, 1.0 - 0.18 * d)
    return max(0.05, 0.65 - 0.12 * (d - 1))


def _sections(meta: dict) -> list[dict]:
    try:
        return list(json.loads(meta.get("sections_json") or "[]"))
    except Exception:
        return []


def transition_point(meta: dict, variant: int = 0) -> float:
    """Точка ухода A: граница секции/фразы во второй половине трека."""
    dur = float(meta.get("duration") or 0.0)
    if dur <= 4.0:
        return max(0.0, dur * 0.7)
    bpm = float(meta.get("bpm") or 120.0)
    bar = 4.0 * 60.0 / max(1.0, bpm)
    off = float(meta.get("grid_offset") or 0.0)
    lo, hi = dur * 0.45, dur - 2.0
    cands: list[float] = []
    for s in _sections(meta):
        label = str(s.get("label") or "")
        for key in ("end", "start"):
            try:
                t = float(s.get(key) or 0.0)
            except (TypeError, ValueError):
                continue
            if lo <= t <= hi:
                cands.append(t)
    for key in ("mix_out", "outro_start"):
        try:
            t = float(meta.get(key) or 0.0)
        except (TypeError, ValueError):
            t = 0.0
        if lo <= t <= hi:
            cands.append(t)
    if not cands:
        cands = [min(hi, max(lo, dur * 0.72))]
    step = 8.0 * bar
    snapped = []
    for t in cands:
        if step > 0.2:
            t = off + round((t - off) / step) * step
        snapped.append(min(hi, max(lo, t)))
    snapped = sorted(set(round(t, 3) for t in snapped))
    if not snapped:
        return min(hi, max(lo, dur * 0.72))
    return snapped[int(variant) % len(snapped)]


def _rows(conn) -> list[dict]:
    q = ("SELECT * FROM tracks WHERE error IS NULL AND kind='track' "
         "AND grid_ok=1 AND duration > 45")
    return [dict(r) for r in conn.execute(q)]


def _bpm(row: dict) -> float:
    return float(row.get("bpm") or 0.0)


def _track_key(row: dict) -> str:
    p = str(row.get("path") or "")
    return p.replace("\\", "/").lower()


def _track_name(row: dict) -> str:
    p = str(row.get("path") or "")
    return p.replace("\\", "/").split("/")[-1].lower()


def _folder(row: dict) -> str:
    p = str(row.get("path") or "").replace("\\", "/")
    parts = [x for x in p.split("/") if x]
    for i, x in enumerate(parts):
        if x.lower() == "music" and i + 1 < len(parts):
            return parts[i + 1].lower()
    return ""


def _closeness(a: float, b: float) -> float:
    if a <= 0 or b <= 0:
        return 0.0
    return float(math.exp(-(abs(math.log2(b / a)) / 0.06) ** 2))


def _energy_arc(pos: float, arc: dict | None = None) -> float:
    """Целевая энергия (0..1 по перцентилю) для позиции 0..1.

    `arc` (необязательно): {"start", "peak", "peak_pos", "end"} — кусочно-
    линейная дуга вайб-сета; без `arc` — прежняя дефолтная дуга.
    """
    if arc:
        try:
            start = float(arc.get("start", 0.35))
            peak = float(arc.get("peak", 0.85))
            peak_pos = min(0.92, max(0.08, float(arc.get("peak_pos", 0.6))))
            end = float(arc.get("end", 0.4))
        except (TypeError, ValueError, AttributeError):
            start, peak, peak_pos, end = 0.35, 0.85, 0.6, 0.4
        pos = min(1.0, max(0.0, float(pos)))
        if pos <= peak_pos:
            return start + (peak - start) * (pos / peak_pos)
        return peak + (end - peak) * ((pos - peak_pos) / max(1e-6, 1.0 - peak_pos))
    if pos < 0.25:
        return 0.35 + 0.6 * (pos / 0.25)
    if pos < 0.75:
        return 0.85
    return max(0.35, 0.85 - 0.6 * ((pos - 0.75) / 0.25))


_RANKER = None


def _set_ranker():
    """Ленивая загрузка библиотечного set-ranker (если файлы есть)."""
    global _RANKER
    if _RANKER is not None:
        return _RANKER or None
    try:
        import json as _json
        from pathlib import Path as _Path

        from .set_ranker import SetRanker

        for base in (_Path("data"),
                     _Path(__file__).resolve().parents[2] / "data"):
            ip = base / "library_index.json"
            mp = base / "library_mert.npz"
            if not (ip.exists() and mp.exists()):
                continue
            index = _json.loads(ip.read_text(encoding="utf-8"))
            import numpy as _np

            z = _np.load(mp, allow_pickle=False)
            mert = {str(k): _np.asarray(v, _np.float32)
                    for k, v in zip(z["ids"], z["vec"])}
            r = SetRanker(index, mert,
                          model_path=[
                              (str(base / "history_ranker.joblib"), 0.30),
                              (str(base / "set_ranker.joblib"), 0.70),
                          ])
            _RANKER = r if r.model is not None else False
            return _RANKER or None
    except Exception:
        _RANKER = False
    return None


def _energy_ranks(rows: list[dict]) -> dict[str, float]:
    """Перцентиль энергии 0..1 внутри библиотеки."""
    vals = sorted((float(r.get("energy_mean") or 0.0), _track_key(r))
                  for r in rows)
    n = max(1, len(vals) - 1)
    return {key: i / n for i, (_, key) in enumerate(vals)}


def _vocal_pen(cur: dict, r: dict) -> float:
    """Штраф за одновременный вокал на стыке (по стемам, если есть)."""
    try:
        from .stemfeat import get_index

        idx = get_index()
        if idx is None:
            return 0.0
        dur_a = float(cur.get("duration") or 0.0)
        ta = float(cur.get("mix_out") or (dur_a * 0.72 if dur_a > 0 else 0.0))
        tb = float(r.get("mix_in") or 0.0)
        wa = idx.window(str(cur.get("path") or ""), ta, ta + 8.0, 24)
        wb = idx.window(str(r.get("path") or ""), tb, tb + 8.0, 24)
        if wa is None or wb is None:
            return 0.0
        va, _ = wa
        vb, _ = wb
        return float(np.mean(np.minimum(va, vb)) /
                     (np.mean(np.maximum(va, vb)) + 1e-6))
    except Exception:  # noqa: BLE001
        return 0.0


def _rank_id(row: dict) -> str:
    return str(row.get("path") or "").replace("\\", "/")


_VOCAL_WIN_CACHE: dict[tuple[str, float], np.ndarray | None] = {}
_VOCAL_PAIR_CACHE: dict[tuple[str, str], float] = {}


def _vocal_vec(path, t: float):
    """Вокальная огибающая трека в окне [t, t+8s] (кэш по path+t)."""
    key = (str(path or ""), round(float(t), 2))
    if key in _VOCAL_WIN_CACHE:
        return _VOCAL_WIN_CACHE[key]
    vec = None
    try:
        from .stemfeat import get_index

        idx = get_index()
        if idx is not None and path:
            g = idx.get(str(path))
            if g is not None:
                voc = g[0]
                a = max(0, int(round(float(t) / idx.hop)))
                b = min(voc.size, int(round((float(t) + 8.0) / idx.hop)))
                if b - a >= 2:
                    x = np.linspace(a, b - 1, 24)
                    i0 = np.floor(x).astype(int)
                    i1 = np.minimum(i0 + 1, voc.size - 1)
                    f = (x - i0).astype(np.float32)
                    vec = voc[i0] * (1.0 - f) + voc[i1] * f
    except Exception:  # noqa: BLE001
        vec = None
    if len(_VOCAL_WIN_CACHE) > 4096:
        _VOCAL_WIN_CACHE.clear()
    _VOCAL_WIN_CACHE[key] = vec
    return vec


def _vocal_pair(cur: dict, r: dict) -> float:
    """Пересечение вокала на стыке (cur уходит -> r входит), 0..1."""
    ck = (_track_key(cur), _track_key(r))
    if ck in _VOCAL_PAIR_CACHE:
        return _VOCAL_PAIR_CACHE[ck]
    dur_a = float(cur.get("duration") or 0.0)
    ta = float(cur.get("mix_out") or (dur_a * 0.72 if dur_a > 0 else 0.0))
    tb = float(r.get("mix_in") or 0.0)
    va = _vocal_vec(cur.get("path"), ta)
    vb = _vocal_vec(r.get("path"), tb)
    if va is None or vb is None:
        p = 0.0
    else:
        p = float(np.mean(np.minimum(va, vb)) /
                  (np.mean(np.maximum(va, vb)) + 1e-6))
    if len(_VOCAL_PAIR_CACHE) > 20000:
        _VOCAL_PAIR_CACHE.clear()
    _VOCAL_PAIR_CACHE[ck] = p
    return p


def _edge_base_cost(cur, cand, cur_attr, cand_attr, target_e, erank,
                    direction: float, bpm_step: float,
                    energy_weight: float = 1.1) -> float:
    """Стоимость перехода без ranker/вокала (ниже — лучше).

    Главное — уровень совместимости (`compat`): зелёный 0, жёлтый 0.9,
    красный 6.0; затем мягкие штрафы за выход за зелёный BPM/ключ/энергию,
    дуга энергии, бонус за движение в выбранную сторону по BPM.
    """
    cb, cparts, ce = cur_attr
    bb, bparts, be = cand_attr

    blvl, bdiff, _ = compat.bpm_metrics(cb, bb)
    klvl, kraw, _, _ = compat.key_metrics(cparts, bparts)
    elvl, ediff, _ = compat.energy_metrics(ce, be)
    if blvl == "red" or klvl == "red":
        lvl_cost = 6.0
    elif blvl == "green" and klvl == "green" and elvl != "red":
        lvl_cost = 0.0
    else:
        lvl_cost = 0.9
    c = lvl_cost
    if bdiff is not None and bdiff > compat.BPM_GREEN:
        c += (bdiff - compat.BPM_GREEN) * 24.0
    if kraw < 1.5:
        c += (1.5 - kraw) * 0.6
    if ediff is not None and ediff > compat.ENERGY_GOOD:
        c += (ediff - compat.ENERGY_GOOD) * 2.0
    c += energy_weight * abs(erank.get(_track_key(cand), 0.5) - target_e)
    if cb > 0 and bb > 0 and bpm_step > 0:
        step = math.log2(bb / cb)
        prog = max(0.0, min(1.0, direction * step / bpm_step))
        c -= 0.8 * prog
    if _folder(cand) == _folder(cur):
        c -= 0.10
    return c


def _pick(conn, used: set[str], current: dict, target_bpm: float,
          pos: float, bpm_tol: float, shuffle: bool = True,
          rng=None, exclude=None, erank=None,
          explore: float = 0.0, direction: float = 1.0,
          bpm_step: float = 0.022) -> dict | None:
    """Один шаг выбора (утилита/совместимость): BPM не отсекает кандидатов.

    `target_bpm` — мягкий ориентир (бонус к близости), не фильтр.
    `explore` — доля случайного выбора из всех оставшихся треков.
    """
    ex = {str(x).replace("\\", "/").lower() for x in (exclude or [])}
    rows = [r for r in _rows(conn)
            if _track_key(r) not in ex and _track_name(r) not in ex]
    rng = rng or random
    avail = [r for r in rows
             if _bpm(r) > 0 and _track_key(r) not in used
             and _track_name(r) not in used
             and _track_key(r) != _track_key(current)]
    if not avail:
        return None
    if shuffle and explore > 0 and rng.random() < explore:
        return rng.choice(avail)
    erank = erank or _energy_ranks(rows)
    target_e = _energy_arc(pos)

    def _attr(r):
        return (_bpm(r), compat.camelot_parts(r.get("camelot")),
                r.get("energy_mean"))

    scored = []
    for r in avail:
        c = _edge_base_cost(current, r, _attr(current), _attr(r),
                            target_e, erank, direction, bpm_step)
        c += _vocal_pair(current, r)
        bpm = _bpm(r)
        if target_bpm and target_bpm > 0 and bpm > 0:
            c += 0.35 * abs(math.log2(bpm / float(target_bpm)))
        scored.append((c, r))
    scored.sort(key=lambda x: (x[0], _track_key(x[1])))
    top = scored[:min(4, len(scored))]
    return rng.choice(top)[1] if shuffle else top[0][1]


def _seed_direction(bpm: float, lo: float, hi: float, span: float,
                    bpm_dir, shuffle: bool) -> float:
    if bpm_dir is not None:
        return 1.0 if float(bpm_dir) >= 0 else -1.0
    if bpm >= hi - 0.02 * span:
        return -1.0
    return 1.0


def plan_set(conn, n_tracks: int = 20, target_bpm: float | None = None,
             bpm_tol: float = 0.05, seed=None, max_minutes: float | None = None,
             allow_vocal: bool = True, exclude=None,
             shuffle: bool = True, bpm_drift: float = 0.0,
             bpm_dir: float | None = None, bpm_step: float = 0.022,
             explore: float = 0.0, beam: int = 6,
             track_bonus: dict[str, float] | list[dict[str, float]] | None = None,
             arc: dict | None = None, arc_weight: float | None = None,
             role_of: dict[str, str] | None = None,
             allow_roles: set[str] | list[str] | None = None,
             max_offrole: int | None = None, role_penalty: float = 1.8,
             **kwargs) -> tuple[float, list[dict]]:
    """Собирает сет beam-search'ом по всей библиотеке.

    Главный критерий перехода — `compat.transition_compat` (BPM/ключ/энергия):
    зелёные и жёлтые стыки предпочтительны, красные допустимы только как
    редкий мост, когда рядом не осталось совместимых треков. Жёсткого
    BPM-коридора нет: стартовый трек выбирается из всей библиотеки, а любой
    оставшийся трек всегда может быть выбран (в т.ч. как seed/якорь цепочки).

    Параметры:
      seed       — id/path стартового трека (для plan_chain);
      bpm_step   — желаемый шаг BPM за слот (доля, 0.022 = 2.2%);
      bpm_dir    — +1 вверх / -1 вниз (по умолчанию вверх с разворотом);
      explore    — доля случайного «дикого» кандидата (0 = выкл.);
      beam       — ширина поиска (сколько вариантов цепочек держим);
      track_bonus — необязательный бонус трека (например, вайб-сходство):
                    dict {ключ: бонус} или список dict по слотам сета
                    (вайб для старта/пика/финала); вычитается из стоимости
                    (плюс = предпочтительнее), влияет на старт и выбор на
                    каждом шаге, но не отменяет совместимость (красный стык
                    всё ещё дорогой);
      arc        — необязательная дуга энергии {"start","peak","peak_pos","end"};
      arc_weight — вес дуги (по умолчанию 1.1, с arc — 2.0; вайб передаёт свой);
      bpm_tol, bpm_drift — оставлены для обратной совместимости вызовов.
    """
    ex = {str(x).replace("\\", "/").lower() for x in (exclude or [])}
    all_rows = _rows(conn)
    if not all_rows:
        return float(target_bpm or 120.0), []

    # --- стартовый трек ищем до применения exclude: сид может быть в exclude
    # (так делает UI при продлении очереди), но план обязан с него начаться.
    seed_row = None
    if seed is not None:
        sid = str(seed)
        sid_key = sid.replace("\\", "/").lower()
        for r in all_rows:
            if (str(r.get("id")) == sid
                    or _track_key(r) == sid_key
                    or str(r.get("path") or "").lower() == sid_key
                    or str(r.get("path") or "") == sid):
                seed_row = r
                break
        if seed_row is None:
            try:
                idx = int(seed)
                if 0 <= idx < len(all_rows):
                    seed_row = all_rows[idx]
            except (TypeError, ValueError):
                pass

    cand_rows = [r for r in all_rows
                 if _track_key(r) not in ex and _track_name(r) not in ex]
    if seed_row is not None:
        # сид не исключаем из плана (он уже первый и помечен used)
        cand_rows = [r for r in cand_rows
                     if _track_key(r) != _track_key(seed_row)] or cand_rows
    pool = [r for r in cand_rows if _bpm(r) > 0]
    if not pool and seed_row is None:
        return float(target_bpm or 120.0), []
    if seed_row is not None and _bpm(seed_row) <= 0:
        seed_row = None
    if not pool and seed_row is not None:
        return float(_bpm(seed_row) or target_bpm or 120.0), [seed_row]

    erank = _energy_ranks(cand_rows if cand_rows else all_rows)
    bpm_vals = [_bpm(r) for r in pool] + ([_bpm(seed_row)] if seed_row else [])
    if not bpm_vals:
        return float(target_bpm or 120.0), []
    lo, hi = min(bpm_vals), max(bpm_vals)
    span = max(1e-6, hi - lo)
    if target_bpm is None:
        target_bpm = float(np.median(bpm_vals))
    target_bpm = float(target_bpm)
    n_slots = max(1, int(n_tracks))
    step = max(0.0, float(bpm_step))

    attrs: dict[str, tuple[float, tuple | None, float | None]] = {}

    def _attr(r):
        k = _track_key(r)
        a = attrs.get(k)
        if a is None:
            a = (_bpm(r), compat.camelot_parts(r.get("camelot")),
                 r.get("energy_mean"))
            attrs[k] = a
        return a

    # --- стартовые состояния
    if isinstance(track_bonus, (list, tuple)):
        bonus_seq = [{str(k).replace("\\", "/").lower(): float(v)
                      for k, v in (d or {}).items()}
                     for d in track_bonus]
    elif track_bonus:
        bonus_seq = [{str(k).replace("\\", "/").lower(): float(v)
                      for k, v in track_bonus.items()}]
    else:
        bonus_seq = []
    bonus = bonus_seq[0] if bonus_seq else {}

    def _bonus_at(slot_i: int, key: str) -> float:
        if not bonus_seq:
            return 0.0
        d = bonus_seq[min(max(0, int(slot_i)), len(bonus_seq) - 1)]
        return d.get(key, 0.0)

    role_map = {str(k).replace("\\", "/").lower(): str(v)
                for k, v in (role_of or {}).items() if v}
    allowed_roles = ({str(x) for x in allow_roles} if allow_roles else None)
    off_limit = (int(max_offrole) if max_offrole is not None
                 else (0 if allowed_roles else -1))
    role_pen = max(0.0, float(role_penalty))

    def _is_off(rk: str) -> bool:
        if not allowed_roles:
            return False
        role = role_map.get(rk)
        # общие/системные треки (роль None) не отсекаются папкой
        return bool(role) and role not in allowed_roles

    start_e = _energy_arc(0.0, arc)
    # с явной дугой (вайб-сет) энергия важнее: вайб-бонус остаётся мягким
    if arc_weight is not None:
        arc_w = float(arc_weight)
    else:
        arc_w = 2.0 if arc else 1.1
    seed_sigma = 0.26 if arc else 0.35
    states: list[dict] = []

    def _mk_state(row, direction):
        k = _track_key(row)
        off = 1 if _is_off(k) else 0
        return {
            "seq": [row],
            "used": {k},
            "names": {dedupe.group_key(row)},
            "cost": (arc_w * abs(erank.get(k, 0.5) - start_e)
                     - _bonus_at(0, k) + role_pen * off),
            "dir": direction,
            "dur": float(row.get("duration") or 0.0),
            "last": k,
            "off": off,
        }

    if allowed_roles and off_limit == 0:
        seed_pool = [r for r in pool if not _is_off(_track_key(r))]
        if not seed_pool:
            seed_pool = pool
    else:
        seed_pool = pool

    if seed_row is not None:
        sb = _bpm(seed_row) or target_bpm
        states.append(_mk_state(
            seed_row,
            _seed_direction(sb, lo, hi, span, bpm_dir, shuffle)))
    elif shuffle:
        # Старт из всех BPM-зон: зоны равновероятны, внутри зоны — вес по
        # близости к старту энергетической дуги (+floor, чтобы любой трек
        # имел ненулевой шанс) и вайб-бонусу трека. Так «Собрать» не
        # сваливается в один темп, а вайб-запрос тянет к подходящим трекам.
        n_zones = 12
        zone_w = [0.0] * n_zones
        raw_w = []
        zone_of = []
        for r in seed_pool:
            bpm = _bpm(r)
            z = min(n_zones - 1, max(0, int((bpm - lo) / span * n_zones)))
            w = math.exp(-abs(erank.get(_track_key(r), 0.5) - start_e)
                         / seed_sigma) + 0.08
            b = _bonus_at(0, _track_key(r))
            if b:
                w *= math.exp(max(-1.8, min(1.8, b)))
            if _is_off(_track_key(r)):
                w *= math.exp(-role_pen)
            raw_w.append(w)
            zone_of.append(z)
            zone_w[z] += w
        weights = [raw_w[i] / zone_w[zone_of[i]]
                   if zone_w[zone_of[i]] > 0 else 0.0
                   for i in range(len(seed_pool))]
        x = random.random() * sum(weights)
        acc = 0.0
        row = seed_pool[-1]
        for r, w in zip(seed_pool, weights):
            acc += w
            if x <= acc:
                row = r
                break
        sb = _bpm(row)
        states.append(_mk_state(
            row, _seed_direction(sb, lo, hi, span, bpm_dir, shuffle)))
    else:
        row = min(seed_pool, key=lambda r: (
            arc_w * abs(erank.get(_track_key(r), 0.5) - start_e)
            - _bonus_at(0, _track_key(r))
            + (role_pen if _is_off(_track_key(r)) else 0.0),
            _track_key(r)))
        sb = _bpm(row)
        states.append(_mk_state(
            row, _seed_direction(sb, lo, hi, span, bpm_dir, shuffle)))

    ranker = _set_ranker()
    k_pre = 64
    rng = random
    finished: list[dict] = []

    for i in range(1, n_slots):
        frac = i / max(1, n_slots - 1)
        if float(bpm_drift) > 0 and target_bpm > 0:
            shape = math.sin(2.0 * math.pi * frac)
            drift_target = target_bpm * (
                1.0 + float(bpm_drift) * shape)
        else:
            drift_target = None
        target_e = _energy_arc(frac, arc)

        # состояния, уже набравшие max_minutes, завершаем
        live: list[dict] = []
        for st in states:
            if max_minutes and st["dur"] / 60.0 >= float(max_minutes):
                finished.append(st)
            else:
                live.append(st)
        if not live:
            break

        shortlists: list[tuple[dict, dict, float, list]] = []
        for st in live:
            cur = st["seq"][-1]
            cur_key = st["last"]
            cb = _bpm(cur)
            direction = float(st["dir"])
            if step > 0 and direction > 0 and cb * 1.002 > hi:
                direction = -1.0
            elif step > 0 and direction < 0 and cb * 0.998 < lo:
                direction = 1.0
            used, names = st["used"], st["names"]
            cur_attr = _attr(cur)
            base = []
            for r in pool:
                rk = _track_key(r)
                if rk in used or dedupe.group_key(r) in names:
                    continue
                cand_off = 1 if _is_off(rk) else 0
                if (cand_off and off_limit >= 0
                        and int(st.get("off") or 0) >= off_limit):
                    continue
                c = _edge_base_cost(cur, r, cur_attr, _attr(r), target_e,
                                    erank, direction, step,
                                    energy_weight=arc_w)
                if bonus_seq:
                    c -= _bonus_at(i, rk)
                if cand_off:
                    c += role_pen * cand_off
                if drift_target is not None and drift_target > 0:
                    c += 1.5 * abs(math.log2(_bpm(r) / max(1e-6, drift_target)))
                base.append((c, rk, r, cand_off))
            if not base:
                continue
            base.sort(key=lambda x: (x[0], x[1]))
            shortlists.append((st, cur, direction, base[:k_pre], base))

        if not shortlists:
            break

        # ranker одним батчем по всем шортлистам (вкусовой бонус, не фильтр)
        pairs = []
        bounds = []
        if ranker is not None:
            for st, cur, direction, short, base in shortlists:
                cid = _rank_id(cur)
                for _, _, r, _off in short:
                    pairs.append((cid, _rank_id(r)))
                bounds.append(len(pairs))
        ps = ranker.scores(pairs) if (ranker is not None and pairs) else None

        succ: list[dict] = []
        p_idx = 0
        for st, cur, direction, short, base in shortlists:
            cur_key = st["last"]
            used, names = st["used"], st["names"]
            for bc, rk, r, cand_off in short:
                if ps is not None:
                    p = float(ps[p_idx])
                    p_idx += 1
                else:
                    p = 0.5
                v = _vocal_pair(cur, r)
                total = st["cost"] + bc - 0.9 * p + 1.0 * v
                succ.append({
                    "seq": st["seq"] + [r],
                    "used": used | {rk},
                    "names": names | {dedupe.group_key(r)},
                    "cost": total,
                    "dir": direction,
                    "dur": st["dur"] + float(r.get("duration") or 0.0),
                    "last": rk,
                    "off": int(st.get("off") or 0) + cand_off,
                })
            # редкий «дикий» кандидат (explore > 0): любой оставшийся трек
            if shuffle and explore > 0 and rng.random() < explore:
                in_short = {x[1] for x in short}
                cur_off = int(st.get("off") or 0)
                extra = [(bc, rk, r, off) for bc, rk, r, off in base
                         if rk not in in_short
                         and (not off or off_limit < 0 or cur_off < off_limit)]
                if extra:
                    bc, rk, r, cand_off = rng.choice(extra)
                    v = _vocal_pair(cur, r)
                    succ.append({
                        "seq": st["seq"] + [r],
                        "used": used | {rk},
                        "names": names | {dedupe.group_key(r)},
                        "cost": st["cost"] + bc + 1.5 + 1.0 * v,
                        "dir": direction,
                        "dur": st["dur"] + float(r.get("duration") or 0.0),
                        "last": rk,
                        "off": cur_off + cand_off,
                    })
        if not succ:
            break
        succ.sort(key=lambda s: (s["cost"], s["last"]))
        nxt: list[dict] = []
        seen_last: set[str] = set()
        for s in succ:
            if s["last"] in seen_last:
                continue
            nxt.append(s)
            seen_last.add(s["last"])
            if len(nxt) >= int(beam):
                break
        if len(nxt) < int(beam):
            chosen_ids = {id(s) for s in nxt}
            for s in succ:
                if id(s) not in chosen_ids:
                    nxt.append(s)
                    if len(nxt) >= int(beam):
                        break
        states = nxt

    final_pool = finished + states
    if not final_pool:
        return target_bpm, []
    max_len = max(len(s["seq"]) for s in final_pool)
    best = min((s for s in final_pool if len(s["seq"]) == max_len),
               key=lambda s: (round(s["cost"], 9),
                              tuple(_track_key(r) for r in s["seq"])))
    out = best["seq"]
    seed_bpm = float(_bpm(out[0]) or target_bpm)
    return seed_bpm, out


def plan_chain(conn, seed, n_tracks: int = 7,
               exclude: list[str] | None = None, **kwargs) -> list[dict]:
    """Продолжение сета после конкретного трека (возвращает только новые)."""
    exclude = set(str(x) for x in (exclude or []))
    all_rows = _rows(conn)
    seed_row = seed if isinstance(seed, dict) else None
    if seed_row is None:
        sid = str(seed)
        for r in all_rows:
            if str(r.get("id")) == sid or str(r.get("path")) == sid:
                seed_row = r
                break
    if seed_row is None:
        return []
    target_bpm = _bpm(seed_row) or 120.0
    seed_arg = (seed_row.get("id")
                if seed_row.get("id") is not None else seed_row.get("path"))
    plan = plan_set(conn, n_tracks=int(n_tracks) + 1, target_bpm=target_bpm,
                    seed=seed_arg, exclude=exclude,
                    shuffle=True, **kwargs)[1]
    out = [r for r in plan[1:] if str(r.get("path")) not in exclude]
    return out[:int(n_tracks)]
