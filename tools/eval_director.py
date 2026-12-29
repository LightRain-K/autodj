"""Сценарная оценка Director: реальная библиотека + локальная 9B/планировщик.

Симулирует вечера без звука: фазы, старт треков, AUTO-продление; считает
совместимость стыков, роли/фазы, повторы, энергию по фазам; проверяет чат и
контролы на реальной локальной LLM (9B через llama_runtime).
Запуск: `.venv\\Scripts\\python.exe -X utf8 tools\\eval_director.py`
"""
from __future__ import annotations

import json
import re
import sys
import tempfile
import time
from datetime import datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from autodj import compat, db as dbmod, director, planner, roles  # noqa: E402
from autodj import transition_critic as tc  # noqa: E402


def _folder_role(path: str) -> str | None:
    return roles.folder_role(path)


def _event_now(description: str) -> float:
    """Время за 30 минут до начала, указанного в описании (для симуляции)."""
    dt = datetime.now().astimezone().replace(second=0, microsecond=0)
    m = re.search(r"(?<!\d)(\d{1,2})[:.](\d{2})", str(description or ""))
    if m:
        h, mi = int(m.group(1)), int(m.group(2))
        if 0 <= h <= 23 and 0 <= mi <= 59:
            dt = dt.replace(hour=h, minute=mi) - timedelta(minutes=30)
    return dt.timestamp()


def simulate_evening(db_path: str, template: str, description: str,
                     n_tracks: int, extra_play: int = 4,
                     include_picked: bool = False) -> dict:
    tmp = Path(tempfile.mkdtemp(prefix="autodj_dir_"))
    now = _event_now(description)
    d = director.Director.start_from_template(
        None, template, description=description, n_tracks=n_tracks,
        target_bpm=None, mode="auto", learn_from_user=True, now=now,
        db_path=db_path, memory_path=tmp / "mem.json",
        events_path=tmp / "events.jsonl")
    target_total = int(n_tracks) + int(extra_play)
    local_q: list[dict] = []
    picked: list[dict] = []
    phases_log: list[dict] = []
    guard = 0
    while len(picked) < target_total and guard < target_total * 6:
        guard += 1
        if not local_q:
            picks = d.extend_queue(horizon=8, now=now)
            if not picks:
                # фаза могла переключиться/очередь в state — добираем ещё раз
                picks = d.extend_queue(horizon=8, now=now + 60)
                if not picks:
                    break
            local_q.extend(picks)
            continue
        t = local_q.pop(0)
        before_phase = d.state.phase_idx
        d.on_track_started(t, now=now)
        now += float(t.get("duration") or 230.0)
        picked.append(t)
        if d.state.phase_idx != before_phase:
            phases_log.append({"after_played": len(picked),
                               "phase_idx": d.state.phase_idx,
                               "label": d.active_phase().get("label")})
    # метрики
    keys = [planner._track_key(r) for r in picked]
    unique = len(set(keys)) == len(keys)
    lv = {"green": 0, "yellow": 0, "red": 0}
    for a, b in zip(picked, picked[1:]):
        lv[compat.transition_compat(a, b)["level"]] += 1
    total_tr = sum(lv.values()) or 1
    by_phase: dict[str, dict] = {}
    for r in picked:
        label = str(r.get("phase") or "—")
        bp = by_phase.setdefault(label, {"count": 0, "energy_sum": 0.0,
                                         "bpm_sum": 0.0, "roles": {},
                                         "off_role": 0})
        bp["count"] += 1
        bp["energy_sum"] += float(r.get("energy_mean") or 0.0)
        bp["bpm_sum"] += float(r.get("bpm") or 0.0)
        role = _folder_role(str(r.get("path") or ""))
        if role:
            bp["roles"][role] = bp["roles"].get(role, 0) + 1
        # допустимые роли фазы
        try:
            ph = next(p for p in d.state.phases
                      if p.get("label") == label)
            allowed = set(ph.get("roles") or [])
            if role and allowed and role not in allowed:
                bp["off_role"] += 1
        except StopIteration:
            pass
    phase_summary = []
    for label, bp in by_phase.items():
        cnt = max(1, bp["count"])
        phase_summary.append({
            "label": label, "count": bp["count"],
            "mean_energy": round(bp["energy_sum"] / cnt, 3),
            "mean_bpm": round(bp["bpm_sum"] / cnt, 1),
            "roles": bp["roles"], "off_role": bp["off_role"],
        })
    # MAE энергии относительно дуги фазы (по перцентилю энергии в библиотеке)
    energy_mae = None
    try:
        conn = dbmod.connect(db_path)
        all_rows = planner._rows(conn)
        conn.close()
        erank = planner._energy_ranks(all_rows)
        counts: dict[str, int] = {}
        errs = []
        phase_by_label = {p.get("label"): p for p in d.state.phases}
        totals = {}
        for r in picked:
            lb = str(r.get("phase") or "")
            totals[lb] = totals.get(lb, 0) + 1
        for r in picked:
            lb = str(r.get("phase") or "")
            idx = counts.get(lb, 0)
            counts[lb] = idx + 1
            ph = phase_by_label.get(lb) or {}
            arc = ph.get("arc") or {"start": 0.35, "peak": 0.85,
                                    "peak_pos": 0.6, "end": 0.4}
            sh = float(d.state.energy_shift or 0.0)
            arc2 = {k: max(0.0, min(1.0, float(arc.get(k, dv)) + sh))
                    for k, dv in (("start", 0.35), ("peak", 0.85),
                                  ("end", 0.4))}
            arc2["peak_pos"] = float(arc.get("peak_pos", 0.6))
            pos = (idx / max(1, totals[lb] - 1)) if totals[lb] > 1 else 0.0
            tgt = planner._energy_arc(pos, arc2)
            errs.append(abs(float(erank.get(planner._track_key(r), 0.5)) - tgt))
        if errs:
            energy_mae = round(sum(errs) / len(errs), 4)
    except Exception:  # noqa: BLE001
        energy_mae = None
    # Transition Critic: объективные «уши» по всем стыкам сета
    try:
        crit = tc.audit_sequence(picked)
        critic_summary = {
            "levels": crit["levels"], "good_pct": crit["good_pct"],
            "avoid_pct": crit["avoid_pct"], "mean_score": crit["mean_score"],
            "worst": [
                {"pair": [r["pair"][0].split("/")[-1], r["pair"][1].split("/")[-1]],
                 "level": r["level"], "score": r["score"],
                 "reasons": r["reasons"][:3]}
                for r in crit["worst"][:3]],
        }
    except Exception as e:  # noqa: BLE001
        critic_summary = {"error": str(e)}
    # ожидаемые фазы шаблона
    from autodj.set_templates import TEMPLATES
    tmpl = TEMPLATES.get(template, {})
    result = {
        "template": template, "description": description,
        "n_tracks": n_tracks, "target_total": target_total,
        "played": len(picked), "unique": unique,
        "phases_expected": [p.get("label") for p in
                            tmpl.get("phases", [])],
        "phases_seen": [p["label"] for p in phase_summary],
        "phase_summary": phase_summary,
        "phase_transitions": phases_log,
        "compat": lv,
        "green_pct": round(100.0 * lv["green"] / total_tr, 1),
        "red_pct": round(100.0 * lv["red"] / total_tr, 1),
        "green_yellow_pct": round(100.0 * (lv["green"] + lv["yellow"])
                                  / total_tr, 1),
        "energy_mae": energy_mae,
        "critic": critic_summary,
        "wall_s": None,
    }
    if include_picked:
        result["picked"] = picked
    return result


CHAT_QUERIES = [
    ("корпоратив 40+, 22:00–02:00, начать спокойно, к 23:30 танцпол, "
     "побольше русской попсы и диско",
     "сделай энергичнее и добавь русской попсы с диско, тяжёлый рэп убери"),
    ("корпоратив 40+, 22:00–02:00, начать спокойно, к 23:30 танцпол, "
     "побольше русской попсы и диско",
     "почему ты выбрал именно этот трек и что будет дальше?"),
    ("свадьба с 16:00 до 23:00: встреча гостей, банкет, танцпол и медляки",
     "гости опаздывают на 30 минут, что делать с планом?"),
    ("клубная ночь с 23:00 до 06:00: разогрев, пик и afterparty",
     "переходи к следующей фазе и продли вечер на 30 минут"),
]


def chat_scenarios(db_path: str) -> list[dict]:
    out = []
    for desc, msg in CHAT_QUERIES:
        tmp = Path(tempfile.mkdtemp(prefix="autodj_dirc_"))
        now0 = _event_now(desc)
        # шаблон определяет conductor по описанию (9B); n_tracks фиксируем
        d = director.Director.start_from_description(
            None, desc, n_tracks=12, target_bpm=None, mode="auto",
            learn_from_user=True, now=now0, db_path=db_path,
            memory_path=tmp / "mem.json", events_path=tmp / "ev.jsonl")
        picks = d.build_initial(horizon=8, now=now0)
        # один трек уже играет, чтобы контекст был живым
        if picks:
            d.on_track_started(picks[0], now=now0 + 30)
        upcoming = [{"name": r.get("name") or Path(str(r.get("path"))).stem,
                     "bpm": r.get("bpm"), "camelot": r.get("camelot"),
                     "energy_mean": r.get("energy_mean"),
                     "phase": r.get("phase")} for r in picks[1:6]]
        t0 = time.time()
        res = d.ask(msg, now=now0 + 300, apply=True, upcoming=upcoming)
        dt = time.time() - t0
        out.append({
            "description": desc, "message": msg,
            "template": d.state.template_key,
            "say": res.get("say"), "actions": res.get("actions"),
            "applied": res.get("applied"), "source": res.get("source"),
            "sec": round(dt, 2),
            "state": {
                "energy_shift": d.state.energy_shift,
                "extra_query": d.state.extra_query,
                "avoid_query": d.state.avoid_query,
                "phase_idx": d.state.phase_idx,
                "phase_label": d.active_phase().get("label"),
                "extended_min": (round((d.state.ends_at_ts - d.state.start_ts) / 60)
                                 if d.state.ends_at_ts else None),
            },
        })
    return out


EVENINGS = [
    ("corporate_3", "корпоратив 40+, 22:00–02:00, начать спокойно, "
     "к 23:30 танцпол, побольше русской попсы и диско, без тяжёлого рэпа", 24),
    ("club_night", "клубная ночь с 23:00 до 06:00: разогрев, пик и afterparty", 20),
    ("wedding_full", "свадьба с 16:00 до 23:00: встреча гостей, банкет, "
     "танцпол и медляки", 24),
    ("kids", "детский день рождения, весёлые быстрые песенки, 12 треков", 12),
]


def main() -> int:
    db = "library.db"
    t0 = time.time()
    evenings = []
    for key, desc, n in EVENINGS:
        t = time.time()
        r = simulate_evening(db, key, desc, n, extra_play=4)
        r["wall_s"] = round(time.time() - t, 1)
        evenings.append(r)
        crit = r.get("critic") or {}
        print(f"[{key}] played={r['played']}/{r['target_total']} "
              f"unique={r['unique']} green={r['green_pct']}% "
              f"green+yellow={r['green_yellow_pct']}% red={r['red_pct']}% "
              f"energy_mae={r['energy_mae']} critic={crit.get('levels')} "
              f"critic_score={crit.get('mean_score')} ({r['wall_s']}s)")
        for ph in r["phase_summary"]:
            print(f"   - {ph['label']}: {ph['count']} трек(ов), "
                  f"E={ph['mean_energy']} BPM={ph['mean_bpm']} "
                  f"роли={ph['roles']} off={ph['off_role']}")
    print("chat scenarios…", flush=True)
    chats = chat_scenarios(db)
    for c in chats:
        print(f"[{c['template']}] {c['sec']}s actions={c['actions']} "
              f"say={str(c['say'])[:110]}")
    metrics = {
        "generated": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "elapsed_s": round(time.time() - t0, 1),
        "evenings": evenings,
        "chats": chats,
    }
    out = ROOT / "data" / "director_eval_metrics.json"
    out.write_text(json.dumps(metrics, ensure_ascii=False, indent=1),
                   encoding="utf-8")
    print("saved", out, f"total {metrics['elapsed_s']}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
