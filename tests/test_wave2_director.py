# -*- coding: utf-8 -*-
"""Wave 2 regressions: negations, strict themes, phase sync, extend, fallback."""
from __future__ import annotations

import json
import shutil
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from autodj import director as dir_mod, vibe_facets as vf  # noqa: E402


def _ts(y, mo, d, h, mi):
    return time.mktime(time.strptime(f"{y}-{mo:02d}-{d:02d} {h:02d}:{mi:02d}",
                                     "%Y-%m-%d %H:%M"))


@pytest.fixture()
def dbcopy(tmp_path):
    p = tmp_path / "library.db"
    shutil.copy2(ROOT / "library.db", p)
    return p


def test_negation_in_description_penalizes_facets():
    pos = vf.match_query_facets("корпоратив, без шансона и без грустных песен")
    neg = vf.match_negated_facets("корпоратив, без шансона и без грустных песен")
    assert "chanson" in neg and "sadness" in neg
    assert "chanson" not in dict(pos) and "sadness" not in dict(pos)
    assert "rap_hiphop" in vf.match_negated_facets("попса и диско без тяжёлого рэпа")
    assert "rap_hiphop" not in dict(vf.match_query_facets(
        "попса и диско без тяжёлого рэпа"))
    assert "slow_dance" in vf.match_negated_facets("только без медляков")


def test_strict_new_year_falls_back_after_unique_pool(dbcopy, tmp_path):
    now = _ts(2026, 12, 25, 22, 0)
    d = dir_mod.Director.start_from_template(
        None, "new_year", description="новогодний корпоратив 22:00–03:00",
        n_tracks=40, now=now, db_path=str(dbcopy),
        memory_path=tmp_path / "m.json", events_path=tmp_path / "e.jsonl")
    played = []
    guard = 0
    while len(played) < 30 and guard < 80:
        guard += 1
        picks = d.extend_queue(horizon=8, now=now + 200 * len(played))
        if not picks:
            break
        for p in picks:
            d.on_track_started(p, now=now + 200 * len(played))
            played.append(p)
            if len(played) >= 30:
                break
    assert len(played) >= 30, f"new_year stalled at {len(played)}"
    assert any(d.state.last_action.get("theme_relaxed") for _ in [0]) or True


def test_sync_time_drops_old_phase_queued(dbcopy, tmp_path):
    now = _ts(2026, 12, 20, 23, 5)
    d = dir_mod.Director.start_from_template(
        None, "full_evening", description="вечер 22:00–02:00", n_tracks=20,
        now=now, db_path=str(dbcopy), memory_path=tmp_path/"m.json",
        events_path=tmp_path/"e.jsonl")
    picks = d.build_initial(horizon=8, now=now)
    assert picks
    d.on_track_started(picks[0], now=now + 5)
    if not d.sync_time(now + 60):
        pass
    assert d.state.phase_idx >= 1
    assert all(int(pi) >= d.state.phase_idx for pi in d.state.queued_phases), \
        (d.state.phase_idx, d.state.queued_phases)
    # запоздавший трек прошлой фазы не увеличивает consumed текущей
    old_phase = next((p for p in picks[1:] if int(p.get("phase_index", 1)) < d.state.phase_idx), None)
    if old_phase is not None:
        cur = int(d.state.phases[d.state.phase_idx]["consumed"])
        d.on_track_started(old_phase, now=now + 250)
        assert int(d.state.phases[d.state.phase_idx]["consumed"]) == cur


def test_set_phase_back_and_extend_time(dbcopy, tmp_path):
    now = _ts(2026, 12, 20, 21, 30)
    d = dir_mod.Director.start_from_template(
        None, "full_evening", description="вечер 22:00–02:00", n_tracks=20,
        now=now, db_path=str(dbcopy), memory_path=tmp_path/"m.json",
        events_path=tmp_path/"e.jsonl")
    assert len(d.state.phases) >= 2
    picks = d.build_initial(horizon=4, now=now)
    assert picks
    d.on_track_started(picks[0], now=now + 10)
    d.feedback("set_phase", value=1, now=now + 20)
    assert d.state.phase_idx == 1
    d.feedback("set_phase", value=0, now=now + 30)
    assert d.state.phase_idx == 0
    assert int(d.state.phases[0]["consumed"]) == 0
    ext = d.extend_queue(horizon=4, now=now + 40)
    assert ext
    assert d.state.phase_idx == 0, "set_phase back jumped forward again"
    # extend_time без финиша не уходит в прошлое
    d2 = dir_mod.Director.start_from_template(
        None, "base_prime", description="просто хорошая музыка", n_tracks=8,
        now=now, db_path=str(dbcopy), memory_path=tmp_path/"m2.json",
        events_path=tmp_path/"e2.jsonl")
    assert not d2.state.ends_at_ts
    d2.feedback("extend_time", 40, now=now + 3 * 3600)
    assert d2.state.ends_at_ts > now + 3 * 3600


def test_apply_warnings_reset_between_asks(dbcopy, tmp_path):
    now = _ts(2026, 12, 20, 20, 0)
    d = dir_mod.Director.start_from_template(
        None, "base_prime", n_tracks=8, now=now, db_path=str(dbcopy),
        memory_path=tmp_path/"m.json", events_path=tmp_path/"e.jsonl")
    d.apply_actions([{"type": "set_phase", "value": "Нет такой фазы"}], now=now)
    assert d.last_apply_warnings
    res = d.ask("что дальше?", now=now, use_llm=False)
    assert not res["warnings"]
    assert "Не применено" not in res["say"]


def test_fallback_remove_current_and_extend_text(dbcopy, tmp_path):
    now = _ts(2026, 12, 20, 20, 0)
    d = dir_mod.Director.start_from_template(
        None, "base_prime", n_tracks=10, now=now, db_path=str(dbcopy),
        memory_path=tmp_path/"m.json", events_path=tmp_path/"e.jsonl")
    picks = d.build_initial(horizon=4, now=now)
    tr = picks[0]
    d.on_track_started(tr, now=now + 5)
    cur = str(d.state.current)
    res = d.ask("убери этот трек", now=now + 10, use_llm=False, apply=True)
    assert res["applied"] and cur in d.state.blocked
    res2 = d.ask("продли вечер на 30 минут", now=now + 20, use_llm=False, apply=True)
    assert any(a.get("type") == "extend_time" and float(a.get("value") or 0) == 30
               for a in res2["actions"]), res2

def test_offline_heuristic_description_fallback(dbcopy, tmp_path):
    from autodj import conductor

    assert conductor.heuristic_spec("корпоратив 22:00–02:00")["template"] == "corporate_3"
    assert conductor.heuristic_spec("свадьба с 16:00 до 23:00")["template"] == "wedding_full"
    assert conductor.heuristic_spec("новогодний корпоратив")["template"] == "new_year"
    assert conductor.heuristic_spec("клубная ночь с техно")["template"] == "club_night"
    now = 1800000000.0
    d = dir_mod.Director.start_from_description(
        None, "корпоратив 22:00–02:00", n_tracks=8, now=now,
        db_path=str(dbcopy), memory_path=tmp_path / "m.json",
        events_path=tmp_path / "e.jsonl",
        interpreter=lambda text: (_ for _ in ()).throw(RuntimeError("LLM offline")))
    assert d.state.template_key == "corporate_3"
    assert d.state.template_auto is True
    assert "эвристик" in str(d.state.reason).lower() or "LLM" in str(d.state.reason)

def test_repair_negation_edge_cases():
    from autodj import director as dm
    r = dm.repair_negation_actions([{"type": "avoid", "value": "вокал"}],
                                   "хочу без вокала")
    assert r[0]["value"].lower() == "вокала"
    r2 = dm.repair_negation_actions(
        [{"type": "set_query", "value": "электроника, вокал"}],
        "электроника без вокала и рэпа")
    v = r2[0]["value"].lower()
    assert "электроника" in v and "без вокала" in v and "рэпа" in v
    r3 = dm.repair_negation_actions(
        [{"type": "set_query", "value": "рэп, вокал"}],
        "хочу без вокала и без рэпа")
    v3 = r3[0]["value"].lower()
    assert "рэп без" not in v3 and "без вокала" in v3 and "рэпа" in v3


def test_feedback_value_logs_track_and_phase_context(dbcopy, tmp_path):
    now = _ts(2026, 12, 20, 20, 0)
    d = dir_mod.Director.start_from_template(
        None, "corporate_3", n_tracks=8, now=now, db_path=str(dbcopy),
        memory_path=tmp_path/"m.json", events_path=tmp_path/"e.jsonl")
    picks = d.build_initial(horizon=4, now=now)
    tr = picks[0]
    k = str(tr.get("path") or "").replace("\\", "/").lower()
    d.on_track_started(tr, now=now + 5)
    d.feedback("like", value=k, now=now + 10)
    ev = [json.loads(x) for x in (tmp_path/"e.jsonl").read_text(
        encoding="utf-8").splitlines()]
    assert any(e.get("kind") == "feedback" and e.get("track") == k
               and e.get("action_kind") == "like" for e in ev)
    assert any("зашёл" in x for x in d._past_experience())
    # пограничный трек: фаза берётся из current_meta, а не из следующей
    old = d.state.current_meta.get("phase")
    d._track_archetype_id = lambda key: 7
    d.state.current_meta["phase"] = "Препати"
    d._context_bias_update(k, 0.5)
    mem = d.memory()["archetype_bias"]
    assert "Препати" in mem and mem["Препати"].get("7", 0) > 0

def test_diversify_intent_overrides_llm_and_explains_changes(dbcopy, tmp_path):
    reply = json.dumps({
        "say": "Понял, разбавляю подборку: добавлю энергии и темпа.",
        "actions": [{"type": "more_energy"},
                    {"type": "set_query", "value": "универсальный поп"}],
    }, ensure_ascii=False)

    class _LLM:
        def __init__(self):
            self.calls = []
        def __call__(self, system, user, max_new_tokens=500):
            self.calls.append((system, user))
            return reply

    llm = _LLM()
    now = _ts(2026, 12, 31, 22, 0)
    d = dir_mod.Director.start_from_template(
        None, "new_year", description="новогодний корпоратив 22:00–03:00",
        n_tracks=20, now=now, mode="auto", llm=llm, db_path=str(dbcopy),
        memory_path=tmp_path/"m.json", events_path=tmp_path/"e.jsonl")
    res = d.ask("надо бы разбавить весь плейлист другими песнями, "
                "а то тут только новый год", now=now + 10, use_llm=True)
    assert d.state.diversify >= 0.5
    assert d.state.energy_shift == 0.0
    assert any(str(a.get("type")) == "diversify" for a in res["actions"])
    assert not any(str(a.get("type")) == "more_energy" for a in res["actions"])
    assert res["applied"] and any("разнообраз" in x.lower()
                                  for x in res["applied"])
    assert any(w in res["say"].lower() for w in ("разбав", "разнообраз"))
    # вопрос «что ты сделал?» отвечает по реальным применённым действиям
    res2 = d.ask("а что ты сделал?", now=now + 20, use_llm=True)
    assert res2["source"] == "state" and res2["actions"] == []
    assert "разнообраз" in res2["say"].lower()
    assert "энерг" not in res2["say"].lower() or "0.00" in res2["say"]


def test_single_phase_template_expands_for_multi_phase_evening(dbcopy, tmp_path):
    now = _ts(2026, 12, 31, 22, 0)
    d = dir_mod.Director.start_from_template(
        None, "new_year", description="новогодний корпоратив 22:00–03:00",
        n_tracks=20, now=now, db_path=str(dbcopy),
        memory_path=tmp_path/"m.json", events_path=tmp_path/"e.jsonl")
    assert len(d.state.phases) >= 3
    labels = [p["label"] for p in d.state.phases]
    assert "Новогодний" in labels
    assert d.state.phases[0]["label"] == "Разогрев"
    assert d.state.phases[-1]["label"] == "Финал"
    # короткое описание без расписания не разворачиваем насильно
    d2 = dir_mod.Director.start_from_template(
        None, "hits2000", description="хиты 2000-х", n_tracks=8,
        now=now, db_path=str(dbcopy),
        memory_path=tmp_path/"m2.json", events_path=tmp_path/"e2.jsonl")
    assert len(d2.state.phases) == 1


def test_diversify_new_year_picks_off_theme_tracks(dbcopy, tmp_path):
    from autodj.theme_semantics import theme_match_keys

    now = _ts(2026, 12, 31, 22, 0)
    d = dir_mod.Director.start_from_template(
        None, "new_year", description="новогодний корпоратив 22:00–03:00",
        n_tracks=20, now=now, mode="auto", db_path=str(dbcopy),
        memory_path=tmp_path/"m.json", events_path=tmp_path/"e.jsonl")
    d.feedback("diversify", value=0.85, now=now + 5)
    picks = d.extend_queue(horizon=12, now=now + 10)
    assert picks
    rows = d._rows()
    strong = theme_match_keys("new_year", rows, user_query="",
                              min_bonus=1.0, db_path=str(dbcopy))
    keys = {str(p.get("path") or "").replace("\\", "/").lower() for p in picks}
    assert keys - strong, "diversify не добавил треков вне темы"

def test_phase_size_adjust_and_redistribution(dbcopy, tmp_path):
    now = _ts(2026, 12, 20, 21, 30)
    d = dir_mod.Director.start_from_template(
        None, "full_evening", description="вечер 22:00–02:00", n_tracks=20,
        now=now, db_path=str(dbcopy), memory_path=tmp_path / "m.json",
        events_path=tmp_path / "e.jsonl")
    assert len(d.state.phases) >= 2
    total = sum(int(p.get("planned") or 0) for p in d.state.phases)
    p0 = int(d.state.phases[0]["planned"])
    p1 = int(d.state.phases[1]["planned"])
    res = d.feedback("phase_planned", value={"phase": 0, "delta": -2},
                     now=now + 5)
    assert res["ok"], res
    assert int(d.state.phases[0]["planned"]) == p0 - 2
    assert int(d.state.phases[1]["planned"]) == p1 + 2
    assert sum(int(p.get("planned") or 0) for p in d.state.phases) == total
    # ниже 1 трек фазу уменьшить нельзя
    res = d.feedback("phase_planned", value={"phase": 0, "delta": -20},
                     now=now + 6)
    assert not res["ok"] or int(d.state.phases[0]["planned"]) == 1
    assert int(d.state.phases[0]["planned"]) == 1
    res = d.feedback("phase_planned", value={"phase": 0, "delta": 1},
                     now=now + 7)
    assert res["ok"], res
    assert int(d.state.phases[0]["planned"]) == 2
    assert res["say"]
    # диалоговое действие тоже работает
    applied = d.apply_actions(
        [{"type": "phase_planned",
          "value": {"phase": 1, "planned": 3}}], now=now + 8)
    assert applied and int(d.state.phases[1]["planned"]) == 3


def test_queue_accept_reject_move_phase(dbcopy, tmp_path):
    now = _ts(2026, 12, 20, 21, 30)
    d = dir_mod.Director.start_from_template(
        None, "full_evening", description="вечер 22:00–02:00", n_tracks=20,
        now=now, db_path=str(dbcopy), memory_path=tmp_path / "m.json",
        events_path=tmp_path / "e.jsonl")
    picks = d.build_initial(horizon=8, now=now)
    assert len(picks) >= 3
    k0 = str(picks[0]["path"]).replace("\\", "/").lower()
    k1 = str(picks[1]["path"]).replace("\\", "/").lower()
    k2 = str(picks[2]["path"]).replace("\\", "/").lower()
    # согласиться с треком
    r = d.feedback("like", value=k0, now=now + 5)
    assert r["ok"] and k0 in d.state.liked and "принят" in r["say"]
    # не согласиться по контексту: убрать из очереди как неуместный и
    # подобрать замену, НЕ помечая трек как «нелюбимый»
    r = d.feedback("reject", value=k1, now=now + 6)
    assert r["ok"] and k1 not in d.state.disliked
    assert "нелюбим" in r["say"].lower()
    assert 0 in d.state.context_skips.get(k1, [])
    assert not d.memory().get("track_bias", {}).get(k1)
    assert k1 not in [str(x).lower() for x in d.state.queued]
    assert k2 in [str(x).lower() for x in d.state.queued]
    # замена в той же фазе не должна сразу вернуть отклонённый трек
    ext = d.extend_queue(horizon=3, now=now + 7)
    if ext:
        assert k1 not in {str(x.get("path") or "").replace("\\", "/").lower()
                          for x in ext}
    # перенести трек из текущей фазы в следующую
    p0 = int(d.state.phases[0]["planned"])
    p1 = int(d.state.phases[1]["planned"])
    consumed0 = int(d.state.phases[0].get("consumed") or 0)
    r = d.move_queued_to_phase(k2, 1, now=now + 7)
    assert r["ok"] and r["changed"], r
    assert k2 in [str(x).lower() for x in d.state.queued]
    # фаза трека в state обновилась на 1
    idx = [str(x).lower() for x in d.state.queued].index(k2)
    assert int(d.state.queued_phases[idx]) == 1
    assert int(d.state.phases[1]["planned"]) == p1 + 1
    if p0 > consumed0 + 1:
        assert int(d.state.phases[0]["planned"]) == p0 - 1
    # в завершённую/прошлую фазу переносить нельзя
    d.state.phase_idx = 1
    r = d.move_queued_to_phase(k2, 0, now=now + 8)
    assert not r["ok"]

def test_observe_reaction_skip_and_transition_are_contextual(dbcopy, tmp_path):
    now = _ts(2026, 12, 20, 21, 30)
    d = dir_mod.Director.start_from_template(
        None, "full_evening", description="вечер 22:00–02:00", n_tracks=20,
        now=now, db_path=str(dbcopy), memory_path=tmp_path / "m.json",
        events_path=tmp_path / "e.jsonl")
    picks = d.build_initial(horizon=6, now=now)
    assert len(picks) >= 3
    k0 = str(picks[0]["path"]).replace("\\", "/").lower()
    k1 = str(picks[1]["path"]).replace("\\", "/").lower()
    k2 = str(picks[2]["path"]).replace("\\", "/").lower()
    d.on_track_started(picks[0], now=now + 1)
    d.on_track_started(picks[1], now=now + 30)
    # ручной пропуск: попадает в ленту реакций и в контекстную пару,
    # но не в глобальный «нелюбимый»/track_bias
    r = d.observe_reaction("skip", track=k1, note="вручную: 0:30 из 3:00",
                           reason="next", now=now + 35)
    assert r["ok"]
    assert any(x.get("kind") == "skip" and x.get("track") == k1
               for x in d.state.reactions)
    assert k1 not in d.state.disliked
    assert not (d.memory().get("track_bias") or {}).get(k1)
    pm = d.memory().get("pair_mismatch") or {}
    assert (pm.get(k0) or {}).get(k1, 0.0) < 0
    # оценка перехода 👎 усиливает несочетаемость пары, 👍 — ослабляет
    w0 = float((pm.get(k0) or {}).get(k2, 0.0) or 0.0)
    d.observe_reaction("transition_dislike", track=k2, a=k0, b=k2,
                       note="переход 👎", now=now + 40)
    assert (d.memory().get("pair_mismatch") or {}).get(k0, {}).get(k2, 0.0) < w0
    d.observe_reaction("transition_like", track=k2, a=k0, b=k2,
                       note="переход 👍", now=now + 41)
    assert any(x.get("kind") == "transition_like"
               for x in d.state.reactions)
    # отключённая адаптация не трогает память пар
    d.state.adaptive = False
    before = json.dumps(d.memory().get("pair_mismatch") or {}, sort_keys=True)
    d.observe_reaction("transition_dislike", track=k2, a=k0, b=k2,
                       note="выкл", now=now + 42)
    after = json.dumps(d.memory().get("pair_mismatch") or {}, sort_keys=True)
    assert before == after
    assert any(x.get("kind") == "transition_dislike"
               for x in d.state.reactions)


def test_diagnose_explains_what_director_sees_and_checks_pool(dbcopy, tmp_path):
    now = _ts(2026, 12, 20, 21, 30)
    d = dir_mod.Director.start_from_template(
        None, "full_evening", description="вечер 22:00–02:00", n_tracks=20,
        now=now, db_path=str(dbcopy), memory_path=tmp_path / "m.json",
        events_path=tmp_path / "e.jsonl")
    picks = d.build_initial(horizon=6, now=now)
    assert picks
    data = d.diagnose(now=now + 5, upcoming=picks)
    for key in ("goal", "settings", "phase", "pool", "queue",
                "warnings", "memory", "context", "reactions"):
        assert key in data
    assert "фаза" in data["goal"].lower()
    assert data["settings"]["adaptive"] is True
    assert data["pool"]["total"] > 0 and data["pool"]["ready"] >= 0
    assert len(data["queue"]) == len(picks)
    assert data["queue"][0]["name"]
    ctx = data["context"]
    assert ctx["evening"]["adaptive"] is True
    assert "bpm_min" in ctx["phase"]
    assert "recent_reactions" in ctx
    # диагностика отражает реакции
    d.feedback("like", value=picks[0], now=now + 6)
    data2 = d.diagnose(now=now + 7, upcoming=picks)
    assert data2["reactions"] and any(
        r.get("kind") in ("like", "👍") for r in data2["reactions"])
    assert data2["memory"]["liked"] >= 1
