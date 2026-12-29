"""Director: время/фазы/контролы/LLM-действия/память (без тяжёлых моделей)."""

from __future__ import annotations

import json
from datetime import datetime, timedelta

import pytest

from autodj import director, planner, roles


def _row(i, folder, bpm, energy, key="8A"):
    return {
        "id": i, "path": f"music/{folder}/t{i}.mp3", "bpm": bpm,
        "duration": 190.0, "camelot": key, "energy_mean": energy,
        "grid_ok": 1, "kind": "track", "error": None,
        "mix_in": 8.0, "mix_out": 170.0, "grid_offset": 0.0,
        "sections_json": json.dumps([{"label": "body", "start": 0,
                                      "end": 190}]),
    }


@pytest.fixture
def lib(monkeypatch):
    rows = []
    i = 1
    for _ in range(10):
        rows.append(_row(i, "!PrePaty", 96.0 + i * 0.4, 0.10 + 0.01 * i))
        i += 1
    for _ in range(18):
        rows.append(_row(i, "PATY", 118.0 + (i % 12), 0.30 + 0.01 * (i % 9)))
        i += 1
    for _ in range(8):
        rows.append(_row(i, "POSTPATY", 92.0 + (i % 7), 0.15 + 0.01 * (i % 5)))
        i += 1
    monkeypatch.setattr(planner, "_rows", lambda conn: rows)
    monkeypatch.setattr(planner, "_set_ranker", lambda: None)
    monkeypatch.setattr(planner, "_vocal_pair", lambda a, b: 0.0)
    monkeypatch.setattr(director, "_semantic_bonus_map",
                        lambda state, rows, scale=0.30: {})
    return rows


class FakeLLM:
    def __init__(self, reply):
        self.reply = reply
        self.calls = []

    def __call__(self, system, user, max_new_tokens=500):
        self.calls.append((system, user, max_new_tokens))
        return self.reply


def _local_ts(hour=21, minute=30):
    now = datetime.now().astimezone().replace(
        hour=hour, minute=minute, second=0, microsecond=0)
    return now.timestamp()


def test_world_context_and_schedule():
    w = director.world_context(_local_ts(21, 30))
    assert w["time"] == "21:30" and w["part_of_day"] == "вечер"
    assert w["weekday"] in director._RU_WEEKDAYS
    ny = director.world_context(datetime(2027, 1, 1, 0, 30).timestamp())
    assert "Новый год" in (ny["holiday"] or "")

    now = _local_ts(21, 30)
    s, e, dur = director.parse_schedule("корпоратив 22:00–02:00, к 23:30 танцпол", now)
    assert dur == 240.0
    assert datetime.fromtimestamp(s).strftime("%H:%M") == "22:00"
    assert datetime.fromtimestamp(e).strftime("%H:%M") == "02:00"
    s2, e2, dur2 = director.parse_schedule("свадьба с 16:00 до 23:00", now)
    assert dur2 == 420.0
    s3, e3, dur3 = director.parse_schedule("посиделки на 2 часа", now)
    assert dur3 == 120.0 and e3 - s3 == 7200.0
    _s4, e4, _d4 = director.parse_schedule("просто хорошая музыка", now)
    assert e4 is None


def test_director_frames_time_phases_and_controls(lib, tmp_path):
    now = _local_ts(21, 30)
    d = director.Director.start_from_template(
        None, "full_evening", description="вечер 22:00–02:00",
        n_tracks=12, now=now, memory_path=tmp_path / "mem.json",
        events_path=tmp_path / "ev.jsonl")
    st = d.state
    assert st.phases and sum(p["planned"] for p in st.phases) == 12
    pr = d.progress(now)
    assert pr["phase_label"] == "Препати"
    assert pr["time_start"] == "22:00" and pr["time_end"] == "02:00"
    assert pr["remaining_min"] == pytest.approx(270.0, abs=1.0)

    picks = d.build_initial(horizon=8, now=now)
    assert 1 <= len(picks) <= st.phases[0]["planned"]
    assert all(p.get("phase") == "Препати" for p in picks)
    assert all("why" in p for p in picks)
    assert len({planner._track_key(p) for p in picks}) == len(picks)

    # старт треков двигает прогресс; после плана фазы — переход к Основе
    first = picks[0]
    d.on_track_started(first, now=now + 10)
    assert d.progress(now)["phase_consumed"] == 1
    assert d.state.current == planner._track_key(first)
    for k, p in enumerate(picks[1:], 2):
        d.on_track_started(p, now=now + 190 * k)
    assert d.state.phase_idx == 1
    assert d.progress(now + 800)["phase_label"] == "Основа"

    main_picks = d.build_initial(horizon=4, now=now + 800)
    assert main_picks and all(p.get("phase") == "Основа" for p in main_picks)
    assert all(roles.folder_role(p["path"]) == "main" for p in main_picks)
    assert not ({planner._track_key(p) for p in main_picks}
                & set(st.played))

    # контролы энергии
    e0 = d.target_energy(now + 800)
    d.feedback("more_energy", now=now + 800)
    assert d.state.energy_shift > 0
    assert d.target_energy(now + 800) > e0
    d.feedback("calmer", now=now + 800)
    d.feedback("calmer", now=now + 800)
    assert d.state.energy_shift < 0.001
    assert d.target_energy(now + 800) <= e0 + 1e-6

    # «не то» блокирует конкретный трек и убирает из очереди
    victim = main_picks[0]
    d.feedback("not_this", track=victim, now=now + 800)
    vk = planner._track_key(victim)
    assert vk in d.state.blocked
    assert vk not in d.state.queued
    tail = d.build_initial(horizon=3, now=now + 800)
    assert vk not in {planner._track_key(p) for p in tail}

    # принудительная следующая фаза
    d.feedback("next_phase", now=now + 800)
    assert d.state.phase_idx == 2
    assert d.progress(now + 800)["phase_label"] == "Постпати"

    # сериализация туда-обратно
    raw = d.to_dict()
    d2 = director.Director.from_dict(
        None, raw, memory_path=tmp_path / "mem.json",
        events_path=tmp_path / "ev.jsonl")
    assert d2.state.phase_idx == 2
    assert d2.state.played == d.state.played
    assert d2.state.energy_shift == d.state.energy_shift


def test_start_from_description_sets_template_auto(tmp_path):
    seen = []

    def interp(text):
        seen.append(text)
        return {"template": "corporate_3", "n_tracks": 10,
                "reason": "корпоратив", "text_query": "русская попса и диско"}

    d = director.Director.start_from_description(
        None, "корпоратив на 10 треков, русская попса и диско",
        interpreter=interp, memory_path=tmp_path / "m.json",
        events_path=tmp_path / "e.jsonl")
    assert seen and d.state.template_key == "corporate_3"
    assert d.state.template_auto is True
    assert d.state.text_query == "русская попса и диско"
    d2 = director.Director.from_dict(
        None, d.to_dict(), memory_path=tmp_path / "m.json",
        events_path=tmp_path / "e.jsonl")
    assert d2.state.template_auto is True


def test_action_validator_warnings_and_context_memory(lib, tmp_path, monkeypatch):
    now = _local_ts(20, 0)
    d = director.Director.start_from_template(
        None, "corporate_3", n_tracks=12, now=now, mode="advisor",
        memory_path=tmp_path / "m.json", events_path=tmp_path / "e.jsonl")
    # неизвестное действие / плохие значения не применяются
    applied = d.apply_actions([
        {"type": "unknown_action", "value": 1},
        {"type": "extend_time", "value": "abc"},
        {"type": "set_query", "value": "   "},
        {"type": "block", "value": "несуществующий трек xyz"},
        {"type": "set_phase", "value": "Нет такой фазы"},
        {"type": "more_energy", "value": 0.2},
    ], now=now)
    assert len(applied) == 1 and "энергия" in applied[0]
    w = d.last_apply_warnings
    assert any("неизвестное действие" in x for x in w)
    assert any("некорректное число" in x for x in w)
    assert any("пустое значение" in x for x in w)
    assert any("не найден" in x for x in w)
    assert any("не найдена" in x for x in w)
    # контекстная память «фаза × архетип» + RAG-подсказка из событий
    monkeypatch.setattr(d, "_track_archetype_id", lambda k: 7)
    picks = d.build_initial(horizon=2, now=now)
    tr = picks[0]
    d.state.current = planner._track_key(tr)
    d.feedback("like", track=tr, now=now)
    mem = json.loads((tmp_path / "m.json").read_text(encoding="utf-8"))
    label = d.state.phases[0]["label"]
    assert mem["archetype_bias"][label]["7"] > 0
    assert d._past_experience()
    assert any("зашёл" in x for x in d._past_experience())


def test_director_delay_start_and_extend(lib, tmp_path):
    now = _local_ts(21, 30)
    d = director.Director.start_from_template(
        None, "corporate_3", description="корпоратив 22:00–02:00",
        n_tracks=12, now=now, memory_path=tmp_path / "m.json",
        events_path=tmp_path / "e.jsonl")
    s0, e0 = d.state.start_ts, d.state.ends_at_ts
    d.feedback("delay_start", value=30, now=now)
    assert d.state.start_ts == pytest.approx(s0 + 1800.0)
    assert d.state.ends_at_ts == pytest.approx(e0)  # конец не сдвигаем
    d.feedback("extend_time", value=30, now=now)
    assert d.state.ends_at_ts == pytest.approx(e0 + 1800.0)
    assert d.state.phases[-1]["planned"] >= 2
    # после сдвига старта процент времени меньше — фаза не перескакивает
    prog = d.progress(now + 25 * 60)
    assert prog["phase_idx"] == 0


def test_director_time_sync_moves_phase_when_running_late(lib, tmp_path):
    now = _local_ts(22, 0)
    d = director.Director.start_from_template(
        None, "full_evening", description="вечер 22:00–02:00",
        n_tracks=12, now=now, memory_path=tmp_path / "m.json",
        events_path=tmp_path / "e.jsonl")
    picks = d.build_initial(horizon=3, now=now)
    d.on_track_started(picks[0], now=now + 5)
    assert d.state.phase_idx == 0
    # к 23:20 прошло >25% вечера → время само переводит на «Основу»
    late = now + 80 * 60
    d.sync_time(late)
    assert d.state.phase_idx == 1
    assert d.progress(late)["phase_label"] == "Основа"


def test_director_llm_actions_and_chat(lib, tmp_path):
    now = _local_ts(20, 0)
    reply = json.dumps({
        "say": "Добавляю энергии и русской попсы с диско.",
        "actions": [
            {"type": "more_energy"},
            {"type": "set_query", "value": "русская попса и диско, танцевально"},
        ],
    }, ensure_ascii=False)
    llm = FakeLLM(reply)
    d = director.Director.start_from_template(
        None, "corporate_3", n_tracks=12, mode="advisor", now=now,
        llm=llm, memory_path=tmp_path / "m.json",
        events_path=tmp_path / "e.jsonl")
    # советник: возвращает предложенные действия, но не применяет сам
    res = d.ask("сделай энергичнее и добавь русской попсы с диско",
                now=now, use_llm=True)
    assert llm.calls and "ДОБАВЬ" not in llm.calls[0][0]
    assert res["source"] == "llm" and res["actions"]
    assert res["applied"] == [] and d.state.energy_shift == 0.0
    assert "попс" in res["say"]

    applied = d.apply_actions(res["actions"], now=now)
    assert applied
    assert d.state.energy_shift > 0
    assert "попса" in d.state.extra_query
    assert any("попса" in r for r in d.memory()["rules"])

    # авто-режим применяет действия сразу
    d.state.mode = "auto"
    res2 = d.ask("добавь ещё драйва", now=now, use_llm=True)
    assert res2["applied"] and d.state.extra_query != ""


def test_director_offline_fallback_and_memory(lib, tmp_path):
    now = _local_ts(20, 0)
    llm = FakeLLM("not json")  # заставит fallback? нет: обёртка считает это say
    d = director.Director.start_from_template(
        None, "corporate_3", n_tracks=12, mode="auto", now=now,
        llm=None, memory_path=tmp_path / "m.json",
        events_path=tmp_path / "e.jsonl")
    # без LLM (симулируем недоступность)
    def boom(*a, **k):
        raise RuntimeError("offline")

    d._llm = boom
    res = d.ask("сколько осталось?", now=now, apply=True, use_llm=True)
    assert res["source"] == "fallback" and "фаза" in res["say"].lower()
    res2 = d.ask("сделай спокойнее", now=now, apply=True, use_llm=True)
    assert res2["source"] == "fallback" and res2["applied"]
    assert d.state.energy_shift < 0

    picks = d.build_initial(horizon=6, now=now)
    liked = picks[0]
    d.feedback("like", track=liked, now=now)
    assert planner._track_key(liked) in d.state.liked
    mem = json.loads((tmp_path / "m.json").read_text(encoding="utf-8"))
    assert mem["track_bias"][planner._track_key(liked)] > 0
    bad = picks[1]
    d.feedback("not_this", track=bad, now=now)
    assert planner._track_key(bad) in d.state.blocked
    again = d.build_initial(horizon=4, now=now)
    assert planner._track_key(bad) not in {planner._track_key(p) for p in again}
    assert (tmp_path / "e.jsonl").exists()
    ev = [json.loads(x) for x in
          (tmp_path / "e.jsonl").read_text(encoding="utf-8").splitlines()]
    assert any(e["kind"] == "feedback" for e in ev)


def test_repair_negation_actions():
    from autodj.director import repair_negation_actions as fix

    r = fix([{"type": "avoid", "value": "электроника, вокал"}],
            "убери электронику без вокала")
    assert len(r) == 1 and "без вокала" in r[0]["value"].lower()
    assert "вокал," not in r[0]["value"].lower()
    assert "электроника" in r[0]["value"].lower()
    r2 = fix([{"type": "set_query", "value": "электроника, вокал"}],
             "добавь электронику и вокал")
    assert r2[0]["value"] == "электроника, вокал"
    r3 = fix(r, "убери электронику без вокала")
    assert r3[0]["value"] == r[0]["value"]
