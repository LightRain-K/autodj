"""Вайб-подбор: разбор ответа LLM, дуга, позиционные CLAP-бонусы."""

import json

import numpy as np
import pytest

from autodj import planner, vibe


def test_extract_json_fenced_and_trailing():
    s = '```json\n{"a": 1, "b": [2, 3,],}\n```'
    assert vibe._extract_json(s) == {"a": 1, "b": [2, 3]}
    with pytest.raises(vibe.VibeError):
        vibe._extract_json("нет json")


def test_explicit_duration_and_bpm_sanitize():
    base = {
        "warmup_en": "warm", "peak_en": "peak", "closing_en": "close",
        "arc": {"start": 0.2, "peak": 0.7, "peak_pos": 0.375, "end": 0.3},
        "vocal": "vocal", "bpm_min": 128, "bpm_max": 145,
        "tracks_hint": 20, "summary_ru": "ok",
    }
    # 22:00–02:00 = 240 мин → 240/4.3 = 56 → clamp 40; BPM не указан → None
    it = vibe._coerce_intent(
        base, prompt_ru="корпоратив 22:00–02:00, к 23:30 танцпол")
    assert it.bpm_range is None
    assert it.tracks_hint == 40
    assert it.arc["peak_pos"] == 0.375

    # явный BPM и длительность сохраняются
    it2 = vibe._coerce_intent(base, prompt_ru="клуб, 128-145 bpm, на 2 часа")
    assert it2.bpm_range == (128.0, 145.0)
    assert it2.tracks_hint == int(round(120 / 4.3))

    # ничего не указано — LLM-догадки отбрасываются
    it3 = vibe._coerce_intent(base, prompt_ru="просто хорошая музыка")
    assert it3.bpm_range is None and it3.tracks_hint is None

    # старый/упрощённый формат с одним vibe_en
    it4 = vibe._coerce_intent(
        {"vibe_en": "warm disco", "vocal": "нечто"}, prompt_ru="x")
    assert it4.captions() == ["warm disco"] * 3
    assert it4.vocal == "any"


def test_explicit_duration_min():
    assert vibe._explicit_duration_min("22:00–02:00") == 240
    assert vibe._explicit_duration_min("с 22:00 до 02:00") == 240
    assert vibe._explicit_duration_min("на 1,5 часа") == 90
    assert vibe._explicit_duration_min("90 минут") == 90
    assert vibe._explicit_duration_min("просто музыка") is None


def test_norm_arc_and_blend_weights():
    a = vibe._norm_arc({"start": -1, "peak": 0.1, "peak_pos": 5,
                        "end": 2})
    assert a == {"start": 0.0, "peak": 1.0, "peak_pos": 0.92, "end": 1.0}
    arc = {"peak_pos": 0.5}
    assert vibe.VibeIndex.blend_weights(arc, 0.0) == (1.0, 0.0, 0.0)
    assert vibe.VibeIndex.blend_weights(arc, 0.25) == (0.5, 0.5, 0.0)
    assert vibe.VibeIndex.blend_weights(arc, 0.5) == (0.0, 1.0, 0.0)
    assert vibe.VibeIndex.blend_weights(arc, 1.0) == (0.0, 0.0, 1.0)


class _FakeEncoder:
    def __init__(self, mapping):
        self.mapping = mapping

    def encode(self, texts):
        return np.stack([np.asarray(self.mapping[t], np.float32)
                         for t in texts])


def _vibe_index(tmp_path):
    keys = [f"music/test/t{i}.mp3" for i in range(4)]
    emb = np.array([[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0],
                    [0.7071, -0.7071]], np.float32)
    ap = tmp_path / "vibe_audio.npz"
    np.savez(ap, keys=np.array(keys), emb=emb)
    lib = tmp_path / "library_index.json"
    lib.write_text(json.dumps({
        keys[0]: {"vocal": 0.1}, keys[1]: {"vocal": 0.6},
        keys[2]: {"vocal": 0.4}, keys[3]: {"vocal": 0.2},
    }), encoding="utf-8")
    return vibe.VibeIndex(audio_path=ap, library_path=lib), keys


def _rows(keys):
    out = []
    for i, k in enumerate(keys):
        out.append({
            "id": i + 1, "path": k, "bpm": 120.0 + i, "camelot": "8A",
            "energy_mean": 0.1 + 0.1 * i, "duration": 240.0,
            "mix_in": 10.0, "mix_out": 200.0, "grid_ok": 1,
            "kind": "track", "error": None,
        })
    return out


def test_phase_bonuses_depend_on_slot_and_avoid(tmp_path):
    idx, keys = _vibe_index(tmp_path)
    fake = _FakeEncoder({
        "warm": [1.0, 0.0], "peak": [0.0, 1.0],
        "close": [-1.0, 0.0], "bad": [0.7071, -0.7071],
    })
    intent = vibe.VibeIntent(
        warmup_en="warm", peak_en="peak", closing_en="close",
        avoid_en="bad",
        arc={"start": 0.3, "peak": 0.8, "peak_pos": 0.5, "end": 0.3},
        vocal="any")
    rows = _rows(keys)
    slots, info = idx.bonuses_for_intent(intent, rows, 3, encoder=fake)
    assert len(slots) == 3
    k0, k1, k2, k3 = (vibe._key(r) for r in rows)
    # старт тянет к warm (t0), пик к peak (t1), финал к close (t2)
    assert max(slots[0], key=slots[0].get) == k0
    assert max(slots[1], key=slots[1].get) == k1
    assert max(slots[2], key=slots[2].get) == k2
    # avoid-трек (t3) получает штраф относительно своей фазы
    assert slots[0][k3] < slots[0][k0]
    assert set(info["phase_top"]) == {"warmup", "peak", "closing"}
    # все бонусы в разумных пределах
    for d in slots:
        assert all(-2.5 <= v <= 2.5 for v in d.values())


def test_build_vibe_plan_integrates_planner(monkeypatch, tmp_path):
    idx, keys = _vibe_index(tmp_path)
    rows = _rows(keys)
    monkeypatch.setattr(planner, "_rows", lambda conn: rows)
    monkeypatch.setattr(planner, "_set_ranker", lambda: None)
    monkeypatch.setattr(planner, "_vocal_pair", lambda a, b: 0.0)
    fake = _FakeEncoder({
        "warm": [1.0, 0.0], "peak": [0.0, 1.0],
        "close": [-1.0, 0.0],
    })
    intent = vibe.VibeIntent(
        warmup_en="warm", peak_en="peak", closing_en="close",
        arc={"start": 0.3, "peak": 0.8, "peak_pos": 0.5, "end": 0.3},
        summary_ru="тестовый сет")
    target, slots, info = vibe.build_vibe_plan(
        None, "описание", n_tracks=3, intent=intent, index=idx,
        encoder=fake)
    assert len(slots) == 3 and len({r["id"] for r in slots}) == 3
    assert info["n_tracks"] == 3 and info["summary_ru"] == "тестовый сет"
    assert "compat" in info and info["phase_top"]
    assert abs(target - float(slots[0]["bpm"])) < 1e-6
