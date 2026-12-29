# -*- coding: utf-8 -*-
"""Тесты сбора пар «какой трек лучше после A» для AUTODJ-1."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from autodj import taste_data as td  # noqa: E402


def _rows(n: int = 16) -> list[dict]:
    rows = []
    folders = ["!PrePaty", "PATY", "POSTPATY", "Retro", "_auto/ia"]
    for i in range(n):
        rows.append({
            "id": i + 1,
            "path": f"music/{folders[i % len(folders)]}/track_{i:02d} - Song {i}.mp3",
            "bpm": 90 + (i * 7) % 60,
            "camelot": f"{(i % 12) + 1}{'A' if i % 2 else 'B'}",
            "energy_mean": round(0.2 + (i % 8) * 0.1, 2),
            "duration": 180 + i * 5,
            "mix_in": 4.0,
            "mix_out": 170.0,
        })
    return rows


def test_track_info_and_title_cleaning():
    info = td.track_info({
        "id": 7, "path": "music/!PrePaty/01. Artist - Track Name (Extended).mp3",
        "bpm": 128.04, "camelot": "8A", "energy_mean": 0.51234,
        "duration": 240.0, "mix_in": 5.5,
    })
    assert info["name"] == "Artist - Track Name (Extended)"
    assert info["folder"] == "!PrePaty"
    assert info["role"] == "preparty"
    assert info["bpm"] == 128.0
    assert info["energy_mean"] == 0.5123
    assert info["id"] == 7
    # относительный путь и нормализация слэшей
    assert td.track_info({"path": "music\\PATY\\a.mp3"})["path"] == "music/PATY/a.mp3"


def test_sampler_query_valid_and_varied():
    smp = td.TasteSampler(rows=_rows(20), seed=123)
    for n in (3, 4):
        anchor, cands = smp.sample_query(n_options=n)
        assert anchor["path"] not in {c["path"] for c in cands}
        assert len(cands) == n
        assert len({c["path"] for c in cands}) == n
        assert all(c["path"] and c["name"] for c in cands)
        assert n <= 4
    # запросы не обязаны совпадать
    q = {tuple(sorted(c["path"] for c in smp.sample_query(4)[1]))
         for _ in range(8)}
    assert len(q) >= 3


def test_sampler_requires_enough_tracks():
    smp = td.TasteSampler(rows=_rows(4), seed=1)
    with pytest.raises(ValueError):
        smp.sample_query(n_options=4)
    with pytest.raises(ValueError):
        td.TasteSampler(rows=_rows(12), seed=1).sample_query(n_options=5)


def test_store_choice_stats_undo_and_hash(tmp_path):
    store = td.TasteStore(tmp_path / "taste.jsonl", session_id="s1")
    smp = td.TasteSampler(rows=_rows(18), seed=5)
    a, cands = smp.sample_query(4, store=store)
    rec = store.record_choice(a, cands, 2, elapsed_ms=1230)
    assert rec["choice"] == 2
    assert rec["chosen_path"] == cands[2]["path"]
    assert rec["session"] == "s1"
    assert rec["n_options"] == 4
    assert rec["query_hash"] == td.query_hash(
        a["path"], [c["path"] for c in cands])
    # порядок кандидатов не меняет хеш запроса
    assert rec["query_hash"] == td.query_hash(
        a["path"], list(reversed([c["path"] for c in cands])))
    st = store.stats()
    assert st["total"] == 1 and st["chosen"] == 1 and st["none"] == 0
    assert st["anchors"] == 1 and st["sessions"] == 1
    assert st["path"] == str(tmp_path / "taste.jsonl")
    # «никто»
    a2, cands2 = smp.sample_query(3, store=store)
    store.record_choice(a2, cands2, -1, elapsed_ms=500)
    st = store.stats()
    assert st["total"] == 2 and st["chosen"] == 1 and st["none"] == 1
    assert st["by_n_options"] == {"3": 1, "4": 1}
    # уникальность запросов учитывается
    seen = store.seen_hashes()
    assert rec["query_hash"] in seen and len(seen) >= 2
    # отмена последней записи
    undone = store.undo_last()
    assert undone and undone["choice"] == -1
    st = store.stats()
    assert st["total"] == 1 and st["none"] == 0
    # отмена последней оставшейся
    undone2 = store.undo_last()
    assert undone2 and undone2["query_hash"] == rec["query_hash"]
    assert store.stats()["total"] == 0 and store.undo_last() is None
    # файл валиден как JSONL
    lines = [x for x in (tmp_path / "taste.jsonl").read_text(
        encoding="utf-8").splitlines() if x.strip()]
    assert lines == []


def test_store_validation_and_corrupt_lines(tmp_path):
    store = td.TasteStore(tmp_path / "t.jsonl")
    smp = td.TasteSampler(rows=_rows(14), seed=7)
    a, cands = smp.sample_query(4)
    with pytest.raises(ValueError):
        td.make_record(a, cands[:2], 0)
    with pytest.raises(ValueError):
        td.make_record(a, cands, 4)
    with pytest.raises(ValueError):
        td.make_record(a, [cands[0], cands[0], cands[1], cands[2]], 0)
    with pytest.raises(ValueError):
        td.make_record(a, [a] + cands[:3], 0)
    with pytest.raises(ValueError):
        td.make_record(a, cands, "x")
    # битые строки не ломают загрузку
    p = tmp_path / "t.jsonl"
    p.write_text('{"bad json"\n\n' + json.dumps(
        td.make_record(a, cands, 0), ensure_ascii=False) + "\n",
        encoding="utf-8")
    recs = store.load()
    assert len(recs) == 1 and recs[0]["choice"] == 0
    assert store.stats()["total"] == 1
    # новая запись дописывается, не затирая старые
    store.record_choice(a, cands, 1)
    assert len(store.load()) == 2


def test_default_taste_path_env(tmp_path, monkeypatch):
    monkeypatch.setenv("AUTODJ_TASTE_PATH", str(tmp_path / "x.jsonl"))
    assert td.default_taste_path() == tmp_path / "x.jsonl"
    monkeypatch.delenv("AUTODJ_TASTE_PATH", raising=False)
    monkeypatch.setenv("AUTODJ_DATA_DIR", str(tmp_path))
    assert td.default_taste_path() == tmp_path / "taste_pairs.jsonl"

def test_coverage_exposure_and_rare_anchor_priority(tmp_path):
    store = td.TasteStore(tmp_path / "t.jsonl", session_id="s")
    rows = _rows(10)
    smp = td.TasteSampler(rows=rows, seed=9)
    a0 = smp.tracks[0]
    cands = smp.tracks[1:5]
    for _ in range(12):
        store.record_choice(a0, cands, 0)
    exp = store.exposure_counts()
    assert exp["anchors"][a0["path"]] == 12
    assert exp["candidates"][cands[0]["path"]] == 12
    assert exp["choices"][cands[0]["path"]] == 12
    paths = [t["path"] for t in smp.tracks]
    cov = store.coverage(paths, target_anchor=2, target_candidate=2)
    assert cov["tracks"] == 10
    assert cov["anchor_seen"] == 1 and cov["anchor_target"] == 1
    assert cov["candidate_seen"] == 4 and cov["candidate_target"] == 4
    assert cov["lowest_anchors"][0] != a0["path"]
    # редкий якорь выбирается заметно чаще перепредставленного
    picks = [smp.sample_query(4, store=store)[0]["path"] for _ in range(40)]
    assert picks.count(a0["path"]) <= 4
    assert len(set(picks)) >= 4

def test_entropy_uncertainty():
    assert td.entropy_uncertainty([0.25, 0.25, 0.25, 0.25]) == 1.0
    assert td.entropy_uncertainty([1.0, 0.0, 0.0, 0.0]) == 0.0
    mid = td.entropy_uncertainty([0.7, 0.1, 0.1, 0.1])
    assert 0.0 < mid < 1.0
    assert 0.0 <= td.entropy_uncertainty([0.4, 0.3, 0.2, 0.1]) < 1.0
    assert td.entropy_uncertainty([]) == 0.0
    assert td.entropy_uncertainty([0.0, 0.0]) == 0.0
