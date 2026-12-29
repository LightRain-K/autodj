# -*- coding: utf-8 -*-
"""Тесты инструмента аудита/сплитов/базлайнов датасета AUTODJ-1."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "tools"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from autodj import taste_data as td  # noqa: E402
import taste_dataset as tds  # noqa: E402


def _track(path: str, bpm: float = 120.0, energy: float = 0.5,
           role: str = "main", role_label: str = "Основной") -> dict:
    return {"id": abs(hash(path)) % 100000, "path": path,
            "name": td.clean_title(path), "folder": "folder",
            "role": role, "role_label": role_label, "bpm": bpm,
            "camelot": "8A", "energy_mean": energy, "duration": 200.0,
            "mix_in": 4.0, "mix_out": 190.0}


def _records(n: int = 30):
    recs = []
    for i in range(n):
        a = _track(f"music/A/song_{i:02d}.mp3", 118 + i % 5, 0.5)
        cands = [
            _track(f"music/X/cand_{i:02d}_a.mp3", 119, 0.5, "main", "Основной"),
            _track(f"music/Y/cand_{i:02d}_b.mp3", 95, 0.2, "preparty", "Препати"),
            _track(f"music/Z/cand_{i:02d}_c.mp3", 140, 0.9, "postparty", "Постпати"),
            _track(f"music/W/cand_{i:02d}_d.mp3", 125, 0.6, "thematic", "Тематический"),
        ]
        recs.append(td.make_record(a, cands, 0 if i % 7 else -1,
                                   elapsed_ms=1000 + i, session="s1"))
    return recs


def test_audit_records_and_estimated_queries():
    recs = _records(30)
    lib = [f"music/A/song_{i:02d}.mp3" for i in range(30)]
    st = tds.audit_records(recs, lib, target_anchor=1, target_candidate=2)
    assert st["total"] == 30 and st["chosen"] == 25 and st["none"] == 5
    assert st["unique_anchors"] == 30
    assert st["library_tracks"] == 30
    assert st["anchor_seen"] == 30 and st["anchor_target"] == 30
    # кандидатов в library_paths нет — покрытие кандидатов 0
    assert st["candidate_seen"] == 0


def test_audit_coverage_targets_and_estimate(tmp_path):
    # 2 трека, цель 2× A и 2× кандидаты
    recs = []
    for i in range(2):
        a = _track(f"music/A/{i}.mp3")
        c = [_track(f"music/C/{i}_{j}.mp3") for j in range(3)]
        recs.append(td.make_record(a, c, 0))
    st = tds.audit_records(recs, ["music/A/0.mp3", "music/A/1.mp3"],
                           target_anchor=2, target_candidate=2)
    assert st["anchor_seen"] == 2 and st["anchor_target"] == 0
    assert st["candidate_seen"] == 0
    # каждому A не хватает 1 якоря => 2; кандидатам не хватает 2*2=4
    # => 4/3 кандидатов на запрос -> ceil=2; итого max(2,2)=2
    assert st["est_queries_to_target"] == 2


def test_audit_dataset_with_db(tmp_path):
    from autodj import db as dbmod

    dbp = tmp_path / "library.db"
    conn = dbmod.connect(str(dbp))
    try:
        for i in range(5):
            conn.execute(
                "INSERT OR IGNORE INTO tracks(path, kind, error, bpm, "
                "camelot, energy_mean, duration) VALUES (?,?,?,?,?,?,?)",
                (f"music/A/{i}.mp3", "track", None, 120.0, "8A", 0.5, 200.0))
        conn.commit()
    finally:
        conn.close()
    store = td.TasteStore(tmp_path / "taste.jsonl", session_id="s1")
    a = _track("music/A/0.mp3")
    cs = [_track(f"music/A/{j}.mp3") for j in (1, 2, 3)]
    store.record_choice(a, cs, 0)
    st = tds.audit_dataset(tmp_path / "taste.jsonl", dbp,
                           target_anchor=1, target_candidate=1)
    assert st["total"] == 1
    assert st["library_tracks"] == 5
    assert st["anchor_seen"] == 1 and st["candidate_seen"] == 3
    assert st["est_queries_to_target"] >= 1


def test_split_no_group_leak_and_export(tmp_path):
    recs = _records(40)
    valid_n = sum(1 for r in recs if int(r["choice"]) >= 0)
    parts = tds.split_records(recs, ratios=(0.8, 0.1, 0.1), seed=11)
    assert sum(len(v) for v in parts.values()) == valid_n
    assert parts["train"] and parts["val"]
    groups = {name: {tds._group_key(r) for r in rs}
              for name, rs in parts.items()}
    assert not (groups["train"] & groups["val"])
    assert not (groups["train"] & groups["test"])
    assert not (groups["val"] & groups["test"])
    # дубли query_hash удаляются (в выбранных записях)
    first = next(r for r in recs if int(r["choice"]) >= 0)
    parts2 = tds.split_records(recs + [dict(first)], seed=11)
    assert sum(len(v) for v in parts2.values()) == valid_n
    out = tmp_path / "splits"
    meta = tds.export_splits(recs, out, seed=11)
    assert meta["counts"]["train"] == len(parts["train"])
    assert all(v == 0 for v in meta["group_overlap"].values())
    for n in ("train", "val", "test"):
        assert (out / f"{n}.jsonl").exists()
    assert json.loads((out / "split_meta.json").read_text(encoding="utf-8"))[
        "seed"] == 11


def test_baseline_metrics_random_heuristic_and_mert(tmp_path):
    recs = []
    # выбор всегда — максимально близкий по BPM/энергии/роли кандидат
    for i in range(12):
        a = _track(f"music/A/{i}.mp3", bpm=120.0, energy=0.5, role="main")
        c0 = _track(f"music/C/{i}_bad.mp3", bpm=90.0, energy=0.2, role="preparty")
        c1 = _track(f"music/C/{i}_good.mp3", bpm=121.0, energy=0.5, role="main")
        c2 = _track(f"music/C/{i}_meh.mp3", bpm=140.0, energy=0.9, role="postparty")
        recs.append(td.make_record(a, [c0, c1, c2], 1))
    recs.append(td.make_record(
        _track("music/A/x.mp3"), [
            _track("music/C/x0.mp3"), _track("music/C/x1.mp3"),
            _track("music/C/x2.mp3")], -1))
    res = tds.baseline_metrics(recs)
    assert res["n"] == 12
    assert res["random_expected_top1"] == pytest.approx(1 / 3, abs=0.01)
    h = res["heuristic_bpm_energy"]
    assert h["top1"] == 1.0 and h["mrr"] == 1.0
    # MERT baseline: у good-кандидата вектор совпадает с якорем
    ids, vec = [], []
    for i in range(12):
        ids += [f"music/A/{i}.mp3", f"music/C/{i}_bad.mp3",
                f"music/C/{i}_good.mp3", f"music/C/{i}_meh.mp3"]
        vec += [[1.0, 0.0], [0.0, 1.0], [1.0, 0.0], [0.0, 1.0]]
    np.savez_compressed(tmp_path / "library_mert_audio.npz",
                        ids=np.array(ids), vec=np.array(vec, np.float32),
                        win=np.zeros((len(ids), 3, 2), np.float32))
    # текстовый baseline (как bge-m3): у good-кандидата текст ближе к якорю
    tids, tvec = [], []
    for i in range(12):
        tids += [f"music/a/{i}.mp3", f"music/c/{i}_bad.mp3",
                 f"music/c/{i}_good.mp3", f"music/c/{i}_meh.mp3"]
        tvec += [[1.0, 0.0], [0.0, 1.0], [1.0, 0.0], [0.0, 1.0]]
    np.savez_compressed(tmp_path / "text_index.npz",
                        keys=np.array(tids), ids=np.arange(len(tids)),
                        emb=np.array(tvec, np.float32))
    res2 = tds.baseline_metrics(recs, data_dir=tmp_path)
    assert res2["mert_cosine"]["top1"] == 1.0
    assert res2["mert_cosine"]["mrr"] == 1.0
    assert res2["text_cosine"]["top1"] == 1.0
    assert res2["text_cosine"]["mrr"] == 1.0


def test_cli_audit_split_baseline(tmp_path, monkeypatch, capsys):
    # готовим датасет и сплиты через CLI
    p = tmp_path / "taste.jsonl"
    store = td.TasteStore(p, session_id="s1")
    for r in _records(20):
        store.append_record(r)
    monkeypatch.setenv("AUTODJ_TASTE_PATH", str(p))
    assert tds.main(["audit", "--json"]) == 0
    out = capsys.readouterr().out
    st = json.loads(out)
    assert st["total"] == 20
    out_dir = tmp_path / "splits"
    assert tds.main(["split", "--out-dir", str(out_dir), "--seed", "3"]) == 0
    meta = json.loads(capsys.readouterr().out)
    assert meta["counts"]["train"] >= 1
    assert tds.main(["baseline", "--splits-dir", str(out_dir),
                     "--split", "all", "--json"]) == 0
    res = json.loads(capsys.readouterr().out)
    assert res["split"] == "all" and "heuristic_bpm_energy" in res
