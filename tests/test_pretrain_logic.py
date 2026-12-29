# -*- coding: utf-8 -*-
"""Smoke-тест pretraining логики последовательностей на Raveform (synthetic)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "tools"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))


def _make_dataset(tmp_path: Path):
    n_tracks = 24
    tracks = []
    ids = []
    for i in range(n_tracks):
        tid = f"tr{i:02d}"
        ids.append(tid)
        tracks.append({
            "id": tid, "title": f"Artist {i} - Song {i}",
            "genre": "Techno" if i < 12 else "House",
            "bpm": 120 + (i % 6) * 2, "duration": 200.0,
        })
    (tmp_path / "tracks.jsonl").write_text(
        "".join(json.dumps(t, ensure_ascii=False) + "\n" for t in tracks),
        encoding="utf-8")
    rng = np.random.default_rng(1)
    emb = rng.normal(size=(n_tracks, 16)).astype(np.float32)
    emb /= np.linalg.norm(emb, axis=1, keepdims=True)
    np.savez_compressed(tmp_path / "emb.npz", ids=np.array(ids), emb=emb)
    # миксы: 0..3 train, 4 val, 5 test; внутри жанра
    transitions = []
    splits = {"train": [], "val": [], "test": []}
    for m in range(6):
        mid = f"mix{m:04d}"
        part = "train" if m < 4 else ("val" if m == 4 else "test")
        splits[part].append(mid)
        base = 0 if m % 2 == 0 else 12
        seq = [f"tr{base + ((m * 2 + k) % 6):02d}" for k in range(5)]
        for k in range(4):
            transitions.append({
                "mix_id": mid, "mix_title": f"Mix {m}", "genre":
                "Techno" if base == 0 else "House",
                "track_a": seq[k], "track_b": seq[k + 1],
                "title_a": f"A {seq[k]}", "title_b": f"B {seq[k+1]}",
                "bpm_a": 120, "bpm_b": 122, "mix_time": k * 60.0,
            })
    (tmp_path / "transitions.jsonl").write_text(
        "".join(json.dumps(t, ensure_ascii=False) + "\n"
                for t in transitions), encoding="utf-8")
    (tmp_path / "splits.json").write_text(
        json.dumps({"seed": 1, "splits": splits}), encoding="utf-8")
    return (tmp_path / "tracks.jsonl", tmp_path / "splits.json",
            tmp_path / "emb.npz", tmp_path / "transitions.jsonl")


def test_load_data_and_negatives(tmp_path):
    import train_raveform_logic as tr

    paths = _make_dataset(tmp_path)
    data = tr.load_data(*paths)
    assert data["n_tracks"] == 24
    assert len(data["by_split"]["train"]) > 0
    assert len(data["by_split"]["val"]) > 0
    assert len(data["by_split"]["test"]) > 0
    rng = __import__("random").Random(1)
    negs = tr.sample_negatives(data, 0, 1, 4, rng)
    assert len(negs) == 4 and 0 not in negs and 1 not in negs
    cands = tr.make_candidates(data, data["by_split"]["val"][:3], 2, seed=1)
    assert cands and len(cands[0]) == 3
    assert cands[0][0][2] == 1 and all(c[2] == 0 for c in cands[0][1:])


def test_train_raveform_logic_cli_smoke(tmp_path):
    import train_raveform_logic as tr

    tracks, splits, emb, transitions = _make_dataset(tmp_path)
    out = tmp_path / "logic.pt"
    metrics = tmp_path / "metrics.json"
    rc = tr.main([
        "--tracks", str(tracks), "--splits", str(splits),
        "--embed", str(emb), "--transitions", str(transitions),
        "--out", str(out), "--metrics", str(metrics),
        "--epochs", "2", "--batch-size", "16", "--neg", "2",
        "--d-model", "16", "--dropout", "0.1", "--device", "cpu",
        "--seed", "3", "--max-train-pairs", "20", "--max-eval-pairs", "20",
    ])
    assert rc == 0
    assert out.exists() and metrics.exists()
    m = json.loads(metrics.read_text(encoding="utf-8"))
    assert m["arch"] == "raveform_text_logic"
    assert m["val"]["n"] > 0 and m["test"]["n"] > 0
    assert "baseline_text_cosine" in m["test"]
    assert m["config"]["dim"] == 16
