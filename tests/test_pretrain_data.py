# -*- coding: utf-8 -*-
"""Тесты подготовки pretraining-данных из Raveform."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "tools"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from autodj.autodj1 import pretrain_data as pd  # noqa: E402


def _write_transitions(path: Path, n_mixes: int = 6) -> list[dict]:
    rows = []
    for m in range(n_mixes):
        mid = f"mix{m:04d}"
        genre = "Techno" if m % 2 == 0 else "House"
        # цепочка из 4 треков: t{m}_0 -> t{m}_1 -> t{m}_2 -> t{m}_3
        for k in range(3):
            rows.append({
                "mix_id": mid, "mix_title": f"Mix {m}", "source": "soundcloud",
                "audio_url": f"https://example/{m}", "genre": genre,
                "track_a": f"t{m}_{k}", "track_b": f"t{m}_{k+1}",
                "title_a": f"Artist {m} - Track {k}",
                "title_b": f"Artist {m} - Track {k+1}",
                "duration_a": 200.0, "duration_b": 210.0,
                "bpm_a": 120.0 + k, "bpm_b": 121.0 + k,
                "mix_time": 10.0 + k * 60.0,
            })
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n",
                    encoding="utf-8")
    return rows


def test_track_table_sequences_and_splits(tmp_path):
    p = tmp_path / "trans.jsonl"
    rows = _write_transitions(p, n_mixes=6)
    trans = pd._read_jsonl(p)
    assert len(trans) == len(rows)
    table = pd.build_track_table(trans)
    assert len(table) == 24
    assert table["t0_1"]["title"] == "Artist 0 - Track 1"
    assert table["t0_1"]["bpm"] == 121.0
    mixes = pd.build_mix_sequences(trans)
    assert len(mixes) == 6
    assert mixes["mix0000"]["sequence"] == ["t0_0", "t0_1", "t0_2", "t0_3"]
    assert mixes["mix0000"]["transitions"] == 3
    sp = pd.split_mixes(list(mixes), ratios=(0.6, 0.2, 0.2), seed=3)
    assert sum(len(v) for v in sp.values()) == 6
    assert sp["train"] and sp["val"]
    all_ids = sp["train"] + sp["val"] + sp["test"]
    assert len(set(all_ids)) == 6
    assert set(sp["train"]).isdisjoint(sp["val"])
    assert set(sp["train"]).isdisjoint(sp["test"])
    # детерминированность
    assert pd.split_mixes(list(mixes), ratios=(0.6, 0.2, 0.2),
                          seed=3) == sp


def test_audio_index_and_cache_build(tmp_path):
    p = tmp_path / "trans.jsonl"
    _write_transitions(p, n_mixes=4)
    tracks_dir = tmp_path / "tracks"
    tracks_dir.mkdir()
    for tid in ("t0_0", "t0_1", "t1_0", "not_in_table"):
        (tracks_dir / f"{tid}.mp3").write_bytes(b"0" * 1000)
    mert = tmp_path / "mert.npz"
    np.savez_compressed(mert, ids=np.array(["t0_0", "t0_1"]),
                        vec=np.zeros((2, 8), np.float32))
    stems = tmp_path / "stems"
    (stems / "htdemucs" / "t0_0").mkdir(parents=True)
    out_dir = tmp_path / "pretrain"
    stats = pd.build_pretrain_cache(
        transitions_path=p, out_dir=out_dir, tracks_dir=tracks_dir,
        mert_npz=mert, stems_dir=stems, seed=1)
    assert stats["transitions"] == 12
    assert stats["mixes"] == 4
    assert stats["unique_tracks"] == 16
    # только t0_0->t0_1 (остальные пары не полностью скачаны)
    assert stats["transitions_both_downloaded"] == 1
    assert stats["transitions_both_mert"] == 1
    assert stats["audio_index"]["downloaded_tracks"] == 4
    assert stats["audio_index"]["with_mert"] == 2
    assert stats["audio_index"]["with_stems"] == 1
    assert (out_dir / "raveform_tracks.jsonl").exists()
    assert (out_dir / "raveform_mix_splits.json").exists()
    rows = (out_dir / "audio_track_index.jsonl").read_text(
        encoding="utf-8").splitlines()
    assert len(rows) == 4
    idx = {json.loads(x)["id"]: json.loads(x) for x in rows}
    assert idx["t0_0"]["has_mert"] and idx["t0_0"]["has_stems"]
    assert idx["not_in_table"]["title"] == ""
    st2 = json.loads((out_dir / "pretrain_raveform_stats.json").read_text(
        encoding="utf-8"))
    assert st2["mix_split_counts"]


def test_embed_text_helper():
    import embed_raveform_titles as em

    assert em.track_text({"title": "A - B", "genre": "Techno"}) == \
        "A - B. Жанр: Techno"
    assert em.track_text({"title": "A", "genre": ""}) == "A"
    assert em.track_text({"title": "", "genre": ""}) == " "

def test_build_pretrain_mert_save_load(tmp_path):
    import numpy as np
    import build_pretrain_mert as bm

    vec = {"id1": np.ones(8, np.float32), "id2": np.zeros(8, np.float32)}
    win = {"id1": np.ones((3, 8), np.float32)}
    p = tmp_path / "mert.npz"
    bm._save(p, vec, win)
    v, w = bm._load_existing(p)
    assert set(v) == {"id1", "id2"}
    assert w["id1"].shape == (3, 8)
    assert np.allclose(w["id2"], 0.0)  # недостающее окно восстановлено из vec
    assert bm._load_existing(tmp_path / "none.npz") == ({}, {})
