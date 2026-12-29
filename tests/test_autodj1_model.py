# -*- coding: utf-8 -*-
"""Тесты AUTODJ-1 v0: признаки, dataset, модель, чекпоинт, обучение-smoke."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "tools"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from autodj.torch_env import ensure_torch  # noqa: E402

torch = ensure_torch()
from autodj import taste_data as td  # noqa: E402
from autodj.autodj1 import (  # noqa: E402
    AudioFeatureBank, Autodj1PairRanker, TasteListwiseDataset,
    collate_listwise, load_checkpoint, save_checkpoint, track_meta_vector,
)
from autodj.autodj1.features import META_DIM, norm_path  # noqa: E402


def _track(path: str, bpm: float = 120.0, energy: float = 0.5,
           role: str = "main") -> dict:
    return {"id": abs(hash(path)) % 100000, "path": path,
            "name": td.clean_title(path), "folder": "F", "role": role,
            "role_label": role, "bpm": bpm, "camelot": "8A",
            "energy_mean": energy, "duration": 200.0, "mix_in": 4.0,
            "mix_out": 190.0}


def _write_features(tmp_path: Path, paths: list[str], mert_dim=8,
                    clap_dim=4, text_dim=6):
    rng = np.random.default_rng(3)
    ids = np.array([p.lower() for p in paths])
    vec = rng.normal(size=(len(paths), mert_dim)).astype(np.float32)
    win = rng.normal(size=(len(paths), 3, mert_dim)).astype(np.float32)
    np.savez_compressed(tmp_path / "library_mert_audio.npz",
                        ids=ids, vec=vec, win=win)
    keys = np.array([p.lower() for p in paths])
    emb = rng.normal(size=(len(paths), clap_dim)).astype(np.float32)
    np.savez_compressed(tmp_path / "vibe_audio.npz", keys=keys, emb=emb)
    temb = rng.normal(size=(len(paths), text_dim)).astype(np.float32)
    np.savez_compressed(tmp_path / "text_index.npz", keys=keys,
                        ids=np.arange(len(paths), dtype=np.int64), emb=temb)


def test_feature_bank_load_and_metadata(tmp_path):
    paths = ["music/A/a.mp3", "music/B/b.mp3"]
    _write_features(tmp_path, paths, mert_dim=8, clap_dim=4, text_dim=6)
    bank = AudioFeatureBank.load(tmp_path)
    assert (bank.mert_dim == 8 and bank.clap_dim == 4
            and bank.text_dim == 6 and bank.n_windows == 3)
    cov = bank.coverage(paths + ["music/C/missing.mp3"])
    assert cov == {"tracks": 3, "mert": 2, "clap": 2, "text": 2,
                   "either": 2, "all": 2}
    f = bank.get("MUSIC\\A\\A.MP3")
    assert (f["mert_win"].shape == (3, 8) and f["clap"].shape == (4,)
            and f["text"].shape == (6,))
    # окна и текст нормализованы по L2
    norms = np.linalg.norm(f["mert_win"], axis=1)
    assert np.allclose(norms, 1.0, atol=1e-4)
    assert abs(float(np.linalg.norm(f["text"])) - 1.0) < 1e-4
    missing = bank.get("music/C/missing.mp3")
    assert (np.all(missing["mert_win"] == 0)
            and np.all(missing["clap"] == 0) and np.all(missing["text"] == 0))
    m = track_meta_vector(_track("music/A/a.mp3", bpm=100.0, energy=0.8,
                                 role="main"))
    assert m.shape == (META_DIM,)
    assert abs(float(m[0]) - 0.5) < 1e-5
    assert abs(float(m[1]) - 0.8) < 1e-5
    assert float(m[2:].sum()) == 1.0
    # роль берётся из пути, если не указана
    m2 = track_meta_vector({"path": "music/POSTPATY/x.mp3", "bpm": 120})
    assert float(m2[2:].sum()) == 1.0


def test_dataset_and_collate():
    bank = AudioFeatureBank(
        mert_win={"music/a.mp3": np.ones((3, 8), np.float32),
                  "music/b.mp3": np.ones((3, 8), np.float32),
                  "music/c.mp3": np.ones((3, 8), np.float32),
                  "music/d.mp3": np.ones((3, 8), np.float32)},
        clap={"music/a.mp3": np.ones((4,), np.float32),
              "music/b.mp3": np.ones((4,), np.float32),
              "music/c.mp3": np.ones((4,), np.float32),
              "music/d.mp3": np.ones((4,), np.float32)},
        text_emb={"music/a.mp3": np.ones((6,), np.float32),
                  "music/b.mp3": np.ones((6,), np.float32),
                  "music/c.mp3": np.ones((6,), np.float32),
                  "music/d.mp3": np.ones((6,), np.float32)},
        mert_dim=8, clap_dim=4, text_dim=6)
    a = _track("music/a.mp3")
    c3 = [_track("music/b.mp3"), _track("music/c.mp3"), _track("music/d.mp3")]
    c4 = c3 + [_track("music/e.mp3")]
    recs = [td.make_record(a, c3, 1), td.make_record(a, c4, 0)]
    ds = TasteListwiseDataset(recs, bank)
    assert len(ds) == 2 and ds.skipped == 0
    it = ds[0]
    assert it["c_mert"].shape == (3, 3, 8)
    assert it["c_clap"].shape == (3, 4)
    assert it["c_text"].shape == (3, 6)
    assert it["c_meta"].shape == (3, META_DIM)
    batch = collate_listwise([ds[0], ds[1]], max_options=4)
    assert batch["c_mert"].shape == (2, 4, 3, 8)
    assert batch["c_clap"].shape == (2, 4, 4)
    assert batch["c_text"].shape == (2, 4, 6)
    assert batch["a_text"].shape == (2, 6)
    assert batch["mask"].tolist() == [[True, True, True, False],
                                      [True, True, True, True]]
    assert batch["labels"].tolist() == [1, 0]
    assert norm_path("Music\\A.MP3") == "music/a.mp3"


def test_model_forward_loss_checkpoint(tmp_path):
    torch.manual_seed(0)
    model = Autodj1PairRanker(mert_dim=8, clap_dim=4, text_dim=6,
                              n_windows=3, d_model=16, n_heads=2, n_layers=1)
    b, n, w, md, cd, tdim = 2, 4, 3, 8, 4, 6
    a_mert = torch.randn(b, w, md)
    a_clap = torch.randn(b, cd)
    a_text = torch.randn(b, tdim)
    a_meta = torch.zeros(b, META_DIM)
    c_mert = torch.randn(b, n, w, md)
    c_clap = torch.randn(b, n, cd)
    c_text = torch.randn(b, n, tdim)
    c_meta = torch.zeros(b, n, META_DIM)
    mask = torch.tensor([[True, True, True, False],
                         [True, True, True, True]])
    logits = model(a_mert, a_clap, a_text, a_meta,
                   c_mert, c_clap, c_text, c_meta, mask)
    assert logits.shape == (b, n)
    assert torch.isneginf(logits[0, 3]) or float(logits[0, 3]) < -1e8
    loss = torch.nn.functional.cross_entropy(
        logits, torch.tensor([1, 2]))
    assert torch.isfinite(loss)
    loss.backward()
    assert any(p.grad is not None for p in model.parameters())
    assert model.text_proj.weight.grad is not None
    # alignment-ветки: L2-норма и конечный InfoNCE-лосс
    za, zt = model.alignment_embeddings(a_mert, a_clap, a_text)
    assert za.shape == (b, 16) and zt.shape == (b, 16)
    assert torch.allclose(za.norm(dim=1), torch.ones(b), atol=1e-4)
    assert torch.allclose(zt.norm(dim=1), torch.ones(b), atol=1e-4)
    import train_autodj1 as tr
    al = tr.alignment_loss(model, {"mert": a_mert, "clap": a_clap,
                                   "text": a_text})
    assert torch.isfinite(al)
    ckpt = tmp_path / "m.pt"
    save_checkpoint(ckpt, model, extra={"note": "test"})
    model2, extra = load_checkpoint(ckpt)
    assert extra.get("note") == "test"
    assert model2.config["d_model"] == 16
    assert model2.config["text_dim"] == 6
    model.eval()
    model2.eval()
    with torch.no_grad():
        l1 = model(a_mert, a_clap, a_text, a_meta,
                   c_mert, c_clap, c_text, c_meta, mask)
        l2 = model2(a_mert, a_clap, a_text, a_meta,
                    c_mert, c_clap, c_text, c_meta, mask)
    assert torch.allclose(l1, l2, atol=1e-6)


def test_apply_modalities_ablation():
    import train_autodj1 as tr

    b = {
        "a_mert": torch.ones(2, 3, 8), "c_mert": torch.ones(2, 4, 3, 8),
        "a_clap": torch.ones(2, 4), "c_clap": torch.ones(2, 4, 4),
        "a_text": torch.ones(2, 6), "c_text": torch.ones(2, 4, 6),
        "a_meta": torch.ones(2, META_DIM), "c_meta": torch.ones(2, 4, META_DIM),
    }
    both = tr.apply_modalities(b, "both")
    assert both["a_text"].sum() > 0 and both["a_mert"].sum() > 0
    audio = tr.apply_modalities(b, "audio")
    assert audio["a_text"].sum() == 0 and audio["c_text"].sum() == 0
    assert audio["a_mert"].sum() > 0 and audio["a_clap"].sum() > 0
    text = tr.apply_modalities(b, "text")
    assert text["a_text"].sum() > 0 and text["c_text"].sum() > 0
    assert text["a_mert"].sum() == 0 and text["a_clap"].sum() == 0
    meta = tr.apply_modalities(b, "meta")
    assert meta["a_text"].sum() == 0 and meta["a_mert"].sum() == 0
    assert meta["a_clap"].sum() == 0 and meta["a_meta"].sum() > 0


def test_train_autodj1_cli_smoke(tmp_path, monkeypatch):
    import train_autodj1 as tr

    paths = []
    recs = []
    rng = np.random.default_rng(1)
    for i in range(24):
        ap = f"music/A/anchor_{i:02d}.mp3"
        paths.append(ap)
        a = _track(ap, bpm=115 + i % 10, energy=0.4 + (i % 4) * 0.1,
                   role="main")
        cands = []
        for j in range(4):
            cp = f"music/C/cand_{i:02d}_{j}.mp3"
            paths.append(cp)
            cands.append(_track(cp, bpm=115 + (i + j) % 10,
                                energy=0.4 + ((i + j) % 4) * 0.1,
                                role="main"))
        recs.append(td.make_record(a, cands, int(i % 4)))
    data_path = tmp_path / "data.jsonl"
    store = td.TasteStore(data_path, session_id="s")
    for r in recs:
        store.append_record(r)
    feat_dir = tmp_path / "feat"
    feat_dir.mkdir()
    _write_features(feat_dir, sorted(set(paths)), mert_dim=8, clap_dim=4,
                    text_dim=6)
    out = tmp_path / "model.pt"
    metrics = tmp_path / "metrics.json"
    rc = tr.main([
        "--data", str(data_path),
        "--splits-dir", str(tmp_path / "no_splits"),
        "--data-dir", str(feat_dir),
        "--out", str(out), "--metrics", str(metrics),
        "--epochs", "2", "--batch-size", "4",
        "--d-model", "16", "--heads", "2", "--layers", "1",
        "--seed", "1", "--device", "cpu", "--log-every", "1",
    ])
    assert rc == 0
    assert out.exists() and metrics.exists()
    m = json.loads(metrics.read_text(encoding="utf-8"))
    assert m["arch"] == "autodj1_pair_ranker_v0"
    assert m["records"]["train"] > 0
    assert m["val"]["n"] >= 0
    assert "top1" in m["val"] and "mrr" in m["val"]
    model, extra = load_checkpoint(out)
    assert model.config["mert_dim"] == 8
    assert model.config["text_dim"] == 6
    assert m["feature_coverage"]["text"] > 0
    assert "alignment" in m
    assert m["alignment"]["audio_to_text"]["n"] > 0
    assert m["alignment"]["text_to_audio"]["n"] > 0
    assert "metrics" in extra
    # нет данных — понятная ошибка и код 2
    rc2 = tr.main([
        "--data", str(tmp_path / "missing.jsonl"),
        "--splits-dir", str(tmp_path / "no_splits"),
        "--data-dir", str(feat_dir),
        "--out", str(tmp_path / "m2.pt"),
        "--metrics", str(tmp_path / "m2.json"),
        "--epochs", "1", "--device", "cpu",
    ])
    assert rc2 == 2

def test_init_text_proj_from_raveform_checkpoint(tmp_path):
    import train_autodj1 as tr

    model = Autodj1PairRanker(mert_dim=8, clap_dim=4, text_dim=6,
                              n_windows=3, d_model=16, n_heads=2, n_layers=1)
    w = torch.randn(16, 6)
    b = torch.randn(16)
    p = tmp_path / "rf.pt"
    torch.save({"arch": "raveform_text_logic",
                "state_dict": {"enc.0.weight": w, "enc.0.bias": b}}, str(p))
    assert tr.init_text_proj_from_checkpoint(model, p) is True
    assert torch.allclose(model.text_proj.weight.detach(), w)
    assert torch.allclose(model.text_proj.bias.detach(), b)
    # несовпадение размеров — аккуратный отказ
    p2 = tmp_path / "bad.pt"
    torch.save({"state_dict": {"enc.0.weight": torch.randn(8, 6)}}, str(p2))
    assert tr.init_text_proj_from_checkpoint(model, p2) is False
    assert tr.init_text_proj_from_checkpoint(model, tmp_path / "none.pt") is False
