# -*- coding: utf-8 -*-
"""Тесты зонда кросс-модальной согласованности аудио ↔ текст."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "tools"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import eval_crossmodal as cm  # noqa: E402


def _make_synth(tmp_path: Path, n: int = 80, text_dim: int = 12,
                audio_dim: int = 8):
    rng = np.random.default_rng(4)
    paths = [f"music/A/track_{i:03d}.mp3" for i in range(n)]
    text = rng.normal(size=(n, text_dim)).astype(np.float32)
    # аудио — линейная проекция текста + небольшой шум
    proj = rng.normal(size=(text_dim, audio_dim)).astype(np.float32)
    audio = (text @ proj + 0.15 * rng.normal(size=(n, audio_dim))).astype(np.float32)
    np.savez_compressed(tmp_path / "text_index.npz",
                        keys=np.array(paths), ids=np.arange(n), emb=text)
    np.savez_compressed(tmp_path / "vibe_audio.npz",
                        keys=np.array(paths), emb=audio)
    return paths


def test_crossmodal_probe_learns_linear_alignment(tmp_path):
    _make_synth(tmp_path, n=90, text_dim=12, audio_dim=8)
    res = cm.probe(tmp_path, test_frac=0.2, seed=42, lam=0.1)
    assert res["files"]["common_with_audio_and_text"] == 90
    a2t = res["audio_to_text"]
    assert a2t["n"] == 18
    assert a2t["recall@1"] >= 0.75
    assert a2t["mrr"] >= 0.8
    assert res["similarity_corr_audio_vs_text"] >= 0.6
    # обратное направление тоже должно работать лучше случайного
    assert res["text_to_audio"]["mrr"] > res["text_to_audio"]["random_expected_mrr"]
    assert res["text_to_text"]["recall@1"] >= 0.99
    assert res["audio_to_text"]["recall@1"] > 0.1


def test_crossmodal_probe_small_data_graceful(tmp_path):
    _make_synth(tmp_path, n=5)
    res = cm.probe(tmp_path, test_frac=0.2, seed=1, lam=1.0)
    assert "error" in res
    assert cm.main(["--data-dir", str(tmp_path)]) == 0


def test_ridge_fit_predict_shapes_and_intercept():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(40, 5))
    y = x @ rng.normal(size=(5, 3)) + 2.0
    pred = cm.ridge_fit_predict(x[:30], y[:30], x[30:], lam=0.01)
    assert pred.shape == (10, 3)
    assert np.allclose(pred, y[30:], atol=2e-2)
