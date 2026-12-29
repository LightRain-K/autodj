"""Оконные эмбеддинги: позиции якорей и выбор окон рядом с переходом."""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from autodj.windows import WindowIndex, positions_for  # noqa: E402


def test_positions() -> None:
    meta = {"duration": 300.0, "mix_in": 10.0, "drop_at": 60.0,
            "mix_out": 260.0}
    pos = positions_for(meta, window=10.0, uniform=8)
    assert pos == sorted(pos)
    assert len(pos) >= 8
    assert all(5.0 <= p <= 295.0 for p in pos)
    assert any(abs(p - 10.0) < 1e-6 for p in pos)
    assert any(abs(p - 60.0) < 1e-6 for p in pos)
    assert any(abs(p - 260.0) < 1e-6 for p in pos)
    assert all(b - a >= 5.5 for a, b in zip(pos, pos[1:]))
    print(f"позиции: {len(pos)} -> {[round(p, 1) for p in pos]}")


def test_index() -> None:
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "w.npz"
        paths = np.array(["a.mp3", "b.mp3"])
        centers = np.array([[10.0, 50.0, 100.0, -1.0],
                            [5.0, 40.0, 90.0, -1.0]], np.float32)
        vectors = np.arange(2 * 4 * 3, dtype=np.float32).reshape(2, 4, 3)
        for i in range(2):
            vectors[i, 2] = 0.0
        counts = np.array([3, 3], np.int32)
        np.savez(p, paths=paths, centers=centers, vectors=vectors,
                 counts=counts)
        idx = WindowIndex(p)
        c, v = idx.get("a.mp3")
        assert len(c) == 3 and v.shape == (3, 3)
        sel, mask = idx.select("a.mp3", 55.0, k=2)
        assert mask.tolist() == [True, True]
        assert len(sel) == 2
        vecs, sides, mask = idx.tokens("a.mp3", "b.mp3", 52.0, 8.0, k=2)
        assert vecs.shape == (4, 3)
        assert sides.tolist() == [0, 0, 1, 1]
        assert mask.all()
        vecs, sides, mask = idx.tokens("нет.mp3", "b.mp3", 52.0, 8.0, k=2)
        assert not mask.any()
        print("окна и токены: ок")


def test_ranker_forward() -> None:
    try:
        from autodj.torch_env import ensure_torch

        torch = ensure_torch()
    except Exception:
        print("ranker: torch недоступен — пропуск")
        return
    from autodj.ranker import NUM_FEATURES, _make_model, _pos_ids

    config = {"emb_dim": 8, "max_tokens": 8, "recipe_dim": len(NUM_FEATURES),
              "d_model": 16, "heads": 2, "ff": 32, "layers": 1,
              "dropout": 0.0, "k": 2}
    model = _make_model(torch, config)
    win = torch.randn(2, 4, 8)
    side = torch.tensor([[0, 0, 1, 1], [0, 0, 1, 1]])
    feats = torch.zeros(2, len(NUM_FEATURES))
    mask = torch.ones(2, 4, dtype=torch.bool)
    out = model(win, side, _pos_ids(torch, side), feats, mask)
    assert out.shape == (2,)
    assert torch.isfinite(out).all()
    print(f"ranker forward: ок ({tuple(out.shape)})")


if __name__ == "__main__":
    test_positions()
    test_index()
    test_ranker_forward()
    print("все проверки пройдены")
