import numpy as np

from autodj.similar import SimilarIndex


def _mk(path, n=5, dim=16):
    rng = np.random.default_rng(4)
    vec = rng.standard_normal((n, dim)).astype(np.float32)
    vec[1] = vec[0] + 0.01 * rng.standard_normal(dim)  # ближайший сосед 0
    vec[2] = -vec[0]
    ids = np.array([str(100 + i) for i in range(n)])
    paths = np.array([f"C:/music/t{i}.mp3" for i in range(n)])
    sec_key = np.repeat(np.arange(n), 4)
    sec_t = np.tile(np.arange(4) * 38.15, n)
    sec = rng.standard_normal((n * 4, dim)).astype(np.float32)
    # интро трека 3 совпадает с аутро трека 0
    sec[0 * 4 + 3] = np.ones(dim, np.float32)
    sec[3 * 4 + 0] = np.ones(dim, np.float32)
    np.savez(path, ids=ids, paths=paths, vec3=vec, sec3=sec,
             sec_key=sec_key, sec_t=sec_t)


def test_track_and_section_ranking(tmp_path):
    p = tmp_path / "emb.npz"
    _mk(p)
    idx = SimilarIndex(p)
    out = idx.similar({"id": 100}, k=3)
    assert out and out[0]["id"] == "101"
    assert all("score" in r for r in out)
    # секционный режим добавляет sec-совместимость и не падает
    out2 = idx.similar({"id": 100}, k=5, section=True)
    r3 = next(r for r in out2 if r["id"] == "103")
    assert r3["sec"] > 0.95


def test_lookup_by_path_and_missing(tmp_path):
    p = tmp_path / "emb.npz"
    _mk(p)
    idx = SimilarIndex(p)
    assert idx.track_row({"path": "music/t0.mp3"}) == 0
    assert idx.track_row({"id": 999999}) is None
    assert idx.similar({"id": 999999}) == []
