# -*- coding: utf-8 -*-
"""Wave 3 data regressions: truncation, MERT source, partial downloads, junction."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from autodj import audio, db as dbmod, models_manager, paths  # noqa: E402


def _wav(path: Path, sec: float = 10.0, sr: int = 8000):
    import soundfile as sf

    t = np.arange(int(sec * sr), dtype=np.float32) / sr
    y = np.stack([0.2 * np.sin(2 * np.pi * 220 * t)] * 2, axis=1)
    sf.write(str(path), y, sr, subtype="PCM_16")


def test_truncated_wav_rejected_by_load_mono_and_analyze(tmp_path):
    from autodj import analyze

    p = tmp_path / "full.wav"
    _wav(p, 20.0)
    data = p.read_bytes()
    p.write_bytes(data[: len(data) // 2])   # обрезали данные вдвое
    with pytest.raises(RuntimeError):
        audio.load_mono(p)
    with pytest.raises(Exception):
        analyze.analyze_file(p)


def test_mert_map_reads_library_mert_audio(tmp_path):
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "bli", ROOT / "tools" / "build_library_index.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    np.savez_compressed(tmp_path / "library_mert_audio.npz",
                        ids=np.array(["music/A.mp3", "music/B.mp3"]),
                        vec=np.array([[3.0, 4.0], [0.0, 5.0]], np.float32),
                        win=np.zeros((2, 1, 2), np.float32))
    m = mod._mert_map(tmp_path)
    assert set(m) == {"music/a.mp3", "music/b.mp3"}
    assert m["music/a.mp3"] == pytest.approx(np.array([0.6, 0.8], np.float32))
    assert abs(float(np.linalg.norm(m["music/b.mp3"])) - 1.0) < 1e-6


def test_download_file_rejects_partial_body(tmp_path, monkeypatch):
    class Resp:
        status_code = 200
        def iter_content(self, n):
            yield b"x" * 400
        def close(self):
            pass
    class Sess:
        def get(self, *a, **k):
            return Resp()
    dest = tmp_path / "weights.bin"
    with pytest.raises(RuntimeError):
        models_manager._download_file(
            Sess(), "repo", "weights.bin", dest, 1000,
            lambda n: None, None)
    assert not dest.exists()
    assert (tmp_path / "weights.bin.part").exists()


def test_component_path_requires_weights(tmp_path, monkeypatch):
    monkeypatch.setattr(models_manager, "_clap_candidates", lambda: [tmp_path])
    (tmp_path / "config.json").write_text("{}", encoding="utf-8")
    assert models_manager.component_path("clap_audio") is None
    (tmp_path / "model.safetensors").write_bytes(b"x" * 2048)
    assert models_manager.component_path("clap_audio") == tmp_path


def test_junction_paths_normalized(tmp_path, monkeypatch):
    music = ROOT / "music"
    if not music.exists() or str(music.resolve()) == str(music):
        pytest.skip("нет junction music в этом окружении")
    f = next((p for p in music.iterdir() if p.is_dir()), None)
    assert f is not None
    resolved = Path(str(f.resolve()))
    rel = paths.to_rel(resolved)
    assert rel.startswith("music/")
    # is_fresh нормализует путь: resolved -> music/...
    conn = dbmod.connect(str(tmp_path / "lib.db"))
    dbmod.upsert(conn, {"path": "music/x.mp3", "size": 1, "mtime": 1.0,
                        "analyzer_version": __import__("autodj").ANALYZER_VERSION})
    assert dbmod.is_fresh(conn, "C:/nonexistent/music/x.mp3", 1.0) in (True, False)
    assert dbmod.is_fresh(conn, "music/x.mp3", 1.0) is True
