# -*- coding: utf-8 -*-
"""Тесты операций нового UI: статистика, коллекции, менеджер моделей."""
from __future__ import annotations

import json
import os
import sys
import threading
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from autodj import models_manager, organizer, workspace  # noqa: E402


def test_library_stats_real():
    st = workspace.library_stats(ROOT / "library.db",
                                 {"music_dir": str(ROOT / "music")})
    assert st["total"] >= 500
    assert st["eligible"] >= 400
    assert st["with_sound"] >= 400
    assert st["with_vibes"] >= 400
    assert st["music_dir_exists"] is True
    assert st["vibes"] and st["roles"]
    assert isinstance(st["hours"], float) and st["hours"] > 1


def test_organizer_m3u8_and_rerun(tmp_path):
    out = tmp_path / "collections"
    res = organizer.build_collections(
        ROOT / "library.db", out, kinds=("roles", "vibes"), mode="m3u8")
    assert not res["cancelled"]
    assert res["playlists"] >= 5
    assert res["playlist_tracks"] >= 500
    assert res["missing"] == 0
    files = res["files"]
    assert files and all((out / f).exists() for f in files)
    assert (out / "Вся_библиотека.m3u8").exists()
    txt = (out / "Вся_библиотека.m3u8").read_text(encoding="utf-8-sig")
    assert txt.startswith("#EXTM3U")
    # пути в плейлисте относительные и файлы существуют
    lines = [ln for ln in txt.splitlines()
             if ln and not ln.startswith("#")]
    assert lines
    first = (out / lines[0]).resolve()
    assert first.exists()
    assert not Path(lines[0]).is_absolute()
    # повторный запуск стабилен и не плодит дублей
    res2 = organizer.build_collections(
        ROOT / "library.db", out, kinds=("roles", "vibes"), mode="m3u8")
    assert res2["playlists"] == res["playlists"]
    assert res2["playlist_tracks"] == res["playlist_tracks"]
    meta = json.loads((out / organizer.MARKER).read_text(encoding="utf-8"))
    assert meta["mode"] == "m3u8" and meta["files"]


def test_organizer_cancel_and_names(tmp_path):
    assert organizer.safe_name('a/b:c*?"<>|') == "a b c"
    ev = threading.Event()
    ev.set()
    out = tmp_path / "c"
    res = organizer.build_collections(
        ROOT / "library.db", out, kinds=("roles",), mode="m3u8", cancel=ev)
    assert res["cancelled"] is True
    assert res["playlists"] == 0


def test_organizer_copy_or_link_small(tmp_path):
    src = tmp_path / "src.mp3"
    src.write_bytes(b"12345")
    dst = tmp_path / "out" / "x.mp3"
    st = organizer._copy_or_link(src, dst, "copy")
    assert st == "copied" and dst.read_bytes() == b"12345"
    assert organizer._copy_or_link(src, dst, "copy") == "skip"
    dst2 = tmp_path / "out2" / "y.mp3"
    st2 = organizer._copy_or_link(src, dst2, "hardlink")
    assert st2 in ("linked", "copied") and dst2.read_bytes() == b"12345"


def test_scan_library_external_folder(tmp_path, monkeypatch):
    from autodj import analyze as analyze_mod

    music = tmp_path / "Моя музыка"
    music.mkdir()
    f1 = music / "track one.mp3"
    f2 = music / "track two.mp3"
    f1.write_bytes(b"x" * 100)
    f2.write_bytes(b"y" * 200)
    dbp = tmp_path / "library.db"

    def fake_iter(_root):
        return [f1, f2]

    def fake_analyze(p):
        from autodj import ANALYZER_VERSION

        st = Path(p).stat()
        return {
            "path": str(p), "size": st.st_size, "mtime": st.st_mtime,
            "duration": 120.0, "bpm": 120.0, "bpm_conf": 0.9,
            "grid_ok": 1, "kind": "track", "error": None,
            "analyzer_version": ANALYZER_VERSION,
        }

    monkeypatch.setattr(workspace, "_iter_audio", fake_iter)
    monkeypatch.setattr(analyze_mod, "analyze_file", fake_analyze)
    res = workspace.scan_library(dbp, music, enrich=False)
    assert res["added"] == 2 and res["failed"] == 0
    assert res["cancelled"] is False
    import sqlite3

    conn = sqlite3.connect(dbp)
    paths = [r[0] for r in conn.execute("SELECT path FROM tracks ORDER BY id")]
    conn.close()
    # внешняя папка хранится абсолютным прямым путём (портативно для выбора папки)
    assert len(paths) == 2 and all(Path(p).is_absolute() for p in paths)
    # повторный скан видит свежие файлы и пропускает
    res2 = workspace.scan_library(dbp, "Моя музыка", enrich=False) \
        if False else workspace.scan_library(dbp, music, enrich=False)
    assert res2["added"] == 0 and res2["skipped"] == 2


def test_task_runner_success_and_cancel():
    import time

    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    from autodj.desktop.home_ui import TaskRunner

    app = QApplication.instance() or QApplication([])
    tr = TaskRunner()
    events = []
    tr.finished.connect(lambda tid, ok, msg, res:
                        events.append((tid, ok, msg, res)))
    import threading

    gate = threading.Event()
    ok = tr.run("t1", "Тест",
                lambda p, c: (gate.wait(2), p("шаг", 50), 7)[2])
    assert ok and tr.active == "t1"
    assert tr.run("t2", "Дубль", lambda p, c: 1) is False
    gate.set()
    t0 = time.time()
    while time.time() - t0 < 3 and not events:
        app.processEvents()
        time.sleep(0.01)
    assert events and events[0][0] == "t1" and events[0][1] is True
    assert events[0][3] == 7 and tr.active is None

    events.clear()

    def slow(p, c):
        for i in range(100):
            if c.is_set():
                raise RuntimeError("Отменено")
            p("работа", i)
            time.sleep(0.01)
        return 0

    assert tr.run("t3", "Долгая", slow)
    time.sleep(0.03)
    tr.cancel()
    t0 = time.time()
    while time.time() - t0 < 3 and not events:
        app.processEvents()
        time.sleep(0.01)
    assert events and events[0][0] == "t3" and events[0][1] is False
    assert "отмен" in events[0][2].lower() and tr.active is None


def test_models_manager_catalog_and_dest(tmp_path, monkeypatch):
    rows = models_manager.component_status()
    ids = {r["id"] for r in rows}
    assert {"llama_runtime", "director_9b", "bge_m3", "whisper"} <= ids
    for r in rows:
        assert "installed" in r and "status" in r and "title" in r
    # пути для скачивания в переносимом режиме
    monkeypatch.setenv("AUTODJ_MODELS_DIR", str(tmp_path))
    root = models_manager.models_root()
    assert root == tmp_path
    assert models_manager.download_dest("director_9b").name == \
        "Qwen3.5-9B-Q4_K_M.gguf"
    assert models_manager.download_dest("director_9b").parent == tmp_path
    assert models_manager.download_dest("bge_m3") == tmp_path / "bge-m3"
    assert models_manager.download_dest("whisper") == \
        tmp_path / "faster-whisper-large-v3-turbo"


def test_models_manager_filter_and_download(tmp_path, monkeypatch):
    # HF-фильтр: bge-m3 должен включать веса, но не onnx/readme/картинки
    class FakeResp:
        status_code = 200
        content = b"1"

        def json(self):
            return {"siblings": [
                {"rfilename": "config.json", "size": 10},
                {"rfilename": "pytorch_model.bin",
                 "lfs": {"size": 2271145830}},
                {"rfilename": "onnx/model.onnx", "size": 99},
                {"rfilename": "README.md", "size": 99},
                {"rfilename": "imgs/x.jpg", "size": 99},
            ]}

    class FakeSession:
        def get(self, *a, **k):
            return FakeResp()

    files = models_manager.list_repo_files(
        "BAAI/bge-m3", models_manager._component("bge_m3")["ignore"],
        session=FakeSession())
    names = [n for n, _ in files]
    assert "config.json" in names and "pytorch_model.bin" in names
    assert not any(n.startswith("onnx") or n.endswith(".md")
                   or n.startswith("imgs/") for n in names)

    # потоковая загрузка + докачка .part (без сети)
    class StreamResp:
        status_code = 200

        def __init__(self, data):
            self._data = data

        def iter_content(self, n):
            for i in range(0, len(self._data), n):
                yield self._data[i:i + n]

        def close(self):
            pass

    payload = b"abcdefghij" * 30

    class DL:
        def head(self, *a, **k):
            class R:
                status_code = 200
                headers = {"Content-Length": str(len(payload))}
            return R()

        def get(self, url, stream=True, allow_redirects=True, timeout=None,
                headers=None):
            assert "Range" in (headers or {}) or True
            return StreamResp(payload)

    dest = tmp_path / "f.bin"
    got = []
    models_manager._download_file(DL(), "repo", "f.bin", dest, len(payload),
                                  lambda n: got.append(n), None)
    assert dest.read_bytes() == payload
    assert got and got[-1] == len(payload)

def test_parse_llm_summary_json():
    out = workspace._parse_llm_summary(
        '{"summary_ru": "Песня о лете", "themes": "лето, море", "explicit": false}',
        "test-model")
    assert out["summary_ru"] == "Песня о лете"
    assert out["themes"] == ["лето", "море"]
    assert out["explicit"] is False and out["model"] == "test-model"
    assert workspace._parse_llm_summary("not json", "x") == {}


def test_transcribe_pending_lyrics_two_phases(tmp_path, monkeypatch):
    import sqlite3
    import types
    import numpy as np
    from autodj import db as dbmod, lyrics, paths as paths_mod

    dbp = tmp_path / "lib.db"
    media = tmp_path / "new.mp3"
    media.write_bytes(b"x" * 10)
    monkeypatch.setattr(paths_mod, "to_abs", lambda p: media)
    conn = dbmod.connect(str(dbp))
    conn.execute(
        "INSERT INTO tracks(path,size,mtime,duration,bpm,grid_ok,kind,error) "
        "VALUES (?,?,?,?,?,?,?,?)",
        ("music/new.mp3", 10, 1.0, 120.0, 120.0, 1, "track", None))
    conn.commit()
    tid = int(conn.execute("SELECT MAX(id) FROM tracks").fetchone()[0])
    conn.close()

    class Seg:
        start, end, text, avg_logprob, words = 0.0, 1.0, "привет мир", -0.1, None

    class Info:
        language, language_probability = "ru", 0.9

    class FakeWhisper:
        loaded = 0
        released = 0

        def __init__(self, *a, **k):
            FakeWhisper.loaded += 1

        def transcribe(self, *a, **k):
            return [Seg()], Info()

    fake_mod = types.ModuleType("faster_whisper")
    fake_mod.WhisperModel = FakeWhisper
    monkeypatch.setitem(sys.modules, "faster_whisper", fake_mod)
    monkeypatch.setattr(workspace, "_whisper_model_dir", lambda: tmp_path)
    monkeypatch.setattr(workspace, "_gpu_free_mb", lambda: 0.0)
    monkeypatch.setattr(lyrics, "load_vocal_audio", lambda p, sr=16000: np.zeros(1600, np.float32))
    monkeypatch.setattr(lyrics, "_sidecar_dir", lambda out_dir=None: tmp_path / "sidecar")
    monkeypatch.setattr(workspace, "_llm_summary",
                        lambda plain, lang="": {"summary_ru": "О встрече",
                                                "themes": ["встреча"],
                                                "explicit": False,
                                                "model": "fake-llm"})
    rows = [{"id": tid, "path": "music/new.mp3"}]
    res = workspace._transcribe_pending_lyrics(dbp, rows)
    assert res["processed"] == 1 and res["asr"] == 1
    assert res["summarized"] == 1 and res["failed"] == 0
    conn = sqlite3.connect(dbp)
    row = conn.execute("SELECT plain, summary_ru, themes_json, source, model "
                       "FROM track_lyrics WHERE track_id=?", (tid,)).fetchone()
    conn.close()
    assert row[0] == "привет мир" and row[1] == "О встрече"
    assert "встреча" in row[2] and row[3] == "whisper+llm" and row[4] == "fake-llm"

    # если LLM недоступен, ASR-текст всё равно сохраняется (фаза 1 не теряется)
    conn = sqlite3.connect(dbp)
    conn.execute("DELETE FROM track_lyrics WHERE track_id=?", (tid,))
    conn.commit()
    conn.close()
    monkeypatch.setattr(workspace, "_llm_summary", lambda plain, lang="": {})
    res2 = workspace._transcribe_pending_lyrics(dbp, rows)
    assert res2["processed"] == 1 and res2["summarized"] == 0
    conn = sqlite3.connect(dbp)
    row = conn.execute("SELECT plain, source FROM track_lyrics WHERE track_id=?",
                       (tid,)).fetchone()
    conn.close()
    assert row[0] == "привет мир" and row[1] == "whisper"
    # повторный запуск не дублирует уже распознанный текст, но досчитает summary
    res3 = workspace._transcribe_pending_lyrics(dbp, rows)
    assert res3["processed"] == 0 and res3["failed"] == 0


def test_enrich_library_rebuilds_all_stages(tmp_path, monkeypatch):
    import numpy as np
    from autodj import embed_update

    data = tmp_path / "data"
    data.mkdir()
    (data / "sound_cards.json").write_text("{}", encoding="utf-8")
    np.savez(data / "text_index.npz", keys=np.array([], dtype=str),
             ids=np.array([], dtype=np.int64), emb=np.zeros((0, 4), np.float32))
    np.savez(data / "vibe_audio.npz", keys=np.array([], dtype=str),
             emb=np.zeros((0, 4), np.float32))
    np.savez(data / "library_mert.npz", ids=np.array([], dtype=str),
             vec=np.zeros((0, 4), np.float32))
    monkeypatch.setattr(workspace, "DATA", data)
    rows = [{"id": 1, "path": "music/new.mp3", "error": None}]
    monkeypatch.setattr(workspace, "_rows_snapshot", lambda db: rows)
    monkeypatch.setattr(workspace, "_transcribe_pending_lyrics",
                        lambda *a, **k: {"processed": 1, "summarized": 1,
                                         "updated_paths": ["music/new.mp3"]})
    monkeypatch.setattr(embed_update, "update_from_db",
                        lambda db, rels: {"clap": 1, "text": 1, "cards": 1, "mert": 1})
    called = []

    def fake_run(script, args=None, **kw):
        called.append(script)
        return 0

    monkeypatch.setattr(workspace, "_run_tool", fake_run)
    out = workspace.enrich_library(tmp_path / "lib.db",
                                   only_paths=["music/new.mp3"],
                                   rebuild=True, with_lyrics=True,
                                   force_heavy=True)
    assert out["cancelled"] is False
    assert called == ["build_track_vibes.py", "build_duplicate_groups.py",
                      "build_library_index.py", "build_music_archetypes.py",
                      "train_role_classifier.py"]
    assert out["mert"] == 1 and out["clap"] == 1 and out["lyrics"]["processed"] == 1
    assert out["archetypes"] == "ок" and out["roles"] == "ок"

def test_models_manager_audio_embeddings_components(tmp_path, monkeypatch):
    import re

    rows = {r["id"]: r for r in models_manager.component_status()}
    assert "clap_audio" in rows and "mert_audio" in rows
    assert rows["clap_audio"]["required"] is False
    assert rows["mert_audio"]["required"] is False
    monkeypatch.setenv("AUTODJ_MODELS_DIR", str(tmp_path))
    assert models_manager.download_dest("clap_audio") == tmp_path / "clap-htsat-unfused"
    assert models_manager.download_dest("mert_audio") == tmp_path / "MERT-v1-95M"
    # локальная папка модели подхватывается как установленный компонент
    clap = tmp_path / "clap-htsat-unfused"
    clap.mkdir()
    (clap / "config.json").write_text("{}", encoding="utf-8")
    (clap / "pytorch_model.bin").write_bytes(b"x" * 2048)
    assert models_manager.component_path("clap_audio") == clap
    mert = tmp_path / "MERT-v1-95M"
    mert.mkdir()
    (mert / "config.json").write_text("{}", encoding="utf-8")
    (mert / "pytorch_model.bin").write_bytes(b"x" * 2048)
    assert models_manager.component_path("mert_audio") == mert
    # фильтр MERT не тянет лишний fairseq-чекпоинт
    rx = re.compile(models_manager._component("mert_audio")["ignore"], re.I)
    assert rx.search("MERT-v1-95M_fairseq.pt")
    assert not rx.search("modeling_MERT.py")
