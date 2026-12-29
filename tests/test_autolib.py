"""Авто-библиотека: лицензии, провайдеры, загрузка, watcher-анализ."""

import hashlib
import json
import os
import sqlite3
from pathlib import Path

import pytest

from autodj import ANALYZER_VERSION, autolib, db as dbmod
from autodj import paths as paths_mod


def test_license_rules_home_vs_events():
    li = autolib.license_info
    assert li("http://creativecommons.org/licenses/by/4.0/")["commercial_ok"]
    assert li("https://creativecommons.org/licenses/by-sa/3.0/")["commercial_ok"]
    assert li("https://creativecommons.org/publicdomain/zero/1.0/")["commercial_ok"]
    nc = li("http://creativecommons.org/licenses/by-nc-nd/3.0/")
    assert nc["known"] and not nc["commercial_ok"] and nc["home_ok"]
    assert autolib.license_allowed("http://creativecommons.org/licenses/by-nc-nd/3.0/", True)
    assert not autolib.license_allowed("http://creativecommons.org/licenses/by-nc-nd/3.0/", False)
    assert not autolib.license_allowed("", True)
    assert not autolib.license_allowed("https://example.com/license", True)
    # ND тоже не для мероприятий (производные/изменения)
    assert not autolib.license_allowed("https://creativecommons.org/licenses/by-nd/4.0/", False)
    assert autolib.license_allowed("https://creativecommons.org/licenses/by-nd/4.0/", True)


class _Resp:
    def __init__(self, data=None, status=200, chunks=None):
        self._data = data
        self.status_code = status
        self._chunks = chunks or []

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")

    def json(self):
        return self._data

    def iter_content(self, n):
        for c in self._chunks:
            yield c


class _FakeSession:
    def __init__(self, get_map):
        self.get_map = get_map
        self.calls = []

    def get(self, url, **kw):
        self.calls.append((url, kw))
        for key, resp in self.get_map.items():
            if key in url:
                return resp
        raise RuntimeError(f"unexpected url {url}")


def test_ia_provider_builds_candidates_and_filters():
    doc = {"identifier": "item1", "title": "Russian Songs",
           "creator": "Artist", "licenseurl": "https://creativecommons.org/licenses/by-sa/3.0/",
           "downloads": 10}
    meta = {
        "metadata": {"title": "Russian Songs", "creator": "Artist",
                     "licenseurl": "https://creativecommons.org/licenses/by-sa/3.0/",
                     "subject": ["music", "russian"], "language": "rus"},
        "files": [
            {"name": "track one.mp3", "format": "VBR MP3", "size": "2000000"},
            {"name": "track one_64kb.mp3", "format": "64Kbps MP3", "size": "800000"},
            {"name": "cover.jpg", "format": "JPEG", "size": "10000"},
        ],
    }
    sess = _FakeSession({
        "advancedsearch.php": _Resp({"response": {"docs": [doc]}}),
        f"/metadata/item1": _Resp(meta),
    })
    src = autolib.InternetArchiveSource()
    got = src.search("", limit=5, home_mode=True, session=sess)
    assert len(got) == 1
    c = got[0]
    assert c["source"] == "internet_archive" and c["title"] == "Russian Songs"
    assert c["artist"] == "Artist" and c["ext"] == ".mp3"
    assert "track%20one.mp3" in c["download_url"]
    # в режиме мероприятий NC/ND не проходит
    doc2 = dict(doc, identifier="item2",
                licenseurl="https://creativecommons.org/licenses/by-nc-nd/3.0/")
    meta2 = {"metadata": {"title": "X", "creator": "Y",
                          "licenseurl": doc2["licenseurl"],
                          "subject": "russian music"},
             "files": meta["files"]}
    sess2 = _FakeSession({
        "advancedsearch.php": _Resp({"response": {"docs": [doc2]}}),
        "/metadata/item2": _Resp(meta2),
    })
    assert src.search("", limit=5, home_mode=False, session=sess2) == []
    assert len(src.search("", limit=5, home_mode=True, session=sess2)) == 1


def test_ia_provider_skips_spoken_word():
    doc = {"identifier": "book", "title": "Audiobook",
           "licenseurl": "https://creativecommons.org/licenses/by/3.0/"}
    meta = {"metadata": {"title": "Audiobook", "subject": ["audiobook"],
                         "licenseurl": doc["licenseurl"]},
            "files": [{"name": "ch1.mp3", "format": "MP3", "size": "2000000"}]}
    sess = _FakeSession({
        "advancedsearch.php": _Resp({"response": {"docs": [doc]}}),
        "/metadata/book": _Resp(meta),
    })
    assert autolib.InternetArchiveSource().search(
        "", limit=5, home_mode=True, session=sess) == []


def test_jamendo_provider_license_and_ru():
    results = [
        {"id": "1", "name": "Песня 1", "artist_name": "Артист",
         "duration": 200, "license_ccurl": "https://creativecommons.org/licenses/by-nc-nd/3.0/",
         "audiodownload_allowed": True,
         "audiodownload": "https://prod.jamendo.com/dl/1.mp3",
         "shareurl": "https://www.jamendo.com/track/1",
         "musicinfo": {"tags": {"genres": ["pop"], "vartags": ["happy"]}},
         "stats": {"rate_downloads_total": 5}},
        {"id": "2", "name": "No DL", "artist_name": "A", "duration": 200,
         "license_ccurl": "https://creativecommons.org/licenses/by/3.0/",
         "audiodownload_allowed": False, "audiodownload": ""},
        {"id": "3", "name": "BY track", "artist_name": "B", "duration": 180,
         "license_ccurl": "https://creativecommons.org/licenses/by/3.0/",
         "audiodownload_allowed": True,
         "audiodownload": "https://prod.jamendo.com/dl/3.mp3",
         "shareurl": "https://www.jamendo.com/track/3"},
    ]
    sess = _FakeSession({"api.jamendo.com": _Resp(
        {"headers": {"status": "success"}, "results": results})})
    js = autolib.JamendoSource("cid")
    home = js.search("", limit=10, home_mode=True, session=sess)
    assert {c["source_id"] for c in home} == {"1", "3"}
    assert sess.calls[0][1]["params"]["lang"] == "ru"
    ev = js.search("", limit=10, home_mode=False, session=sess)
    assert [c["source_id"] for c in ev] == ["3"]
    with pytest.raises(autolib.AutoLibError):
        autolib.JamendoSource("").search("", limit=1)


def test_download_candidate_license_sidecar_and_dedupe(tmp_path):
    payload = b"x" * 60000
    sess = _FakeSession({"dl": _Resp(chunks=[payload, b"y" * 1000])})
    cand = {"source": "jamendo", "source_id": "42", "title": 'My: "Song"?',
            "artist": "Артист/Тест", "ext": ".mp3",
            "license_url": "https://creativecommons.org/licenses/by-nc-nd/3.0/",
            "source_url": "https://www.jamendo.com/track/42",
            "download_url": "https://prod.jamendo.com/dl/42.mp3"}
    bad = autolib.download_candidate(cand, tmp_path, home_mode=False, session=sess)
    assert bad["ok"] is False and not list(tmp_path.rglob("*.mp3"))
    res = autolib.download_candidate(cand, tmp_path, home_mode=True, session=sess)
    assert res["ok"] is True
    f = Path(res["path"])
    assert f.exists() and f.stat().st_size == 61000
    assert res["sha256"] == hashlib.sha256(payload + b"y" * 1000).hexdigest()
    assert res["rel"].startswith("music/_auto/jamendo/")
    side = f.with_name(f.name + ".json")
    meta = json.loads(side.read_text(encoding="utf-8"))
    assert meta["source_id"] == "42" and "NC" in meta["license"]
    # второй раз с тем же source_id создаёт отдельный файл, не перезаписывает
    res2 = autolib.download_candidate(cand, tmp_path, home_mode=True, session=sess)
    assert res2["ok"] and res2["path"] != res["path"]


def test_autolibrary_scan_once_incremental(tmp_path, monkeypatch):
    dbp = tmp_path / "test.db"
    music = tmp_path / "music"
    monkeypatch.setattr(paths_mod, "app_dir", lambda: tmp_path)
    (music / "Artist").mkdir(parents=True)
    audio = music / "Artist" / "Song.mp3"
    audio.write_bytes(b"fake-audio-bytes" * 500)
    mgr = autolib.AutoLibrary(db_path=dbp, music_root=music,
                              autolib_dir=tmp_path / "D_Auto")
    calls = []

    def fake_analyze(p):
        calls.append(Path(p).name)
        return {"path": str(p), "bpm": 120.0, "camelot": "8A",
                "duration": 200.0, "grid_ok": 1, "kind": "track",
                "energy_mean": 0.3, "error": None,
                "analyzer_version": ANALYZER_VERSION}

    r1 = mgr.scan_once(analyze_fn=fake_analyze, rebuild=False)
    assert r1["analyzed"] == 1 and r1["failed"] == 0
    assert calls == ["Song.mp3"]
    conn = dbmod.connect(dbp)
    row = conn.execute("SELECT path, bpm, camelot FROM tracks").fetchone()
    assert row["path"] == "music/Artist/Song.mp3" and row["bpm"] == 120.0
    assert conn.execute("SELECT name FROM sqlite_master WHERE name='track_origin'").fetchone()
    conn.close()
    # повторный скан — файл свежий, не анализируем
    r2 = mgr.scan_once(analyze_fn=fake_analyze, rebuild=False)
    assert r2["analyzed"] == 0 and r2["skipped"] == 1 and calls == ["Song.mp3"]
    # новый файл — подхватывается
    (music / "Artist" / "Song2.mp3").write_bytes(b"other" * 1000)
    r3 = mgr.scan_once(analyze_fn=fake_analyze, rebuild=False)
    assert r3["analyzed"] == 1 and calls == ["Song.mp3", "Song2.mp3"]


def test_download_selected_only_chosen(tmp_path, monkeypatch):
    dbp = tmp_path / "sel.db"
    music = tmp_path / "music"
    music.mkdir()
    monkeypatch.setattr(paths_mod, "app_dir", lambda: tmp_path)
    mgr = autolib.AutoLibrary(db_path=dbp, music_root=music,
                              autolib_dir=tmp_path / "D_Auto",
                              home_mode=True)
    calls = []

    def fake_dl(cand, root, home_mode=True, session=None, **kw):
        calls.append(cand["title"])
        rel = f"music/_auto/test/{cand['title']}.mp3"
        p = tmp_path / "D_Auto" / "test" / f"{cand['title']}.mp3"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"x" * 100)
        meta = {"source": cand["source"], "source_id": cand["source_id"],
                "source_url": cand["source_url"], "title": cand["title"],
                "artist": cand["artist"], "license_url": cand["license_url"],
                "downloaded_at": "2026-12-19T00:00:00"}
        return {"ok": True, "path": str(p), "rel": rel,
                "sha256": hashlib.sha256(cand["title"].encode()).hexdigest(),
                "size": 100, "meta": meta}

    monkeypatch.setattr(autolib, "download_candidate", fake_dl)
    mgr.scan_once = lambda **kw: {"analyzed": 1, "failed": 0, "skipped": 0,
                                  "index_error": None}
    c1 = {"source": "jamendo", "source_id": "1", "title": "chosen",
          "artist": "A", "ext": ".mp3", "source_url": "u1",
          "license_url": "https://creativecommons.org/licenses/by/4.0/"}
    c2 = {"source": "jamendo", "source_id": "2", "title": "unlicensed",
          "artist": "B", "ext": ".mp3", "source_url": "u2",
          "license_url": "https://example.com/unknown"}
    c3 = {"source": "jamendo", "source_id": "3", "title": "not selected",
          "artist": "C", "ext": ".mp3", "source_url": "u3",
          "license_url": "https://creativecommons.org/licenses/by/4.0/"}
    res = mgr.download_selected([c1, c2], rebuild=False)
    assert res["downloaded"] == 1 and res["skipped"] == 1
    assert calls == ["chosen"]  # c3 не выбран — не скачивался
    assert any("лицензия" in e for e in res["errors"])
    conn = dbmod.connect(dbp)
    rows = [dict(r) for r in conn.execute("SELECT * FROM track_origin")]
    conn.close()
    assert len(rows) == 1 and rows[0]["source_id"] == "1"
    assert rows[0]["commercial_ok"] == 1 and "CC BY 4.0" in rows[0]["license"]
    # повторное скачивание того же source_id пропускается как дубль
    res2 = mgr.download_selected([c1], rebuild=False)
    assert res2["downloaded"] == 0 and res2["skipped"] == 1
    assert calls == ["chosen"]


def test_paths_keep_junction_relative(tmp_path, monkeypatch):
    if os.name != "nt":
        pytest.skip("junction только Windows")
    proj = tmp_path / "proj"
    (proj / "music").mkdir(parents=True)
    external = tmp_path / "D_Auto"
    external.mkdir()
    link = proj / "music" / "_auto"
    import subprocess

    r = subprocess.run(["cmd", "/c", "mklink", "/J", str(link), str(external)],
                       capture_output=True)
    if r.returncode != 0:
        pytest.skip("не удалось создать junction")
    try:
        f = link / "a.mp3"
        f.write_bytes(b"123")
        monkeypatch.setattr(paths_mod, "app_dir", lambda: proj)
        assert paths_mod.to_rel(f) == "music/_auto/a.mp3"
        assert paths_mod.to_abs("music/_auto/a.mp3") == proj / "music" / "_auto" / "a.mp3"
    finally:
        try:
            os.rmdir(link)
        except OSError:
            pass
