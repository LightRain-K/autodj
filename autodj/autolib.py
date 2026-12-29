"""Авто-библиотека: легальные источники → D:\\AutoDJMusic → анализ и индексы.

- Лицензии: home_mode=True разрешает любые CC/PD (включая NC/ND);
  home_mode=False (для мероприятий) — только коммерчески разрешённые
  (PD/CC0/CC-BY/CC-BY-SA; NC и ND исключаются).
- Источники: Jamendo API v3 (нужен бесплатный client_id, язык ru) и
  Internet Archive (открытый API, только явно указанные CC/PD лицензии).
- Файлы качаются в `autolib_dir` (по умолчанию D:\\AutoDJMusic), который
  подключается junction'ом `music/_auto`, поэтому существующий сканер,
  приложение и относительные пути `music/_auto/...` работают без изменений.
- Watcher в фоне подхватывает любые новые аудиофайлы в `music/`, разбирает
  их (BPM/ключ/энергия/секции) и обновляет `data/library_index.json`.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import sqlite3
import subprocess
import sys
import threading
import time
from pathlib import Path
from urllib.parse import quote

from . import db as dbmod
from .paths import app_dir, to_rel

DEFAULT_AUTOLIB_DIR = "D:/AutoDJMusic"
AUTO_LINK_NAME = "_auto"
AUTO_REL_PREFIX = "music/_auto"

README_LICENSE_NOTE = (
    "Авто-библиотека скачивает только треки с явной лицензией Creative "
    "Commons / Public Domain. Атрибуция хранится в library.db (track_origin) "
    "и в sidecar .json рядом с файлом.")


class AutoLibError(RuntimeError):
    pass


# --- лицензии ---------------------------------------------------------------

def license_info(url: str | None) -> dict:
    """Разбор URL лицензии Creative Commons / Public Domain."""
    s = str(url or "").strip()
    low = s.lower()
    if not s:
        return {"known": False, "label": "лицензия не указана",
                "commercial_ok": False, "derivatives_ok": False,
                "home_ok": False}
    if "publicdomain/zero" in low or low.rstrip("/").endswith("/cc0") \
            or "creativecommons.org/publicdomain/zero" in low:
        return {"known": True, "label": "CC0 1.0 (Public Domain)",
                "commercial_ok": True, "derivatives_ok": True,
                "home_ok": True}
    if "publicdomain" in low:
        return {"known": True, "label": "Public Domain",
                "commercial_ok": True, "derivatives_ok": True,
                "home_ok": True}
    m = re.search(r"creativecommons\.org/licenses/([a-z\-]+)/([0-9.]+)", low)
    if m:
        kind, ver = m.group(1), m.group(2)
        parts = kind.split("-")
        nc = "nc" in parts
        nd = "nd" in parts
        sa = "sa" in parts
        label = "CC " + kind.upper().replace("-", " ").replace("SA", "SA") + f" {ver}"
        if nc:
            label += " (некоммерческая)"
        if nd:
            label += " (без производных)"
        elif sa:
            label += " (ShareAlike)"
        return {"known": True, "label": label,
                "commercial_ok": (not nc and not nd),
                "derivatives_ok": not nd, "home_ok": True}
    return {"known": False, "label": f"неизвестная лицензия: {s[:60]}",
            "commercial_ok": False, "derivatives_ok": False, "home_ok": False}


def license_allowed(url: str | None, home_mode: bool) -> bool:
    info = license_info(url)
    if not info["known"]:
        return False
    return bool(info["home_ok"] if home_mode else info["commercial_ok"])


# --- вспомогательное --------------------------------------------------------

def _safe_part(s: str, maxlen: int = 70) -> str:
    s = re.sub(r'[<>:"/\\|?*\x00-\x1f]+', " ", str(s or ""))
    s = re.sub(r"\s+", " ", s).strip(" .-_")
    if not s:
        s = "track"
    return s[:maxlen].strip() or "track"


def _norm_ext(ext: str, name: str = "") -> str:
    e = str(ext or "").strip().lower()
    if not e:
        e = Path(str(name)).suffix.lower()
    if not e.startswith("."):
        e = "." + e
    if e not in (".mp3", ".flac", ".ogg", ".wav", ".m4a", ".opus"):
        e = ".mp3"
    return e


def _creator_str(v) -> str:
    if isinstance(v, (list, tuple)):
        return ", ".join(str(x) for x in v if x)
    return str(v or "").strip()


def _size_int(v) -> int:
    try:
        return int(float(v))
    except (TypeError, ValueError):
        return 0


def _looks_spoken(meta: dict) -> bool:
    subj = meta.get("subject")
    coll = meta.get("collection")
    text = " ".join(
        [str(meta.get("title") or ""), _creator_str(meta.get("creator")),
         _creator_str(meta.get("description"))]
        + ([str(x) for x in subj] if isinstance(subj, (list, tuple)) else [str(subj or "")])
        + ([str(x) for x in coll] if isinstance(coll, (list, tuple)) else [str(coll or "")])
    ).lower()
    bad = ("audiobook", "librivox", "spoken word", "podcast", "language course",
           "аудиокниг", "лекци", "радиопостанов", "аудиоспектак",
           "interview", "интервью", "sermon", "lecture", "speech",
           "conference", "доклад", "радиопередач")
    if any(w in text for w in bad):
        return True
    # рассказы/главы одного чтеца
    if re.search(r"глава\s+\d+|chapter\s+\d+", text):
        return True
    return False


# --- провайдеры -------------------------------------------------------------

class InternetArchiveSource:
    name = "internet_archive"
    label = "Internet Archive (CC/PD, русская музыка)"
    BASE = "https://archive.org"

    def search(self, query: str = "", limit: int = 20,
               home_mode: bool = True, session=None,
               progress=None) -> list[dict]:
        import requests

        sess = session or requests.Session()
        q = ('mediatype:audio AND '
             '(subject:music OR subject:rock OR subject:pop OR subject:disco OR '
             'subject:folk OR subject:electronic OR subject:jazz OR '
             'subject:songs OR subject:песни OR subject:"русская музыка" OR '
             'subject:"russian music" OR collection:audio_music OR '
             'collection:opensource_audio) AND '
             '(language:rus OR language:russian OR subject:russian OR '
             'subject:русск* OR title:russian OR title:русск* OR '
             'creator:russian OR creator:русск* OR description:russian OR '
             'description:русск*) AND '
             '(licenseurl:*creativecommons.org* OR licenseurl:*publicdomain*) '
             'AND NOT collection:librivoxaudio AND NOT subject:audiobook AND '
             'NOT subject:podcast AND NOT subject:"spoken word"')
        if query and str(query).strip():
            term = str(query).strip().replace('"', "'")
            q = f"{q} AND ({term})"
        out: list[dict] = []
        seen_ids = set()
        page = 1
        while len(out) < limit and page <= 3:
            try:
                r = sess.get(self.BASE + "/advancedsearch.php", params={
                    "q": q,
                    "fl[]": ["identifier", "title", "creator", "licenseurl",
                             "downloads"],
                    "rows": max(20, min(100, int(limit) * 2)),
                    "page": page, "output": "json",
                    "sort[]": "downloads desc",
                }, timeout=30)
                r.raise_for_status()
                docs = (r.json().get("response") or {}).get("docs") or []
            except Exception as e:  # noqa: BLE001
                raise AutoLibError(f"Internet Archive недоступен: {e}") from e
            if not docs:
                break
            for doc in docs:
                if len(out) >= limit:
                    break
                ident = str(doc.get("identifier") or "")
                if not ident or ident in seen_ids:
                    continue
                seen_ids.add(ident)
                doc_lic = _creator_str(doc.get("licenseurl"))
                if not license_allowed(doc_lic, home_mode):
                    continue
                try:
                    mr = sess.get(f"{self.BASE}/metadata/{ident}", timeout=30)
                    mr.raise_for_status()
                    meta_all = mr.json()
                except Exception:  # noqa: BLE001
                    continue
                meta = meta_all.get("metadata") or {}
                if _looks_spoken(meta):
                    continue
                lic_url = _creator_str(meta.get("licenseurl")) or doc_lic
                if not license_allowed(lic_url, home_mode):
                    continue
                files = meta_all.get("files") or []
                audio = []
                stems = set()
                for f in files:
                    name = str(f.get("name") or "")
                    low = name.lower()
                    if not low.endswith((".mp3", ".ogg", ".flac", ".wav")):
                        continue
                    if "sample" in low or "preview" in low:
                        continue
                    if low.endswith("_64kb.mp3"):
                        continue
                    size = _size_int(f.get("size"))
                    if size and (size < 250_000 or size > 80_000_000):
                        continue
                    # длительность IA: секунды или MM:SS — отсекаем короткие
                    # джинглы/речь и длинные лекции/миксы
                    length = f.get("length")
                    secs = 0.0
                    if isinstance(length, (int, float)):
                        secs = float(length)
                    elif isinstance(length, str) and length.strip():
                        try:
                            parts = length.strip().split(":")
                            secs = float(parts[-1])
                            if len(parts) >= 2:
                                secs += 60.0 * float(parts[-2])
                            if len(parts) >= 3:
                                secs += 3600.0 * float(parts[-3])
                        except (TypeError, ValueError):
                            secs = 0.0
                    if secs and (secs < 45.0 or secs > 900.0):
                        continue
                    fmt = str(f.get("format") or "")
                    score = {"VBR MP3": 0, "MP3": 1, "Flac": 2,
                             "Ogg Vorbis": 3}.get(fmt, 4)
                    stem = Path(name).stem.lower()
                    audio.append((score, name, size, stem))
                audio.sort(key=lambda x: (x[0], x[2] if x[2] else 10**12))
                artist = _creator_str(meta.get("creator")) or "Unknown"
                item_title = str(meta.get("title") or ident)
                for score, name, size, stem in audio:
                    if len(out) >= limit:
                        break
                    if stem in stems:
                        continue
                    stems.add(stem)
                    ext = _norm_ext("", name)
                    if len(stems) == 1 and len(audio) == 1:
                        title = item_title
                    else:
                        title = Path(name).stem.replace("_", " ")
                        if title.lower().startswith(ident.lower()):
                            title = title[len(ident):].strip(" -_") or item_title
                    out.append({
                        "source": self.name,
                        "source_id": f"{ident}:{name}",
                        "title": title,
                        "artist": artist,
                        "download_url": (f"{self.BASE}/download/{quote(ident)}/"
                                         f"{quote(name)}"),
                        "source_url": f"{self.BASE}/details/{ident}",
                        "license_url": lic_url,
                        "license": license_info(lic_url)["label"],
                        "ext": ext,
                        "tags": [],
                        "quality": _size_int(doc.get("downloads")),
                    })
                    if len({s for _, _, _, s in audio[:2]}) and len(stems) >= 2:
                        break
                if progress:
                    progress(f"IA: просмотрено {len(seen_ids)} items, "
                             f"найдено {len(out)} треков")
            page += 1
        return out[:limit]


class JamendoSource:
    name = "jamendo"
    label = "Jamendo (CC, русскоязычные треки)"
    BASE = "https://api.jamendo.com/v3.0/tracks/"

    def __init__(self, client_id: str):
        self.client_id = str(client_id or "").strip()

    def search(self, query: str = "", limit: int = 20,
               home_mode: bool = True, session=None,
               progress=None) -> list[dict]:
        import requests

        if not self.client_id:
            raise AutoLibError(
                "Для Jamendo нужен бесплатный client_id: зарегистрируй "
                "приложение на devportal.jamendo.com и впиши ключ в Настройках")
        sess = session or requests.Session()
        out: list[dict] = []
        seen = set()
        offset = 0
        while len(out) < limit and offset < 1000:
            params = {
                "client_id": self.client_id, "format": "json",
                "limit": str(min(200, max(50, int(limit) * 2))),
                "offset": str(offset),
                "lang": "ru",
                "audioformat": "mp32", "audiodlformat": "mp32",
                "include": "musicinfo+licenses",
                "order": "popularity_total",
            }
            if query and str(query).strip():
                params["search"] = str(query).strip()
            try:
                r = sess.get(self.BASE, params=params, timeout=30)
                r.raise_for_status()
                data = r.json()
            except Exception as e:  # noqa: BLE001
                raise AutoLibError(f"Jamendo недоступен: {e}") from e
            headers = data.get("headers") or {}
            results = data.get("results") or []
            if str(headers.get("status") or "").lower() == "failed":
                raise AutoLibError(
                    "Jamendo: " + str(headers.get("error_message") or
                                      "ошибка API (проверь client_id)"))
            if not results:
                break
            for t in results:
                if len(out) >= limit:
                    break
                if not t.get("audiodownload_allowed"):
                    continue
                dl = str(t.get("audiodownload") or "").strip()
                if not dl:
                    continue
                lic = str(t.get("license_ccurl") or "")
                if not license_allowed(lic, home_mode):
                    continue
                try:
                    dur = float(t.get("duration") or 0)
                except (TypeError, ValueError):
                    dur = 0.0
                if dur and dur < 45.0:
                    continue
                tid = str(t.get("id") or "")
                if not tid or tid in seen:
                    continue
                seen.add(tid)
                mi = t.get("musicinfo") or {}
                tags = []
                mt = mi.get("tags") if isinstance(mi, dict) else {}
                if isinstance(mt, dict):
                    for vals in mt.values():
                        if isinstance(vals, list):
                            tags.extend(str(v) for v in vals)
                out.append({
                    "source": self.name,
                    "source_id": tid,
                    "title": str(t.get("name") or "track"),
                    "artist": str(t.get("artist_name") or "Unknown"),
                    "download_url": dl,
                    "source_url": str(t.get("shareurl") or
                                      "https://www.jamendo.com/track/" + tid),
                    "license_url": lic,
                    "license": license_info(lic)["label"],
                    "ext": ".mp3",
                    "tags": tags[:12],
                    "duration": dur,
                    "quality": int(float(t.get("stats", {}).get(
                        "rate_downloads_total", 0) or 0))
                    if isinstance(t.get("stats"), dict) else 0,
                })
            offset += len(results)
            if len(results) < int(params["limit"]):
                break
            if progress:
                progress(f"Jamendo: найдено {len(out)} подходящих треков")
        return out[:limit]


# --- загрузка ---------------------------------------------------------------

def download_candidate(cand: dict, autolib_dir: Path | str,
                       home_mode: bool = True, session=None,
                       timeout: float = 90.0, stop_event=None) -> dict:
    """Скачивает кандидата в autolib_dir/<source>/<artist>/<title>.<ext>."""
    import requests

    lic_url = cand.get("license_url")
    if not license_allowed(lic_url, home_mode):
        return {"ok": False, "error": "лицензия не допускает скачивание в "
                                      "выбранном режиме"}
    root = Path(autolib_dir)
    source = _safe_part(cand.get("source") or "web", 24)
    artist = _safe_part(cand.get("artist") or "Unknown", 60)
    title = _safe_part(cand.get("title") or "track", 80)
    ext = _norm_ext(cand.get("ext") or "", cand.get("title") or "")
    folder = root / source / artist
    try:
        folder.mkdir(parents=True, exist_ok=True)
    except Exception as e:  # noqa: BLE001
        return {"ok": False, "error": f"не удалось создать папку {folder}: {e}"}
    fname = f"{title}{ext}"
    dest = folder / fname
    if dest.exists():
        sid = _safe_part(cand.get("source_id") or "dup", 24)
        dest = folder / f"{title} [{sid}]{ext}"
    base = dest.with_suffix("")
    n = 1
    while dest.exists():
        dest = Path(str(base) + f" ({n})" + ext)
        n += 1
    part = dest.with_name(dest.name + ".part")
    sess = session or requests.Session()
    url = str(cand.get("download_url") or "")
    try:
        r = sess.get(url, stream=True, timeout=timeout, headers={
            "User-Agent": "AutoDJ/1.0 (local music library)"})
        try:
            if getattr(r, "status_code", 200) != 200:
                return {"ok": False, "error": f"HTTP {r.status_code}"}
            h = hashlib.sha256()
            size = 0
            with open(part, "wb") as f:
                for chunk in r.iter_content(65536):
                    if stop_event is not None and stop_event.is_set():
                        raise RuntimeError("скачивание отменено")
                    if chunk:
                        f.write(chunk)
                        h.update(chunk)
                        size += len(chunk)
        finally:
            try:
                r.close()
            except Exception:  # noqa: BLE001
                pass
        if size < 50_000:
            try:
                part.unlink()
            except OSError:
                pass
            return {"ok": False, "error": f"файл слишком маленький ({size} Б)"}
        os.replace(part, dest)
    except Exception as e:  # noqa: BLE001
        try:
            part.unlink(missing_ok=True)
        except OSError:
            pass
        return {"ok": False, "error": str(e)}
    sha = h.hexdigest()
    info = license_info(lic_url)
    meta = {
        "source": cand.get("source"), "source_id": cand.get("source_id"),
        "source_url": cand.get("source_url"), "title": cand.get("title"),
        "artist": cand.get("artist"), "license": info["label"],
        "license_url": lic_url, "commercial_ok": info["commercial_ok"],
        "downloaded_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "sha256": sha, "tags": cand.get("tags") or [],
        "download_url": url,
    }
    try:
        from .atomic_io import atomic_write_text

        atomic_write_text(dest.with_name(dest.name + ".json"),
                          json.dumps(meta, ensure_ascii=False, indent=1))
    except Exception:  # noqa: BLE001
        pass
    rel = f"{AUTO_REL_PREFIX}/{source}/{artist}/{dest.name}"
    return {"ok": True, "path": str(dest), "rel": rel, "sha256": sha,
            "size": size, "meta": meta}


# --- менеджер: хранилище, импорт, watcher -----------------------------------

class AutoLibrary:
    def __init__(self, db_path: str | Path = "library.db",
                 music_root: str | Path | None = None,
                 autolib_dir: str | Path | None = None,
                 home_mode: bool = True, jamendo_client_id: str = "",
                 update_embeddings: bool = False):
        self.db_path = str(db_path)
        self.root = app_dir()
        self.music_root = (Path(music_root) if music_root
                           else self.root / "music")
        self.autolib_dir = Path(str(autolib_dir or DEFAULT_AUTOLIB_DIR))
        self.home_mode = bool(home_mode)
        self.jamendo_client_id = str(jamendo_client_id or "")
        self.update_embeddings = bool(update_embeddings)
        self.link = self.music_root / AUTO_LINK_NAME

    # -- хранилище на D: через junction music/_auto
    def ensure_storage(self) -> Path:
        self.autolib_dir.mkdir(parents=True, exist_ok=True)
        self.music_root.mkdir(parents=True, exist_ok=True)
        if self.link.exists():
            try:
                target = Path(os.path.realpath(str(self.link)))
                wanted = Path(os.path.realpath(str(self.autolib_dir)))
                if os.path.normcase(str(target)) != os.path.normcase(str(wanted)):
                    # уже есть обычная папка music/_auto (например, музыка
                    # лежит на junction-диске) — не ломаемся, если выбранная
                    # в настройках папка пуста/не создана: используем её
                    try:
                        is_real_dir = (self.link.is_dir()
                                       and not os.path.islink(str(self.link)))
                        cfg_empty = (not self.autolib_dir.exists()
                                     or not any(self.autolib_dir.iterdir()))
                    except OSError:
                        is_real_dir = cfg_empty = False
                    if is_real_dir and cfg_empty:
                        self.autolib_dir = Path(target)
                        return self.link
                    raise AutoLibError(
                        f"{self.link} уже указывает на {target}, а в настройках "
                        f"выбран {self.autolib_dir}")
            except AutoLibError:
                raise
            except Exception:  # noqa: BLE001
                pass
            return self.link
        if os.name == "nt":
            r = subprocess.run(
                ["cmd", "/c", "mklink", "/J", str(self.link),
                 str(self.autolib_dir)],
                capture_output=True)
            if r.returncode != 0 or not self.link.exists():
                msg = (r.stderr or r.stdout or b"").decode(
                    "mbcs" if os.name == "nt" else "utf-8", errors="replace")
                raise AutoLibError(
                    "не удалось создать junction music/_auto → "
                    f"{self.autolib_dir}: {msg.strip()}")
        else:
            os.symlink(str(self.autolib_dir), str(self.link),
                       target_is_directory=True)
        return self.link

    def _connect(self) -> sqlite3.Connection:
        return dbmod.connect(self.db_path)

    @staticmethod
    def _record_origin(conn: sqlite3.Connection, res: dict) -> None:
        meta = res.get("meta") or {}
        info = license_info(meta.get("license_url"))
        attribution = (f"{meta.get('artist') or 'Unknown'} — "
                       f"{meta.get('title') or 'track'} ({info['label']}, "
                       f"{meta.get('source_url') or ''})")
        conn.execute(
            "INSERT OR REPLACE INTO track_origin (track_path, source, "
            "source_id, source_url, title, artist, license, license_url, "
            "commercial_ok, attribution, downloaded_at, sha256, meta_json) "
            "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (to_rel(res["rel"]), meta.get("source"), str(meta.get("source_id")),
             meta.get("source_url"), meta.get("title"), meta.get("artist"),
             info["label"], meta.get("license_url"),
             int(bool(info["commercial_ok"])), attribution,
             meta.get("downloaded_at"), res.get("sha256"),
             json.dumps(meta, ensure_ascii=False)))
        conn.commit()

    def rebuild_index(self) -> str | None:
        """Пересобрать data/library_index.json после новых треков."""
        script = self.root / "tools" / "build_library_index.py"
        if not script.exists():
            return "нет tools/build_library_index.py"
        try:
            env = dict(os.environ)
            env.setdefault("AUTODJ_DB_PATH", str(Path(self.db_path).resolve()))
            env.setdefault("AUTODJ_DATA_DIR", str((self.root / "data").resolve()))
            r = subprocess.run([sys.executable, str(script)],
                               cwd=str(self.root), capture_output=True,
                               text=True, timeout=600, env=env)
            if r.returncode != 0:
                return (r.stderr or r.stdout or "ошибка").strip()[-400:]
            return None
        except Exception as e:  # noqa: BLE001
            return str(e)

    def scan_once(self, progress=None, analyze_fn=None, stop_event=None,
                  rebuild: bool = True, limit: int | None = None) -> dict:
        """Находит новые/изменённые аудиофайлы в music/ и разбирает их."""
        from . import ANALYZER_VERSION
        from .audio import is_audio

        if analyze_fn is None:
            from .analyze import analyze_file as analyze_fn
        self.music_root.mkdir(parents=True, exist_ok=True)
        files = []
        for p in self.music_root.rglob("*"):
            try:
                if p.is_file() and is_audio(p):
                    files.append(p)
            except OSError:
                continue
        files.sort()
        conn = self._connect()
        analyzed = failed = skipped = 0
        last_ok = []
        try:
            for p in files:
                if stop_event is not None and stop_event.is_set():
                    break
                if limit is not None and analyzed >= int(limit):
                    break
                try:
                    st = p.stat()
                except OSError:
                    continue
                if st.st_size < 4096:
                    continue
                rel = to_rel(p)
                row = conn.execute(
                    "SELECT analyzer_version, mtime, error FROM tracks "
                    "WHERE path = ?", (rel,)).fetchone()
                if row is not None:
                    same_m = abs(float(row["mtime"] or 0) - st.st_mtime) < 1.0
                    if same_m and str(row["analyzer_version"] or "") == ANALYZER_VERSION:
                        skipped += 1
                        continue
                    if same_m and row["error"]:
                        skipped += 1
                        continue
                try:
                    rec = analyze_fn(p)
                    if not isinstance(rec, dict):
                        raise ValueError("analyze_fn вернул не dict")
                    rec["path"] = rel
                    rec.setdefault("size", int(st.st_size))
                    rec.setdefault("mtime", float(st.st_mtime))
                    dbmod.upsert(conn, rec)
                    analyzed += 1
                    if rec.get("error") is None:
                        last_ok.append(rel)
                    if progress:
                        progress(
                            f"авто-анализ: {p.name} — "
                            f"{rec.get('bpm') or 0:.0f} BPM "
                            f"{rec.get('camelot') or '?'}")
                except Exception as e:  # noqa: BLE001
                    failed += 1
                    try:
                        dbmod.upsert(conn, {
                            "path": rel, "size": int(st.st_size),
                            "mtime": float(st.st_mtime), "error": str(e)[:300],
                            "analyzer_version": ANALYZER_VERSION})
                    except Exception:  # noqa: BLE001
                        pass
                    if progress:
                        progress(f"авто-анализ: ошибка {p.name}: {e}")
        finally:
            conn.close()
        index_err = None
        emb_err = None
        emb_update = None
        if analyzed and (rebuild or self.update_embeddings):
            try:
                from .atomic_io import index_lock

                lock = index_lock(self.root / "data", timeout=180.0)
            except Exception:  # noqa: BLE001
                from contextlib import nullcontext

                lock = nullcontext()
            with lock:
                if rebuild:
                    if progress:
                        progress("обновляю индекс библиотеки…")
                    index_err = self.rebuild_index()
                if self.update_embeddings and last_ok:
                    if progress:
                        progress("считаю CLAP/bge эмбеддинги новых треков…")
                    try:
                        from . import embed_update

                        emb_update = embed_update.update_from_db(
                            self.db_path, last_ok)
                    except Exception as e:  # noqa: BLE001
                        emb_err = str(e)
                        emb_update = None
        return {"analyzed": analyzed, "failed": failed, "skipped": skipped,
                "new_paths": last_ok, "index_error": index_err,
                "emb_update": emb_update, "embed_error": emb_err}

    def _provider(self, source: str):
        src = str(source or "internet_archive").lower()
        if src in ("ia", "archive", "internet_archive"):
            return InternetArchiveSource()
        if src == "jamendo":
            return JamendoSource(self.jamendo_client_id)
        raise AutoLibError(f"неизвестный источник: {source}")

    def search(self, source: str, query: str = "", limit: int = 20,
               progress=None, session=None) -> list[dict]:
        """Только поиск кандидатов (без скачивания) для выбора в UI."""
        provider = self._provider(source)
        if progress:
            progress(f"поиск: {provider.label} · лицензии: "
                     + ("для дома (все CC/PD)" if self.home_mode
                        else "только для мероприятий (без NC/ND)"))
        try:
            return provider.search(query, limit=max(1, int(limit)),
                                   home_mode=self.home_mode, session=session,
                                   progress=progress)
        except AutoLibError:
            raise
        except Exception as e:  # noqa: BLE001
            raise AutoLibError(str(e)) from e

    def download_selected(self, candidates: list[dict],
                          progress=None, stop_event=None,
                          rebuild: bool = True, session=None) -> dict:
        """Скачивает только выбранные пользователем кандидаты и анализирует."""
        import requests

        candidates = [c for c in (candidates or []) if isinstance(c, dict)]
        self.ensure_storage()
        sess = session or requests.Session()
        if progress:
            progress(f"скачиваю выбранное: {len(candidates)} шт. · лицензии: "
                     + ("для дома (все CC/PD)" if self.home_mode
                        else "только для мероприятий (без NC/ND)"))
        conn = self._connect()
        downloaded = skipped = 0
        errors: list[str] = []
        seen_rel: set[str] = set()
        try:
            for i, cand in enumerate(candidates, 1):
                if stop_event is not None and stop_event.is_set():
                    break
                src_name = str(cand.get("source") or "web")
                sid = str(cand.get("source_id") or "")
                if not license_allowed(cand.get("license_url"), self.home_mode):
                    skipped += 1
                    errors.append(f"{cand.get('title')}: лицензия не подходит "
                                  "для выбранного режима")
                    continue
                dup = conn.execute(
                    "SELECT 1 FROM track_origin WHERE source = ? AND "
                    "source_id = ?", (src_name, sid)).fetchone() if sid else None
                if dup:
                    skipped += 1
                    continue
                if progress:
                    progress(f"скачиваю {i}/{len(candidates)}: "
                             f"{cand.get('artist')} — {cand.get('title')}")
                res = download_candidate(cand, self.autolib_dir,
                                         home_mode=self.home_mode, session=sess,
                                         stop_event=stop_event)
                if not res.get("ok"):
                    errors.append(f"{cand.get('title')}: {res.get('error')}")
                    continue
                rel = res["rel"]
                if rel in seen_rel:
                    skipped += 1
                    try:
                        Path(res["path"]).unlink(missing_ok=True)
                    except OSError:
                        pass
                    continue
                dup_sha = conn.execute(
                    "SELECT track_path FROM track_origin WHERE sha256 = ?",
                    (res["sha256"],)).fetchone()
                if dup_sha:
                    skipped += 1
                    try:
                        Path(res["path"]).unlink(missing_ok=True)
                    except OSError:
                        pass
                    continue
                seen_rel.add(rel)
                self._record_origin(conn, res)
                downloaded += 1
                if progress:
                    progress(f"скачано {downloaded}: {Path(res['path']).name}")
        finally:
            conn.close()
        scan = {"analyzed": 0, "failed": 0, "skipped": 0, "index_error": None}
        if downloaded:
            if progress:
                progress("анализирую новые треки…")
            scan = self.scan_once(progress=progress, stop_event=stop_event,
                                  rebuild=rebuild)
        return {"ok": True, "found": len(candidates),
                "downloaded": downloaded, "skipped": skipped,
                "errors": errors[:10], "analyzed": scan.get("analyzed", 0),
                "failed": scan.get("failed", 0),
                "scan_skipped": scan.get("skipped", 0),
                "index_error": scan.get("index_error")}

    def fetch_and_import(self, source: str, query: str = "", limit: int = 20,
                         progress=None, stop_event=None,
                         rebuild: bool = True) -> dict:
        """CLI-совместимость: поиск → сразу скачать до limit → анализ."""
        import requests

        sess = requests.Session()
        cands = self.search(source, query, limit=max(1, int(limit)),
                            progress=progress, session=sess)
        if progress:
            progress(f"найдено кандидатов: {len(cands)} — качаю…")
        res = self.download_selected(cands[:int(limit)], progress=progress,
                                     stop_event=stop_event, rebuild=rebuild,
                                     session=sess)
        res["found"] = len(cands)
        return res


def watch_library(manager_factory, stop_event: threading.Event,
                  progress=None, interval: float = 25.0) -> None:
    """Фоновый watcher: периодически подхватывает новые файлы в music/."""
    while not stop_event.is_set():
        try:
            mgr = manager_factory()
            res = mgr.scan_once(progress=progress, stop_event=stop_event,
                                rebuild=True)
            if res.get("analyzed") and progress:
                progress(f"авто-библиотека: обработано новых треков "
                         f"{res['analyzed']}")
            if res.get("index_error") and progress:
                progress(f"авто-библиотека: индекс не обновлён — "
                         f"{str(res['index_error'])[:200]}")
        except Exception as e:  # noqa: BLE001
            if progress:
                progress(f"авто-библиотека: {e}")
        stop_event.wait(max(2.0, float(interval)))


def list_origins(db_path: str | Path = "library.db") -> list[dict]:
    try:
        conn = dbmod.connect(str(db_path))
        rows = [dict(r) for r in conn.execute(
            "SELECT * FROM track_origin ORDER BY downloaded_at DESC")]
        conn.close()
        return rows
    except Exception:  # noqa: BLE001
        return []
