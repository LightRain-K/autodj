"""SQLite-хранилище результатов анализа."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS tracks (
    id                INTEGER PRIMARY KEY,
    path              TEXT UNIQUE NOT NULL,
    size              INTEGER,
    mtime             REAL,
    duration          REAL,
    bpm               REAL,
    bpm_conf          REAL,
    grid_offset       REAL,
    grid_stability_ms REAL,
    fit               REAL,
    line_ratio        REAL,
    grid_constant     INTEGER,
    grid_ok           INTEGER,
    time_signature    INTEGER,
    n_bars            INTEGER,
    key_root          INTEGER,
    key_mode          TEXT,
    key_name          TEXT,
    camelot           TEXT,
    key_conf          REAL,
    energy_mean       REAL,
    energy_peak       REAL,
    mix_in            REAL,
    drop_at           REAL,
    mix_out           REAL,
    intro_end         REAL,
    outro_start       REAL,
    sections_json     TEXT,
    analyzer_version  TEXT,
    analyzed_at       TEXT,
    error             TEXT,
    kind              TEXT
);
CREATE INDEX IF NOT EXISTS idx_tracks_bpm     ON tracks(bpm);
CREATE INDEX IF NOT EXISTS idx_tracks_camelot ON tracks(camelot);
CREATE INDEX IF NOT EXISTS idx_tracks_mtime   ON tracks(mtime);
CREATE TABLE IF NOT EXISTS light_cues (
    id        INTEGER PRIMARY KEY,
    track_id  INTEGER NOT NULL,
    t         REAL NOT NULL,
    preset    TEXT NOT NULL,
    label     TEXT,
    UNIQUE(track_id, t)
);
CREATE TABLE IF NOT EXISTS feedback (
    id       INTEGER PRIMARY KEY,
    ts       TEXT,
    pair_id  TEXT,
    track_a  TEXT,
    track_b  TEXT,
    style    TEXT,
    vote     INTEGER,
    a_bpm    REAL,
    b_bpm    REAL,
    a_key    TEXT,
    b_key    TEXT,
    a_energy REAL,
    b_energy REAL,
    point    REAL,
    fade     REAL,
    context  TEXT,
    reasons  TEXT,
    note     TEXT
);
CREATE TABLE IF NOT EXISTS hot_cues (
    track_id INTEGER NOT NULL,
    slot     INTEGER NOT NULL,
    t        REAL NOT NULL,
    PRIMARY KEY (track_id, slot)
);
CREATE TABLE IF NOT EXISTS playlists (
    id      INTEGER PRIMARY KEY,
    name    TEXT UNIQUE NOT NULL,
    created TEXT
);
CREATE TABLE IF NOT EXISTS playlist_items (
    playlist_id INTEGER NOT NULL,
    track_id    INTEGER NOT NULL,
    pos         INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS wanted (
    id      INTEGER PRIMARY KEY,
    title   TEXT,
    artist  TEXT,
    url     TEXT,
    note    TEXT,
    created TEXT
);
CREATE TABLE IF NOT EXISTS history (
    id       INTEGER PRIMARY KEY,
    ts       TEXT,
    track_id INTEGER,
    path     TEXT,
    name     TEXT,
    deck     TEXT,
    bpm      REAL,
    camelot  TEXT
);
CREATE TABLE IF NOT EXISTS track_origin (
    track_path     TEXT PRIMARY KEY,
    source         TEXT,
    source_id      TEXT,
    source_url     TEXT,
    title          TEXT,
    artist         TEXT,
    license        TEXT,
    license_url    TEXT,
    commercial_ok  INTEGER,
    attribution    TEXT,
    downloaded_at  TEXT,
    sha256         TEXT,
    meta_json      TEXT
);
CREATE INDEX IF NOT EXISTS idx_origin_sha ON track_origin(sha256);
CREATE INDEX IF NOT EXISTS idx_origin_src ON track_origin(source, source_id);
CREATE TABLE IF NOT EXISTS track_lyrics (
    track_id     INTEGER PRIMARY KEY,
    lang         TEXT,
    source       TEXT,
    model        TEXT,
    confidence   REAL,
    lines_json   TEXT,
    plain        TEXT,
    summary_ru   TEXT,
    themes_json  TEXT,
    explicit     INTEGER DEFAULT 0,
    updated_at   TEXT
);
"""

COLUMNS = [
    "path", "size", "mtime", "duration", "bpm", "bpm_conf", "grid_offset",
    "grid_stability_ms", "fit", "line_ratio", "grid_constant", "grid_ok",
    "time_signature", "n_bars",
    "key_root", "key_mode", "key_name", "camelot", "key_conf",
    "energy_mean", "energy_peak", "mix_in", "drop_at", "mix_out", "intro_end",
    "outro_start", "sections_json", "analyzer_version", "analyzed_at", "error",
    "kind",
]


def _migrate(conn: sqlite3.Connection) -> None:
    cols = {r["name"] for r in conn.execute("PRAGMA table_info(tracks)")}
    for name, decl in (("fit", "REAL"), ("grid_ok", "INTEGER"), ("kind", "TEXT"),
                       ("line_ratio", "REAL")):
        if name not in cols:
            conn.execute(f"ALTER TABLE tracks ADD COLUMN {name} {decl}")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_tracks_kind ON tracks(kind)")

    fcols = {r["name"] for r in conn.execute("PRAGMA table_info(feedback)")}
    for name, decl in (("pair_id", "TEXT"), ("a_bpm", "REAL"), ("b_bpm", "REAL"),
                       ("a_key", "TEXT"), ("b_key", "TEXT"),
                       ("a_energy", "REAL"), ("b_energy", "REAL"),
                       ("point", "REAL"), ("fade", "REAL"), ("context", "TEXT"),
                       ("reasons", "TEXT"), ("clip", "TEXT")):
        if name not in fcols:
            conn.execute(f"ALTER TABLE feedback ADD COLUMN {name} {decl}")
    conn.commit()


def backup_if_due(path: str | Path, hours: float = 12) -> Path | None:
    """Копия базы рядом с собой, не чаще раза в `hours` часов.

    База — самое дорогое, что есть (анализ 648 треков). Флешка/сбой не должны
    её убивать: раньше она лежала только на D: и потерялась.
    """
    import time as _t

    src = Path(path)
    if not src.exists() or src.stat().st_size == 0:
        return None
    dest = src.with_suffix(src.suffix + ".bak")
    if dest.exists() and (_t.time() - dest.stat().st_mtime) < hours * 3600:
        return None
    try:
        s = sqlite3.connect(str(src))
        d = sqlite3.connect(str(dest))
        with d:
            s.backup(d)
        s.close()
        d.close()
        return dest
    except Exception:  # noqa: BLE001
        return None


def connect(path: str | Path) -> sqlite3.Connection:
    conn = sqlite3.connect(str(path), timeout=10.0)
    # WAL + таймаут ожидания: без них параллельные процессы (скан + приложение)
    # уже убивали базу (library.db.corrupt_20261216).
    try:
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA busy_timeout=10000")
        conn.execute("PRAGMA synchronous=NORMAL")
    except sqlite3.OperationalError:
        pass
    conn.row_factory = sqlite3.Row
    conn.executescript(SCHEMA)
    _migrate(conn)
    conn.commit()
    return conn


def upsert(conn: sqlite3.Connection, rec: dict) -> None:
    row = dict(rec)
    if row.get("path"):
        from .paths import to_rel

        row["path"] = to_rel(row["path"])
    if isinstance(row.get("sections_json"), (list, dict)):
        row["sections_json"] = json.dumps(row["sections_json"], ensure_ascii=False)
    values = []
    for c in COLUMNS:
        v = row.get(c)
        if isinstance(v, bool):
            v = int(v)
        values.append(v)

    placeholders = ", ".join("?" for _ in COLUMNS)
    updates = ", ".join(f"{c}=excluded.{c}" for c in COLUMNS if c != "path")
    conn.execute(
        f"INSERT INTO tracks ({', '.join(COLUMNS)}) VALUES ({placeholders}) "
        f"ON CONFLICT(path) DO UPDATE SET {updates}",
        values,
    )
    conn.commit()


def is_fresh(conn: sqlite3.Connection, path: str, mtime: float) -> bool:
    """Файл уже разбирали, он не менялся и разобран текущей версией анализатора.

    Ошибка тоже результат: пустой/битый файл бессмысленно пережёвывать при
    каждом скане. Перекачал файл — меняется mtime, и он разберётся заново.
    Подняли версию анализатора — база пересчитается без `--force`.
    """
    from . import ANALYZER_VERSION
    from .paths import to_rel

    key = to_rel(str(path or ""))
    cur = conn.execute(
        "SELECT mtime, analyzer_version FROM tracks WHERE path = ?", (key,)
    )
    r = cur.fetchone()
    if not r:
        return False
    if str(r["analyzer_version"] or "") != ANALYZER_VERSION:
        return False
    return abs((r["mtime"] or 0) - mtime) < 1.0


def cues_for(conn: sqlite3.Connection, track_id: int) -> list[dict]:
    rows = conn.execute(
        "SELECT id, t, preset, label FROM light_cues WHERE track_id = ? ORDER BY t",
        (int(track_id),),
    ).fetchall()
    return [dict(r) for r in rows]


def add_cue(conn: sqlite3.Connection, track_id: int, t: float,
            preset: str, label: str = "") -> None:
    # ON CONFLICT ... DO UPDATE (а не INSERT OR REPLACE) сохраняет id ключа:
    # иначе повторная запись в ту же секунду меняет id, и старый список
    # ключей / _last_cue может ссылаться на уже несуществующую строку.
    conn.execute(
        "INSERT INTO light_cues (track_id, t, preset, label) "
        "VALUES (?, ?, ?, ?) "
        "ON CONFLICT(track_id, t) DO UPDATE SET "
        "preset = excluded.preset, label = excluded.label",
        (int(track_id), round(float(t), 3), preset, label),
    )
    conn.commit()


def delete_cue(conn: sqlite3.Connection, cue_id: int) -> None:
    conn.execute("DELETE FROM light_cues WHERE id = ?", (int(cue_id),))
    conn.commit()


FEEDBACK_COLUMNS = [
    "ts", "pair_id", "track_a", "track_b", "style", "vote",
    "a_bpm", "b_bpm", "a_key", "b_key", "a_energy", "b_energy",
    "point", "fade", "context", "reasons", "note", "clip",
]


def add_feedback(conn: sqlite3.Connection, rec: dict) -> None:
    import time as _t

    rec = dict(rec)
    rec.setdefault("ts", _t.strftime("%Y-%m-%dT%H:%M:%S"))
    values = [rec.get(c) for c in FEEDBACK_COLUMNS]
    placeholders = ", ".join("?" for _ in FEEDBACK_COLUMNS)
    conn.execute(
        f"INSERT INTO feedback ({', '.join(FEEDBACK_COLUMNS)}) "
        f"VALUES ({placeholders})",
        values,
    )
    conn.commit()


def feedback_stats(conn: sqlite3.Connection) -> dict:
    total = conn.execute("SELECT COUNT(*) c FROM feedback").fetchone()["c"]
    good = conn.execute("SELECT COUNT(*) c FROM feedback WHERE vote = 1").fetchone()["c"]
    by_style = {r["style"]: [r["c"], r["g"]] for r in conn.execute(
        "SELECT style, COUNT(*) c, SUM(vote) g FROM feedback GROUP BY style"
    )}
    return {"total": total, "good": good, "by_style": by_style}


def hot_cues_for(conn: sqlite3.Connection, track_id: int) -> dict[int, float]:
    return {
        int(r["slot"]): float(r["t"])
        for r in conn.execute(
            "SELECT slot, t FROM hot_cues WHERE track_id = ? ORDER BY slot",
            (int(track_id),),
        )
    }


def set_hot_cue(conn: sqlite3.Connection, track_id: int, slot: int, t: float) -> None:
    conn.execute(
        "INSERT OR REPLACE INTO hot_cues (track_id, slot, t) VALUES (?, ?, ?)",
        (int(track_id), int(slot), round(float(t), 3)),
    )
    conn.commit()


def clear_hot_cue(conn: sqlite3.Connection, track_id: int, slot: int) -> None:
    conn.execute(
        "DELETE FROM hot_cues WHERE track_id = ? AND slot = ?",
        (int(track_id), int(slot)),
    )
    conn.commit()


def save_playlist(conn: sqlite3.Connection, name: str, track_ids: list[int]) -> None:
    import time as _t

    cur = conn.execute(
        "INSERT INTO playlists (name, created) VALUES (?, ?) "
        "ON CONFLICT(name) DO UPDATE SET created = excluded.created",
        (name, _t.strftime("%Y-%m-%dT%H:%M:%S")),
    )
    pid = cur.lastrowid
    if pid is None:
        pid = conn.execute("SELECT id FROM playlists WHERE name = ?", (name,)).fetchone()["id"]
    conn.execute("DELETE FROM playlist_items WHERE playlist_id = ?", (pid,))
    conn.executemany(
        "INSERT INTO playlist_items (playlist_id, track_id, pos) VALUES (?, ?, ?)",
        [(pid, int(tid), i) for i, tid in enumerate(track_ids)],
    )
    conn.commit()


def add_to_playlist(conn: sqlite3.Connection, name: str,
                    track_ids: list[int]) -> None:
    import time as _t

    name = (name or "").strip()
    if not name or not track_ids:
        return
    conn.execute(
        "INSERT INTO playlists (name, created) VALUES (?, ?) "
        "ON CONFLICT(name) DO NOTHING",
        (name, _t.strftime("%Y-%m-%dT%H:%M:%S")),
    )
    row = conn.execute("SELECT id FROM playlists WHERE name = ?", (name,)).fetchone()
    if row is None:
        return
    pid = int(row["id"])
    have = {int(r["track_id"]) for r in conn.execute(
        "SELECT track_id FROM playlist_items WHERE playlist_id = ?", (pid,))}
    pos = conn.execute(
        "SELECT COALESCE(MAX(pos), -1) + 1 AS p FROM playlist_items "
        "WHERE playlist_id = ?", (pid,),
    ).fetchone()["p"]
    for tid in track_ids:
        tid = int(tid)
        if tid in have:
            continue
        conn.execute(
            "INSERT INTO playlist_items (playlist_id, track_id, pos) "
            "VALUES (?, ?, ?)", (pid, tid, pos),
        )
        have.add(tid)
        pos += 1
    conn.commit()


def delete_playlist(conn: sqlite3.Connection, name: str) -> None:
    row = conn.execute("SELECT id FROM playlists WHERE name = ?", (name,)).fetchone()
    if row is None:
        return
    pid = int(row["id"])
    conn.execute("DELETE FROM playlist_items WHERE playlist_id = ?", (pid,))
    conn.execute("DELETE FROM playlists WHERE id = ?", (pid,))
    conn.commit()


def list_playlists(conn: sqlite3.Connection) -> list[str]:
    return [r["name"] for r in conn.execute(
        "SELECT name FROM playlists ORDER BY created DESC"
    )]


def playlist_ids(conn: sqlite3.Connection, name: str) -> list[int]:
    return [int(r["track_id"]) for r in conn.execute(
        "SELECT track_id FROM playlist_items pi JOIN playlists p "
        "ON p.id = pi.playlist_id WHERE p.name = ? ORDER BY pi.pos",
        (name,),
    )]


def add_wanted(conn: sqlite3.Connection, title: str, artist: str,
               url: str, note: str = "") -> None:
    import time as _t

    conn.execute(
        "INSERT INTO wanted (title, artist, url, note, created) VALUES (?, ?, ?, ?, ?)",
        (title, artist, url, note, _t.strftime("%Y-%m-%dT%H:%M:%S")),
    )
    conn.commit()


def add_history(conn: sqlite3.Connection, rec: dict) -> None:
    import time as _t

    conn.execute(
        "INSERT INTO history (ts, track_id, path, name, deck, bpm, camelot) "
        "VALUES (?, ?, ?, ?, ?, ?, ?)",
        (
            _t.strftime("%Y-%m-%dT%H:%M:%S"), rec.get("track_id"),
            rec.get("path"), rec.get("name"), rec.get("deck"),
            rec.get("bpm"), rec.get("camelot"),
        ),
    )
    conn.commit()


def history(conn: sqlite3.Connection, limit: int = 200) -> list[dict]:
    return [dict(r) for r in conn.execute(
        "SELECT id, ts, track_id, path, name, deck, bpm, camelot "
        "FROM history ORDER BY id DESC LIMIT ?", (int(limit),)
    )]


def clear_history(conn: sqlite3.Connection) -> None:
    conn.execute("DELETE FROM history")
    conn.commit()


def list_wanted(conn: sqlite3.Connection) -> list[dict]:
    return [dict(r) for r in conn.execute(
        "SELECT id, title, artist, url, note, created FROM wanted ORDER BY id DESC"
    )]


def stats(conn: sqlite3.Connection) -> dict:
    total = conn.execute("SELECT COUNT(*) c FROM tracks").fetchone()["c"]
    ok = conn.execute("SELECT COUNT(*) c FROM tracks WHERE error IS NULL").fetchone()["c"]
    bpm = [r["bpm"] for r in conn.execute(
        "SELECT bpm FROM tracks WHERE bpm IS NOT NULL AND error IS NULL"
    )]
    keys = {r["camelot"]: r["c"] for r in conn.execute(
        "SELECT camelot, COUNT(*) c FROM tracks "
        "WHERE camelot IS NOT NULL AND error IS NULL GROUP BY camelot ORDER BY c DESC"
    )}
    grid_ok = conn.execute(
        "SELECT COUNT(*) c FROM tracks WHERE grid_ok = 1 AND error IS NULL"
    ).fetchone()["c"]
    return {"total": total, "ok": ok, "bpm": bpm, "keys": keys, "grid_ok": grid_ok}
