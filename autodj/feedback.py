"""Журнал оценок: оценки не должны жить только внутри library.db.

Каждый голос пишется строкой в JSONL рядом с базой (append-only). При старте
сервер дочитывает журнал в базу, если строк там не хватает. Поэтому
пересборка/потеря базы больше не убивает накопленные оценки.
"""

from __future__ import annotations

import csv
import json
import sqlite3
from pathlib import Path

from . import db as dbmod


def journal_path(db_path: str | Path) -> Path:
    p = Path(db_path)
    return p.with_name(p.stem + ".feedback.jsonl")


def append(path: str | Path, rec: dict) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(rec, ensure_ascii=False)
    with p.open("a", encoding="utf-8") as f:
        f.write(line + "\n")
        f.flush()


def read_journal(path: str | Path) -> list[dict]:
    p = Path(path)
    if not p.exists():
        return []
    out: list[dict] = []
    with p.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(rec, dict):
                out.append(rec)
    return out


def _key(rec: dict):
    pair = rec.get("pair_id")
    if pair:
        return ("p", pair)
    return ("t", rec.get("track_a"), rec.get("track_b"), rec.get("ts"))


def seed(conn: sqlite3.Connection, path: str | Path) -> int:
    """Дописывает в журнал оценки, которые уже есть в базе.

    Нужно для баз, накопленных до появления журнала: первый запуск сервера
    переносит их в JSONL, дальше журнал пополняется каждым голосом.
    """
    have = {_key(r) for r in read_journal(path)}
    added = 0
    for row in conn.execute("SELECT * FROM feedback ORDER BY id"):
        rec = {c: row[c] for c in dbmod.FEEDBACK_COLUMNS}
        k = _key(rec)
        if k in have:
            continue
        append(path, rec)
        have.add(k)
        added += 1
    return added


def sync(conn: sqlite3.Connection, path: str | Path) -> int:
    """Добавляет в базу оценки из журнала, если строк там не хватает."""
    rows = read_journal(path)
    if not rows:
        return 0
    have = {_key(dict(r)) for r in conn.execute("SELECT * FROM feedback")}
    added = 0
    for rec in rows:
        k = _key(rec)
        if k in have:
            continue
        dbmod.add_feedback(conn, rec)
        have.add(k)
        added += 1
    return added


def export_csv(conn: sqlite3.Connection, dest: str | Path) -> Path:
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    cols = dbmod.FEEDBACK_COLUMNS
    rows = conn.execute(
        f"SELECT {', '.join(cols)} FROM feedback ORDER BY id"
    ).fetchall()
    with dest.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for r in rows:
            w.writerow([r[c] for c in cols])
    return dest
