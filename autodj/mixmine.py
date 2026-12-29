"""Разбор реального микса: треклист → переходы → клипы и метаданные.

Пока без тяжёлого DTW-выравнивания: берём тайминги из треклиста, режем
окно вокруг каждого стыка и пытаемся сопоставить названия с библиотекой.
Дальше клипы можно слушать, размечать и использовать как positive-примеры
«так свёл живой DJ».

Формат треклиста (CSV): time,title[,path]
  time: 12:34 или 754 или 12:34:56
  path: необязательный точный путь к треку в библиотеке
JSON: [{"time": "12:34", "title": "...", "path": "..."}] или {"tracks": [...]}
"""

from __future__ import annotations

import csv
import json
import re
from pathlib import Path

import numpy as np
import soundfile as sf

from .stems import DEMUCS_SR, load_stereo


def parse_time(value) -> float:
    if isinstance(value, (int, float)):
        return float(value)
    s = str(value).strip().replace(",", ".")
    if not s:
        return 0.0
    parts = [p for p in re.split(r"[:.]", s) if p != ""]
    try:
        nums = [float(p) for p in parts]
    except ValueError:
        return 0.0
    if len(nums) == 1:
        return nums[0]
    if len(nums) == 2:
        return nums[0] * 60 + nums[1]
    return nums[0] * 3600 + nums[1] * 60 + nums[2]


def _norm(text: str) -> str:
    text = Path(str(text)).stem.lower()
    text = re.sub(r"\[[^\]]*\]|\([^)]*\)", " ", text)
    text = re.sub(r"[_\-.]+", " ", text)
    return re.sub(r"[^0-9a-zа-яё]+", " ", text).strip()


def _tokens(text: str) -> set[str]:
    stop = {"feat", "ft", "original", "mix", "remix", "extended", "edit",
            "radio", "version", "the", "and", "vs", "prod", "by"}
    return {t for t in _norm(text).split() if len(t) > 1 and t not in stop}


def read_tracklist(path: str | Path) -> list[dict]:
    p = Path(path)
    text = p.read_text(encoding="utf-8-sig")
    if p.suffix.lower() == ".json":
        data = json.loads(text)
        items = data.get("tracks") if isinstance(data, dict) else data
        out = []
        for row in items or []:
            if not isinstance(row, dict):
                continue
            out.append({
                "time": parse_time(row.get("time") or row.get("timestamp")
                                   or row.get("t") or 0),
                "title": str(row.get("title") or row.get("track") or ""),
                "artist": str(row.get("artist") or ""),
                "path": str(row.get("path") or ""),
            })
        return [x for x in out if x["title"] or x["path"]]
    rows = list(csv.DictReader(text.splitlines()))
    out = []
    for row in rows:
        low = {str(k).strip().lower(): v for k, v in row.items() if k}
        out.append({
            "time": parse_time(low.get("time") or low.get("timestamp")
                               or low.get("t") or 0),
            "title": str(low.get("title") or low.get("track") or ""),
            "artist": str(low.get("artist") or ""),
            "path": str(low.get("path") or ""),
        })
    return [x for x in out if x["title"] or x["path"]]


def _library(db_path: str | Path) -> list[dict]:
    from . import db as dbmod

    conn = dbmod.connect(db_path)
    rows = []
    for r in conn.execute(
        "SELECT path, bpm, camelot, duration, energy_mean, mix_in, drop_at, "
        "mix_out, sections_json, kind, grid_ok FROM tracks "
        "WHERE error IS NULL"
    ):
        row = dict(r)
        row["_name"] = _norm(row["path"])
        row["_tokens"] = _tokens(row["path"])
        rows.append(row)
    return rows


def match_track(item: dict, library: list[dict]) -> dict | None:
    path = item.get("path") or ""
    if path:
        p = Path(path)
        if p.exists():
            for row in library:
                if Path(row["path"]) == p:
                    return row
    query = f"{item.get('artist') or ''} {item.get('title') or ''}".strip()
    if not query:
        return None
    qn = _norm(query)
    qt = _tokens(query)
    if not qt:
        return None
    best = None
    best_score = 0.0
    for row in library:
        if qn and (qn in row["_name"] or row["_name"] in qn):
            score = 1.0
        else:
            inter = len(qt & row["_tokens"])
            score = inter / max(1, len(qt | row["_tokens"]))
            if inter >= 2:
                score = max(score, 0.55 + 0.1 * min(4, inter))
        if score > best_score:
            best, best_score = row, score
    return best if best_score >= 0.55 else None


def extract(mix_path: str | Path, tracklist: str | Path | None = None,
            db_path: str | Path = "library.db",
            out: str | Path = "real_mixes.jsonl",
            clips_dir: str | Path | None = "real_clips",
            before: float = 8.0, after: float = 12.0,
            raveform: str | Path | None = None,
            mix_id: str = "") -> dict:
    if raveform and mix_id:
        from .mixes import alignments, load_tracks

        al = alignments(raveform, mix_id)
        titles = load_tracks(raveform)
        al.sort(key=lambda r: float(r.get("mixin_time_mix") or 0.0))
        items = []
        for r in al:
            tid = str(r.get("track_id") or "")
            items.append({
                "time": float(r.get("mixin_time_mix") or 0.0),
                "title": str((titles.get(tid) or {}).get("title") or tid),
                "artist": "",
                "path": "",
                "track_id": tid,
                "source_time": float(r.get("mixin_time_track") or 0.0),
                "out_time": float(r.get("mixout_time_track") or 0.0),
                "match_rate": float(r.get("match_rate") or 0.0),
            })
    else:
        if not tracklist:
            raise ValueError("нужен --tracklist или --raveform + --mix-id")
        items = read_tracklist(tracklist)
        items.sort(key=lambda x: x["time"])
    if len(items) < 2:
        raise ValueError("меньше двух треков в треклисте/выравнивании")
    library = _library(db_path)
    mix = load_stereo(mix_path, DEMUCS_SR)
    duration = mix.shape[0] / DEMUCS_SR
    clips = Path(clips_dir) if clips_dir else None
    if clips:
        clips.mkdir(parents=True, exist_ok=True)

    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    n = matched = 0
    with out.open("w", encoding="utf-8") as f:
        for i in range(1, len(items)):
            prev, nxt = items[i - 1], items[i]
            t = float(nxt["time"])
            if t <= 1.0 or t >= duration - 1.0:
                continue
            a = match_track(prev, library)
            b = match_track(nxt, library)
            matched += int(bool(a)) + int(bool(b))
            clip_name = ""
            if clips:
                i0 = max(0, int((t - before) * DEMUCS_SR))
                i1 = min(mix.shape[0], int((t + after) * DEMUCS_SR))
                if i1 - i0 > DEMUCS_SR:
                    clip_name = f"{n:04d}_{int(t)}s.flac"
                    sf.write(str(clips / clip_name), mix[i0:i1],
                             DEMUCS_SR, format="FLAC")
            rec = {
                "source": "raveform" if (raveform and mix_id) else "real_mix",
                "label": 1,
                "aligned": bool(raveform and mix_id),
                "mix": str(mix_path),
                "mix_id": mix_id or "",
                "mix_time": round(t, 2),
                "clip": clip_name,
                "prev": {"title": prev["title"], "artist": prev["artist"],
                         "path": a["path"] if a else "",
                         "track_id": prev.get("track_id", ""),
                         "source_time": prev.get("out_time", 0.0)},
                "next": {"title": nxt["title"], "artist": nxt["artist"],
                         "path": b["path"] if b else "",
                         "track_id": nxt.get("track_id", ""),
                         "source_time": nxt.get("source_time", 0.0)},
                "match": {"prev": bool(a), "next": bool(b)},
            }
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            n += 1
    return {"transitions": n, "tracks": len(items),
            "matched": matched, "clips": n if clips else 0,
            "out": str(out), "clips_dir": str(clips) if clips else ""}
