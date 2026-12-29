"""Каталог реальных миксов Raveform: какие качать в первую очередь.

Raveform (`raveform.zip`) содержит `mixes.jsonl` с 4 902 миксами: ссылки на
аудио (YouTube/SoundCloud/Mixcloud), треклисты и число доступных переходов,
а также `alignments/<MIX_ID>.align.jsonl` с точками входа/выхода каждого
трека. Здесь — только каталог: выбрать миксы, где переходов много и аудио
доступно, чтобы не качать случайные двухчасовые сеты.
"""

from __future__ import annotations

import csv
import json
import zipfile
from pathlib import Path


def _members(zf: zipfile.ZipFile, suffix: str) -> list[str]:
    return [n for n in zf.namelist() if n.endswith(suffix)]


def load_mixes(zip_path: str | Path) -> list[dict]:
    """Читает mixes.jsonl прямо из zip, не распаковывая аудио."""
    path = Path(zip_path)
    if path.suffix.lower() == ".jsonl":
        rows = []
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    rows.append(json.loads(line))
        return rows
    with zipfile.ZipFile(path) as zf:
        names = _members(zf, "mixes.jsonl")
        if not names:
            raise ValueError("в архиве нет mixes.jsonl")
        raw = zf.read(names[0]).decode("utf-8")
    return [json.loads(line) for line in raw.splitlines() if line.strip()]


def rank_mixes(rows: list[dict], min_transitions: int = 8,
               source: str = "", genre: str = "",
               limit: int = 50) -> list[dict]:
    out = []
    for r in rows:
        try:
            n_tr = int(r.get("num_available_transitions") or 0)
        except (TypeError, ValueError):
            n_tr = 0
        if n_tr < min_transitions:
            continue
        if source and str(r.get("audio_source") or "").lower() != source.lower():
            continue
        genres = [str(g) for g in (r.get("genres") or [])]
        if genre and not any(genre.lower() in g.lower() for g in genres):
            continue
        n_tracks = int(r.get("num_total_tracks") or 0)
        frac = 0.0
        try:
            frac = float(r.get("frac_identified_tracks") or 0.0)
        except (TypeError, ValueError):
            frac = 0.0
        out.append({
            "mix_id": r.get("id"),
            "title": r.get("title") or "",
            "url": r.get("url") or "",
            "audio_url": r.get("audio_url") or "",
            "audio_source": r.get("audio_source") or "",
            "duration_min": round(float(r.get("duration") or 0.0) / 60.0, 1),
            "transitions": n_tr,
            "tracks": n_tracks,
            "identified": round(frac, 2),
            "timestamps": int(r.get("num_timestamps") or 0),
            "genres": ", ".join(genres[:4]),
        })
    out.sort(key=lambda x: (-x["transitions"], -x["identified"],
                            -x["timestamps"]))
    return out[:max(1, limit)]


def write_csv(rows: list[dict], out: str | Path) -> Path:
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0].keys()) if rows else [
        "mix_id", "title", "url", "audio_url", "audio_source",
        "duration_min", "transitions", "tracks", "identified", "timestamps",
        "genres",
    ]
    with out.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    return out


def alignments(zip_path: str | Path, mix_id: str) -> list[dict]:
    """Точки входа/выхода треков в миксе — для нарезки переходов."""
    with zipfile.ZipFile(zip_path) as zf:
        names = [n for n in zf.namelist()
                 if n.endswith(f"alignments/{mix_id}.align.jsonl")]
        if not names:
            return []
        raw = zf.read(names[0]).decode("utf-8")
    return [json.loads(line) for line in raw.splitlines() if line.strip()]


def load_tracks(zip_path: str | Path) -> dict[str, dict]:
    """Метаданные треков Raveform: YouTube ID -> title/duration."""
    with zipfile.ZipFile(zip_path) as zf:
        names = _members(zf, "tracks.jsonl")
        if not names:
            return {}
        raw = zf.read(names[0]).decode("utf-8")
    out = {}
    for line in raw.splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        out[str(row.get("id") or "")] = row
    return out
