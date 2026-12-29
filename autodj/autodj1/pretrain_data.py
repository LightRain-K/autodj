"""Локальный датасет для pretraining AUTODJ-1: реальные DJ-миксы Raveform.

`data/raveform_transitions.jsonl` содержит 31k+ переходов A→B из 4.7k реальных
DJ-миксов (жанр, BPM, названия, тайминги, overlap/bars). Используем его для
pretraining логики последовательностей/переходов и (для совпавших с
загруженными треками) аудио-текстовых пар. Сплиты — по mix_id, чтобы один
микс не попал одновременно в train и val/test.
"""
from __future__ import annotations

import json
import os
import random
from collections import Counter, defaultdict
from pathlib import Path

from .. import paths as paths_mod


def default_raveform_path() -> Path:
    env = os.environ.get("AUTODJ_RAVEFORM_PATH")
    if env:
        return Path(env)
    return paths_mod.app_dir() / "data" / "raveform_transitions.jsonl"


def _read_jsonl(path: str | Path) -> list[dict]:
    p = Path(path)
    if not p.exists():
        return []
    out: list[dict] = []
    for ln in p.read_text(encoding="utf-8", errors="replace").splitlines():
        ln = ln.strip()
        if not ln:
            continue
        try:
            d = json.loads(ln)
        except Exception:  # noqa: BLE001
            continue
        if isinstance(d, dict):
            out.append(d)
    return out


def _float(v, default=0.0) -> float:
    try:
        return float(v)
    except (TypeError, ValueError):
        return float(default)


def _int(v) -> int:
    try:
        return int(v)
    except (TypeError, ValueError):
        return 0


def build_track_table(transitions: list[dict]) -> dict[str, dict]:
    """Собрать метаданные треков по всем переходам (id -> info)."""
    table: dict[str, dict] = {}
    for r in transitions:
        genre = str(r.get("genre") or "").strip()
        for side in ("a", "b"):
            tid = str(r.get(f"track_{side}") or "").strip()
            if not tid:
                continue
            title = str(r.get(f"title_{side}") or "").strip()
            bpm = _float(r.get(f"bpm_{side}"), 0.0)
            dur = _float(r.get(f"duration_{side}"), 0.0)
            cur = table.get(tid)
            if cur is None:
                table[tid] = {
                    "id": tid, "title": title, "bpm": round(bpm, 2) if bpm else None,
                    "duration": round(dur, 2) if dur else None,
                    "genre": genre,
                    "mix_ids": [str(r.get("mix_id") or "")] if r.get("mix_id") else [],
                }
            else:
                if not cur.get("title") and title:
                    cur["title"] = title
                if not cur.get("bpm") and bpm:
                    cur["bpm"] = round(bpm, 2)
                if not cur.get("duration") and dur:
                    cur["duration"] = round(dur, 2)
                if not cur.get("genre") and genre:
                    cur["genre"] = genre
                mid = str(r.get("mix_id") or "")
                if mid and mid not in cur["mix_ids"] and len(cur["mix_ids"]) < 50:
                    cur["mix_ids"].append(mid)
    return table


def build_mix_sequences(transitions: list[dict]) -> dict[str, dict]:
    """Собрать упорядоченные последовательности треков по mix_id."""
    by_mix: dict[str, list[dict]] = defaultdict(list)
    for r in transitions:
        mid = str(r.get("mix_id") or "").strip()
        if mid:
            by_mix[mid].append(r)
    out: dict[str, dict] = {}
    for mid, rows in by_mix.items():
        rows_sorted = sorted(rows, key=lambda r: _float(r.get("mix_time")))
        seq: list[str] = []
        for r in rows_sorted:
            a = str(r.get("track_a") or "").strip()
            b = str(r.get("track_b") or "").strip()
            if a and (not seq or seq[-1] != a):
                if a not in seq:
                    seq.append(a)
            if b and b not in seq:
                seq.append(b)
        first = rows_sorted[0] if rows_sorted else {}
        out[mid] = {
            "mix_id": mid,
            "mix_title": str(first.get("mix_title") or ""),
            "source": str(first.get("source") or ""),
            "audio_url": str(first.get("audio_url") or ""),
            "genre": str(first.get("genre") or ""),
            "sequence": seq,
            "transitions": len(rows),
        }
    return out


def split_mixes(mix_ids: list[str], ratios: tuple[float, float, float] =
                (0.8, 0.1, 0.1), seed: int = 42) -> dict[str, list[str]]:
    """Детерминированный сплит по mix_id (без утечки одного микса)."""
    ids = sorted({str(x) for x in mix_ids if x})
    rnd = random.Random(int(seed))
    rnd.shuffle(ids)
    total = len(ids)
    tr, va, te = (float(x) for x in ratios)
    s = max(1e-9, tr + va + te)
    tr, va, te = tr / s, va / s, te / s
    n_train = int(round(total * tr))
    n_val = int(round(total * va))
    if total >= 3:
        n_train = max(1, min(total - 2, n_train))
        n_val = max(1, min(total - n_train - 1, n_val))
    else:
        n_train = max(1, total - 1) if total > 1 else total
        n_val = total - n_train
    n_test = max(0, total - n_train - n_val)
    out = {"train": [], "val": [], "test": []}
    for i, x in enumerate(ids):
        if i < n_train:
            out["train"].append(x)
        elif i < n_train + n_val:
            out["val"].append(x)
        else:
            out["test"].append(x)
    _ = n_test
    return out


def build_audio_index(tracks_dir: str | Path, table: dict[str, dict],
                      mert_npz: str | Path | None = None,
                      stems_dir: str | Path | None = None) -> tuple[list[dict], dict]:
    """Сопоставить ID из Raveform с загруженными аудиофайлами/MERT/стемами."""
    td = Path(tracks_dir)
    by_stem: dict[str, Path] = {}
    if td.exists():
        for p in td.iterdir():
            if p.is_file() and p.suffix.lower() in (
                    ".mp3", ".flac", ".wav", ".m4a", ".ogg", ".aac"):
                by_stem[p.stem] = p
    mert_ids: set[str] = set()
    if mert_npz is not None:
        mp = Path(mert_npz)
        if mp.exists():
            try:
                import numpy as np

                z = np.load(str(mp), allow_pickle=False)
                try:
                    mert_ids = {str(x) for x in z["ids"]}
                finally:
                    z.close()
            except Exception:  # noqa: BLE001
                mert_ids = set()
    stems_root = Path(stems_dir) if stems_dir else None
    rows: list[dict] = []
    for tid, p in sorted(by_stem.items()):
        meta = table.get(tid) or {}
        has_stems = False
        if stems_root is not None:
            # типичная раскладка stems/htdemucs/<id>/*.wav или stems/lib/...
            for cand in (stems_root / "htdemucs" / tid,
                         stems_root / "lib" / tid):
                if cand.exists():
                    has_stems = True
                    break
        rows.append({
            "id": tid,
            "path": str(p),
            "size_mb": round(p.stat().st_size / 1e6, 2),
            "title": meta.get("title") or "",
            "genre": meta.get("genre") or "",
            "bpm": meta.get("bpm"),
            "duration": meta.get("duration"),
            "has_mert": tid in mert_ids,
            "has_stems": bool(has_stems),
        })
    stats = {
        "downloaded_tracks": len(by_stem),
        "with_meta": sum(1 for r in rows if r["title"] or r["bpm"]),
        "with_mert": sum(1 for r in rows if r["has_mert"]),
        "with_stems": sum(1 for r in rows if r["has_stems"]),
    }
    return rows, stats


def build_pretrain_cache(transitions_path: str | Path | None = None,
                         out_dir: str | Path | None = None,
                         tracks_dir: str | Path | None = None,
                         mert_npz: str | Path | None = None,
                         stems_dir: str | Path | None = None,
                         seed: int = 42) -> dict:
    """Построить кэш pretraining-данных Raveform и вернуть статистику."""
    tp = Path(transitions_path) if transitions_path else default_raveform_path()
    transitions = _read_jsonl(tp)
    table = build_track_table(transitions)
    mixes = build_mix_sequences(transitions)
    splits = split_mixes(list(mixes.keys()), seed=seed)
    mix_split = {mid: name for name, ids in splits.items() for mid in ids}
    genres = Counter()
    sequences = []
    for mid, m in mixes.items():
        genres[m.get("genre") or "—"] += 1
        sequences.append(m)
    # статистика переходов
    pair_both_audio = pair_any_audio = 0
    if tracks_dir is not None:
        td = Path(tracks_dir)
        stems = {p.stem for p in td.iterdir()
                 if p.is_file()} if td.exists() else set()
    else:
        stems = set()
    mert_set: set[str] = set()
    if mert_npz is not None and Path(mert_npz).exists():
        try:
            import numpy as np

            z = np.load(str(mert_npz), allow_pickle=False)
            try:
                mert_set = {str(x) for x in z["ids"]}
            finally:
                z.close()
        except Exception:  # noqa: BLE001
            mert_set = set()
    trans_with_mert_both = 0
    for r in transitions:
        a = str(r.get("track_a") or "")
        b = str(r.get("track_b") or "")
        if stems:
            if a in stems and b in stems:
                pair_both_audio += 1
            if a in stems or b in stems:
                pair_any_audio += 1
        if a in mert_set and b in mert_set:
            trans_with_mert_both += 1
    stats = {
        "source": str(tp),
        "transitions": len(transitions),
        "mixes": len(mixes),
        "unique_tracks": len(table),
        "tracks_with_bpm": sum(1 for v in table.values() if v.get("bpm")),
        "tracks_with_title": sum(1 for v in table.values() if v.get("title")),
        "genres_top": genres.most_common(15),
        "mix_split_counts": {k: len(v) for k, v in splits.items()},
        "mix_split_transitions": {
            name: sum(int(mixes[mid].get("transitions") or 0)
                      for mid in ids if mid in mixes)
            for name, ids in splits.items()},
        "sequences": {
            "avg_len": round(sum(len(m.get("sequence") or []) for m in sequences)
                             / max(1, len(sequences)), 2),
            "min_len": min((len(m.get("sequence") or []) for m in sequences),
                           default=0),
            "max_len": max((len(m.get("sequence") or []) for m in sequences),
                           default=0),
        },
        "transitions_both_downloaded": pair_both_audio,
        "transitions_any_downloaded": pair_any_audio,
        "transitions_both_mert": trans_with_mert_both,
        "mert_tracks": len(mert_set),
    }
    audio_rows, audio_stats = build_audio_index(
        tracks_dir, table, mert_npz=mert_npz, stems_dir=stems_dir) \
        if tracks_dir is not None else ([], {})
    stats["audio_index"] = audio_stats
    if out_dir is not None:
        od = Path(out_dir)
        od.mkdir(parents=True, exist_ok=True)
        # таблица треков (метаданные, без аудио)
        with (od / "raveform_tracks.jsonl").open("w", encoding="utf-8") as f:
            for tid in sorted(table):
                f.write(json.dumps(table[tid], ensure_ascii=False,
                                   separators=(",", ":")) + "\n")
        (od / "raveform_mix_splits.json").write_text(
            json.dumps({"seed": int(seed), "splits": splits},
                       ensure_ascii=False, indent=1), encoding="utf-8")
        (od / "raveform_mix_split_map.json").write_text(
            json.dumps(mix_split, ensure_ascii=False, indent=1),
            encoding="utf-8")
        if audio_rows:
            with (od / "audio_track_index.jsonl").open("w",
                                                       encoding="utf-8") as f:
                for r in audio_rows:
                    f.write(json.dumps(r, ensure_ascii=False,
                                       separators=(",", ":")) + "\n")
        (od / "pretrain_raveform_stats.json").write_text(
            json.dumps(stats, ensure_ascii=False, indent=1), encoding="utf-8")
    return stats
