"""Пары вкуса из реальной истории проигрываний (library.db, таблица history).

Последовательные проигрывания одного вечера A -> B превращаются в запись
формата taste_pairs: позитив B (сыгран на самом деле), негативы —
стратифицированно из библиотеки (та же папка, близкий BPM, случайный).
БД открывается только для чтения.

  python tools/build_history_pairs.py --db library.db --out data/history_pairs.jsonl
"""
from __future__ import annotations

import argparse
import json
import random
import sqlite3
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from autodj.roles import folder_role  # noqa: E402

ROLE_LABELS = {
    "preparty": "Препати", "main": "Основа", "postparty": "Постпати",
    "thematic": "Тематика", "fanfare": "Фанфары", "general": "Общее",
}


def _track_view(row: sqlite3.Row) -> dict:
    path = str(row["path"] or "")
    role = folder_role(path)
    folder = path.replace("\\", "/").rsplit("/", 1)[0] if "/" in path else ""
    name = Path(path).stem or str(row["name"] or "")
    def _f(k):
        try:
            return float(row[k]) if row[k] is not None else None
        except Exception:  # noqa: BLE001
            return None
    return {
        "id": int(row["id"]), "path": path, "name": name, "folder": folder,
        "role": role, "role_label": ROLE_LABELS.get(role or "", ""),
        "bpm": _f("bpm"), "camelot": row["camelot"],
        "energy_mean": _f("energy_mean"), "duration": _f("duration"),
        "mix_in": _f("mix_in"), "mix_out": _f("mix_out"),
    }


def build(db_path: Path, max_gap_s: float = 1800.0, seed: int = 42) -> list[dict]:
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    tracks = {int(r["id"]): r for r in conn.execute("SELECT * FROM tracks")}
    hist = conn.execute(
        "SELECT ts, track_id FROM history ORDER BY ts, id").fetchall()
    conn.close()
    rng = random.Random(int(seed))

    from datetime import datetime

    def _ts(s):
        try:
            return datetime.fromisoformat(str(s)).timestamp()
        except Exception:  # noqa: BLE001
            return None

    plays = []
    for h in hist:
        tid = h["track_id"]
        t = _ts(h["ts"])
        if tid is None or t is None or int(tid) not in tracks:
            continue
        plays.append((t, int(tid)))
    plays.sort()

    by_folder: dict[str, list[int]] = {}
    for tid, r in tracks.items():
        p = str(r["path"] or "").replace("\\", "/")
        folder = p.rsplit("/", 1)[0] if "/" in p else ""
        by_folder.setdefault(folder, []).append(tid)
    all_ids = sorted(tracks)

    def _negatives(a_id: int, b_id: int) -> list[int]:
        a = tracks[a_id]
        a_path = str(a["path"] or "").replace("\\", "/")
        a_folder = a_path.rsplit("/", 1)[0] if "/" in a_path else ""
        a_bpm = None
        try:
            a_bpm = float(a["bpm"]) if a["bpm"] is not None else None
        except Exception:  # noqa: BLE001
            a_bpm = None
        out: list[int] = []
        pool_folder = [x for x in by_folder.get(a_folder, [])
                       if x not in (a_id, b_id)]
        if pool_folder:
            out.append(rng.choice(pool_folder))
        if a_bpm:
            close = []
            for tid in all_ids:
                if tid in (a_id, b_id) or tid in out:
                    continue
                try:
                    bpm = float(tracks[tid]["bpm"])
                except Exception:  # noqa: BLE001
                    continue
                if bpm and abs(bpm - a_bpm) / a_bpm < 0.08:
                    close.append(tid)
            if close:
                out.append(rng.choice(close))
        rest = [x for x in all_ids if x not in (a_id, b_id) and x not in out]
        while len(out) < 3 and rest:
            out.append(rng.choice(rest))
        return out[:3]

    records: list[dict] = []
    seen: set[tuple[int, int]] = set()
    for (t0, a_id), (t1, b_id) in zip(plays, plays[1:]):
        if a_id == b_id or (t1 - t0) > float(max_gap_s) or (t1 - t0) < 0:
            continue
        if (a_id, b_id) in seen:
            continue
        seen.add((a_id, b_id))
        negs = _negatives(a_id, b_id)
        if len(negs) < 3:
            continue
        cand_ids = negs[:]
        pos = rng.randrange(4)
        cand_ids.insert(pos, b_id)
        records.append({
            "v": 1, "source": "history",
            "anchor": _track_view(tracks[a_id]),
            "candidates": [_track_view(tracks[c]) for c in cand_ids],
            "choice": pos, "chosen_path": str(tracks[b_id]["path"] or ""),
            "n_options": 4,
        })
    return records


def main(argv=None) -> int:
    ap = argparse.ArgumentParser("build_history_pairs")
    ap.add_argument("--db", default="library.db")
    ap.add_argument("--out", default="data/history_pairs.jsonl")
    ap.add_argument("--max-gap", type=float, default=1800.0)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args(argv)
    records = build(Path(args.db), float(args.max_gap), int(args.seed))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    anchors = len({r["anchor"]["path"] for r in records})
    print(f"history pairs: {len(records)} записей, уникальных якорей "
          f"{anchors} -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
