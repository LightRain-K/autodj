"""Пары вкуса из таблицы feedback: одобренные переходы (vote=1) -> A->B.

Позитив — пара (track_a, track_b) с vote=1 (пути мапятся на tracks.path),
негативы стратифицированы как в build_history_pairs. БД — только чтение.

  python tools/build_feedback_pairs.py --db library.db --out data/feedback_pairs.jsonl
"""
from __future__ import annotations

import argparse
import json
import random
import sqlite3
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TOOLS = ROOT / "tools"
for p in (ROOT, TOOLS):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from build_history_pairs import _track_view  # noqa: E402


def _norm(p) -> str:
    return str(p or "").replace("\\", "/").strip().lower()


def build(db_path: Path, seed: int = 43) -> list[dict]:
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    tracks = {int(r["id"]): r for r in conn.execute("SELECT * FROM tracks")}
    by_path = {_norm(r["path"]): int(r["id"]) for r in tracks.values()}
    rows = conn.execute(
        "SELECT track_a, track_b, style FROM feedback WHERE vote = 1"
    ).fetchall()
    conn.close()
    rng = random.Random(int(seed))

    pairs: list[tuple[int, int, str]] = []
    seen: set[tuple[int, int]] = set()
    for r in rows:
        a_id = by_path.get(_norm(r["track_a"]))
        b_id = by_path.get(_norm(r["track_b"]))
        if a_id is None or b_id is None or a_id == b_id:
            continue
        if (a_id, b_id) in seen:
            continue
        seen.add((a_id, b_id))
        pairs.append((a_id, b_id, str(r["style"] or "")))

    by_folder: dict[str, list[int]] = {}
    for tid, r in tracks.items():
        p = _norm(r["path"])
        by_folder.setdefault(p.rsplit("/", 1)[0] if "/" in p else "",
                             []).append(tid)
    all_ids = sorted(tracks)

    def negatives(a_id: int, b_id: int) -> list[int]:
        a = tracks[a_id]
        a_path = _norm(a["path"])
        a_folder = a_path.rsplit("/", 1)[0] if "/" in a_path else ""
        out: list[int] = []
        pool = [x for x in by_folder.get(a_folder, [])
                if x not in (a_id, b_id)]
        if pool:
            out.append(rng.choice(pool))
        try:
            a_bpm = float(a["bpm"]) if a["bpm"] is not None else None
        except Exception:  # noqa: BLE001
            a_bpm = None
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
        rest = [x for x in all_ids
                if x not in (a_id, b_id) and x not in out]
        while len(out) < 3 and rest:
            out.append(rng.choice(rest))
        return out[:3]

    records: list[dict] = []
    for a_id, b_id, style in pairs:
        negs = negatives(a_id, b_id)
        if len(negs) < 3:
            continue
        cand_ids = negs[:]
        pos = rng.randrange(4)
        cand_ids.insert(pos, b_id)
        rec = {
            "v": 1, "source": "feedback",
            "anchor": _track_view(tracks[a_id]),
            "candidates": [_track_view(tracks[c]) for c in cand_ids],
            "choice": pos, "chosen_path": str(tracks[b_id]["path"] or ""),
            "n_options": 4,
        }
        if style:
            rec["style"] = style
        records.append(rec)
    return records


def main(argv=None) -> int:
    ap = argparse.ArgumentParser("build_feedback_pairs")
    ap.add_argument("--db", default="library.db")
    ap.add_argument("--out", default="data/feedback_pairs.jsonl")
    ap.add_argument("--seed", type=int, default=43)
    args = ap.parse_args(argv)
    records = build(Path(args.db), int(args.seed))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    anchors = len({r["anchor"]["path"] for r in records})
    print(f"feedback pairs: {len(records)} записей, уникальных якорей "
          f"{anchors} -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
