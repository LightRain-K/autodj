"""Бэкфилл аудиоклипов перехода для уже сохранённых оценок.

Рецепт восстанавливается из `context.recipe` сравнением с `decide()`:
совпадает ~98% строк. Клип рендерится тем же движком, что и в `/rate`,
и путь пишется в `feedback.clip` — это датасет для энкодера перехода.

    python -m autodj clips --db library.db --out clips --limit 300
"""
from __future__ import annotations

import json
import time
from pathlib import Path

from . import db as dbmod

KEYS = ("style", "start", "fade_bars", "low_cut_a", "filter_a", "filter_b",
        "echo", "cut", "roll", "chop")


def _norm(value):
    if isinstance(value, (list, tuple)):
        return tuple(round(float(x), 2) for x in value)
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return round(float(value), 2)
    return str(value)


def _match_variant(a: dict, b: dict, point: float, recipe: dict,
                   variants: int = 24) -> int | None:
    from .transition import decide

    for v in range(variants):
        d = decide(a, b, point, 8, v)
        if all(_norm(d.get(k)) == _norm(recipe.get(k)) for k in KEYS):
            return v
    return None


def backfill(db: str = "library.db", out_dir: str = "clips",
             limit: int = 0, since: str = "", force: bool = False) -> dict:
    from . import server

    server.OUT_DIR = Path(out_dir)
    server.OUT_DIR.mkdir(parents=True, exist_ok=True)
    conn = dbmod.connect(db)
    meta = {str(r["path"]): dict(r) for r in conn.execute(
        "SELECT * FROM tracks WHERE error IS NULL")}
    rows = [dict(r) for r in conn.execute(
        "SELECT * FROM feedback WHERE note = 'compare' ORDER BY id DESC")]
    if since:
        rows = [r for r in rows if str(r.get("ts") or "")[:10] >= since]
    if limit:
        rows = rows[:limit]

    done = skipped = failed = 0
    t0 = time.time()
    for i, row in enumerate(rows, 1):
        if row.get("clip") and not force:
            skipped += 1
            continue
        a = meta.get(str(row.get("track_a") or ""))
        b = meta.get(str(row.get("track_b") or ""))
        if not a or not b:
            skipped += 1
            continue
        try:
            context = json.loads(row.get("context") or "{}")
        except Exception:
            context = {}
        recipe = context.get("recipe") or {}
        point = float(row.get("point") or 0.0)
        variant = _match_variant(a, b, point, recipe)
        if variant is None:
            skipped += 1
            continue
        name = f"rate_clip_{row['id']}.flac"
        try:
            server._render_live_pair(
                a, b, point, variant=variant, out_name=name,
                before=6.0, after=8.0,
                entry=(recipe.get("entry") or "mix_in"),
            )
        except Exception as e:  # noqa: BLE001
            failed += 1
            print(f"[{i}/{len(rows)}] {type(e).__name__}: {e}")
            continue
        conn.execute("UPDATE feedback SET clip = ? WHERE id = ?",
                     (name, int(row["id"])))
        conn.commit()
        done += 1
        if i % 10 == 0:
            rate = (time.time() - t0) / max(1, done)
            left = (len(rows) - i) * rate
            print(f"[{i}/{len(rows)}] клипов: {done}, "
                  f"~{rate:.1f} с/клип, осталось ~{left/60:.0f} мин",
                  flush=True)
    return {"rendered": done, "skipped": skipped, "failed": failed,
            "total": len(rows)}
