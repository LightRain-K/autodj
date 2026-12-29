"""Сборка data/text_index.npz (bge-m3) из library.db + track_lyrics.

  .venv\\Scripts\\python.exe -X utf8 tools\\build_text_index.py
"""
from __future__ import annotations

import argparse
import json
import sqlite3
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from autodj import db as dbmod  # noqa: E402
from autodj import lyrics, text_embed  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default=str(ROOT / "library.db"))
    ap.add_argument("--out", default=str(ROOT / "data" / "text_index.npz"))
    ap.add_argument("--meta", default=str(ROOT / "data" / "text_index_meta.json"))
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--max-length", type=int, default=512)
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()
    conn = sqlite3.connect(f"file:{args.db}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    rows = [dict(r) for r in conn.execute(
        "SELECT id, path, bpm, camelot, energy_mean, duration FROM tracks "
        "WHERE error IS NULL AND kind='track' AND duration>45 ORDER BY id")]
    n_lyr = 0
    docs = []
    ids = []
    for r in rows:
        lyr = lyrics.load_lyrics(conn, int(r["id"]))
        if lyr:
            if lyr.get("plain") or lyr.get("summary_ru"):
                n_lyr += 1
        docs.append(text_embed.track_doc(r, lyr))
        ids.append(int(r["id"]))
    conn.close()
    print(f"треков {len(rows)}, с текстом/смыслом {n_lyr}, "
          f"эмбеддинг bge-m3...", flush=True)
    t0 = time.time()
    enc = text_embed.BgeEncoder(device=args.device)
    emb = enc.encode(docs, batch_size=args.batch,
                     max_length=args.max_length)
    keys = np.array([text_embed.norm_key(r) for r in rows])
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, keys=keys, ids=np.array(ids),
                        emb=emb.astype(np.float32))
    meta = {
        "model": "BAAI/bge-m3", "model_dir": str(enc.model_dir),
        "dim": int(emb.shape[1]), "n_tracks": len(ids),
        "n_with_lyrics": int(n_lyr), "built_sec": round(time.time() - t0, 1),
        "pooling": "cls+l2", "max_length": args.max_length,
    }
    Path(args.meta).write_text(json.dumps(meta, ensure_ascii=False, indent=2),
                               encoding="utf-8")
    print("готово:", out, emb.shape, f"за {time.time() - t0:.0f}s", flush=True)
    # быстрый смысловой смоук-тест
    idx = text_embed.TextIndex(out, args.meta)
    for q in ("песня про любовь", "лето и море", "новогодняя праздничная",
              "грустная печальная"):
        res = idx.search_vec(enc.encode([q])[0], k=5)
        names = [Path(k).name[:32] for k, _, _ in
                 [(r["key"], r["score"], r["id"]) for r in res]]
        print(f"Q: {q} -> " + " | ".join(
            f"{r['score']:.2f} {Path(r['key']).name[:34]}" for r in res[:4]),
            flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
