"""bge-m3 эмбеддинги названий/жанров Raveform для pretraining логики.

Читает `data/pretrain/raveform_tracks.jsonl` (id, title, genre, bpm) и пишет
`data/pretrain/raveform_text_bge.npz` (ids, emb). Это позволяет учить
последовательности/переходы в том же текстовом пространстве bge-m3, что и
локальная библиотека (`data/text_index.npz`), а позже перенести логику на
4B-башню.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def load_tracks(path: Path) -> list[dict]:
    rows: list[dict] = []
    if not path.exists():
        return rows
    for ln in path.read_text(encoding="utf-8", errors="replace").splitlines():
        ln = ln.strip()
        if not ln:
            continue
        try:
            d = json.loads(ln)
        except Exception:  # noqa: BLE001
            continue
        if isinstance(d, dict) and d.get("id"):
            rows.append(d)
    return rows


def track_text(t: dict) -> str:
    title = str(t.get("title") or "").strip()
    genre = str(t.get("genre") or "").strip()
    if title and genre:
        return f"{title}. Жанр: {genre}"
    return title or genre or " "


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser("embed_raveform_titles")
    p.add_argument("--tracks", default=str(ROOT / "data" / "pretrain" /
                                          "raveform_tracks.jsonl"))
    p.add_argument("--out", default=str(ROOT / "data" / "pretrain" /
                                       "raveform_text_bge.npz"))
    p.add_argument("--device", default="cuda")
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--max-length", type=int, default=96)
    p.add_argument("--limit", type=int, default=0)
    args = p.parse_args(argv)
    tracks = load_tracks(Path(args.tracks))
    if args.limit:
        tracks = tracks[:int(args.limit)]
    if not tracks:
        print("Нет tracks:", args.tracks, flush=True)
        return 2
    texts = [track_text(t) for t in tracks]
    ids = [str(t["id"]) for t in tracks]
    from autodj.text_embed import BgeEncoder

    dev = str(args.device)
    if dev == "cuda":
        try:
            from autodj.torch_env import ensure_torch

            torch = ensure_torch()
            if not torch.cuda.is_available():
                dev = "cpu"
        except Exception:  # noqa: BLE001
            dev = "cpu"
    print(f"bge-m3: {len(texts)} текстов, device={dev}, "
          f"batch={args.batch_size}, max_len={args.max_length}", flush=True)
    t0 = time.time()
    enc = BgeEncoder(device=dev)
    emb = enc.encode(texts, batch_size=int(args.batch_size),
                     max_length=int(args.max_length))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, ids=np.array(ids), emb=emb.astype(np.float32))
    meta = {
        "model": "BAAI/bge-m3", "n": len(ids), "dim": int(emb.shape[1]),
        "device": dev, "batch_size": int(args.batch_size),
        "max_length": int(args.max_length),
        "built_sec": round(time.time() - t0, 1),
    }
    out.with_suffix(".meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"готово: {out} shape={emb.shape} за {meta['built_sec']}s"
          f" (норма[0]={float(np.linalg.norm(emb[0])):.3f})", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
