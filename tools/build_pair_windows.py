"""Собирает чистые пары A/B из скачанных исходных треков Raveform.

Для каждого реального перехода берём 3 MERT-окна до точки выхода A и 3 окна
после входа B. Получается `data/pair_windows.npz` — датасет для модели,
которая оценивает пару A→B, точку и вход без ручной разметки.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from autodj.audio import load_mono
from autodj.embed import EMBED_SR, embed_arrays
from autodj.realdata import _chunks


def main(argv: list[str] | None = None) -> int:
    import argparse

    p = argparse.ArgumentParser("build_pair_windows")
    p.add_argument("--transitions", default="data/audio_manifest.jsonl")
    p.add_argument("--out", default="data/pair_windows.npz")
    p.add_argument("--tracks", default="data/tracks")
    args = p.parse_args(argv)
    src = Path(args.transitions)
    if not src.exists():
        src = Path("data/pair_transitions.jsonl")
    rows = [json.loads(l) for l in src.read_text(encoding="utf-8").splitlines()
            if l.strip()]
    tracks = Path(args.tracks)
    out = Path(args.out)
    wins, sides, masks, meta = [], [], [], []
    done = 0
    for i, r in enumerate(rows, 1):
        pa = tracks / f"{r['track_a']}.mp3"
        pb = tracks / f"{r['track_b']}.mp3"
        if not (pa.exists() and pb.exists()):
            continue
        try:
            ya = load_mono(str(pa), EMBED_SR)
            yb = load_mono(str(pb), EMBED_SR)
        except Exception as e:  # noqa: BLE001
            print(f"skip {r['track_a']}/{r['track_b']}: {e}", flush=True)
            continue
        da, db = ya.size / EMBED_SR, yb.size / EMBED_SR
        ta = float(r.get("a_pos_at_b") or 0.0)
        tb = float(r.get("b_in_pos") or 0.0)
        if not (15 < ta < da - 10 and 10 < tb < db - 15):
            continue
        centers = [ta - 15.0, ta - 10.0, ta - 5.0,
                   tb, tb + 5.0, tb + 10.0]
        ca, oka = _chunks(ya, centers[:3])
        cb, okb = _chunks(yb, centers[3:])
        chunks, ok = ca + cb, oka + okb
        try:
            vecs = embed_arrays(chunks, device="cuda", batch_size=6)
        except Exception as e:  # noqa: BLE001
            print(f"embed skip: {e}", flush=True)
            continue
        wins.append(vecs)
        sides.append(np.array([0, 0, 0, 1, 1, 1], np.int64))
        masks.append(np.array(ok, bool))
        meta.append({
            **r,
            "duration_a_audio": round(da, 2),
            "duration_b_audio": round(db, 2),
            "point_frac_a": round(ta / da, 4),
            "entry_frac_b": round(tb / db, 4),
        })
        done += 1
        if done % 5 == 0:
            print(f"{i}/{len(rows)} pairs={done}", flush=True)
    if not wins:
        raise SystemExit("нет полных пар A/B")
    np.savez_compressed(
        out, win=np.stack(wins).astype(np.float32),
        side=np.stack(sides), mask=np.stack(masks),
        meta=np.array([json.dumps(m, ensure_ascii=False) for m in meta]),
        label=np.ones(len(wins), np.int64),
    )
    print(f"saved {len(wins)} pairs → {out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
