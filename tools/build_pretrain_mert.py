"""MERT-эмбеддинги для загруженных треков Raveform (D:/AI/Datasets/autodj).

Дополняет `data/track_mert_audio.npz` (594 трека) до всех совпавших с
метаданными (~1190) и пишет `data/pretrain/raveform_mert_audio.npz`
(ids/vec/win) для self-supervised audio/audio-text pretraining AUTODJ-1.
Поддерживает докачку: уже посчитанные id из --existing/--out не пересчитываются.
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


def _load_existing(path: Path) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    vec: dict[str, np.ndarray] = {}
    win: dict[str, np.ndarray] = {}
    if not path.exists():
        return vec, win
    try:
        z = np.load(str(path), allow_pickle=False)
        try:
            ids = [str(x) for x in z["ids"]]
            vs = np.asarray(z["vec"], np.float32)
            ws = np.asarray(z["win"], np.float32) if "win" in z.files else None
            for i, tid in enumerate(ids):
                vec[tid] = vs[i]
                if ws is not None:
                    win[tid] = ws[i]
        finally:
            z.close()
    except Exception:  # noqa: BLE001
        pass
    return vec, win


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser("build_pretrain_mert")
    p.add_argument("--index", default=str(ROOT / "data" / "pretrain" /
                                          "audio_track_index.jsonl"))
    p.add_argument("--existing", default=str(ROOT / "data" /
                                             "track_mert_audio.npz"))
    p.add_argument("--out", default=str(ROOT / "data" / "pretrain" /
                                        "raveform_mert_audio.npz"))
    p.add_argument("--device", default="cuda")
    p.add_argument("--batch-tracks", type=int, default=12)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--only-meta", action="store_true", default=True)
    args = p.parse_args(argv)

    idx_path = Path(args.index)
    if not idx_path.exists():
        print("Нет индекса:", idx_path, flush=True)
        return 2
    rows = []
    for ln in idx_path.read_text(encoding="utf-8", errors="replace").splitlines():
        ln = ln.strip()
        if not ln:
            continue
        try:
            r = json.loads(ln)
        except Exception:  # noqa: BLE001
            continue
        if not r.get("id") or not Path(str(r.get("path") or "")).exists():
            continue
        if args.only_meta and not (r.get("title") or r.get("bpm")):
            continue
        rows.append(r)
    if args.limit:
        rows = rows[:int(args.limit)]
    out_path = Path(args.out)
    # объединяем уже посчитанное из existing и out (докачка)
    vec, win = _load_existing(Path(args.existing))
    v2, w2 = _load_existing(out_path)
    vec.update(v2)
    win.update(w2)
    todo = [r for r in rows if str(r["id"]) not in vec]
    print(f"всего с мета: {len(rows)} · уже есть MERT: "
          f"{len(rows) - len(todo)} · досчитать: {len(todo)}", flush=True)
    if not todo:
        # всё равно сохраняем объединённый out (может, нужно добавить existing)
        _save(out_path, vec, win)
        print("нечего досчитывать; сохранено", out_path, flush=True)
        return 0

    from autodj.embed import embed_arrays
    from autodj.embed_update import _mert_windows
    from autodj.torch_env import ensure_torch

    torch = ensure_torch()
    dev = str(args.device)
    if dev == "cuda" and not torch.cuda.is_available():
        dev = "cpu"
    print(f"MERT: device={dev} batch_tracks={args.batch_tracks}", flush=True)
    t0 = time.time()
    b_ids: list[str] = []
    b_chunks: list[list[np.ndarray]] = []
    done = 0
    failed = 0

    def flush():
        nonlocal done
        if not b_ids:
            return
        arrs = [c for ch in b_chunks for c in ch]
        try:
            vv = embed_arrays(arrs, device=dev, batch_size=8)
        except Exception as e:  # noqa: BLE001
            print("ошибка батча MERT:", str(e)[:120], flush=True)
            b_ids.clear()
            b_chunks.clear()
            return
        k = 0
        for tid, ch in zip(b_ids, b_chunks):
            ww = np.asarray(vv[k:k + len(ch)], np.float32)
            k += len(ch)
            win[tid] = ww
            vec[tid] = ww.mean(axis=0)
        done += len(b_ids)
        el = time.time() - t0
        print(f"{done}/{len(todo)} MERT ({el:.0f}s)", flush=True)
        b_ids.clear()
        b_chunks.clear()

    for r in todo:
        tid = str(r["id"])
        ch = _mert_windows(str(r["path"]))
        if not ch:
            failed += 1
            continue
        b_ids.append(tid)
        b_chunks.append(ch)
        if len(b_ids) >= int(args.batch_tracks):
            flush()
    flush()
    _save(out_path, vec, win)
    print(f"готово: {len(vec)} треков с MERT · ошибок чтения {failed} · "
          f"{time.time()-t0:.0f}s -> {out_path}", flush=True)
    return 0


def _save(path: Path, vec: dict[str, np.ndarray],
          win: dict[str, np.ndarray]) -> None:
    ids = sorted(vec)
    if not ids:
        return
    wins = []
    for tid in ids:
        w = win.get(tid)
        if w is None:
            w = np.repeat(vec[tid][None, :], 3, axis=0)
        wins.append(np.asarray(w, np.float32))
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp.npz")
    np.savez_compressed(str(tmp), ids=np.array(ids),
                        vec=np.stack([vec[t] for t in ids]).astype(np.float32),
                        win=np.stack(wins).astype(np.float32))
    tmp.replace(path)


if __name__ == "__main__":
    raise SystemExit(main())
