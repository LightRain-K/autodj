"""Окна MERT из реальных переходов: то, что свёл живой DJ.

Берём `real_mixes/*.jsonl` (нарезка по Raveform alignment), из полного аудио
микса вырезаем по 3 окна слева и справа от стыка и считаем MERT. Эти векторы
добавляются в обучение ranker как эталонные положительные примеры.

Формат `real_windows.npz`:
  win    (N, 6, 768)
  side   (N, 6)      0 = уходящий, 1 = приходящий
  mask   (N, 6)
  mix_id (N,)
  time   (N,)
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .audio import load_mono
from .embed import EMBED_SR, embed_arrays

K = 3
WINDOW = 10.0
STEP = 5.0


def _read_records(real_dir: str | Path) -> list[dict]:
    out = []
    for path in sorted(Path(real_dir).glob("*.jsonl")):
        for line in path.open(encoding="utf-8"):
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if row.get("label") == 1 and row.get("mix"):
                out.append(row)
    return out


def _chunks(y: np.ndarray, centers: list[float],
            window: float = WINDOW) -> tuple[list[np.ndarray], list[bool]]:
    n = int(window * EMBED_SR)
    out, ok = [], []
    for c in centers:
        a = max(0, int((c - window / 2) * EMBED_SR))
        b = min(y.size, int((c + window / 2) * EMBED_SR))
        seg = y[a:b]
        good = seg.size >= int(0.5 * EMBED_SR)
        if seg.size < n:
            seg = np.pad(seg, (0, n - seg.size))
        else:
            seg = seg[:n]
        out.append(seg)
        ok.append(good)
    return out, ok


def build_index(real_dir: str | Path = "real_mixes",
                out: str | Path = "real_windows.npz",
                device: str = "cuda", limit: int = 0,
                progress=None) -> dict:
    records = _read_records(real_dir)
    if limit:
        records = records[:limit]
    if not records:
        raise ValueError("нет real_mixes/*.jsonl")
    from collections import defaultdict

    by_mix: dict[str, list[dict]] = defaultdict(list)
    for r in records:
        by_mix[str(r["mix"])].append(r)

    all_win, all_side, all_mask = [], [], []
    mix_ids, times = [], []
    done = 0
    for mix_path, rows in by_mix.items():
        if progress:
            progress(f"микс {Path(mix_path).name}: переходов {len(rows)}")
        try:
            y = load_mono(mix_path, EMBED_SR)
        except Exception as e:  # noqa: BLE001
            if progress:
                progress(f"пропуск микса: {e}")
            continue
        dur = y.size / EMBED_SR
        for row in rows:
            t = float(row.get("mix_time") or 0.0)
            if not (WINDOW <= t <= dur - WINDOW):
                continue
            centers = ([t - 15.0, t - 10.0, t - 5.0]
                       + [t, t + 5.0, t + 10.0])
            chunks, ok = _chunks(y, centers)
            try:
                vecs = embed_arrays(chunks, device=device, batch_size=6)
            except Exception as e:  # noqa: BLE001
                if progress:
                    progress(f"пропуск {t:.0f}с: {e}")
                continue
            all_win.append(vecs)
            all_side.append(np.array([0] * K + [1] * K, np.int64))
            all_mask.append(np.array(ok, bool))
            mix_ids.append(str(row.get("mix_id") or ""))
            times.append(t)
            done += 1
            if progress and done % 10 == 0:
                progress(f"  окон посчитано: {done}")

    if not all_win:
        raise ValueError("не удалось посчитать ни одного реального перехода")
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        str(out), win=np.stack(all_win).astype(np.float32),
        side=np.stack(all_side).astype(np.int64),
        mask=np.stack(all_mask).astype(bool),
        mix_id=np.array(mix_ids), time=np.array(times, np.float32),
    )
    return {"transitions": len(all_win), "dim": int(all_win[0].shape[1]),
            "path": str(out)}
