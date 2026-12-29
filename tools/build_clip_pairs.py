"""Пары для инференса действий из 20-секундных клипов нарезки.

Берём `data/real_mixes_rf/*.jsonl`, оставляем строки, где оба A/B уже
скачаны, и формируем meta для `infer_actions`.
"""

from __future__ import annotations

import glob
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

CLIP_SEC = 20.0


def estimate_bpm(path: Path) -> float:
    try:
        import librosa

        from autodj.audio import load_mono

        y = load_mono(str(path), 22050)
        if y.size > 22050 * 90:
            y = y[:22050 * 90]
        tempo, _ = librosa.beat.beat_track(y=y, sr=22050)
        return float(np.atleast_1d(tempo)[0])
    except Exception:
        return 0.0


def main() -> int:
    index = {}
    p = Path("data/track_index.json")
    if p.exists():
        index = {str(k): float(v.get("bpm") or 0)
                 for k, v in json.loads(p.read_text(encoding="utf-8")).items()}
    tracks = Path("data/tracks")
    have = {q.stem for q in tracks.glob("*.mp3")}
    rows = []
    seen = set()
    for p in glob.glob("data/real_mixes_rf/*.jsonl"):
        mix_id = Path(p).stem
        for line in open(p, encoding="utf-8"):
            if not line.strip():
                continue
            r = json.loads(line)
            a = (r.get("prev") or {}).get("track_id")
            b = (r.get("next") or {}).get("track_id")
            sa = (r.get("prev") or {}).get("source_time")
            sb = (r.get("next") or {}).get("source_time")
            t0 = r.get("mix_time")
            clip = r.get("clip")
            if not (a and b and sa is not None and sb is not None
                    and t0 is not None and clip):
                continue
            if a not in have or b not in have:
                continue
            key = (mix_id, round(float(t0), 2))
            if key in seen:
                continue
            seen.add(key)
            rows.append((mix_id, a, b, float(sa), float(sb), float(t0), clip))
    print("candidate rows", len(rows))
    metas = []
    for mix_id, a, b, sa, sb, t0, clip in rows:
        bpm_a = index.get(a, 0.0)
        bpm_b = index.get(b, 0.0)
        if bpm_a <= 0:
            bpm_a = estimate_bpm(tracks / f"{a}.mp3")
        if bpm_b <= 0:
            bpm_b = estimate_bpm(tracks / f"{b}.mp3")
        bpm_mix = bpm_a if bpm_a > 0 else (bpm_b or 120.0)
        ra = bpm_mix / max(1.0, bpm_a or bpm_mix)
        rb = bpm_mix / max(1.0, bpm_b or bpm_mix)
        start = max(0.0, t0 - CLIP_SEC / 2)
        a_pos = max(0.0, sa - (t0 - start) * ra)
        b_pos = max(0.0, sb - (t0 - start) * rb)
        metas.append({
            "mix_id": mix_id, "track_a": a, "track_b": b,
            "mix_time": round(start, 3), "overlap": CLIP_SEC,
            "bpm_a": round(bpm_a, 2), "bpm_b": round(bpm_b, 2),
            "bpm_mix": round(bpm_mix, 2),
            "a_pos_at_b": round(a_pos, 3), "b_in_pos": round(b_pos, 3),
            "point_frac_a": round(a_pos / max(1.0, bpm_a), 4),
            "entry_frac_b": round(b_pos / max(1.0, bpm_b), 4),
            "clip": clip, "source": "clip_rf",
        })
    np.savez_compressed("data/clip_pairs.npz",
                        meta=np.array([json.dumps(m, ensure_ascii=False)
                                       for m in metas]),
                        win=np.zeros((len(metas), 6, 768), np.float32))
    print("saved", len(metas), "pairs → data/clip_pairs.npz")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
