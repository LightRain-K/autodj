"""Raveform → реальные переходы без ручной разметки.

Raveform содержит mixes.jsonl, tracks.jsonl, alignments/*.jsonl и beats/*.
Из выравниваний видно, где в миксе входит следующий трек, где уходит
предыдущий, на каком бите и с каким перекрытием. Это готовая разметка
«точка / вход / длина перехода» от живых диджеев.

Использование:
    python -m autodj.raveform --src data/raveform_extract/raveform \
        --out data/raveform_transitions.jsonl --stats
"""

from __future__ import annotations

import json
import math
import sys
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np


def _read_jsonl(path: Path) -> list[dict]:
    out = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    out.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
    return out


def _read_jsonl_zip(zf: zipfile.ZipFile, name: str) -> list[dict]:
    out = []
    for line in zf.read(name).decode("utf-8").splitlines():
        line = line.strip()
        if line:
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return out


class Source:
    """Единый доступ к папке Raveform или к zip-архиву."""

    def __init__(self, src: str | Path):
        self.path = Path(src)
        self.zip: zipfile.ZipFile | None = None
        self.root = ""
        if self.path.suffix.lower() == ".zip":
            self.zip = zipfile.ZipFile(self.path)
            names = self.zip.namelist()
            pref = next((n for n in names if n.endswith("mixes.jsonl")), "")
            self.root = pref[: -len("mixes.jsonl")]
        else:
            base = self.path
            if (base / "raveform").is_dir():
                base = base / "raveform"
            self.root = str(base)

    def read_jsonl(self, rel: str) -> list[dict]:
        if self.zip is not None:
            name = self.root + rel
            if name not in self.zip.namelist():
                return []
            return _read_jsonl_zip(self.zip, name)
        p = Path(self.root) / rel
        return _read_jsonl(p) if p.exists() else []

    def read_json(self, rel: str):
        if self.zip is not None:
            name = self.root + rel
            if name not in self.zip.namelist():
                return None
            try:
                return json.loads(self.zip.read(name).decode("utf-8"))
            except Exception:
                return None
        p = Path(self.root) / rel
        if not p.exists():
            return None
        try:
            return json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            return None

    def alignment_files(self) -> list[str]:
        if self.zip is not None:
            return sorted(n for n in self.zip.namelist()
                          if n.endswith(".align.jsonl"))
        return sorted(str(p) for p in (Path(self.root) / "alignments").glob(
            "*.align.jsonl"))

    def read_alignment(self, name: str) -> list[dict]:
        if self.zip is not None:
            return _read_jsonl_zip(self.zip, name)
        return _read_jsonl(Path(name))


def _f(v, default: float = 0.0) -> float:
    try:
        x = float(v)
    except (TypeError, ValueError):
        return default
    return x if math.isfinite(x) else default


def _bpm(dt: float, db: float) -> float | None:
    if dt <= 0.2 or abs(db) < 2.0:
        return None
    b = abs(db) * 60.0 / abs(dt)
    return b if 60.0 <= b <= 220.0 else None


def _section_at(seg: dict | None, t: float) -> str:
    if not seg:
        return ""
    for s in seg.get("sections") or []:
        try:
            if float(s.get("start", 0)) <= t < float(s.get("end", 0)):
                return str(s.get("name") or "")
        except (TypeError, ValueError):
            continue
    return ""


def build_transitions(src: str | Path,
                      out: str | Path = "data/raveform_transitions.jsonl",
                      min_overlap: float = 0.4,
                      min_match: float = 0.0,
                      progress=None) -> dict:
    """Из выравниваний Raveform делает реальные переходы A → B."""
    source = Source(src)
    mixes = {str(m.get("id")): m for m in source.read_jsonl("mixes.jsonl")}
    tracks = {str(t.get("id")): t for t in source.read_jsonl("tracks.jsonl")}
    segments: dict[str, dict] = {}
    for s in source.read_json("structures/segments.json") or []:
        tid = str(s.get("id") or "")
        if tid:
            segments[tid] = s

    files = source.alignment_files()
    out_path = Path(out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    total = 0
    kept = 0
    reasons = Counter()
    rows_out = []

    for k, name in enumerate(files):
        rows = source.read_alignment(name)
        mix_id = ""
        if rows:
            mix_id = str(rows[0].get("mix_id") or "")
        mix = mixes.get(mix_id) or {}
        mix_dur = _f(mix.get("duration"))
        genres = mix.get("genres") or []
        genre = str(genres[0]) if genres else ""
        rows = [r for r in rows if r.get("track_id")]
        rows.sort(key=lambda r: _f(r.get("mixin_time_mix")))
        for a, b in zip(rows, rows[1:]):
            total += 1
            aid = str(a.get("track_id") or "")
            bid = str(b.get("track_id") or "")
            ta = tracks.get(aid) or {}
            tb = tracks.get(bid) or {}
            a_dur = _f(ta.get("duration"))
            b_dur = _f(tb.get("duration"))
            a_in_m = _f(a.get("mixin_time_mix"))
            a_out_m = _f(a.get("mixout_time_mix"))
            b_in_m = _f(b.get("mixin_time_mix"))
            a_in_t = _f(a.get("mixin_time_track"))
            a_out_t = _f(a.get("mixout_time_track"))
            b_in_t = _f(b.get("mixin_time_track"))
            overlap = a_out_m - b_in_m
            if overlap < min_overlap:
                reasons["no_overlap"] += 1
                continue
            if a_out_m <= a_in_m or b_in_m < a_in_m - 1.0:
                reasons["bad_order"] += 1
                continue
            if min_match and (float(a.get("match_rate") or 0) < min_match
                              or float(b.get("match_rate") or 0) < min_match):
                reasons["low_match"] += 1
                continue
            if not a_dur or not b_dur:
                reasons["no_duration"] += 1
            a_rate = ((a_out_t - a_in_t) / (a_out_m - a_in_m)
                      if a_out_m > a_in_m else 1.0)
            a_pos_at_b = a_in_t + (b_in_m - a_in_m) * max(0.2, a_rate)
            a_pos_at_b = max(0.0, min(a_dur - 0.5, a_pos_at_b))
            bpm_a = _bpm(a_out_t - a_in_t,
                         _f(a.get("mixout_beat_track"))
                         - _f(a.get("mixin_beat_track")))
            bpm_b = _bpm(_f(b.get("mixout_time_track"))
                         - _f(b.get("mixin_time_track")),
                         _f(b.get("mixout_beat_track"))
                         - _f(b.get("mixin_beat_track")))
            bpm_mix = _bpm(overlap,
                           _f(a.get("mixout_beat_mix"))
                           - _f(b.get("mixin_beat_mix")))
            bpm_ref = bpm_mix or bpm_a or bpm_b
            bars = (overlap / (4 * 60.0 / bpm_ref)) if bpm_ref else 0.0
            a_beat_at_b = (_f(a.get("mixin_beat_track"))
                           + (b_in_m - a_in_m) * max(0.2, a_rate)
                           * (bpm_a or 120.0) / 60.0)
            rec = {
                "mix_id": mix_id,
                "mix_title": str(mix.get("title") or ""),
                "source": str(mix.get("audio_source") or ""),
                "audio_url": str(mix.get("audio_url") or ""),
                "genre": genre,
                "track_a": aid,
                "track_b": bid,
                "title_a": str(ta.get("title") or ""),
                "title_b": str(tb.get("title") or ""),
                "duration_a": round(a_dur, 2),
                "duration_b": round(b_dur, 2),
                "bpm_a": round(bpm_a, 2) if bpm_a else None,
                "bpm_b": round(bpm_b, 2) if bpm_b else None,
                "bpm_mix": round(bpm_mix, 2) if bpm_mix else None,
                "mix_time": round(b_in_m, 3),
                "a_out_mix": round(a_out_m, 3),
                "overlap": round(overlap, 3),
                "bars": round(bars, 2),
                "a_pos_at_b": round(a_pos_at_b, 3),
                "a_out_pos": round(a_out_t, 3),
                "b_in_pos": round(b_in_t, 3),
                "a_frac_at_b": round(a_pos_at_b / a_dur, 3) if a_dur else None,
                "b_frac_in": round(b_in_t / b_dur, 3) if b_dur else None,
                "a_section_at_b": _section_at(segments.get(aid), a_pos_at_b),
                "b_section_in": _section_at(segments.get(bid), b_in_t),
                "match_a": round(_f(a.get("match_rate")), 3),
                "match_b": round(_f(b.get("match_rate")), 3),
                "a_beat_at_b": round(a_beat_at_b, 2),
                "b_in_beat": _f(b.get("mixin_beat_track")),
            }
            rows_out.append(rec)
            kept += 1
        if progress and (k + 1) % 400 == 0:
            progress(f"{k + 1}/{len(files)} миксов, переходов {kept}")

    with out_path.open("w", encoding="utf-8") as f:
        for r in rows_out:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    stats = transition_stats(rows_out)
    stats.update({"total_candidates": total, "kept": kept,
                  "out": str(out_path), "skipped": dict(reasons)})
    return stats


def transition_stats(rows: list[dict]) -> dict:
    if not rows:
        return {"n": 0}
    ov = np.array([r["overlap"] for r in rows], dtype=float)
    bars = np.array([r["bars"] for r in rows], dtype=float)
    af = np.array([r.get("a_frac_at_b") or 0.0 for r in rows], dtype=float)
    bf = np.array([r.get("b_frac_in") or 0.0 for r in rows], dtype=float)
    bpm = np.array([r.get("bpm_a") or 0.0 for r in rows], dtype=float)
    sec = Counter(r.get("a_section_at_b") or "?" for r in rows)
    secb = Counter(r.get("b_section_in") or "?" for r in rows)
    return {
        "n": len(rows),
        "mixes": len({r["mix_id"] for r in rows}),
        "overlap_sec": {
            "p10": round(float(np.percentile(ov, 10)), 2),
            "median": round(float(np.median(ov)), 2),
            "p90": round(float(np.percentile(ov, 90)), 2),
            "max": round(float(ov.max()), 2),
        },
        "bars": {
            "p10": round(float(np.percentile(bars, 10)), 2),
            "median": round(float(np.median(bars)), 2),
            "p90": round(float(np.percentile(bars, 90)), 2),
        },
        "a_frac_at_b": {
            "median": round(float(np.median(af)), 3),
            "p90": round(float(np.percentile(af, 90)), 3),
        },
        "b_frac_in": {
            "median": round(float(np.median(bf)), 3),
            "p90": round(float(np.percentile(bf, 90)), 3),
        },
        "bpm_median": round(float(np.median(bpm[bpm > 0])), 2) if (bpm > 0).any() else None,
        "a_section": sec.most_common(8),
        "b_section": secb.most_common(8),
    }


def main(argv: list[str] | None = None) -> int:
    import argparse

    p = argparse.ArgumentParser("raveform")
    p.add_argument("--src", default="data/raveform_extract/raveform")
    p.add_argument("--out", default="data/raveform_transitions.jsonl")
    p.add_argument("--min-overlap", type=float, default=0.4)
    p.add_argument("--min-match", type=float, default=0.0)
    p.add_argument("--stats", action="store_true")
    args = p.parse_args(argv)
    res = build_transitions(
        args.src, args.out, min_overlap=args.min_overlap,
        min_match=args.min_match,
        progress=lambda s: print(s, flush=True),
    )
    print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
