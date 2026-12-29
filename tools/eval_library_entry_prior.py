"""Проверка переноса entry/exit prior'а с Raveform-треков на библиотеку.

Меток реальных диджеев для библиотечных треков нет, поэтому проверяем
согласованность с музыкальной структурой из `library_index.sections_json`
(эвристический анализатор секций): prior входа B должен быть выше на
границах секций (и особенно на входе в энергичную секцию high/drop), чем
в среднем по сетке тактов; prior выхода A — на концах секций/аутро.
"""
from __future__ import annotations

import json
import sys

import numpy as np

ROOT = __import__("pathlib").Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from autodj import entry_prior as ep  # noqa: E402


def _sections(meta):
    s = meta.get("sections_json")
    if isinstance(s, str):
        try:
            s = json.loads(s or "[]")
        except Exception:
            return []
    return s if isinstance(s, list) else []


def _auc(labels, scores):
    labels = np.asarray(labels, np.int32)
    scores = np.asarray(scores, np.float64)
    pos, neg = scores[labels == 1], scores[labels == 0]
    if len(pos) == 0 or len(neg) == 0:
        return None
    order = np.argsort(np.r_[pos, neg])
    ranks = np.empty(len(order), np.float64)
    ranks[order] = np.arange(1, len(order) + 1)
    r_pos = ranks[:len(pos)].sum()
    return float((r_pos - len(pos) * (len(pos) + 1) / 2) /
                 (len(pos) * len(neg)))


def main() -> int:
    assert ep.load_env(), "нет data/library_env.npz"
    index = json.loads((ROOT / "data" / "library_index.json").read_text(
        encoding="utf-8"))
    tracks = [v for v in index.values()
              if float(v.get("bpm") or 0) > 0 and float(v.get("duration") or 0) > 60
              and _sections(v)]
    print("tracks with sections:", len(tracks), flush=True)
    out = {}
    for task in ("entry", "exit"):
        all_lab, all_z = [], []
        top_fracs = []
        n_tracks = 0
        mean_boundary_z, mean_top1_at_boundary = [], []
        for meta in tracks:
            gp = ep.grid_prior(task, meta)
            if gp is None:
                continue
            times, z = gp
            if len(times) < 6:
                continue
            secs = _sections(meta)
            bar = 4.0 * 60.0 / max(1.0, float(meta.get("bpm") or 120.0))
            marks = []
            for si, s in enumerate(secs):
                if task == "entry":
                    if si == 0:
                        continue
                    tmark = float(s.get("start") or 0.0)
                    label = str(s.get("label") or "")
                else:
                    tmark = float(s.get("end") or 0.0)
                    label = str(s.get("label") or "")
                    if si == len(secs) - 1:
                        continue
                if tmark < times[0] - bar * 0.5 or tmark > times[-1] + bar * 0.5:
                    continue
                j = int(np.argmin(np.abs(times - tmark)))
                if abs(times[j] - tmark) <= max(bar, 4.0) * 1.01:
                    marks.append((j, label))
            if not marks:
                continue
            n_tracks += 1
            mark_idx = {j for j, _ in marks}
            z_at = [z[j] for j in sorted(mark_idx)]
            mean_boundary_z.append(float(np.mean(z_at)))
            top_j = int(np.argmax(z))
            mean_top1_at_boundary.append(1.0 if top_j in mark_idx else 0.0)
            top_fracs.append(float(times[top_j] / max(1.0, float(meta.get("duration") or 1))))
            # энергетичные границы (high/chorus/drop) отдельно
            hi_idx = {j for j, lab in marks
                      if lab in ("high", "chorus", "drop", "verse")}
            if hi_idx:
                for j in range(len(times)):
                    all_lab.append(1 if j in hi_idx else 0)
                    all_z.append(float(z[j]))
        res = {
            "n_tracks_scored": n_tracks,
            "mean_z_at_boundaries": round(float(np.mean(mean_boundary_z)), 4)
            if mean_boundary_z else None,
            "share_top1_on_boundary": round(float(np.mean(mean_top1_at_boundary)), 4)
            if mean_top1_at_boundary else None,
            "top1_frac_time_q": {
                q: round(float(np.quantile(top_fracs, q)), 3)
                for q in (0.1, 0.25, 0.5, 0.75, 0.9)} if top_fracs else None,
            "auc_boundary_high_vs_other": round(_auc(all_lab, all_z), 4)
            if _auc(all_lab, all_z) is not None else None,
            "n_points_hi": len(all_lab),
        }
        # prior_z в точках mix_in/drop_at vs среднее по сетке
        for key in ("mix_in", "drop_at", "intro_end"):
            zs = []
            for meta in tracks:
                t = float(meta.get(key) or 0.0)
                if t <= 0:
                    continue
                if key == "drop_at" and task == "exit":
                    pass
                z = ep.prior_z(task, meta, t)
                if z is not None:
                    zs.append(z)
            res[f"z_at_{key}"] = round(float(np.mean(zs)), 4) if zs else None
        out[task] = res
        print(task, json.dumps(res, ensure_ascii=False, indent=1), flush=True)
    (ROOT / "data" / "library_prior_eval.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print("saved data/library_prior_eval.json", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
