"""Индекс библиотеки приложения: BPM, key, energy, vocal, MERT.

Источники: library.db (read-only), vocals.npz, bands.npz, embeddings.npz.
Сохраняет `data/library_index.json` и `data/library_mert.npz`.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from autodj import db
from autodj.bands import BandIndex
from autodj.vocals import VocalIndex


def norm_path(p: str) -> str:
    return str(p).replace("\\", "/")


def _atomic_savez(path: Path, **arrays) -> None:
    import os
    import tempfile

    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(suffix=".npz", dir=str(path.parent))
    os.close(fd)
    try:
        with open(tmp, "wb") as f:
            np.savez_compressed(f, **arrays)
        for i in range(10):
            try:
                os.replace(tmp, path)
                break
            except PermissionError:
                if i >= 9:
                    raise
                import time as _t

                _t.sleep(0.15 * (i + 1))
    finally:
        try:
            if os.path.exists(tmp):
                os.remove(tmp)
        except OSError:
            pass


def _mert_map(data_dir: Path) -> dict[str, np.ndarray]:
    """Актуальные MERT-векторы из library_mert_audio.npz (по путям music/...)."""
    out: dict[str, np.ndarray] = {}
    p = data_dir / "library_mert_audio.npz"
    if not p.exists():
        return out
    try:
        z = np.load(str(p), allow_pickle=False)
        try:
            ids = [norm_path(x).lower() for x in z["ids"]]
            vecs = np.asarray(z["vec"], np.float32)
        finally:
            z.close()
        for k, v in zip(ids, vecs):
            n = float(np.linalg.norm(v))
            if n > 1e-9:
                out[k] = (v / n).astype(np.float32)
    except Exception as e:  # noqa: BLE001
        print("MERT index недоступен:", e, flush=True)
    return out


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    data_dir = Path(os.environ.get("AUTODJ_DATA_DIR") or (root / "data"))
    dbp = Path(os.environ.get("AUTODJ_DB_PATH") or (root / "library.db"))
    conn = db.connect(str(dbp))
    rows = [dict(r) for r in conn.execute(
        "SELECT * FROM tracks WHERE error IS NULL AND kind='track' "
        "AND grid_ok=1 AND duration > 20")]
    try:
        vocab = VocalIndex(str(root / "vocals.npz"))
        bands = BandIndex(str(root / "bands.npz"))
    except Exception:  # noqa: BLE001
        vocab = bands = None
    try:
        from autodj.stemfeat import get_index
        sf_idx = get_index()
    except Exception:
        sf_idx = None
    try:
        from autodj import stems_lib
        stems_base = stems_lib.BASE
    except Exception:
        stems_base = None
    mert = _mert_map(data_dir)
    energies = [float(r.get("energy_mean") or 0.0) for r in rows]
    lo, hi = np.percentile(energies, 5), np.percentile(energies, 95)
    out = {}
    mert_ids, mert_vec = [], []
    n_stems = 0
    for r in rows:
        path = norm_path(r["path"])
        key = path
        e = float(r.get("energy_mean") or 0.0)
        energy = float(np.clip((e - lo) / (hi - lo + 1e-9), 0, 1))
        # играбельные стемы (vocal_swap работает) — папка data/stems/lib/<id>
        has_stems = 0
        if stems_base is not None and r.get("id"):
            d = stems_base / str(r["id"])
            has_stems = int((d / "vocals.flac").exists()
                            and (d / "no_vocals.flac").exists())
        n_stems += has_stems
        # вокал: сначала покадровые фичи стемов, потом vocals.npz
        voc = None
        if sf_idx is not None:
            g = sf_idx.get(path)
            if g is not None:
                voc = float(np.mean(g[0]))
        if voc is None:
            try:
                voc = (vocab.mean(path, 0.0, float(r.get("duration") or 0.0))
                       if vocab is not None else 0.0)
            except Exception:
                voc = 0.0
        if bands is not None:
            try:
                low = float(bands.mean(path, bands.low, 0.0,
                                       float(r.get("duration") or 0.0)))
                mid = float(bands.mean(path, bands.mid, 0.0,
                                       float(r.get("duration") or 0.0)))
                high = float(bands.mean(path, bands.high, 0.0,
                                        float(r.get("duration") or 0.0)))
            except Exception:
                low = mid = high = 0.0
        else:
            low = mid = high = 0.0
        vec = mert.get(key.lower())
        out[key] = {
            "path": path, "id": r.get("id"), "bpm": r.get("bpm"),
            "camelot": r.get("camelot"), "duration": r.get("duration"),
            "energy": round(energy, 3), "vocal": round(float(voc), 4),
            "low": round(float(low), 4), "mid": round(float(mid), 4),
            "high": round(float(high), 4), "has_stems": has_stems,
            "mix_in": r.get("mix_in"), "mix_out": r.get("mix_out"),
            "drop_at": r.get("drop_at"), "intro_end": r.get("intro_end"),
            "grid_offset": r.get("grid_offset"),
            "sections_json": r.get("sections_json"),
        }
        if vec is not None:
            mert_ids.append(key)
            mert_vec.append(vec)
    outp = data_dir / "library_index.json"
    outp.parent.mkdir(parents=True, exist_ok=True)
    tmp = outp.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    tmp.replace(outp)
    if mert_vec:
        _atomic_savez(data_dir / "library_mert.npz",
                      ids=np.array(mert_ids),
                      vec=np.stack(mert_vec).astype(np.float32))
    print(f"saved {len(out)} tracks, stems {n_stems}, mert {len(mert_ids)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
