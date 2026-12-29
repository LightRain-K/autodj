"""Признаки трека для AUTODJ-1 v0: музыка + текст.

Берём уже посчитанные в проекте представления:
- `data/library_mert_audio.npz`: 3 MERT-окна по 768 на трек (звук);
- `data/vibe_audio.npz`: CLAP-эмбеддинг 512 на трек (звук);
- `data/text_index.npz`: bge-m3 эмбеддинг 1024 на трек (название + смысл +
  темы + текст песни, см. `text_embed.track_doc`).

Так модель уже на v0 учится учитывать и звучание, и название/текст. Позже
аудио- и текстовую башни заменит единый backbone AUTODJ-1 (4B LLM-часть
будет работать с названиями, текстами, командами и контекстом напрямую).
Если трек отсутствует в каком-то индексе — соответствующий вектор нулевой.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

ROLE_VOCAB = ("preparty", "main", "postparty", "thematic", "fanfare", "general")
META_DIM = 2 + len(ROLE_VOCAB)  # bpm_norm, energy, role one-hot


def norm_path(p) -> str:
    return str(p or "").replace("\\", "/").strip().lower()


def _l2_rows(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    if x.ndim == 1:
        n = float(np.linalg.norm(x))
        return x / max(n, 1e-9)
    n = np.linalg.norm(x, axis=-1, keepdims=True)
    return x / np.maximum(n, 1e-9)


class AudioFeatureBank:
    def __init__(self, mert_win: dict[str, np.ndarray] | None = None,
                 clap: dict[str, np.ndarray] | None = None,
                 text_emb: dict[str, np.ndarray] | None = None,
                 mert_dim: int = 768, clap_dim: int = 512,
                 text_dim: int = 1024, n_windows: int = 3):
        self.mert_win = {norm_path(k): np.asarray(v, dtype=np.float32)
                         for k, v in (mert_win or {}).items()}
        self.clap = {norm_path(k): np.asarray(v, dtype=np.float32)
                     for k, v in (clap or {}).items()}
        self.text = {norm_path(k): np.asarray(v, dtype=np.float32)
                     for k, v in (text_emb or {}).items()}
        self.mert_dim = int(mert_dim)
        self.clap_dim = int(clap_dim)
        self.text_dim = int(text_dim)
        self.n_windows = int(n_windows)
        self._zero_mert = np.zeros((self.n_windows, self.mert_dim), np.float32)
        self._zero_clap = np.zeros((self.clap_dim,), np.float32)
        self._zero_text = np.zeros((self.text_dim,), np.float32)

    @classmethod
    def load(cls, data_dir: str | Path | None = None) -> "AudioFeatureBank":
        from .. import paths as paths_mod

        dd = Path(data_dir) if data_dir else (paths_mod.app_dir() / "data")
        mert_win: dict[str, np.ndarray] = {}
        mert_dim, n_windows = 768, 3
        mp = dd / "library_mert_audio.npz"
        if mp.exists():
            try:
                z = np.load(str(mp), allow_pickle=False)
                try:
                    ids = [norm_path(x) for x in z["ids"]]
                    if "win" in z.files and z["win"].ndim == 3:
                        win = np.asarray(z["win"], np.float32)
                        n_windows = int(win.shape[1])
                        mert_dim = int(win.shape[2])
                        win = _l2_rows(win)
                        for i, k in enumerate(ids):
                            mert_win[k] = win[i]
                    elif "vec" in z.files:
                        vec = np.asarray(z["vec"], np.float32)
                        mert_dim = int(vec.shape[1])
                        vec = _l2_rows(vec)
                        for i, k in enumerate(ids):
                            mert_win[k] = np.repeat(vec[i][None, :],
                                                    n_windows, axis=0)
                finally:
                    z.close()
            except Exception:  # noqa: BLE001
                mert_win = {}
        clap: dict[str, np.ndarray] = {}
        clap_dim = 512
        cp = dd / "vibe_audio.npz"
        if cp.exists():
            try:
                z = np.load(str(cp), allow_pickle=False)
                try:
                    keys = [norm_path(x) for x in z["keys"]]
                    emb = _l2_rows(np.asarray(z["emb"], np.float32))
                    clap_dim = int(emb.shape[1])
                    for i, k in enumerate(keys):
                        clap[k] = emb[i]
                finally:
                    z.close()
            except Exception:  # noqa: BLE001
                clap = {}
        text_emb: dict[str, np.ndarray] = {}
        text_dim = 1024
        tp = dd / "text_index.npz"
        if tp.exists():
            try:
                z = np.load(str(tp), allow_pickle=False)
                try:
                    keys = [norm_path(x) for x in z["keys"]]
                    emb = _l2_rows(np.asarray(z["emb"], np.float32))
                    text_dim = int(emb.shape[1])
                    for i, k in enumerate(keys):
                        text_emb[k] = emb[i]
                finally:
                    z.close()
            except Exception:  # noqa: BLE001
                text_emb = {}
        return cls(mert_win=mert_win, clap=clap, text_emb=text_emb,
                   mert_dim=mert_dim, clap_dim=clap_dim, text_dim=text_dim,
                   n_windows=n_windows)

    def get(self, path) -> dict[str, np.ndarray]:
        k = norm_path(path)
        mw = self.mert_win.get(k)
        if mw is None:
            mw = self._zero_mert
        elif mw.shape != (self.n_windows, self.mert_dim):
            mw = self._zero_mert
        cv = self.clap.get(k)
        if cv is None or cv.shape != (self.clap_dim,):
            cv = self._zero_clap
        tv = self.text.get(k)
        if tv is None or tv.shape != (self.text_dim,):
            tv = self._zero_text
        return {"mert_win": mw, "clap": cv, "text": tv}

    def coverage(self, paths: list[str]) -> dict:
        ps = [norm_path(p) for p in (paths or []) if p]
        if not ps:
            return {"tracks": 0, "mert": 0, "clap": 0, "text": 0,
                    "either": 0, "all": 0}
        m = sum(1 for p in ps if p in self.mert_win)
        c = sum(1 for p in ps if p in self.clap)
        t = sum(1 for p in ps if p in self.text)
        e = sum(1 for p in ps if p in self.mert_win or p in self.clap
                or p in self.text)
        all3 = sum(1 for p in ps if p in self.mert_win and p in self.clap
                   and p in self.text)
        return {"tracks": len(ps), "mert": m, "clap": c, "text": t,
                "either": e, "all": all3}


def track_meta_vector(track: dict | None) -> np.ndarray:
    t = dict(track or {})
    v = np.zeros(META_DIM, np.float32)
    try:
        bpm = float(t.get("bpm") or 0.0)
    except (TypeError, ValueError):
        bpm = 0.0
    v[0] = max(0.0, min(1.5, bpm / 200.0))
    try:
        en = t.get("energy_mean")
        en = 0.5 if en is None else float(en)
    except (TypeError, ValueError):
        en = 0.5
    v[1] = max(0.0, min(1.0, en))
    role = t.get("role")
    if not role:
        try:
            from ..roles import folder_role

            role = folder_role(t.get("path"))
        except Exception:  # noqa: BLE001
            role = None
    if role in ROLE_VOCAB:
        v[2 + ROLE_VOCAB.index(role)] = 1.0
    return v
