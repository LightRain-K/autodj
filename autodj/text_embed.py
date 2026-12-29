"""Смысловые текстовые эмбеддинги (bge-m3) для треков и запросов.

Модель: локальная `D:/AutoDJModels/bge-m3` (BAAI/bge-m3, XLM-R, 1024-d),
CLS-pooling + L2-нормировка (рекомендация BGE-M3). По умолчанию CPU,
чтобы не конфликтовать с GPU LM Studio/ASR.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
INDEX_PATH = ROOT / "data" / "text_index.npz"
META_PATH = ROOT / "data" / "text_index_meta.json"


def _bgem3_dirs() -> tuple[Path, ...]:
    """Портативный поиск bge-m3: env → models/ рядом с приложением → D: → home."""
    out: list[Path] = []
    env = str(os.environ.get("AUTODJ_BGE_PATH", "") or "").strip()
    if env:
        out.append(Path(env))
    for base in (ROOT, Path(os.getcwd())):
        out.append(base / "models" / "bge-m3")
    try:
        from .paths import app_dir

        out.append(Path(app_dir()) / "models" / "bge-m3")
    except Exception:  # noqa: BLE001
        pass
    out.extend((Path("D:/AutoDJModels/bge-m3"),
                Path.home() / "AutoDJModels" / "bge-m3"))
    uniq: list[Path] = []
    for p in out:
        if p not in uniq:
            uniq.append(p)
    return tuple(uniq)


MODEL_DIRS = _bgem3_dirs()


class TextEncoderError(RuntimeError):
    pass


class BgeEncoder:
    def __init__(self, model_dir: str | Path | None = None,
                 device: str = "cpu"):
        self.model_dir = Path(model_dir or next(
            (p for p in MODEL_DIRS if (p / "config.json").exists()),
            MODEL_DIRS[0]))
        self.device = device
        self._tok = None
        self._model = None
        self._torch = None
        self.dim: int | None = None

    def load(self):
        if self._model is not None:
            return
        if not (self.model_dir / "config.json").exists():
            raise TextEncoderError(
                f"bge-m3 не найден в {self.model_dir}: запусти "
                "tools/fetch_hf_model.py --repo BAAI/bge-m3 ...")
        from .torch_env import ensure_torch

        torch = ensure_torch()
        from transformers import AutoModel, AutoTokenizer

        tok = AutoTokenizer.from_pretrained(str(self.model_dir),
                                            local_files_only=True)
        model = AutoModel.from_pretrained(str(self.model_dir),
                                          local_files_only=True)
        model = model.to(self.device).eval()
        self._tok, self._model, self._torch = tok, model, torch

    def encode(self, texts: list[str], batch_size: int = 8,
               max_length: int = 512) -> np.ndarray:
        texts = [str(t or "").strip() or " " for t in texts]
        if not texts:
            return np.zeros((0, 1024), np.float32)
        self.load()
        torch = self._torch
        out = []
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]
            inp = self._tok(batch, return_tensors="pt", padding=True,
                            truncation=True, max_length=max_length)
            inp = {k: (v.to(self.device) if hasattr(v, "to") else v)
                   for k, v in inp.items()}
            with torch.no_grad():
                h = self._model(**inp).last_hidden_state[:, 0]
                h = torch.nn.functional.normalize(h, dim=-1)
            out.append(h.cpu().numpy().astype(np.float32))
        emb = np.concatenate(out, axis=0)
        self.dim = int(emb.shape[1])
        return emb


def norm_key(path_or_row) -> str:
    p = (str(path_or_row.get("path") or "")
         if isinstance(path_or_row, dict) else str(path_or_row or ""))
    return p.replace("\\", "/").lower()


def track_doc(row: dict, lyr: dict | None) -> str:
    """Текст для эмбеддинга: название (очищенное) + смысл + темы + текст."""
    from .desktop.ui import pretty_name

    name = pretty_name(str(row.get("path") or ""))
    parts = [name]
    if lyr:
        if lyr.get("summary_ru"):
            parts.append("О чём песня: " + str(lyr["summary_ru"]))
        themes = lyr.get("themes") or []
        if themes:
            parts.append("Темы: " + ", ".join(str(x) for x in themes))
        plain = str(lyr.get("plain") or "").strip()
        if plain:
            parts.append("Текст: " + plain[:900])
    return "\n".join(parts)


class TextIndex:
    def __init__(self, path: Path | str = INDEX_PATH,
                 meta_path: Path | str = META_PATH):
        self.path = Path(path)
        self.meta_path = Path(meta_path)
        z = np.load(str(self.path), allow_pickle=False)
        self.keys = [str(k) for k in z["keys"]]
        self.ids = [int(i) for i in z["ids"]]
        self.emb = np.asarray(z["emb"], np.float32)
        self.pos = {k: i for i, k in enumerate(self.keys)}
        self.meta = {}
        if self.meta_path.exists():
            try:
                self.meta = json.loads(self.meta_path.read_text(encoding="utf-8"))
            except Exception:  # noqa: BLE001
                self.meta = {}

    def search_vec(self, qvec: np.ndarray, k: int = 10) -> list[dict]:
        q = np.asarray(qvec, np.float32).reshape(-1)
        q = q / max(1e-9, float(np.linalg.norm(q)))
        sims = self.emb @ q
        order = np.argsort(-sims)[:max(1, int(k))]
        return [{"key": self.keys[int(i)], "id": self.ids[int(i)],
                 "score": round(float(sims[int(i)]), 4)} for i in order]

    def search(self, query: str, k: int = 10,
               encoder: BgeEncoder | None = None) -> list[dict]:
        enc = encoder or BgeEncoder()
        return self.search_vec(enc.encode([query])[0], k=k)
