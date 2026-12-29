"""Аудио-эмбеддинги для поиска «похожего» без метаданных.

Модель: MERT (music undERstanding model with large-scale self-supervised
Training). Работает по звуку, поэтому имена файлов и теги не нужны — а в
библиотеке из 650 файлов с именами вида `5utra_-_Za_oknom_...` это важно.

Вектор усредняется по времени и нормируется: косинусное расстояние.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

EMBED_SR = 24000
EMBED_MODEL = "m-a-p/MERT-v1-95M"
MAX_SECONDS = 120.0

_CACHE: dict = {}


def _torch():
    from .torch_env import ensure_torch

    return ensure_torch()


def _load(model_name: str, device: str):
    key = (model_name, device)
    if key not in _CACHE:
        _torch()
        from transformers import AutoModel, Wav2Vec2FeatureExtractor

        sources: list[tuple[str, bool]] = []
        if model_name == EMBED_MODEL:
            try:
                from . import models_manager

                local = models_manager.component_path("mert_audio")
                if local is not None:
                    sources.append((str(local), True))
            except Exception:  # noqa: BLE001
                pass
        sources.append((model_name, False))
        last_err: Exception | None = None
        proc = model = None
        for src, local_only in sources:
            try:
                proc = Wav2Vec2FeatureExtractor.from_pretrained(
                    src, trust_remote_code=True, local_files_only=local_only
                )
                model = AutoModel.from_pretrained(
                    src, trust_remote_code=True, local_files_only=local_only
                )
                break
            except Exception as e:  # noqa: BLE001
                last_err = e
                proc = model = None
        if model is None or proc is None:
            raise RuntimeError(f"MERT недоступен: {last_err}")
        model.to(device)
        model.eval()
        _CACHE[key] = (proc, model)
    return _CACHE[key]


def embed_arrays(arrays, device: str = "cuda", model_name: str = EMBED_MODEL,
                 batch_size: int = 8) -> np.ndarray:
    """MERT-векторы для пачки фрагментов (моно, 24 кГц), батчами.

    Один вызов на 8 окон в разы быстрее, чем 8 отдельных: GPU не простаивает.
    """
    torch = _torch()
    proc, model = _load(model_name, device)
    vecs: list[np.ndarray] = []
    for start in range(0, len(arrays), max(1, batch_size)):
        chunk = [np.asarray(a, dtype=np.float32) for a in
                 arrays[start:start + max(1, batch_size)]]
        chunk = [a for a in chunk if a.size]
        if not chunk:
            continue
        inputs = proc(chunk, sampling_rate=EMBED_SR, return_tensors="pt",
                      padding=True)
        inputs = {k: v.to(device) for k, v in inputs.items()}
        with torch.no_grad():
            out = model(**inputs, output_hidden_states=True)
        hs = getattr(out, "hidden_states", None)
        h = hs[-1] if hs else getattr(out, "last_hidden_state", None)
        if h is None:
            h = out[0]
        emb = h.mean(dim=1).float().cpu().numpy()
        n = np.linalg.norm(emb, axis=1, keepdims=True)
        emb = emb / np.maximum(n, 1e-9)
        vecs.extend(emb.astype(np.float32))
    if not vecs:
        raise ValueError("пустая пачка фрагментов")
    return np.vstack(vecs)


def embed_array(y: np.ndarray, device: str = "cuda",
                model_name: str = EMBED_MODEL) -> np.ndarray:
    """MERT-вектор для готового аудио-фрагмента (моно, 24 кГц)."""
    y = np.asarray(y, dtype=np.float32)
    if y.size == 0:
        raise ValueError("пустой фрагмент")
    return embed_arrays([y], device=device, model_name=model_name)[0]


def embed_file(path, device: str = "cuda", model_name: str = EMBED_MODEL) -> np.ndarray:
    torch = _torch()
    from .audio import load_mono

    y = load_mono(path, EMBED_SR)
    if y.size > int(MAX_SECONDS * EMBED_SR):
        start = (y.size - int(MAX_SECONDS * EMBED_SR)) // 2
        y = y[start:start + int(MAX_SECONDS * EMBED_SR)]
    return embed_array(y, device=device, model_name=model_name)


def index_folder(paths, device: str = "cuda", model_name: str = EMBED_MODEL,
                 progress=None) -> dict:
    keys, vecs = [], []
    for i, p in enumerate(paths):
        try:
            vecs.append(embed_file(p, device=device, model_name=model_name))
            keys.append(str(p))
        except Exception as e:  # noqa: BLE001
            if progress:
                progress(f"пропуск {p}: {e}")
            continue
        if progress:
            progress(f"[{i + 1}/{len(paths)}] {Path(p).name}")
    return {"paths": np.array(keys), "vectors": np.vstack(vecs) if vecs else np.zeros((0, 0))}


def save_index(index: dict, path) -> None:
    np.savez_compressed(str(path), paths=index["paths"], vectors=index["vectors"])


def load_index(path) -> dict:
    d = np.load(str(path), allow_pickle=False)
    return {"paths": d["paths"], "vectors": d["vectors"]}


def similar(query_vec: np.ndarray, index: dict, k: int = 10) -> list[tuple[str, float]]:
    vecs = index["vectors"]
    if vecs.size == 0:
        return []
    sims = vecs @ query_vec
    order = np.argsort(sims)[::-1][:k]
    return [(str(index["paths"][i]), float(sims[i])) for i in order]
