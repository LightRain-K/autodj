"""Данные для единой AUTODJ-1: один формат примера из всех источников.

Пример: якорь A + кандидаты + команда DJ + датчики зала -> choice.
- звук: окна музыкального энкодера из AudioFeatureBank (MERT-инициализация
  аудио-башни; bge/CLAP в единую модель НЕ подаются);
- текст: название/папка/роль/Camelot трека (и lyrics, если есть в записи)
  токенизируются тем же токенизатором, что у backbone; для tiny-backbone —
  хэш-токены фиксированного словаря;
- датчики зала: вектор SENSOR_DIM из unified_model (zeros + флаг has_sensors),
  пока источника нет — нули;
- Raveform-претрейн: build_raveform_examples() строит те же примеры из
  символических переходов (текст = название+жанр, MIDI нет, аудио — если
  есть MERT по data/pretrain/raveform_mert_audio.npz).
"""
from __future__ import annotations

import re
import zlib

import numpy as np

from ..torch_env import ensure_torch

torch = ensure_torch()
Dataset = torch.utils.data.Dataset

from .features import AudioFeatureBank, track_meta_vector  # noqa: E402
from .unified_model import SENSOR_DIM  # noqa: E402

_WORD = re.compile(r"[0-9a-zа-яё]+", re.IGNORECASE)


def text_to_ids(text: str, tokenizer=None, vocab_size: int = 8192,
                max_len: int = 48) -> list[int]:
    """Текст -> id токенов. 0 = pad. Для tiny — стабильный хэш слов."""
    text = str(text or "")
    if tokenizer is not None:
        ids = tokenizer(text, add_special_tokens=False)["input_ids"]
        return [int(x) for x in ids[:int(max_len)]]
    ids: list[int] = []
    for w in _WORD.findall(text.lower()):
        h = zlib.crc32(w.encode("utf-8")) % (int(vocab_size) - 2)
        ids.append(int(h) + 2)
        if len(ids) >= int(max_len):
            break
    return ids


def _pad(ids_list: list[list[int]], max_len: int) -> np.ndarray:
    out = np.zeros((len(ids_list), int(max_len)), dtype=np.int64)
    for i, ids in enumerate(ids_list):
        if ids:
            out[i, :len(ids)] = ids[:int(max_len)]
    return out


def _mask(ids: np.ndarray) -> np.ndarray:
    return (ids != 0)


def track_text(track: dict | None) -> str:
    t = dict(track or {})
    parts = [str(t.get("name") or t.get("title") or "")]
    if t.get("folder"):
        parts.append(str(t["folder"]))
    if t.get("role_label"):
        parts.append(str(t["role_label"]))
    if t.get("camelot"):
        parts.append(f"тональность {t['camelot']}")
    if t.get("genre"):
        parts.append(str(t["genre"]))
    if t.get("lyrics"):
        parts.append(str(t["lyrics"])[:600])
    return " ".join(p for p in parts if p).strip()


class UnifiedTasteDataset(Dataset):
    """Записи вкусовых выборов (data/taste_pairs.jsonl / сплиты) в формат
    единой модели. choice=-1 («никто») в обучение не идёт, как в v0."""

    def __init__(self, records: list[dict], bank: AudioFeatureBank,
                 tokenizer=None, vocab_size: int = 8192,
                 max_text_len: int = 48, max_cmd_len: int = 64):
        self.tokenizer = tokenizer
        self.vocab_size = int(vocab_size)
        self.max_text_len = int(max_text_len)
        self.max_cmd_len = int(max_cmd_len)
        self.items: list[dict] = []
        self.skipped = 0
        for r in records or []:
            if not isinstance(r, dict):
                self.skipped += 1
                continue
            cands = list(r.get("candidates") or [])
            try:
                ci = int(r.get("choice", -1))
            except (TypeError, ValueError):
                ci = -1
            anchor = dict(r.get("anchor") or {})
            if ci < 0 or ci >= len(cands) or not anchor.get("path"):
                self.skipped += 1
                continue
            af = bank.get(anchor["path"])
            cm, ct, cmeta, ctexts = [], [], [], []
            for c in cands:
                c = dict(c or {})
                cf = bank.get(c.get("path"))
                cm.append(cf["mert_win"])
                ctexts.append(text_to_ids(
                    track_text(c), tokenizer, self.vocab_size,
                    self.max_text_len))
                cmeta.append(track_meta_vector(c))
            sensors = np.zeros(SENSOR_DIM, dtype=np.float32)
            raw = r.get("sensors")
            if isinstance(raw, (list, tuple)) and len(raw) >= 1:
                v = np.asarray(raw, dtype=np.float32).ravel()
                sensors[:min(SENSOR_DIM, v.size)] = v[:SENSOR_DIM]
                sensors[-1] = 1.0
            self.items.append({
                "a_mert": np.asarray(af["mert_win"], np.float32),
                "a_text": text_to_ids(track_text(anchor), tokenizer,
                                      self.vocab_size, self.max_text_len),
                "a_meta": track_meta_vector(anchor),
                "c_mert": np.stack(cm, axis=0).astype(np.float32),
                "c_text": ctexts,
                "c_meta": np.stack(cmeta, axis=0).astype(np.float32),
                "command": text_to_ids(str(r.get("command") or ""),
                                       tokenizer, self.vocab_size,
                                       self.max_cmd_len),
                "sensors": sensors,
                "choice": ci,
                "n_options": len(cands),
            })

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> dict:
        it = self.items[idx]
        return {
            "a_mert": torch.from_numpy(it["a_mert"].copy()),
            "a_text": list(it["a_text"]),
            "a_meta": torch.from_numpy(it["a_meta"].copy()),
            "c_mert": torch.from_numpy(it["c_mert"].copy()),
            "c_text": [list(x) for x in it["c_text"]],
            "c_meta": torch.from_numpy(it["c_meta"].copy()),
            "command": list(it["command"]),
            "sensors": torch.from_numpy(it["sensors"].copy()),
            "choice": int(it["choice"]),
            "n_options": int(it["n_options"]),
        }


def collate_unified(batch: list[dict], max_options: int = 4) -> dict:
    b = len(batch)
    n_max = max(1, min(int(max_options),
                       max(int(x["n_options"]) for x in batch)))
    text_len = max(1, max(len(x["a_text"]) for x in batch))
    text_len = max(text_len, max((len(t) for x in batch for t in x["c_text"]),
                                 default=1))
    cmd_len = max((len(x["command"]) for x in batch), default=0)

    a_text = _pad([x["a_text"] for x in batch], text_len)
    c_text = np.zeros((b, n_max, text_len), dtype=np.int64)
    cmd = _pad([x["command"] for x in batch], max(1, cmd_len)) \
        if cmd_len else np.zeros((b, 0), dtype=np.int64)
    w, md = tuple(batch[0]["c_mert"].shape[1:])
    c_mert = torch.zeros((b, n_max, w, md), dtype=torch.float32)
    c_meta = torch.zeros((b, n_max, batch[0]["c_meta"].shape[-1]),
                         dtype=torch.float32)
    mask = torch.zeros((b, n_max), dtype=torch.bool)
    labels = torch.zeros((b,), dtype=torch.long)
    for i, x in enumerate(batch):
        n = min(int(x["n_options"]), n_max)
        for j in range(n):
            ids = x["c_text"][j]
            if ids:
                c_text[i, j, :len(ids)] = ids
        c_mert[i, :n] = x["c_mert"][:n]
        c_meta[i, :n] = x["c_meta"][:n]
        mask[i, :n] = True
        labels[i] = int(x["choice"]) if int(x["choice"]) < n else 0
    return {
        "a_mert": torch.stack([x["a_mert"] for x in batch]),
        "a_text_ids": torch.from_numpy(a_text),
        "a_text_mask": torch.from_numpy(_mask(a_text)),
        "a_meta": torch.stack([x["a_meta"] for x in batch]),
        "c_mert": c_mert,
        "c_text_ids": torch.from_numpy(c_text.reshape(b * n_max, text_len)),
        "c_text_mask": torch.from_numpy(
            _mask(c_text).reshape(b * n_max, text_len)),
        "c_meta": c_meta,
        "command_ids": torch.from_numpy(cmd),
        "command_mask": torch.from_numpy(_mask(cmd)) if cmd_len else
            torch.zeros((b, 0), dtype=torch.bool),
        "sensors": torch.stack([x["sensors"] for x in batch]),
        "mask": mask,
        "labels": labels,
    }


def load_raveform_mert(path) -> dict:
    """MERT-окна Raveform по id трека (data/pretrain/raveform_mert_audio.npz)."""
    from pathlib import Path

    p = Path(path)
    out: dict[str, np.ndarray] = {}
    if not p.exists():
        return out
    z = np.load(str(p), allow_pickle=False)
    try:
        ids = [str(x) for x in z["ids"]]
        if "win" in z.files and z["win"].ndim == 3:
            win = np.asarray(z["win"], np.float32)
            for i, k in enumerate(ids):
                out[k] = win[i]
        elif "vec" in z.files:
            vec = np.asarray(z["vec"], np.float32)
            for i, k in enumerate(ids):
                out[k] = np.repeat(vec[i][None, :], 3, axis=0)
    finally:
        z.close()
    return out


def raveform_meta(track: dict | None) -> np.ndarray:
    """Meta-вектор Raveform-трека в том же формате, что track_meta_vector,
    но без роли библиотеки (energy неизвестна -> 0.5)."""
    from .features import META_DIM

    t = dict(track or {})
    v = np.zeros(META_DIM, np.float32)
    try:
        v[0] = max(0.0, min(1.5, float(t.get("bpm") or 0.0) / 200.0))
    except (TypeError, ValueError):
        pass
    v[1] = 0.5
    return v


class RaveformUnifiedDataset(Dataset):
    """Pretrain единой модели на Raveform: A -> реальный следующий B среди
    негативов того же жанра. Аудио — MERT, где посчитан; где нет — нули
    (модальность учится работать и без звука, как задумано)."""

    def __init__(self, transitions: list[dict], tracks: dict[str, dict],
                 mert_by_id: dict | None = None, negatives: int = 4,
                 seed: int = 42, tokenizer=None, vocab_size: int = 8192,
                 max_text_len: int = 32, n_windows: int = 3,
                 mert_dim: int = 768):
        import random

        from collections import defaultdict

        self.tokenizer = tokenizer
        self.vocab_size = int(vocab_size)
        self.max_text_len = int(max_text_len)
        self.n_windows = int(n_windows)
        self.mert_dim = int(mert_dim)
        self.zero_win = np.zeros((self.n_windows, self.mert_dim), np.float32)
        mert_by_id = mert_by_id or {}
        by_genre: dict[str, list[str]] = defaultdict(list)
        for tid, t in (tracks or {}).items():
            by_genre[str(t.get("genre") or "")].append(str(tid))
        rng = random.Random(int(seed))
        self.items: list[dict] = []
        for r in transitions or []:
            if not isinstance(r, dict):
                continue
            a_id = str(r.get("track_a") or "")
            b_id = str(r.get("track_b") or "")
            if not a_id or not b_id or a_id == b_id:
                continue
            genre = str(r.get("genre") or "")
            pool = [x for x in by_genre.get(genre, []) if x != b_id]
            if len(pool) < int(negatives):
                pool = [x for x in tracks if x != b_id]
            if len(pool) < int(negatives):
                continue
            negs = rng.sample(pool, int(negatives))
            pos_at = rng.randrange(int(negatives) + 1)
            cand_ids = negs[:]
            cand_ids.insert(pos_at, b_id)
            self.items.append({
                "a_id": a_id, "cand_ids": cand_ids, "choice": pos_at,
                "genre": genre,
            })
        self._tracks = tracks or {}
        self._mert = mert_by_id

    def _win(self, tid: str) -> np.ndarray:
        w = self._mert.get(str(tid))
        if w is None or np.asarray(w).shape != (self.n_windows,
                                                self.mert_dim):
            return self.zero_win
        return np.asarray(w, dtype=np.float32)

    def _text(self, tid: str) -> list[int]:
        t = self._tracks.get(str(tid)) or {}
        return text_to_ids(track_text(t), self.tokenizer, self.vocab_size,
                           self.max_text_len)

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> dict:
        it = self.items[idx]
        return {
            "a_mert": torch.from_numpy(self._win(it["a_id"]).copy()),
            "a_text": self._text(it["a_id"]),
            "a_meta": torch.from_numpy(
                raveform_meta(self._tracks.get(it["a_id"]))),
            "c_mert": torch.from_numpy(
                np.stack([self._win(c) for c in it["cand_ids"]])),
            "c_text": [self._text(c) for c in it["cand_ids"]],
            "c_meta": torch.from_numpy(np.stack(
                [raveform_meta(self._tracks.get(c))
                 for c in it["cand_ids"]])),
            "command": [],
            "sensors": torch.from_numpy(
                np.zeros(SENSOR_DIM, dtype=np.float32)),
            "choice": int(it["choice"]),
            "n_options": len(it["cand_ids"]),
        }
