"""Dataset listwise-выборов AUTODJ-1: якорь A + 3–4 кандидата -> choice."""
from __future__ import annotations

import numpy as np

from ..torch_env import ensure_torch

torch = ensure_torch()
Dataset = torch.utils.data.Dataset

from .features import AudioFeatureBank, track_meta_vector  # noqa: E402


class TasteListwiseDataset(Dataset):
    def __init__(self, records: list[dict], bank: AudioFeatureBank,
                 min_options: int = 2):
        self.bank = bank
        self.items: list[dict] = []
        self.skipped = 0
        for r in records or []:
            if not isinstance(r, dict):
                self.skipped += 1
                continue
            ch = r.get("choice", -1)
            cands = list(r.get("candidates") or [])
            try:
                ci = int(ch)
            except (TypeError, ValueError):
                ci = -1
            if ci < 0 or ci >= len(cands) or len(cands) < min_options:
                self.skipped += 1
                continue
            anchor = dict(r.get("anchor") or {})
            if not anchor.get("path"):
                self.skipped += 1
                continue
            af = bank.get(anchor["path"])
            cm, cc, ct, cmeta = [], [], [], []
            for c in cands:
                c = dict(c or {})
                cf = bank.get(c.get("path"))
                cm.append(cf["mert_win"])
                cc.append(cf["clap"])
                ct.append(cf["text"])
                cmeta.append(track_meta_vector(c))
            self.items.append({
                "anchor_path": str(anchor.get("path") or ""),
                "choice": ci,
                "n_options": len(cands),
                "a_mert": af["mert_win"],
                "a_clap": af["clap"],
                "a_text": af["text"],
                "a_meta": track_meta_vector(anchor),
                "c_mert": torch.from_numpy(np.stack(cm, axis=0)),
                "c_clap": torch.from_numpy(np.stack(cc, axis=0)),
                "c_text": torch.from_numpy(np.stack(ct, axis=0)),
                "c_meta": torch.from_numpy(np.stack(cmeta, axis=0)),
            })

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> dict:
        it = self.items[idx]
        return {
            "a_mert": torch.from_numpy(it["a_mert"].copy()),
            "a_clap": torch.from_numpy(it["a_clap"].copy()),
            "a_text": torch.from_numpy(it["a_text"].copy()),
            "a_meta": torch.from_numpy(it["a_meta"].copy()),
            "c_mert": it["c_mert"].clone(),
            "c_clap": it["c_clap"].clone(),
            "c_text": it["c_text"].clone(),
            "c_meta": it["c_meta"].clone(),
            "choice": int(it["choice"]),
            "n_options": int(it["n_options"]),
        }


def collate_listwise(batch: list[dict], max_options: int = 4) -> dict:
    """Собрать батч с паддингом кандидатов до max_options."""
    b = len(batch)
    n_max = max(1, min(int(max_options),
                       max(int(x["n_options"]) for x in batch)))
    a_mert = torch.stack([x["a_mert"] for x in batch], dim=0)
    a_clap = torch.stack([x["a_clap"] for x in batch], dim=0)
    a_text = torch.stack([x["a_text"] for x in batch], dim=0)
    a_meta = torch.stack([x["a_meta"] for x in batch], dim=0)
    shape_m = tuple(batch[0]["c_mert"].shape[1:])
    shape_c = tuple(batch[0]["c_clap"].shape[1:])
    shape_t = tuple(batch[0]["c_text"].shape[1:])
    shape_meta = tuple(batch[0]["c_meta"].shape[1:])
    c_mert = torch.zeros((b, n_max) + shape_m)
    c_clap = torch.zeros((b, n_max) + shape_c)
    c_text = torch.zeros((b, n_max) + shape_t)
    c_meta = torch.zeros((b, n_max) + shape_meta)
    mask = torch.zeros((b, n_max), dtype=torch.bool)
    labels = torch.zeros((b,), dtype=torch.long)
    for i, x in enumerate(batch):
        n = min(int(x["n_options"]), n_max)
        c_mert[i, :n] = x["c_mert"][:n]
        c_clap[i, :n] = x["c_clap"][:n]
        c_text[i, :n] = x["c_text"][:n]
        c_meta[i, :n] = x["c_meta"][:n]
        mask[i, :n] = True
        labels[i] = int(x["choice"]) if int(x["choice"]) < n else 0
    return {
        "a_mert": a_mert, "a_clap": a_clap, "a_text": a_text,
        "a_meta": a_meta,
        "c_mert": c_mert, "c_clap": c_clap, "c_text": c_text,
        "c_meta": c_meta,
        "mask": mask, "labels": labels,
    }
