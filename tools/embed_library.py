"""Эмбеддинги библиотеки (v1 и v3) для поиска/похожих/секций/pair-фич.

Использует `data/mels_manifest.jsonl` (kind='lib') и обучечные чекпоинты
`data/enc/enc_v1.pt`, `data/enc/enc_v3.pt`.

Пишет `data/enc/library_emb.npz`:
  keys (N,) — ключи mel-кэша, ids (N,), paths (N,) (из manifest)
  sec3 (M, 1280) float16 — эмбеддинги 4-сек окон v3,
  sec_key (M,) int32 — индекс трека, sec_t (M,) float32 — время начала окна (с)
  vec1 (N, 1024), vec3 (N, 1280) — средние по окнам (для трек-поиска)

    python tools/embed_library.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from autodj.torch_env import ensure_torch  # noqa: E402
from tools.encoder_transfer import (  # noqa: E402
    CROP, make_encoder, window_patches,
)


def main() -> int:
    torch = ensure_torch()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    man = [json.loads(x) for x in (ROOT / "data" / "mels_manifest.jsonl")
           .read_text(encoding="utf-8").splitlines() if x.strip()]
    lib = [r for r in man if r.get("kind") == "lib"
           and r.get("frames", 0) > CROP]
    print(f"library tracks with mel: {len(lib)}", flush=True)
    e1, d1 = make_encoder(torch, "data/enc/enc_v1.pt", dev)
    e3, d3 = make_encoder(torch, "data/enc/enc_v3.pt", dev)
    keys, ids, paths = [], [], []
    vec1, vec3, sec3, sec_key, sec_t = [], [], [], [], []
    for k, r in enumerate(lib, 1):
        try:
            mm = np.load(str(ROOT / "data" / "mels" / f"{r['key']}.npy"),
                         mmap_mode="r")
        except Exception:  # noqa: BLE001
            continue
        n = int(mm.shape[0])
        if n <= CROP:
            continue
        # окна 4 с с шагом 4 с, не более 12 на трек
        starts = list(range(0, n - CROP + 1, CROP))
        if len(starts) > 12:
            starts = list(np.linspace(0, n - CROP, 12).astype(int))
        mats = [window_patches(np.asarray(mm[s:s + CROP], np.float32), 0)
                for s in starts]
        cls3, tok3, cls1, tok1 = [], [], [], []
        for i0 in range(0, len(mats), 16):
            xt = torch.tensor(np.stack(mats[i0:i0 + 16]), device=dev,
                              dtype=torch.float32)
            c, t = e3.embed(xt)
            cls3.append(c.float().cpu().numpy())
            tok3.append(t.float().mean(1).cpu().numpy())
            c, t = e1.embed(xt)
            cls1.append(c.float().cpu().numpy())
            tok1.append(t.float().mean(1).cpu().numpy())
        s3 = np.concatenate([np.concatenate(cls3), np.concatenate(tok3)],
                            axis=1)
        s1 = np.concatenate([np.concatenate(cls1), np.concatenate(tok1)],
                            axis=1)
        keys.append(r["key"])
        ids.append(str(r.get("id")))
        paths.append(str(r.get("path")))
        vec3.append(s3.mean(0))
        vec1.append(s1.mean(0))
        sec3.append(s3.astype(np.float16))
        sec_key.extend([len(keys) - 1] * len(starts))
        sec_t.extend([round(s * 256 / 22050.0, 2) for s in starts])
        if k % 25 == 0 or k == len(lib):
            print(f"{k}/{len(lib)} tracks", flush=True)
    out = ROOT / "data" / "enc" / "library_emb.npz"
    np.savez_compressed(
        str(out),
        keys=np.array(keys), ids=np.array(ids), paths=np.array(paths),
        vec1=np.stack(vec1).astype(np.float32),
        vec3=np.stack(vec3).astype(np.float32),
        sec3=np.concatenate(sec3).astype(np.float16),
        sec_key=np.array(sec_key, np.int32),
        sec_t=np.array(sec_t, np.float32),
    )
    print(f"saved {len(keys)} tracks, sections={len(sec_key)} -> {out}",
          flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
