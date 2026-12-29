"""MERT-FT признаки вокала/инструментала для треков БЕЗ стемов.

Досчитывает 4-секундные окна MERT-FT (хоп 0.5 с) для библиотечных треков,
которых нет в `data/stems/lib/_feat.npz`, и дописывает их туда же
(формат как у стемов: voc / inst на сетке 0.25 с).

    python tools/mert_track_feat.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from autodj.torch_env import ensure_torch  # noqa: E402

MODEL = "m-a-p/MERT-v1-95M"
SR = 24000
WIN = 4.0
HOP = 0.5


def main() -> int:
    torch = ensure_torch()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    from transformers import AutoModel, Wav2Vec2FeatureExtractor
    import torch.nn as nn
    import librosa

    fp = ROOT / "data" / "stems" / "lib" / "_feat.npz"
    d = np.load(str(fp), allow_pickle=False)
    old_names = {Path(str(p)).name for p in d["paths"]}
    proc = Wav2Vec2FeatureExtractor.from_pretrained(MODEL,
                                                     trust_remote_code=True)
    model = AutoModel.from_pretrained(MODEL, trust_remote_code=True).to(dev)
    st = torch.load("data/enc/mert_ft.pt", map_location=dev,
                    weights_only=False)
    model.load_state_dict(st["model"], strict=False)
    head = nn.Sequential(nn.LayerNorm(768), nn.Linear(768, 128), nn.GELU(),
                         nn.Linear(128, 2)).to(dev)
    head.load_state_dict(st["head"])
    model.eval()
    head.eval()
    # статистика таргетов из finetune_mert (z-инверсия)
    av = np.concatenate([d["voc"][i, :int(d["counts"][i])][::4].astype(np.float32)
                         for i in range(min(120, len(d["counts"])))]).astype(np.float32)
    ai = np.concatenate([d["inst"][i, :int(d["counts"][i])][::4].astype(np.float32)
                         for i in range(min(120, len(d["counts"])))]).astype(np.float32)
    mu = torch.tensor([float(av.mean()), float(ai.mean())], device=dev)
    sd = torch.tensor([float(av.std()) + 1e-6, float(ai.std()) + 1e-6],
                      device=dev)
    man = [json.loads(x) for x in (ROOT / "data" / "mels_manifest.jsonl")
           .read_text(encoding="utf-8").splitlines() if x.strip()]
    todo = [r for r in man if r.get("kind") == "lib"
            and Path(str(r.get("path") or "")).name not in old_names
            and Path(str(r.get("path") or "")).exists()]
    print(f"todo={len(todo)} (without stem features)", flush=True)
    new_paths, new_voc, new_inst = [], [], []
    for k, r in enumerate(todo, 1):
        path = str(r["path"])
        try:
            y, _ = librosa.load(path, sr=SR, mono=True)
        except Exception as e:  # noqa: BLE001
            print("skip", Path(path).name[:40], str(e)[:50], flush=True)
            continue
        if y.size < int(WIN * SR):
            continue
        starts = list(range(0, y.size - int(WIN * SR) + 1, int(HOP * SR)))
        windows = [y[s:s + int(WIN * SR)] for s in starts]
        preds = []
        B = 16
        with torch.no_grad():
            for i0 in range(0, len(windows), B):
                inp = proc(windows[i0:i0 + B], sampling_rate=SR,
                           return_tensors="pt", padding=True)
                inp = {kk: v.to(dev) for kk, v in inp.items()}
                with torch.autocast("cuda", dtype=torch.bfloat16,
                                    enabled=(dev.type == "cuda")):
                    h = model(**inp, output_hidden_states=True).last_hidden_state
                    z = head(h.float().mean(1)).float()
                preds.append((z * sd + mu).float().cpu().numpy())
        p = np.concatenate(preds, 0)
        # центры окон -> сетка 0.25 с (значение на кадр — линейная интерполяция)
        t_pred = np.array(starts) / SR + WIN / 2.0
        n_out = int(y.size / SR / 0.25) + 1
        t_out = np.arange(n_out) * 0.25 - 0.125
        voc = np.maximum(np.interp(t_out, t_pred, p[:, 0]), 0.0)
        inst = np.maximum(np.interp(t_out, t_pred, p[:, 1]), 0.0)
        voc = voc.astype(np.float32)
        inst = inst.astype(np.float32)
        new_paths.append(path)
        new_voc.append(voc)
        new_inst.append(inst)
        if k % 5 == 0 or k == len(todo):
            print(f"{k}/{len(todo)} {Path(path).name[:40]}", flush=True)
    if not new_paths:
        print("nothing to add")
        return 0
    max_old = d["voc"].shape[1]
    max_new = max(v.size for v in new_voc)
    max_len = max(max_old, max_new)
    voc = np.zeros((len(d["paths"]) + len(new_paths), max_len), np.float16)
    inst = np.zeros_like(voc)
    for i in range(len(d["paths"])):
        n = int(d["counts"][i])
        voc[i, :n] = d["voc"][i, :n]
        inst[i, :n] = d["inst"][i, :n]
    counts = list(int(x) for x in d["counts"])
    for j, (v, ii) in enumerate(zip(new_voc, new_inst)):
        row = len(d["paths"]) + j
        voc[row, :v.size] = v
        inst[row, :v.size] = ii
        counts.append(v.size)
    paths = np.concatenate([d["paths"], np.array(new_paths)])
    np.savez_compressed(str(fp), paths=paths, hop=d["hop"], voc=voc,
                        inst=inst, counts=np.array(counts, np.int32))
    print(f"added {len(new_paths)} tracks -> {fp} "
          f"(total {len(paths)})", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
