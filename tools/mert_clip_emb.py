"""Эмбеддинги MERT-FT для клипов transition_cache -> data/enc_clip_emb.npz."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from autodj.torch_env import ensure_torch  # noqa: E402

MODEL = "m-a-p/MERT-v1-95M"
SR = 24000


def main() -> int:
    torch = ensure_torch()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    from transformers import AutoModel, Wav2Vec2FeatureExtractor
    import torch.nn as nn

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

    import librosa

    cache = sorted(Path("data/transition_cache").glob("*.npz"))

    def emb_audio(y: np.ndarray) -> np.ndarray:
        y = librosa.resample(y.astype(np.float32), orig_sr=44100,
                             target_sr=SR)
        n = len(y)
        starts = [0] if n <= 4 * SR else list(np.linspace(0, n - 4 * SR, 2).astype(int))
        imgs = [y[s:s + 4 * SR] for s in starts]
        inp = proc(imgs, sampling_rate=SR, return_tensors="pt", padding=True)
        inp = {k: v.to(dev) for k, v in inp.items()}
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16,
                                             enabled=(dev.type == "cuda")):
            h = model(**inp, output_hidden_states=True).last_hidden_state
            e = h.float().mean(1)
        return e.float().cpu().numpy().mean(0)

    p = Path("data/enc_clip_emb.npz")
    z = np.load(str(p), allow_pickle=False)
    meta = json.loads(str(z["meta"]))
    out = []
    for k, fp in enumerate(cache, 1):
        zz = np.load(fp, allow_pickle=False)
        ea = emb_audio(zz["a"])
        eb = emb_audio(zz["b"])
        out.append(np.concatenate([ea, eb]))
        if k % 25 == 0:
            print(f"{k}/{len(cache)}", flush=True)
    arr = np.stack(out).astype(np.float32)
    np.savez_compressed(str(p), v1=z["v1"], v3=z["v3"], mert=arr,
                        meta=np.array(json.dumps(meta)))
    print("saved mert clip emb", arr.shape, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
