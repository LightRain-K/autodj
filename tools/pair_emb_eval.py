"""Pair-compatibility по эмбеддингам энкодеров v1/v3.

Позитивы: реальные пары (track_a, track_b) из pair_windows*.npz (окно A на
a_pos_at_b, окно B на b_in_pos). Негативы: чужие B-окна (same A -> твёрдые)
и случайные пары. Метрика — ROC-AUC косинуса эмбеддингов.

    python tools/pair_emb_eval.py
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
    CROP, make_encoder, mel_from_audio, window_patches,
)

SR = 44100


def main() -> int:
    torch = ensure_torch()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    from sklearn.metrics import roc_auc_score

    man = [json.loads(x) for x in (ROOT / "data" / "mels_manifest.jsonl")
           .read_text(encoding="utf-8").splitlines() if x.strip()]
    dsk = {str(r["id"]): r["key"] for r in man if r.get("kind") == "ds"}
    pos, seen = [], set()
    for fp in ("data/pair_windows.npz", "data/pair_windows_unlock.npz",
               "data/pair_windows_readymix.npz",
               "data/pair_windows_packs.npz"):
        if not Path(fp).exists():
            continue
        z = np.load(fp, allow_pickle=False)
        for raw in z["meta"]:
            m = json.loads(raw)
            ta, tb = str(m.get("track_a") or ""), str(m.get("track_b") or "")
            if ta not in dsk or tb not in dsk or ta == tb:
                continue
            k = (ta, tb)
            if k in seen:
                continue
            seen.add(k)
            pos.append({
                "a": dsk[ta], "b": dsk[tb],
                "ta": float(m.get("a_pos_at_b") or 0.0),
                "tb": float(m.get("b_in_pos") or 0.0),
                "mix": str(m.get("mix_id")),
            })
    print(f"positive pairs: {len(pos)}", flush=True)
    if len(pos) < 20:
        return 1
    e1, d1 = make_encoder(torch, "data/enc/enc_v1.pt", dev)
    e3, d3 = make_encoder(torch, "data/enc/enc_v3.pt", dev)

    def win_emb(encoder, key: str, t: float):
        try:
            mm = np.load(str(ROOT / "data" / "mels" / f"{key}.npy"),
                         mmap_mode="r")
        except Exception:  # noqa: BLE001
            return None
        n = int(mm.shape[0])
        st = max(0, min(n - 1, int(round(t * 22050.0 / 256.0))))
        seg = np.asarray(mm[st:st + CROP], np.float32)
        if seg.shape[0] < CROP:
            seg = np.pad(seg, ((0, CROP - seg.shape[0]), (0, 0)))
        p = window_patches(seg, 0)
        with torch.no_grad():
            xt = torch.tensor(p[None], device=dev, dtype=torch.float32)
            cls, tok = encoder.embed(xt)
            e = torch.cat([cls.float(), tok.float().mean(1)], -1)
        v = e.cpu().numpy()[0]
        return v / (np.linalg.norm(v) + 1e-9)

    out = {"pairs": len(pos)}
    for name, enc in (("v1", e1), ("v3", e3)):
        A, B = [], []
        for p in pos:
            A.append(win_emb(enc, p["a"], p["ta"]))
            B.append(win_emb(enc, p["b"], p["tb"]))
        A = np.stack(A)
        B = np.stack(B)
        pos_sim = (A * B).sum(1)
        rng = np.random.default_rng(0)
        perm = rng.permutation(len(pos))
        # чужие B (hard): тот же A — другое B
        neg_sim = (A * B[perm]).sum(1)
        # случайные пары (A из одного, B из другого)
        i1 = rng.permutation(len(pos))
        neg_rand = (A[i1] * B[perm]).sum(1)
        auc_hard = float(roc_auc_score(
            np.r_[np.ones(len(pos)), np.zeros(len(pos))],
            np.r_[pos_sim, neg_sim]))
        auc_rand = float(roc_auc_score(
            np.r_[np.ones(len(pos)), np.zeros(len(pos))],
            np.r_[pos_sim, neg_rand]))
        out[name] = {"auc_hard": round(auc_hard, 3),
                     "auc_random": round(auc_rand, 3),
                     "pos_mean": round(float(pos_sim.mean()), 3),
                     "neg_hard_mean": round(float(neg_sim.mean()), 3)}
        print(name, out[name], flush=True)
    Path("data/pair_emb_eval.json").write_text(
        json.dumps(out, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
