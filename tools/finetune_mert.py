"""Дообучение MERT-v1-95M (foundation) для вокал/энергии и пар.

Голова: mean-pool последнего hidden -> (vocal, inst) на 4-секундное окно.
Метки: `data/stems/lib/_feat.npz` (RMS вокала и инструментала, шаг 0.25 с,
нормированные на RMS трека). Обучаются последние 4 слоя энкодера + голова,
остальные веса заморожены; чекпоинт `data/enc/mert_ft.pt`, лог
`data/mert_ft.log`. Возобновляемое: та же команда продолжит с чекпоинта.

    python tools/finetune_mert.py --epochs 4 --steps 150 --batch 8
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from autodj.torch_env import ensure_torch  # noqa: E402

SR = 24000
WIN = 4.0
MODEL = "m-a-p/MERT-v1-95M"


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser("finetune_mert")
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--steps", type=int, default=250)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--lr", type=float, default=3e-5)
    p.add_argument("--unfreeze", type=int, default=4)
    p.add_argument("--out", default="data/enc/mert_ft.pt")
    args = p.parse_args(argv)
    torch = ensure_torch()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    from transformers import AutoModel, Wav2Vec2FeatureExtractor
    import torch.nn as nn

    proc = Wav2Vec2FeatureExtractor.from_pretrained(MODEL,
                                                     trust_remote_code=True)
    model = AutoModel.from_pretrained(MODEL, trust_remote_code=True)
    model.to(dev)
    hidden = int(getattr(model.config, "hidden_size", 768))
    # замораживаем всё, размораживаем последние N слоёв энкодера
    for q in model.parameters():
        q.requires_grad_(False)
    layer_ids = sorted({int(n.split("layers.")[1].split(".")[0])
                        for n, _ in model.named_parameters()
                        if "layers." in n and n.split("layers.")[1][:1].isdigit()})
    unfreeze_ids = set(layer_ids[-args.unfreeze:]) if layer_ids else set()
    for n, q in model.named_parameters():
        if "layers." in n:
            try:
                li = int(n.split("layers.")[1].split(".")[0])
            except ValueError:
                li = -1
            if li in unfreeze_ids:
                q.requires_grad_(True)
    head = nn.Sequential(nn.LayerNorm(hidden), nn.Linear(hidden, 128),
                         nn.GELU(), nn.Linear(128, 2)).to(dev)
    n_train = sum(q.numel() for q in model.parameters() if q.requires_grad)
    n_train += sum(q.numel() for q in head.parameters())
    print(f"layers={layer_ids} unfreeze={sorted(unfreeze_ids)} "
          f"trainable={n_train/1e6:.2f}M dev={dev}", flush=True)

    # метки: файл -> (voc, inst)
    fd = np.load(str(ROOT / "data" / "stems" / "lib" / "_feat.npz"),
                 allow_pickle=False)
    names = [Path(str(x)).name for x in fd["paths"]]
    feat = {}
    for i, nm in enumerate(names):
        n = int(fd["counts"][i])
        if n >= 8:
            feat[nm] = (fd["voc"][i, :n].astype(np.float32),
                        fd["inst"][i, :n].astype(np.float32))
    fhop = 0.25
    # z-стандартизация таргетов: иначе вокал «съедает» инструментал
    av = np.concatenate([v[0][::4] for v in list(feat.values())[:120]])
    ai = np.concatenate([v[1][::4] for v in list(feat.values())[:120]])
    mu = torch.tensor([float(av.mean()), float(ai.mean())], device=dev)
    sd = torch.tensor([float(av.std()) + 1e-6, float(ai.std()) + 1e-6],
                      device=dev)
    print(f"label stats vocal={float(av.mean()):.3f}/{float(av.std()):.3f} "
          f"inst={float(ai.mean()):.3f}/{float(ai.std()):.3f}", flush=True)
    man = [json.loads(x) for x in (ROOT / "data" / "mels_manifest.jsonl")
           .read_text(encoding="utf-8").splitlines() if x.strip()]
    items = []
    for r in man:
        if r.get("kind") != "lib":
            continue
        nm = Path(str(r.get("path") or "")).name
        if nm not in feat:
            continue
        # абсолютный путь: manifest lib хранит as_abs
        pp = Path(str(r["path"]))
        if not pp.exists():
            continue
        items.append({"id": r["id"], "path": str(pp), "key": r["key"],
                      "nm": nm, "split": "val" if r.get("split") == "val"
                      else "train", "dur": float(r.get("seconds") or 0)})
    tr = [it for it in items if it["split"] == "train" and it["dur"] > 8]
    va = [it for it in items if it["split"] == "val" and it["dur"] > 8]
    if not va:
        va = tr[:32]
    print(f"items train={len(tr)} val={len(va)}", flush=True)

    import soundfile as sf

    def sample(it, rng, fixed_t=None):
        dur = max(4.0, it["dur"] - WIN - 0.5)
        t = fixed_t if fixed_t is not None else float(rng.uniform(0, dur))
        try:
            with sf.SoundFile(it["path"]) as f:
                sr = f.samplerate
                st = int(max(0.0, t) * sr)
                f.seek(min(st, max(0, f.frames - 1)))
                y = f.read(int(WIN * sr), dtype="float32", always_2d=True)
            y = y.mean(axis=1)
            if sr != SR:
                import librosa
                y = librosa.resample(y, orig_sr=sr, target_sr=SR)
            y = np.asarray(y, np.float32)
            if y.size < int(WIN * SR):
                y = np.pad(y, (0, int(WIN * SR) - y.size))
            y = y[:int(WIN * SR)]
        except Exception:  # noqa: BLE001
            y = np.zeros(int(WIN * SR), np.float32)
        fv, fi = feat[it["nm"]]
        a0 = int(t / fhop)
        a1 = min(fv.size, int((t + WIN) / fhop))
        if a1 - a0 < 2:
            lab = np.array([0.0, 0.0], np.float32)
        else:
            lab = np.array([float(fv[a0:a1].mean()), float(fi[a0:a1].mean())],
                           np.float32)
        return y, lab

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    log = ROOT / "data" / "mert_ft.log"
    params = [q for q in model.parameters() if q.requires_grad] + \
        list(head.parameters())
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.01)
    start_ep, gstep = 0, 0
    if out.exists():
        st = torch.load(str(out), map_location=dev, weights_only=False)
        model.load_state_dict(st["model"], strict=False)
        head.load_state_dict(st["head"])
        opt.load_state_dict(st["opt"])
        start_ep = int(st.get("epoch", 0)) + 1
        gstep = int(st.get("step", 0))
        print(f"resume from epoch {start_ep}", flush=True)
    vrng = np.random.default_rng(7)
    val_wav, val_lab = [], []
    for j in range(24):
        it = va[j % len(va)]
        w, l = sample(it, vrng, fixed_t=it["dur"] * 0.4)
        val_wav.append(w)
        val_lab.append(l)
    vlab_t = torch.tensor(np.stack(val_lab), device=dev)

    @torch.no_grad()
    def evaluate():
        model.eval()
        head.eval()
        inp = proc(val_wav, sampling_rate=SR, return_tensors="pt",
                   padding=True)
        inp = {k: v.to(dev) for k, v in inp.items()}
        with torch.autocast("cuda", dtype=torch.bfloat16,
                            enabled=(dev.type == "cuda")):
            h = model(**inp, output_hidden_states=True).last_hidden_state
            pred = head(h.float().mean(dim=1)).float()
        model.train()
        head.train()
        p_ = (pred * sd + mu).cpu().numpy()
        y_ = vlab_t.cpu().numpy()
        res = {}
        for k, nm in enumerate(("vocal", "inst")):
            c = float(np.corrcoef(y_[:, k], p_[:, k])[0, 1])
            r2 = 1 - float(np.sum((y_[:, k] - p_[:, k]) ** 2) /
                           (np.sum((y_[:, k] - y_[:, k].mean()) ** 2) + 1e-9))
            res[nm] = {"corr": round(c, 3), "r2": round(r2, 3)}
        return res

    best_score = -9.0
    if out.exists():
        try:
            best_score = float(torch.load(str(out), map_location="cpu",
                                          weights_only=False).get("score", -9.0))
        except Exception:  # noqa: BLE001
            pass
    rng = np.random.default_rng(123)
    t0 = time.time()
    total = args.epochs * args.steps
    warm = min(50, max(5, total // 10))
    for ep in range(start_ep, start_ep + args.epochs):
        model.train()
        head.train()
        run = 0.0
        for si in range(args.steps):
            wavs, labs = [], []
            for _ in range(args.batch):
                it = tr[int(rng.integers(0, len(tr)))]
                w, l = sample(it, rng)
                wavs.append(w)
                labs.append(l)
            inp = proc(wavs, sampling_rate=SR, return_tensors="pt",
                       padding=True)
            inp = {k: v.to(dev) for k, v in inp.items()}
            lab_t = torch.tensor(np.stack(labs), device=dev)
            with torch.autocast("cuda", dtype=torch.bfloat16,
                                enabled=(dev.type == "cuda")):
                hs = model(**inp, output_hidden_states=True).last_hidden_state
                pred = head(hs.float().mean(dim=1)).float()
                loss = ((pred - (lab_t - mu) / sd) ** 2).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            gstep += 1
            if gstep <= warm:
                lr = args.lr * gstep / warm
            else:
                k = (gstep - warm) / max(1, total - warm)
                lr = args.lr * (0.05 + 0.95 * 0.5 *
                                (1 + math.cos(math.pi * min(1.0, k))))
            for g in opt.param_groups:
                g["lr"] = lr
            run += float(loss)
            if (si + 1) % 25 == 0 or si + 1 == args.steps:
                msg = (f"ep {ep+1} step {si+1}/{args.steps} "
                       f"loss={run/(si+1):.4f} lr={lr:.2e} "
                       f"{time.time()-t0:.0f}s")
                print(msg, flush=True)
                with log.open("a", encoding="utf-8") as f:
                    f.write(msg + "\n")
        res = evaluate()
        msg = f"EPOCH {ep+1} done val={json.dumps(res)} " \
              f"{time.time()-t0:.0f}s"
        print(msg, flush=True)
        with log.open("a", encoding="utf-8") as f:
            f.write(msg + "\n")
        score = 0.5 * (res["vocal"]["corr"] + res["inst"]["corr"])
        ck = {"model": model.state_dict(), "head": head.state_dict(),
              "opt": opt.state_dict(), "epoch": ep, "step": gstep,
              "score": score, "args": vars(args)}
        torch.save(ck, str(out.with_suffix(".last.pt")))
        if score > best_score:
            best_score = score
            torch.save(ck, str(out))
            print(f"best model saved (score={score:.3f})", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
