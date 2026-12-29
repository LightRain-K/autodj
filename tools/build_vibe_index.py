"""Собирает CLAP-эмбеддинги аудио библиотеки для вайб-подбора.

Запуск (нужен torch/transformers из robot/.venv, см. autodj.torch_env):
    .venv\\Scripts\\python.exe -X utf8 tools\\build_vibe_index.py

Читает `data/library_index.json` (513 треков), для каждого берёт 3 окна по 10 с
(20%, 50%, 80% длительности), считает CLAP-эмбеддинги `laion/clap-htsat-unfused`
и сохраняет средний нормированный вектор в `data/vibe_audio.npz`.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from autodj.torch_env import ensure_torch  # noqa: E402

SR = 48000
WIN = 10.0
FRACTIONS = (0.2, 0.5, 0.8)


def _load_window(path: str, center: float) -> np.ndarray:
    """10 с моно 48 кГц вокруг center; быстрое чтение через soundfile."""
    import librosa
    import soundfile as sf

    with sf.SoundFile(path) as f:
        sr0 = int(f.samplerate)
        n0 = int(round(WIN * sr0))
        start = max(0, int(round((center - WIN / 2.0) * sr0)))
        f.seek(min(start, max(0, f.frames - 1)))
        y = f.read(n0, dtype="float32", always_2d=False)
    if getattr(y, "ndim", 1) > 1:
        y = y.mean(axis=1)
    y = np.asarray(y, np.float32)
    if sr0 != SR and y.size:
        y = librosa.resample(y, orig_sr=sr0, target_sr=SR)
    need = int(round(WIN * SR))
    if y.size < need:
        y = np.pad(y, (0, need - y.size))
    else:
        y = y[:need]
    y = np.nan_to_num(y, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    peak = float(np.max(np.abs(y))) if y.size else 0.0
    if peak > 1e-6:
        y = y * (0.9 / peak)
    return y.astype(np.float32)


def _load_track_windows(item):
    key, info = item
    dur = float(info.get("duration") or 0.0)
    path = key
    if not Path(path).exists():
        alt = ROOT / key
        if alt.exists():
            path = str(alt)
    waves = []
    for frac in FRACTIONS:
        center = min(max(WIN / 2.0, dur * frac), max(WIN / 2.0, dur - WIN / 2.0))
        try:
            w = _load_window(path, center)
        except Exception:
            import librosa

            y, _ = librosa.load(path, sr=SR, mono=True,
                                offset=max(0.0, center - WIN / 2.0),
                                duration=WIN)
            if y.size < int(WIN * SR):
                y = np.pad(y, (0, int(WIN * SR) - y.size))
            y = y[: int(WIN * SR)].astype(np.float32)
            peak = float(np.max(np.abs(y))) if y.size else 0.0
            if peak > 1e-6:
                y = y * (0.9 / peak)
            w = y.astype(np.float32)
        waves.append(w)
    return key, waves


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="laion/clap-htsat-unfused")
    ap.add_argument("--index", default=str(ROOT / "data" / "library_index.json"))
    ap.add_argument("--out", default=str(ROOT / "data" / "vibe_audio.npz"))
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    torch = ensure_torch()
    from transformers import ClapModel, ClapProcessor

    dev = args.device if (args.device == "cpu" or torch.cuda.is_available()) else "cpu"
    t0 = time.time()
    model = ClapModel.from_pretrained(args.model, local_files_only=True)
    proc = ClapProcessor.from_pretrained(args.model, local_files_only=True)
    model = model.to(dev).eval()
    print(f"CLAP {args.model} загружен на {dev} за {time.time() - t0:.1f}s", flush=True)

    index = json.loads(Path(args.index).read_text(encoding="utf-8"))
    items = list(index.items())
    if args.limit:
        items = items[: args.limit]
    n_tracks = len(items)
    print(f"треков: {n_tracks}; окна: {len(FRACTIONS)}x{WIN:.0f}s", flush=True)

    def norm(a):
        return a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-9)

    def embed(waves):
        with torch.no_grad():
            inp = proc(audio=waves, sampling_rate=SR, return_tensors="pt")
            inp = {k: v.to(dev) for k, v in inp.items() if hasattr(v, "to")}
            out = model.get_audio_features(**inp)
            e = out.pooler_output if hasattr(out, "pooler_output") else out
        return torch.nn.functional.normalize(e, dim=-1).cpu().numpy().astype(np.float32)

    keys: list[str] = []
    embs: list[np.ndarray] = []
    t0 = time.time()
    loader = ThreadPoolExecutor(max_workers=4)
    it = iter(items)
    pending = []

    def submit_more():
        while len(pending) < args.batch * 4:
            try:
                item = next(it)
            except StopIteration:
                break
            pending.append(loader.submit(_load_track_windows, item))

    def flush(ks, ws):
        if not ks:
            return
        # по 3 окна на трек; батч по args.batch треков
        for start in range(0, len(ks), args.batch):
            k_chunk = ks[start:start + args.batch]
            w_chunk = ws[start * len(FRACTIONS):
                         (start + len(k_chunk)) * len(FRACTIONS)]
            e = embed(w_chunk)
            for j in range(len(k_chunk)):
                chunk = e[j * len(FRACTIONS):(j + 1) * len(FRACTIONS)]
                avg = chunk.mean(axis=0)
                avg = avg / max(1e-9, float(np.linalg.norm(avg)))
                embs.append(avg.astype(np.float32))

    buf_keys: list[str] = []
    buf_waves: list[np.ndarray] = []
    submit_more()
    while pending:
        fut = pending.pop(0)
        try:
            key, waves = fut.result()
        except Exception as e:  # noqa: BLE001
            print("  пропуск трека:", type(e).__name__, e, flush=True)
            submit_more()
            continue
        keys.append(key.replace("\\", "/").lower())
        buf_keys.append(keys[-1])
        buf_waves.extend(waves)
        if len(buf_keys) >= args.batch:
            flush(buf_keys, buf_waves)
            buf_keys, buf_waves = [], []
        submit_more()
        if len(keys) % 25 == 0:
            el = time.time() - t0
            print(f"  {len(keys)}/{n_tracks} треков, {el:.0f}s "
                  f"({el / max(1, len(keys)) * 1000:.0f} мс/трек)", flush=True)
    if buf_keys:
        flush(buf_keys, buf_waves)
    loader.shutdown(wait=False)
    el = time.time() - t0
    print(f"  эмбеддинги: {len(embs)}/{len(keys)} треков за {el:.0f}s", flush=True)

    emb = np.stack(embs).astype(np.float32) if embs else np.zeros((0, 512), np.float32)
    keys = keys[: len(emb)]
    np.savez_compressed(args.out, keys=np.array(keys), emb=emb)
    meta = {
        "model": args.model, "n_tracks": int(len(keys)),
        "windows_per_track": len(FRACTIONS), "window_sec": WIN,
        "sr": SR, "fractions": list(FRACTIONS),
        "built_sec": round(time.time() - t0, 1),
        "file": args.out,
    }
    Path(args.out).with_name("vibe_audio_meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print("готово:", args.out, "треков", len(keys), "размерность", emb.shape,
          f"за {time.time() - t0:.0f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
