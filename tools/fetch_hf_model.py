"""Параллельная загрузка файлов HF-репозитория (обходит медленный CDN).

  python tools/fetch_hf_model.py --repo BAAI/bge-m3 --dir D:/AutoDJModels/bge-m3 \
      --files config.json tokenizer.json tokenizer_config.json \
      special_tokens_map.json sentencepiece.bpe.model model.safetensors
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import os
import time
from pathlib import Path

import requests


def fetch_file(repo: str, name: str, dest: Path, workers: int = 40,
               chunk: int = 1024 * 1024) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    url = f"https://huggingface.co/{repo}/resolve/main/{name}"
    out = dest / name
    h = requests.head(url, allow_redirects=True, timeout=30)
    h.raise_for_status()
    total = int(h.headers.get("content-length") or 0)
    if total <= 8 * 1024 * 1024 or "model" not in name.lower() and total < 20 * 1024 * 1024:
        r = requests.get(url, timeout=180)
        r.raise_for_status()
        out.write_bytes(r.content)
        print(f"ok {name} {len(r.content)} B", flush=True)
        return
    if out.exists() and out.stat().st_size == total:
        print(f"skip {name} (already {total / 1e6:.1f} MB)", flush=True)
        return
    part = dest / (name + ".part")
    with open(part, "wb") as f:
        f.truncate(total)
    ranges = [(a, min(total - 1, a + chunk - 1)) for a in range(0, total, chunk)]
    print(f"{name}: {total / 1e6:.1f} MB, chunks={len(ranges)}, workers={workers}", flush=True)
    t0 = time.time()
    done = 0
    ok_n = 0

    def one(rg):
        a, b = rg
        last = None
        for attempt in range(8):
            try:
                rr = requests.get(url, headers={"Range": f"bytes={a}-{b}"},
                                  timeout=180)
                if rr.status_code in (200, 206) and len(rr.content) == b - a + 1:
                    return a, rr.content
                last = f"HTTP {rr.status_code} len {len(rr.content)}"
            except Exception as e:  # noqa: BLE001
                last = str(e)
            time.sleep(1.5 * (attempt + 1))
        raise RuntimeError(f"range {a}-{b}: {last}")

    with open(part, "r+b") as f, cf.ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(one, rg) for rg in ranges]
        for fut in cf.as_completed(futs):
            a, data = fut.result()
            f.seek(a)
            f.write(data)
            done += len(data)
            ok_n += 1
            if ok_n % 100 == 0 or done >= total:
                el = max(0.1, time.time() - t0)
                print(f"  {name}: {done / 1e6:.1f}/{total / 1e6:.1f} MB "
                      f"({done / el / 1e6:.1f} MB/s)", flush=True)
    os.replace(part, out)
    print(f"done {name} {total / 1e6:.1f} MB in {time.time() - t0:.0f}s", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--dir", required=True)
    ap.add_argument("--files", nargs="+", required=True)
    ap.add_argument("--workers", type=int, default=40)
    args = ap.parse_args()
    dest = Path(args.dir)
    for name in args.files:
        fetch_file(args.repo, name, dest, workers=args.workers)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
