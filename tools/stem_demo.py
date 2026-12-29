"""Демо стемового сведения: обычный кроссфейд vs vocal-safe vs мэшап.

    python tools/stem_demo.py

Для пары из `data/stem_demo_pair.json` считает стемы (Demucs, GPU),
рендерит три версии перехода и печатает объективные метрики:
вокальное перекрытие, провал громкости, клики.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
ROBOT = Path(r"C:\Users\pc\robot\.venv\Scripts\python.exe")
STEMS = ROOT / "data" / "stems" / "demo"
SR = 44100


def _demucs(src: Path) -> tuple[np.ndarray, np.ndarray]:
    name = src.stem
    base = STEMS / "htdemucs" / name
    voc = base / "vocals.wav"
    no = base / "no_vocals.wav"
    if not (voc.exists() and no.exists()):
        STEMS.mkdir(parents=True, exist_ok=True)
        print(f"demucs: {src.name} ...", flush=True)
        r = subprocess.run(
            [str(ROBOT), "-m", "demucs", "-n", "htdemucs",
             "--two-stems=vocals", "-o", str(STEMS), str(src)],
            capture_output=True, text=True, encoding="utf-8",
            errors="replace")
        if r.returncode != 0 or not voc.exists():
            raise RuntimeError((r.stderr or "")[-400:])
    v, sr1 = sf.read(str(voc), dtype="float32", always_2d=True)
    n, sr2 = sf.read(str(no), dtype="float32", always_2d=True)
    if sr1 != SR or sr2 != SR:
        raise RuntimeError(f"samplerate {sr1}/{sr2}")
    return v, n


def _seg(y: np.ndarray, a: float, b: float) -> np.ndarray:
    i0 = max(0, int(a * SR))
    i1 = min(len(y), int(b * SR))
    out = y[i0:i1]
    if out.shape[0] < int((b - a) * SR):
        out = np.pad(out, ((0, int((b - a) * SR) - out.shape[0]), (0, 0)))
    return out


def _eq(n: int, rate: float = 1.0, rise: float = 0.0) -> np.ndarray:
    s = np.linspace(0.0, 1.0, n) ** max(0.2, rate)
    if rise > 0:
        s = np.clip(s / rise, 0.0, 1.0)
    return s


def _fade(y: np.ndarray, n: int, up: bool) -> np.ndarray:
    e = np.linspace(0.0 if up else 1.0, 1.0 if up else 0.0, n)
    e = (e ** 2 * (3 - 2 * e)).astype(np.float32)
    y = y.copy()
    y[:n] *= e[:, None]
    return y


def _metric(y: np.ndarray, va: np.ndarray, vb: np.ndarray, gav, gbv,
            start: int, length: int, la=None, lb=None, gla=None,
            glb=None) -> dict:
    """Вокальное перекрытие и провал по окнам 50 мс."""
    i0 = max(0, int(start))
    i1 = min(len(y), i0 + int(length))
    y = y[i0:i1]
    va = va[i0:i1]
    vb = vb[i0:i1]
    gav = gav[i0:i1]
    gbv = gbv[i0:i1]
    n = min(len(y), len(va), len(vb))
    w = int(0.05 * SR)
    k = n // w
    if k < 2:
        return {}
    env = np.sqrt(np.mean(y[:k * w].reshape(k, w, -1) ** 2, axis=(1, 2)))
    ea = np.sqrt(np.mean((va[:k * w] * gav[:k * w, None]).reshape(
        k, w, 2) ** 2, axis=(1, 2)))
    eb = np.sqrt(np.mean((vb[:k * w] * gbv[:k * w, None]).reshape(
        k, w, 2) ** 2, axis=(1, 2)))
    vocal = float(np.mean(np.minimum(ea, eb)) /
                  (np.mean(np.maximum(ea, eb)) + 1e-6))
    dip = float(1.0 - env.min() / (env.max() + 1e-6))
    out = {"vocal_overlap": round(vocal, 4), "dip": round(dip, 3),
           "rms": round(float(np.sqrt(np.mean(y ** 2))), 4)}
    if la is not None and lb is not None and gla is not None and glb is not None:
        la = la[i0:i1]
        lb = lb[i0:i1]
        gla = gla[i0:i1]
        glb = glb[i0:i1]
        la_ = np.sqrt(np.mean((la[:k * w] * gla[:k * w, None]).reshape(
            k, w, 2) ** 2, axis=(1, 2)))
        lb_ = np.sqrt(np.mean((lb[:k * w] * glb[:k * w, None]).reshape(
            k, w, 2) ** 2, axis=(1, 2)))
        out["bass_overlap"] = round(float(
            np.mean(np.minimum(la_, lb_)) /
            (np.mean(np.maximum(la_, lb_)) + 1e-6)), 4)
    return out


def main() -> int:
    cfg = json.loads(Path("data/stem_demo_pair.json").read_text(
        encoding="utf-8"))
    pa = ROOT / cfg["a"]
    pb = ROOT / cfg["b"]
    print("A:", pa.name, "| B:", pb.name, flush=True)
    av, ai = _demucs(pa)
    bv, bi = _demucs(pb)
    bpm = float(cfg["bpm"])
    bar = 4 * 60.0 / bpm
    fade = 4.0 * bar
    point = float(cfg["point"])
    start_b = float(cfg["start_b"])
    a_meta = {"bpm": bpm, "grid_offset": 0.0}
    b_meta = {"bpm": bpm, "grid_offset": 0.0}
    try:
        from autodj import db as dbmod

        conn = dbmod.connect("library.db")
        for key, path in (("a", cfg["a"]), ("b", cfg["b"])):
            row = conn.execute(
                "SELECT * FROM tracks WHERE path = ?", (path,)).fetchone()
            if row is not None:
                meta = dict(row)
                meta["bpm"] = float(meta.get("bpm") or bpm)
                if key == "a":
                    a_meta = meta
                else:
                    b_meta = meta
    except Exception as e:  # noqa: BLE001
        print(f"meta: {type(e).__name__}: {e}")
    from autodj.align_fix import fix_timing

    fixed = fix_timing(a_meta, b_meta, point, start_b, None,
                       float(a_meta.get("bpm") or bpm),
                       float(b_meta.get("bpm") or bpm))
    point = fixed["point"]
    start_b = fixed["start_b"]
    print(f"aligned: point={point:.2f} start_b={start_b:.2f}", flush=True)
    n = int(fade * SR)
    s = _eq(n)
    ga = np.cos(s * np.pi / 2)
    gb = np.sin(s * np.pi / 2)

    A_full = ai + av
    B_full = bi + bv
    base = np.zeros((n, 2), np.float32)
    # 0.4 бара до перехода и 1 бар после — чтобы слышать контекст
    pre = int(0.4 * bar * SR)
    post = int(1.0 * bar * SR)
    total = pre + n + post
    out_plain = np.zeros((total, 2), np.float32)
    out_safe = np.zeros((total, 2), np.float32)
    out_mash = np.zeros((total, 2), np.float32)
    a_ctx = _seg(A_full, point - pre / SR, point + fade + post / SR)
    b_ctx_v = _seg(bv, start_b - pre / SR, start_b + fade + post / SR)
    b_ctx_i = _seg(bi, start_b - pre / SR, start_b + fade + post / SR)
    a_ctx_i = _seg(ai, point - pre / SR, point + fade + post / SR)
    a_ctx_v = _seg(av, point - pre / SR, point + fade + post / SR)
    L = min(total, len(a_ctx), len(b_ctx_v), len(b_ctx_i))
    ga_f = np.ones(L)
    gb_f = np.zeros(L)
    ga_f[pre:pre + n] = ga
    gb_f[pre:pre + n] = gb
    if pre + n < L:
        ga_f[pre + n:] = 0.0
        gb_f[pre + n:] = 1.0
    # обычный кроссфейд полными треками
    out_plain[:L] = (a_ctx[:L] * ga_f[:, None]
                     + (b_ctx_i[:L] + b_ctx_v[:L]) * gb_f[:, None])
    # бас-своп: низ A уходит до входа низа B (иначе «режет» на стыке)
    from scipy.signal import butter, sosfilt

    sos = butter(2, 120.0, "low", fs=SR, output="sos")
    lo_a = sosfilt(sos, ai, axis=0).astype(np.float32)
    hi_a = (ai - lo_a).astype(np.float32)
    lo_b = sosfilt(sos, bi, axis=0).astype(np.float32)
    hi_b = (bi - lo_b).astype(np.float32)
    a_lo_ctx = _seg(lo_a, point - pre / SR, point + fade + post / SR)
    a_hi_ctx = _seg(hi_a, point - pre / SR, point + fade + post / SR)
    b_lo_ctx = _seg(lo_b, start_b - pre / SR, start_b + fade + post / SR)
    b_hi_ctx = _seg(hi_b, start_b - pre / SR, start_b + fade + post / SR)
    t = np.arange(L, dtype=np.float32)
    bal0 = pre + 0.18 * n
    bal1 = pre + 0.55 * n
    bbl0 = pre + 0.45 * n
    bbl1 = pre + 0.85 * n
    gAlo = 1.0 - np.clip((t - bal0) / max(1.0, bal1 - bal0), 0.0, 1.0)
    gBlo = np.clip((t - bbl0) / max(1.0, bbl1 - bbl0), 0.0, 1.0)
    gAlo = gAlo * gAlo * (3 - 2 * gAlo)
    gBlo = gBlo * gBlo * (3 - 2 * gBlo)
    # vocal_swap: инструменталы — обычный кроссфейд, вокалы перекрещиваются
    # в середине перехода по equal-power, чтобы не было ни дыры, ни наложения
    tv0 = pre + 0.15 * n
    tv1 = pre + 0.85 * n
    vc = np.clip((t - tv0) / max(1.0, tv1 - tv0), 0.0, 1.0)
    vc = vc * vc * (3 - 2 * vc)
    gav = np.cos(vc * np.pi / 2)
    gbv = np.sin(vc * np.pi / 2)
    out_safe[:L] = (a_hi_ctx[:L] * ga_f[:, None]
                    + a_lo_ctx[:L] * gAlo[:, None]
                    + a_ctx_v[:L] * gav[:, None]
                    + b_hi_ctx[:L] * gb_f[:, None]
                    + b_lo_ctx[:L] * gBlo[:, None]
                    + b_ctx_v[:L] * gbv[:, None])
    # мэшап: B-вокал (акапелла) входит раньше, инструментал B — во второй половине
    gbv_m = np.clip((t - pre) / max(1.0, 0.5 * n), 0.0, 1.0)
    gbv_m = gbv_m * gbv_m * (3 - 2 * gbv_m)
    gbi_m = np.clip((t - pre - 0.5 * n) / max(1.0, 0.5 * n), 0.0, 1.0)
    gbi_m = gbi_m * gbi_m * (3 - 2 * gbi_m)
    gbv_m[pre + n:] = 1.0
    gbi_m[pre + n:] = 1.0
    out_mash[:L] = (a_hi_ctx[:L] * ga_f[:, None]
                    + a_lo_ctx[:L] * gAlo[:, None]
                    + a_ctx_v[:L] * gav[:, None]
                    + b_ctx_v[:L] * gbv_m[:, None]
                    + b_hi_ctx[:L] * gbi_m[:, None]
                    + b_lo_ctx[:L] * (gbi_m * gBlo)[:, None])

    rows = {}
    for name, y, gv_a, gv_b, gla, glb in (
            ("plain", out_plain, ga_f, gb_f, ga_f, gb_f),
            ("vocal_safe", out_safe, gav, gbv, gAlo, gBlo),
            ("mashup", out_mash, gav, gbv_m, gAlo, gBlo)):
        p = Path("data") / f"stem_demo_{name}.flac"
        sf.write(str(p), np.clip(y, -1.0, 1.0), SR)
        rows[name] = _metric(y, a_ctx_v, b_ctx_v, gv_a, gv_b, pre, n,
                             la=a_lo_ctx, lb=b_lo_ctx, gla=gla, glb=glb)
        rows[name]["file"] = str(p)
    print(json.dumps(rows, ensure_ascii=False, indent=1))
    Path("data/stem_demo_metrics.json").write_text(
        json.dumps(rows, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
