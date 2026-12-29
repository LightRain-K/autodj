"""Инкрементальные смысловые эмбеддинги для новых треков (авто-библиотека).

- CLAP audio (`data/vibe_audio.npz`): 3 окна по 10 с, средний нормированный
  вектор (как tools/build_vibe_index.py).
- bge-m3 текст (`data/text_index.npz`): doc из названия/описания/текста.
Тяжёлые модели грузятся лениво только при реальном новом треке.
"""
from __future__ import annotations

import os
import sqlite3
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
FRACTIONS = (0.2, 0.5, 0.8)
SR = 48000


def _load_npz_map(path: Path, vec_key: str = "emb"):
    if not path.exists():
        return [], {}, np.zeros((0, 0), np.float32)
    z = np.load(str(path), allow_pickle=False)
    keys = [str(k).replace("\\", "/").lower() for k in z["keys"]]
    vec = np.asarray(z[vec_key], np.float32)
    return keys, {k: i for i, k in enumerate(keys)}, vec


_CLAP_STATE: dict = {}


def _clap_encoder():
    if _CLAP_STATE.get("model") is not None:
        return (_CLAP_STATE["model"], _CLAP_STATE["proc"],
                _CLAP_STATE["torch"], _CLAP_STATE["dev"])
    from .torch_env import ensure_torch

    torch = ensure_torch()
    try:
        from .lyrics import setup_cuda_dll_dirs

        setup_cuda_dll_dirs()
    except Exception:  # noqa: BLE001
        pass
    from transformers import ClapModel, ClapProcessor

    name = "laion/clap-htsat-unfused"
    sources: list[str] = []
    try:
        from . import models_manager

        local = models_manager.component_path("clap_audio")
        if local is not None:
            sources.append(str(local))
    except Exception:  # noqa: BLE001
        pass
    sources.append(name)
    last_err: Exception | None = None
    model = proc = None
    for src in sources:
        try:
            model = ClapModel.from_pretrained(src, local_files_only=True)
            proc = ClapProcessor.from_pretrained(src, local_files_only=True)
            break
        except Exception as e:  # noqa: BLE001
            last_err = e
            model = proc = None
    if model is None or proc is None:
        raise RuntimeError(f"CLAP недоступен ({last_err})")
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(dev).eval()
    _CLAP_STATE.update({"model": model, "proc": proc,
                        "torch": torch, "dev": dev})
    return model, proc, torch, dev


def _load_window(path: str, center: float) -> np.ndarray:
    import librosa
    import soundfile as sf

    need = int(round(10.0 * SR))
    try:
        with sf.SoundFile(path) as f:
            sr0 = int(f.samplerate)
            n0 = int(round(10.0 * sr0))
            f.seek(min(max(0, int((center - 5.0) * sr0)),
                       max(0, f.frames - 1)))
            y = f.read(n0, dtype="float32", always_2d=False)
        if getattr(y, "ndim", 1) > 1:
            y = y.mean(axis=1)
        y = np.asarray(y, np.float32)
        if sr0 != SR and y.size:
            y = librosa.resample(y, orig_sr=sr0, target_sr=SR)
    except Exception:  # noqa: BLE001
        # форматы вроде m4a/aac/wma/ape читаем единым ffmpeg-путём
        from .audio import load_mono

        full = np.asarray(load_mono(path, SR), np.float32)
        st0 = int(max(0.0, min((center - 5.0) * SR,
                               max(0.0, full.size - need))))
        y = full[st0:st0 + need]
    y = y[:need] if y.size >= need else np.pad(y, (0, need - y.size))
    pk = float(np.max(np.abs(y))) if y.size else 0.0
    if pk > 1e-6:
        y = y * (0.9 / pk)
    return np.ascontiguousarray(y, np.float32)


def clap_audio_embed(path: str | Path, duration: float) -> np.ndarray:
    model, proc, torch, dev = _clap_encoder()
    waves = [_load_window(str(path), min(max(5.0, float(duration) * fr),
                                         max(5.0, float(duration) - 5.0)))
             for fr in FRACTIONS]
    with torch.no_grad():
        inp = proc(audio=waves, sampling_rate=SR, return_tensors="pt")
        inp = {k: v.to(dev) for k, v in inp.items() if hasattr(v, "to")}
        out = model.get_audio_features(**inp)
        e = out.pooler_output if hasattr(out, "pooler_output") else out
        e = torch.nn.functional.normalize(e, dim=-1).cpu().numpy()
    avg = e.mean(axis=0)
    return (avg / max(1e-9, float(np.linalg.norm(avg)))).astype(np.float32)


def update_vibe_audio(key: str, abs_path: str, duration: float,
                      npz_path: Path | None = None) -> bool:
    path = npz_path or (DATA / "vibe_audio.npz")
    try:
        vec = clap_audio_embed(abs_path, duration)
    except Exception as e:  # noqa: BLE001
        print("CLAP-эмбеддинг нового трека не готов:", e, flush=True)
        return False
    keys, pos, emb = _load_npz_map(path)
    if not keys:
        # чистый индекс/новая установка: создаём с первого трека
        _atomic_savez(path, keys=np.array([key]),
                      emb=vec.reshape(1, -1).astype(np.float32))
        return True
    if key in pos:
        emb[pos[key]] = vec
    else:
        keys.append(key)
        emb = np.vstack([emb, vec.reshape(1, -1)])
    _atomic_savez(path, keys=np.array(keys), emb=emb.astype(np.float32))
    return True


def _text_encoder():
    from .text_embed import BgeEncoder

    return BgeEncoder(device="cpu")


def _atomic_savez(path: Path, **arrays) -> None:
    """Атомарная запись npz (чтобы не побить индекс при обрыве/отмене)."""
    import tempfile

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(suffix=".npz", dir=str(path.parent))
    os.close(fd)
    try:
        with open(tmp, "wb") as f:
            np.savez_compressed(f, **arrays)
        import time as _time

        for attempt in range(6):
            try:
                os.replace(tmp, path)
                break
            except PermissionError:
                if attempt >= 5:
                    raise
                _time.sleep(0.15 * (attempt + 1))
    finally:
        try:
            if os.path.exists(tmp):
                os.remove(tmp)
        except OSError:
            pass


def _mert_windows(abs_path: str, win_s: float = 10.0,
                  n_win: int = 3, sr: int = 24000) -> list[np.ndarray] | None:
    try:
        import soundfile as sf
        from scipy.signal import resample_poly

        try:
            info = sf.info(abs_path)
            dur = info.frames / max(1, info.samplerate)
            start = max(0.0, min(dur - win_s * n_win, dur * 0.25))
            with sf.SoundFile(abs_path) as f:
                f.seek(min(int(start * info.samplerate), max(0, len(f) - 1)))
                y = f.read(int(win_s * n_win * info.samplerate),
                           dtype="float32", always_2d=True)
            y = y.mean(axis=1)
            if info.samplerate != sr:
                y = resample_poly(y, sr, info.samplerate).astype(np.float32)
        except Exception:  # noqa: BLE001
            from .audio import load_mono

            y = np.asarray(load_mono(abs_path, sr), np.float32)
            dur = y.size / float(sr)
            start = max(0.0, min(dur - win_s * n_win, dur * 0.25))
            y = y[int(start * sr):int((start + win_s * n_win) * sr)]
        n = int(win_s * sr)
        out = []
        for i in range(n_win):
            seg = y[i * n:(i + 1) * n]
            if seg.size < n:
                seg = np.pad(seg, (0, n - seg.size))
            out.append(np.ascontiguousarray(seg[:n], np.float32))
        return out
    except Exception:  # noqa: BLE001
        return None


def update_mert_vectors(rows: list[dict], data_dir: Path | None = None) -> int:
    """Досчитать MERT-эмбеддинги для новых треков (library_mert*.npz).

    Нужны для архетипов, ролей, вайбов и планировщика. Пустые/битые файлы
    пропускаются; существующие записи сохраняются.
    """
    base = Path(data_dir or DATA)
    if not rows:
        return 0
    from . import paths as paths_mod

    try:
        from . import embed
    except Exception as e:  # noqa: BLE001
        print("MERT-эмбеддинги недоступны:", e, flush=True)
        return 0
    a_path = base / "library_mert_audio.npz"
    m_path = base / "library_mert.npz"
    if not a_path.exists():
        return 0
    za = np.load(str(a_path), allow_pickle=False)
    try:
        a_ids = [str(k).replace("\\", "/") for k in za["ids"]]
        a_vec = np.asarray(za["vec"], np.float32)
        a_win = np.asarray(za["win"], np.float32)
    finally:
        za.close()
    a_pos = {k.lower(): i for i, k in enumerate(a_ids)}
    m_ids: list[str] = []
    m_vec = np.zeros((0, 0), np.float32)
    m_pos = {}
    if m_path.exists():
        zm = np.load(str(m_path), allow_pickle=False)
        try:
            m_ids = [str(k).replace("\\", "/") for k in zm["ids"]]
            m_vec = np.asarray(zm["vec"], np.float32)
        finally:
            zm.close()
        m_pos = {k.lower(): i for i, k in enumerate(m_ids)}
    todo: list[tuple[dict, str]] = []
    for r in rows:
        tid = r.get("id")
        if tid is None:
            continue
        rel = str(r.get("path") or "").replace("\\", "/")
        if not rel:
            continue
        low = rel.lower()
        if low in a_pos and low in m_pos:
            continue
        todo.append((r, rel))
    if not todo:
        return 0
    torch = None
    try:
        from .torch_env import ensure_torch

        torch = ensure_torch()
        try:
            from .lyrics import setup_cuda_dll_dirs

            setup_cuda_dll_dirs()
        except Exception:  # noqa: BLE001
            pass
        device = "cpu"
        if torch.cuda.is_available():
            try:
                free, _total = torch.cuda.mem_get_info()
                # оставляем запас для приложения/llama-server
                if free >= 1800 * 1024 * 1024:
                    device = "cuda"
            except Exception:  # noqa: BLE001
                device = "cuda"
    except Exception:  # noqa: BLE001
        device = "cpu"
    added = 0
    new_a_ids = list(a_ids)
    new_a_vec = list(a_vec)
    new_a_win = list(a_win)
    new_m_ids = list(m_ids)
    new_m_vec = list(m_vec) if m_vec.size else []
    for r, rel in todo:
        abs_p = paths_mod.to_abs(rel)
        if not abs_p.exists():
            continue
        ch = _mert_windows(str(abs_p))
        if not ch:
            continue
        try:
            v = embed.embed_arrays(ch, device=device, batch_size=8)
        except Exception as e:  # noqa: BLE001
            print(f"MERT нового трека не готов ({rel}): {e}", flush=True)
            # при ошибке CUDA пробуем CPU один раз
            if device == "cuda":
                try:
                    device = "cpu"
                    v = embed.embed_arrays(ch, device="cpu", batch_size=4)
                except Exception:  # noqa: BLE001
                    continue
            else:
                continue
        v = np.asarray(v, np.float32)
        mean = v.mean(axis=0)
        mean = mean / max(1e-9, float(np.linalg.norm(mean)))
        rec = str(r.get("path") or "").replace("\\", "/")
        low = rec.lower()
        if low in a_pos:
            i = a_pos[low]
            new_a_vec[i] = mean.astype(np.float32)
            if new_a_win[i].shape == v.shape:
                new_a_win[i] = v
        else:
            a_pos[low] = len(new_a_ids)
            new_a_ids.append(rec)
            new_a_vec.append(mean.astype(np.float32))
            new_a_win.append(v)
        if m_vec.size:
            if low in m_pos:
                new_m_vec[m_pos[low]] = mean.astype(np.float32)
            else:
                m_pos[low] = len(new_m_ids)
                new_m_ids.append(rec)
                new_m_vec.append(mean.astype(np.float32))
        added += 1
    if not added:
        return 0
    _atomic_savez(
        a_path,
        ids=np.array(new_a_ids),
        vec=np.stack([np.asarray(x, np.float32) for x in new_a_vec]).astype(np.float32),
        win=np.stack([np.asarray(x, np.float32) for x in new_a_win]).astype(np.float32),
    )
    if m_vec.size:
        _atomic_savez(
            m_path,
            ids=np.array(new_m_ids),
            vec=np.stack([np.asarray(x, np.float32) for x in new_m_vec]).astype(np.float32),
        )
    elif new_a_ids:
        # library_mert.npz отсутствовал — создаём из актуальных audio MERT
        try:
            _atomic_savez(
                m_path,
                ids=np.array(new_a_ids),
                vec=np.stack([np.asarray(x, np.float32)
                              for x in new_a_vec]).astype(np.float32),
            )
        except Exception:  # noqa: BLE001
            pass
    try:
        free_cache = getattr(torch, "cuda", None) if torch is not None else None
        if free_cache is not None and free_cache.is_available():
            free_cache.empty_cache()
    except Exception:  # noqa: BLE001
        pass
    return added


def update_text_index(rows: list[dict], lyrics_map: dict, db_ids: list[int],
                      npz_path: Path | None = None) -> int:
    path = npz_path or (DATA / "text_index.npz")
    try:
        ids_list: list[int] = []
        keys: list[str] = []
        pos: dict[str, int] = {}
        emb = np.zeros((0, 0), np.float32)
        if path.exists():
            z0 = np.load(str(path), allow_pickle=False)
            try:
                ids_list = [int(x) for x in (z0["ids"] if "ids" in z0.files else [])]
            finally:
                z0.close()
            keys, pos, emb = _load_npz_map(path)
        from . import text_embed

        enc = _text_encoder()
        docs = [text_embed.track_doc(r, lyrics_map.get(str(r.get("id"))))
                for r in rows]
        if not docs:
            return 0
        vecs = enc.encode(docs)
        written = 0
        for r, vid, v in zip(rows, db_ids, vecs):
            k = text_embed.norm_key(r)
            v = np.asarray(v, np.float32)
            if k in pos:
                emb[pos[k]] = v
            else:
                if not keys:
                    emb = v.reshape(1, -1).astype(np.float32)
                else:
                    emb = np.vstack([emb, v.reshape(1, -1)])
                pos[k] = len(keys)
                keys.append(k)
                ids_list.append(int(vid))
            written += 1
        if keys and written:
            _atomic_savez(path, keys=np.array(keys),
                          ids=np.asarray(ids_list, dtype=np.int64),
                          emb=np.asarray(emb, np.float32))
        return int(written)
    except Exception as e:  # noqa: BLE001
        print("bge-эмбеддинг нового трека не готов:", e, flush=True)
        return 0


def update_sound_cards(db_path: str | Path, rel_paths: list[str]) -> int:
    """Досчитать/обновить Sound Card для новых треков (без env-огибающих)."""
    import json
    import math

    rels = {str(p).replace("\\", "/").lower() for p in (rel_paths or []) if p}
    if not rels:
        return 0
    cards_path = DATA / "sound_cards.json"
    try:
        cards = json.loads(cards_path.read_text(encoding="utf-8")) if cards_path.exists() else {}
    except Exception:  # noqa: BLE001
        cards = {}
    try:
        idx_raw = json.loads((DATA / "library_index.json").read_text(encoding="utf-8"))
        idx = {str(k).replace("\\", "/").lower(): v for k, v in idx_raw.items()}
    except Exception:  # noqa: BLE001
        idx = {}
    try:
        from tools.build_sound_cards import (
            TARGET_LUFS, _clamp, _dance_proxy, _pulse_clarity, _quality,
            scan_audio,
        )
    except Exception as e:  # noqa: BLE001
        print("sound card builder недоступен:", e, flush=True)
        return 0
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    rows = []
    for r in conn.execute("SELECT * FROM tracks WHERE error IS NULL "
                          "AND kind='track' ORDER BY id"):
        k = str(r["path"]).replace("\\", "/").lower()
        if k in rels:
            rows.append(dict(r))
    conn.close()
    n = 0
    for r in rows:
        key = str(r["path"]).replace("\\", "/").lower()
        abs_p = ROOT / str(r["path"]).replace("\\", "/")
        try:
            from . import paths as paths_mod

            abs_p = paths_mod.to_abs(str(r["path"]).replace("\\", "/"))
        except Exception:  # noqa: BLE001
            pass
        if not abs_p.exists():
            continue
        tid, audio = scan_audio((int(r["id"]), key, str(abs_p)))
        if not audio.get("audio_ok"):
            continue
        li = idx.get(key) or {}
        env = {"has_env": False}
        lufs = audio.get("lufs")
        gain = (round(_clamp(TARGET_LUFS - float(lufs), -14.0, 14.0), 2)
                if lufs is not None else None)
        data_dir = ROOT / "data" / "stems" / "lib" / str(r["id"])
        has_stems = int((data_dir / "vocals.flac").exists()
                        and (data_dir / "no_vocals.flac").exists())
        card = {
            "id": r.get("id"), "path": str(r["path"]).replace("\\", "/"),
            "mtime": r.get("mtime"),
            "name": None, "artist": None,
            "bpm": r.get("bpm"), "camelot": r.get("camelot"),
            "key_conf": r.get("key_conf"), "duration": r.get("duration"),
            "bpm_conf": r.get("bpm_conf"), "fit": r.get("fit"),
            "grid_stability_ms": r.get("grid_stability_ms"),
            "has_stems": has_stems,
            "sections_json": r.get("sections_json"),
            "mix_in": r.get("mix_in"), "mix_out": r.get("mix_out"),
            "drop_at": r.get("drop_at"),
            "energy_index": li.get("energy") if li.get("energy") is not None
            else _clamp(float(r.get("energy_mean") or 0.0) / 0.4, 0.0, 1.0),
            "vocal_index": li.get("vocal"),
            "low": li.get("low"), "mid": li.get("mid"), "high": li.get("high"),
            **{kk: audio.get(kk) for kk in (
                "lufs", "peak_dbfs", "rms_dbfs", "crest_db", "dyn_db",
                "active_ratio", "clip_frac", "sr", "channels", "subtype",
                "audio_ok")},
            "gain_to_target_db": gain,
            **env,
            "pulse_clarity": _pulse_clarity(r),
            "dance_proxy": _dance_proxy(
                r, li, {"has_env": False, "flux_mean": 0.0,
                        "low_share": float(li.get("low") or 0.0)}),
        }
        card["quality"] = _quality(r, audio)
        cards[key] = card
        n += 1
    if n:
        from .atomic_io import atomic_write_text

        atomic_write_text(cards_path, json.dumps(cards, ensure_ascii=False))
    return n


def _schedule_vibe_rebuild(db_path: str | Path) -> bool:
    """Пересчитать `data/track_vibes.npz` в фоне после пополнения библиотеки.

    Вайб-оценки нужны шаблонам/чату; делаем в отдельном процессе, чтобы не
    блокировать UI/скан. Запускаем только для боевой library.db (не tmp-БД
    тестов) и без AUTODJ_NO_VIBE_REBUILD.
    """
    try:
        if os.environ.get("AUTODJ_NO_VIBE_REBUILD"):
            return False
        if Path(db_path).resolve() != (ROOT / "library.db").resolve():
            return False
        script = ROOT / "tools" / "build_track_vibes.py"
        if not script.exists():
            return False
        import subprocess
        import sys
        import threading

        def _run():
            try:
                logp = DATA / "track_vibes_build.log"
                with logp.open("a", encoding="utf-8", errors="replace") as lf:
                    env = dict(os.environ)
                    env["PYTHONUTF8"] = "1"
                    flags = (getattr(subprocess, "CREATE_NO_WINDOW", 0)
                             if os.name == "nt" else 0)
                    subprocess.run(
                        [sys.executable, "-X", "utf8", str(script)],
                        cwd=str(ROOT), env=env, stdout=lf,
                        stderr=subprocess.STDOUT, creationflags=flags,
                        timeout=900, check=False)
            except Exception:  # noqa: BLE001
                pass

        threading.Thread(target=_run, name="vibe-rebuild", daemon=True).start()
        return True
    except Exception:  # noqa: BLE001
        return False


def update_from_db(db_path: str | Path, rel_paths: list[str]) -> dict:
    """Обновить CLAP/bge/sound card для новых треков из БД."""
    rels = {str(p).replace("\\", "/").lower() for p in (rel_paths or []) if p}
    if not rels:
        return {"clap": 0, "text": 0, "cards": 0}
    from . import lyrics as lyr_mod

    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    rows = [dict(r) for r in conn.execute(
        "SELECT id, path, duration FROM tracks WHERE error IS NULL AND "
        "kind='track' ORDER BY id")]
    lmap = {}
    for r in rows:
        if str(r["path"]).replace("\\", "/").lower() in rels:
            lyr = lyr_mod.load_lyrics(conn, int(r["id"]))
            if lyr:
                lmap[str(r["id"])] = lyr
    conn.close()
    new_rows = [r for r in rows
                if str(r["path"]).replace("\\", "/").lower() in rels]
    n_clap = 0
    for r in new_rows:
        rel = str(r["path"]).replace("\\", "/")
        abs_p = ROOT / rel
        try:
            from . import paths as paths_mod

            abs_p = paths_mod.to_abs(rel)
        except Exception:  # noqa: BLE001
            pass
        if abs_p.exists():
            k = rel.lower()
            if update_vibe_audio(k, str(abs_p), float(r.get("duration") or 0)):
                n_clap += 1
    n_text = update_text_index(new_rows, lmap, [int(r["id"]) for r in new_rows])
    n_mert = 0
    try:
        n_mert = update_mert_vectors(new_rows)
    except Exception as e:  # noqa: BLE001
        print("MERT нового трека не готов:", e, flush=True)
    tmp = 0
    try:
        tmp = update_sound_cards(db_path, rel_paths)
    except Exception as e:  # noqa: BLE001
        print("sound card нового трека не готов:", e, flush=True)
    if n_clap or n_text or tmp or n_mert:
        _schedule_vibe_rebuild(db_path)
    return {"clap": n_clap, "text": n_text, "cards": tmp, "mert": n_mert}
