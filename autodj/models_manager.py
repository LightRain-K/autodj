"""Модели и локальные компоненты autodj: статус и авто-скачивание.

Приложение должно быть переносимым: на новой машине пользователь выбирает
папку с музыкой, а тяжёлые модели докачиваются из интерфейса в `models/`
рядом с приложением. В dev-режиме, если уже есть `D:/AutoDJModels`, новые
файлы кладутся туда же (чтобы не занимать C:).

Компоненты:
- llama-server (CUDA) — локальный движок 9B, без LM Studio;
- Qwen3.5-9B Q4_K_M (unsloth/Qwen3.5-9B-GGUF) — основной Директор;
- bge-m3 (BAAI/bge-m3) — смысл/вайбы/тематика;
- Whisper large-v3-turbo (faster-whisper) — тексты песен для новых треков;
- Qwen3-4B-Instruct-2507 HF + conductor LoRA — опциональный fallback.

Скачивание идёт потоково, с докачкой `.part`, прогрессом и отменой.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import sys
import time
from pathlib import Path
from urllib.parse import quote

ROOT = Path(__file__).resolve().parents[1]
HF_API = "https://huggingface.co/api/models/{repo}"
HF_RESOLVE = "https://huggingface.co/{repo}/resolve/main/{file}"


class DownloadCancelled(RuntimeError):
    pass


def _app_root() -> Path:
    try:
        from .paths import app_dir

        return Path(app_dir())
    except Exception:  # noqa: BLE001
        return ROOT


def models_root() -> Path:
    """Куда класть/где искать модели в переносимом режиме и в dev."""
    env = os.environ.get("AUTODJ_MODELS_DIR")
    if env:
        return Path(env)
    app = _app_root()
    local_models = app / "models"
    if getattr(sys, "frozen", False) or local_models.exists():
        return local_models
    if os.name == "nt" and Path("D:/AutoDJModels").exists():
        return Path("D:/AutoDJModels")
    return local_models


def _is_legacy_models_root(root: Path) -> bool:
    try:
        return (not getattr(sys, "frozen", False)
                and root.resolve() == Path("D:/AutoDJModels").resolve())
    except Exception:  # noqa: BLE001
        return False


# ожидаемые размеры (МБ) для карточки; фактические — из HF API/заголовков
COMPONENTS: list[dict] = [
    {
        "id": "llama_runtime",
        "title": "llama-server (CUDA)",
        "desc": "Локальный движок для 9B-Директора — без LM Studio и внешних серверов.",
        "required": True, "size_mb": 210, "downloadable": False,
    },
    {
        "id": "director_9b",
        "title": "Qwen3.5-9B Q4_K_M — Директор",
        "desc": "Основной мозг вечера: понимает запрос, ведёт фазы, отвечает в чате.",
        "required": True, "size_mb": 5420, "downloadable": True,
        "repo": "unsloth/Qwen3.5-9B-GGUF",
        "files": ["Qwen3.5-9B-Q4_K_M.gguf"], "kind": "gguf",
    },
    {
        "id": "bge_m3",
        "title": "bge-m3 — смысл и вайбы",
        "desc": "Семантический поиск, темы, вайб-фасеты и подбор по описанию.",
        "required": True, "size_mb": 2290, "downloadable": True,
        "repo": "BAAI/bge-m3", "kind": "bge",
        "ignore": r"(^\.git|^README|^imgs/|\.md$|\.png$|\.jpg$|\.webp$|"
                  r"colbert|sparse|onnx|openvino|msgpack|\.h5$|\.ot$)",
    },
    {
        "id": "whisper",
        "title": "Whisper large-v3-turbo — тексты песен",
        "desc": "Распознавание вокала для новых треков (смысл/темы/вайбы). "
                "Нужен для обогащения новой музыки.",
        "required": False, "size_mb": 1620, "downloadable": True,
        "repo": "mobiuslabsgmbh/faster-whisper-large-v3-turbo",
        "kind": "whisper",
        "ignore": r"(^\.git|^README|\.md$)",
    },
    {
        "id": "clap_audio",
        "title": "CLAP audio — вайбы и вовлечённость",
        "desc": "Аудио-эмбеддинги для вайбов и понимания звучания новых треков. "
                "Нужен при сканировании новой музыки.",
        "required": False, "size_mb": 620, "downloadable": True,
        "repo": "laion/clap-htsat-unfused", "kind": "hfdir",
        "ignore": r"(^\.git|^README|\.md$|\.png$|\.jpg$)",
    },
    {
        "id": "mert_audio",
        "title": "MERT-v1-95M — архетипы и роли",
        "desc": "Музыкальные эмбеддинги для архетипов, ролей и планировщика "
                "новых треков.",
        "required": False, "size_mb": 380, "downloadable": True,
        "repo": "m-a-p/MERT-v1-95M", "kind": "hfdir",
        "ignore": r"(^\.git|^README|\.md$|fairseq)",
    },
    {
        "id": "conductor_4b",
        "title": "Qwen3-4B-Instruct-2507 + LoRA (fallback)",
        "desc": "Опциональный запасной мозг, если 9B недоступен. Обычно не нужен.",
        "required": False, "size_mb": 8200, "downloadable": True,
        "repo": "Qwen/Qwen3-4B-Instruct-2507", "kind": "hf4b",
        "ignore": r"(^\.git|^README|\.md$|\.png$|\.jpg$|\.bin$|onnx|"
                  r"openvino|msgpack|\.h5$|flax|tf_)",
    },
    {
        "id": "director_lora_9b",
        "title": "LoRA Директора 9B (обучение)",
        "desc": "Дообученный адаптер 9B для точных действий и чата. "
                "Не скачивается — обучается локально.",
        "required": False, "size_mb": 170, "downloadable": False,
    },
]


def _component(cid: str) -> dict:
    for c in COMPONENTS:
        if c["id"] == cid:
            return c
    raise KeyError(cid)


def _bge_candidates() -> list[Path]:
    root = models_root()
    out = []
    for p in (root / "bge-m3", ROOT / "models" / "bge-m3",
              Path("D:/AutoDJModels/bge-m3"),
              Path.home() / "AutoDJModels" / "bge-m3"):
        if p not in out:
            out.append(p)
    return out


def _whisper_candidates() -> list[Path]:
    root = models_root()
    out = []
    for p in (root / "faster-whisper-large-v3-turbo",
              ROOT / "models" / "faster-whisper-large-v3-turbo",
              Path("D:/AutoDJModels/faster-whisper-large-v3-turbo"),
              Path.home() / "AutoDJModels" / "faster-whisper-large-v3-turbo"):
        if p not in out:
            out.append(p)
    return out


def _clap_candidates() -> list[Path]:
    root = models_root()
    out = []
    for p in (root / "clap-htsat-unfused", ROOT / "models" / "clap-htsat-unfused",
              Path("D:/AutoDJModels/clap-htsat-unfused"),
              Path.home() / "AutoDJModels" / "clap-htsat-unfused"):
        if p not in out:
            out.append(p)
    return out


def _mert_candidates() -> list[Path]:
    root = models_root()
    out = []
    for p in (root / "MERT-v1-95M", ROOT / "models" / "MERT-v1-95M",
              Path("D:/AutoDJModels/MERT-v1-95M"),
              Path.home() / "AutoDJModels" / "MERT-v1-95M"):
        if p not in out:
            out.append(p)
    return out


def _dir_size_mb(path: Path) -> float:
    try:
        if not path.exists():
            return 0.0
        if path.is_file():
            return path.stat().st_size / 1e6
        total = 0
        for p in path.rglob("*"):
            if p.is_file():
                total += p.stat().st_size
        return total / 1e6
    except OSError:
        return 0.0


def _weights_present(path: Path, min_bytes: int = 1024) -> bool:
    """Есть ли в папке модели непустые веса (не только config.json)."""
    try:
        if not path.is_dir():
            return False
        patterns = ("model*.safetensors", "pytorch_model*.bin",
                    "model.bin", "*.gguf")
        for pat in patterns:
            for f in path.glob(pat):
                try:
                    if f.is_file() and f.stat().st_size >= min_bytes:
                        return True
                except OSError:
                    continue
    except OSError:
        return False
    return False


def component_path(cid: str) -> Path | None:
    """Фактический путь установленного компонента (или None)."""
    if cid == "llama_runtime":
        try:
            from . import llama_runtime as lr

            return lr.exe_path()
        except Exception:  # noqa: BLE001
            return None
    if cid == "director_9b":
        try:
            from . import llama_runtime as lr

            p = lr.model_path()
            return p if p is not None else None
        except Exception:  # noqa: BLE001
            return None
    if cid == "bge_m3":
        for p in _bge_candidates():
            if (p / "config.json").exists() and _weights_present(p):
                return p
        return None
    if cid == "whisper":
        for p in _whisper_candidates():
            try:
                if ((p / "config.json").exists()
                        and (p / "model.bin").exists()
                        and (p / "model.bin").stat().st_size > 1024):
                    return p
            except OSError:
                continue
        return None
    if cid == "clap_audio":
        for p in _clap_candidates():
            if (p / "config.json").exists() and _weights_present(p):
                return p
        return None
    if cid == "mert_audio":
        for p in _mert_candidates():
            if (p / "config.json").exists() and _weights_present(p):
                return p
        return None
    if cid == "conductor_4b":
        try:
            from . import local_llm

            return local_llm.base_dir()
        except Exception:  # noqa: BLE001
            return None
    if cid == "director_lora_9b":
        for p in (ROOT / "data" / "director_lora_9b",
                  ROOT / "models" / "director_lora_9b"):
            if (p / "adapter_config.json").exists():
                return p
        try:
            from . import llama_runtime as lr

            gguf = lr.lora_path()
            if gguf is not None:
                return gguf
        except Exception:  # noqa: BLE001
            pass
        return None
    return None


def download_dest(cid: str, root: Path | None = None) -> Path:
    """Куда скачивать компонент."""
    root = Path(root) if root is not None else models_root()
    legacy = _is_legacy_models_root(root)
    if cid == "director_9b":
        c = _component(cid)
        fname = c["files"][0]
        return (root / "qwen3.5-9b" / fname) if legacy else (root / fname)
    if cid == "bge_m3":
        return root / "bge-m3"
    if cid == "whisper":
        return root / "faster-whisper-large-v3-turbo"
    if cid == "clap_audio":
        return root / "clap-htsat-unfused"
    if cid == "mert_audio":
        return root / "MERT-v1-95M"
    if cid == "conductor_4b":
        return root / "Qwen3-4B-Instruct-2507-HF"
    return root / cid


def _lora_state() -> dict | None:
    try:
        st = ROOT / "data" / "director_lora_9b" / "train_state.json"
        if not st.exists():
            return None
        data = json.loads(st.read_text(encoding="utf-8"))
        done = (ROOT / "data" / "director_lora_9b" / "train_meta.json").exists()
        data["done"] = bool(done)
        return data
    except Exception:  # noqa: BLE001
        return None


def component_status() -> list[dict]:
    """Список компонентов с состоянием для UI."""
    out: list[dict] = []
    for c in COMPONENTS:
        cid = c["id"]
        path = component_path(cid)
        item = dict(c)
        item["installed"] = path is not None
        item["path"] = str(path) if path else ""
        item["actual_mb"] = round(_dir_size_mb(path), 1) if path else 0.0
        item["status"] = "ok" if path is not None else "missing"
        if cid == "director_lora_9b":
            st = _lora_state()
            if st and not st.get("done"):
                item["status"] = "training"
                item["note"] = (f"обучается: шаг {st.get('step')}/"
                                f"{st.get('total_steps')}")
            elif path is not None:
                item["status"] = "ok"
                item["note"] = "адаптер готов"
            else:
                item["status"] = "optional"
                item["note"] = "не обучен"
        if cid in ("whisper", "clap_audio", "mert_audio") and path is None:
            item["status"] = "optional"
        if cid == "conductor_4b" and path is None:
            item["status"] = "optional"
        out.append(item)
    return out


def required_missing() -> list[dict]:
    return [c for c in component_status()
            if c.get("required") and not c.get("installed")
            and c.get("downloadable")]


def missing_downloadable(include_optional: bool = False) -> list[dict]:
    rows = []
    for c in component_status():
        if c.get("installed") or not c.get("downloadable"):
            continue
        if c.get("required") or include_optional:
            rows.append(c)
    return rows


# ---------------------------------------------------------------------------
# HF-скачивание
# ---------------------------------------------------------------------------


def _http_session():
    import requests

    s = requests.Session()
    s.headers.update({"User-Agent": "autodj-model-manager/1.0"})
    return s


def list_repo_files(repo: str, ignore: str | None = None,
                    session=None) -> list[tuple[str, int]]:
    """[(rfilename, size_bytes)] из HF API; size может быть 0."""
    s = session or _http_session()
    r = s.get(HF_API.format(repo=repo) + "?blobs=true", timeout=30)
    if r.status_code != 200:
        # fallback без размеров
        r = s.get(HF_API.format(repo=repo), timeout=30)
    if r.status_code != 200:
        raise RuntimeError(f"HF API {repo}: HTTP {r.status_code}")
    data = r.json() if r.content else {}
    rx = re.compile(ignore, flags=re.I) if ignore else None
    out: list[tuple[str, int]] = []
    for sib in data.get("siblings") or []:
        name = str(sib.get("rfilename") or sib.get("path") or "")
        if not name or (rx and rx.search(name)):
            continue
        size = 0
        for k in ("size", "size_bytes"):
            if sib.get(k):
                try:
                    size = int(sib[k])
                    break
                except (TypeError, ValueError):
                    pass
        lfs = sib.get("lfs")
        if not size and isinstance(lfs, dict) and lfs.get("size"):
            try:
                size = int(lfs["size"])
            except (TypeError, ValueError):
                size = 0
        out.append((name, size))
    return out


def _head_size(session, url: str) -> int:
    try:
        r = session.head(url, allow_redirects=True, timeout=20)
        if r.status_code == 200:
            return int(r.headers.get("Content-Length") or 0)
    except Exception:  # noqa: BLE001
        pass
    return 0


def _download_file(session, repo: str, fname: str, dest: Path,
                   expected: int, on_bytes, cancel=None) -> None:
    url = HF_RESOLVE.format(repo=repo, file=quote(fname))
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and expected and dest.stat().st_size == expected:
        on_bytes(expected)
        return
    part = dest.with_name(dest.name + ".part")
    have = part.stat().st_size if part.exists() else 0
    if expected and have > expected:
        try:
            part.unlink()
        except OSError:
            pass
        have = 0
    if expected and have == expected:
        try:
            part.replace(dest)
        except OSError:
            pass
        on_bytes(expected)
        return
    headers = {"Range": f"bytes={have}-"} if have else {}
    r = session.get(url, stream=True, allow_redirects=True, timeout=(20, 120),
                    headers=headers)
    if r.status_code == 416 and have and expected and have >= expected:
        r.close()
        part.replace(dest)
        on_bytes(expected)
        return
    if r.status_code not in (200, 206):
        r.close()
        raise RuntimeError(f"HF {repo}/{fname}: HTTP {r.status_code}")
    if r.status_code == 200 and have:
        # сервер не умеет докачку
        have = 0
        part.write_bytes(b"")
    elif r.status_code == 200:
        have = 0
    mode = "ab" if have else "wb"
    done = have
    try:
        with open(part, mode) as f:
            for chunk in r.iter_content(1024 * 1024):
                if cancel is not None and cancel.is_set():
                    raise DownloadCancelled("Скачивание отменено")
                if not chunk:
                    continue
                f.write(chunk)
                done += len(chunk)
                on_bytes(done)
    finally:
        r.close()
    if expected and done != expected:
        # недокачанный файл нельзя делать финальным: оставляем .part для
        # докачки и сообщаем ошибку, иначе модель «установится» битой
        raise RuntimeError(
            f"{fname}: скачано {done} из {expected} байт — докачайте ещё раз")
    part.replace(dest)


def download_component(cid: str, progress=None, cancel=None,
                       root: Path | None = None) -> dict:
    """Скачать один компонент. progress(detail, percent|-1)."""
    c = _component(cid)
    if not c.get("downloadable"):
        raise RuntimeError(f"Компонент {cid} не скачивается автоматически")
    if component_path(cid) is not None:
        return {"id": cid, "skipped": True, "path": str(component_path(cid))}

    def emit(detail: str, pct: float = -1.0):
        if progress:
            try:
                progress(detail, float(pct))
            except Exception:  # noqa: BLE001
                pass

    repo = c["repo"]
    dest_root = download_dest(cid, root)
    session = _http_session()
    emit(f"{c['title']}: получаю список файлов…")
    if c.get("files"):
        files = [(f, 0) for f in c["files"]]
    else:
        files = list_repo_files(repo, c.get("ignore"), session=session)
    if not files:
        raise RuntimeError(f"{repo}: HF вернул пустой список файлов")
    # размеры: из API или HEAD
    sized: list[tuple[str, int]] = []
    for name, size in files:
        if not size:
            url = HF_RESOLVE.format(repo=repo, file=quote(name))
            size = _head_size(session, url)
        sized.append((name, int(size or 0)))
    total = sum(sz for _, sz in sized)
    done_total = [0]

    def _on_bytes(done_file: int):
        # done_file — сколько байт файла уже есть/скачано
        # пересчёт агрегата ведём по текущему файлу
        pass

    for fname, fsize in sized:
        if cancel is not None and cancel.is_set():
            raise DownloadCancelled("Скачивание отменено")
        if c.get("kind") == "gguf" and c.get("files"):
            target = dest_root
        else:
            target = dest_root / Path(fname)
        base = done_total[0]

        def on_bytes(done, _base=base, _fsize=fsize, _fname=fname):
            cur = min(_fsize or done, done) if _fsize else done
            tot = total if total else 0
            pct = ((_base + cur) * 100.0 / tot) if tot else -1.0
            mb_done = (_base + cur) / 1e6
            mb_tot = (tot / 1e6) if tot else 0.0
            if mb_tot:
                emit(f"{c['title']}: {mb_done:.0f}/{mb_tot:.0f} МБ — {_fname}", pct)
            else:
                emit(f"{c['title']}: {mb_done:.0f} МБ — {_fname}", -1.0)

        _download_file(session, repo, fname, target, fsize, on_bytes, cancel)
        done_total[0] += fsize or (target.stat().st_size if target.exists() else 0)
    emit(f"{c['title']}: готово", 100.0)
    return {"id": cid, "path": str(dest_root)}


def download_components(ids: list[str] | None = None, progress=None,
                        cancel=None, include_optional: bool = False) -> list[dict]:
    """Скачать несколько компонентов последовательно."""
    if ids is None:
        ids = [c["id"] for c in missing_downloadable(include_optional)]
    results = []
    for cid in ids:
        if cancel is not None and cancel.is_set():
            raise DownloadCancelled("Скачивание отменено")
        try:
            results.append(download_component(cid, progress=progress,
                                              cancel=cancel))
        except DownloadCancelled:
            raise
        except Exception as e:  # noqa: BLE001
            if progress:
                try:
                    progress(f"{cid}: ошибка — {e}", -1.0)
                except Exception:  # noqa: BLE001
                    pass
            results.append({"id": cid, "error": str(e)})
    return results
