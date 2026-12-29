"""Локальный рантайм Director-модели (Qwen3.5-9B Q4_K_M) без LM Studio.

Управляет нашим `llama-server.exe` (llama.cpp CUDA) как дочерним процессом:
- ищет exe и модель переносимо (`runtime/llama/`, `models/`, `D:/AutoDJModels/`);
- если сервер уже слушает порт — переиспользует его;
- иначе стартует `llama-server.exe` на 127.0.0.1:1235 и ждёт готовности;
- `generate()` — OpenAI-совместимый `/v1/chat/completions` с отключённым
  thinking (`enable_thinking: false`), чтобы 9B отвечала сразу JSON/текстом;
- при выходе процесса приложения дочерний сервер гасится (`atexit`).
"""
from __future__ import annotations

import atexit
import os
import subprocess
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXE_NAME = "llama-server.exe"
MODEL_NAME = "Qwen3.5-9B-Q4_K_M.gguf"
DEFAULT_PORT = 1235
DEFAULT_CTX = 8192
DEFAULT_NGL = 99
DEFAULT_THREADS = 8

_LOCK = threading.RLock()
_STATE: dict = {}


def _app_root() -> Path:
    try:
        from .paths import app_dir

        return Path(app_dir())
    except Exception:  # noqa: BLE001
        return ROOT


def _exe_candidates() -> list[Path]:
    out: list[Path] = []
    env = os.environ.get("AUTODJ_LLAMA_SERVER")
    if env:
        p = Path(env)
        out.append(p if p.suffix.lower() == ".exe" else p / EXE_NAME)
    for base in (ROOT / "runtime" / "llama", _app_root() / "runtime" / "llama",
                 Path("D:/AutoDJModels/runtime/llama"),
                 Path.home() / "AutoDJModels" / "runtime" / "llama"):
        out.append(base / EXE_NAME)
    return out


def _model_candidates() -> list[Path]:
    out: list[Path] = []
    env = os.environ.get("AUTODJ_DIRECTOR_MODEL")
    if env:
        out.append(Path(env))
    explicit = os.environ.get("AUTODJ_LLAMA_MODEL")
    if explicit:
        out.append(Path(explicit))
    for base in (_app_root() / "models", ROOT / "models",
                 Path("D:/AutoDJModels/qwen3.5-9b"),
                 Path.home() / "AutoDJModels" / "qwen3.5-9b"):
        out.append(base / MODEL_NAME)
    return out


def exe_path() -> Path | None:
    for p in _exe_candidates():
        try:
            if p.is_file():
                return p
        except OSError:
            continue
    return None


def model_path() -> Path | None:
    for p in _model_candidates():
        try:
            if p.is_file() and p.stat().st_size > 1_000_000:
                return p
        except OSError:
            continue
    return None


def _lora_candidates() -> list[Path]:
    out: list[Path] = []
    env = os.environ.get("AUTODJ_LLAMA_LORA")
    if env:
        if str(env).strip().lower() in ("0", "none", "off", "false"):
            return []
        out.append(Path(env))
    name = "director_lora_9b.gguf"
    for base in (_app_root() / "models", ROOT / "models",
                 _app_root() / "data", ROOT / "data",
                 Path("D:/AutoDJModels/lora"), Path("D:/AutoDJModels"),
                 Path.home() / "AutoDJModels"):
        out.append(base / name)
    return out


def lora_path() -> Path | None:
    """GGUF-адаптер LoRA Директора (если обучен и сконвертирован)."""
    for p in _lora_candidates():
        try:
            if p.is_file() and p.stat().st_size > 500_000:
                return p
        except OSError:
            continue
    return None


def port() -> int:
    try:
        return int(os.environ.get("AUTODJ_LLAMA_PORT") or DEFAULT_PORT)
    except ValueError:
        return DEFAULT_PORT


def base_url() -> str:
    return f"http://127.0.0.1:{port()}/v1"


def available() -> bool:
    """Можно ли поднять/использовать 9B: есть наш exe и файл модели."""
    return exe_path() is not None and model_path() is not None


def _cuda_dirs() -> list[str]:
    dirs: list[str] = []
    cands: list[Path] = [
        ROOT / "runtime" / "cuda",
        _app_root() / "runtime" / "cuda",
        Path("D:/AutoDJModels/cuda"),
        Path.home() / "AutoDJModels" / "cuda",
    ]
    env = os.environ.get("AUTODJ_CUDA_DIR")
    if env:
        cands.append(Path(env))
    for d in cands:
        try:
            if d.is_dir():
                s = str(d)
                if s not in dirs:
                    dirs.append(s)
        except OSError:
            pass
    return dirs


def _child_env(exe: Path) -> dict:
    env = dict(os.environ)
    parts: list[str] = []
    for d in _cuda_dirs():
        if d not in parts:
            parts.append(d)
    parts.append(str(exe.parent))
    old = env.get("PATH", "")
    env["PATH"] = os.pathsep.join(parts + ([old] if old else []))
    # llama.cpp на Windows ищет CUDA DLL рядом/в PATH
    if "CUDA_PATH" not in env:
        for cand in (Path("C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA"),
                     Path("D:/AutoDJModels/cuda")):
            if cand.is_dir():
                env["CUDA_PATH"] = str(cand)
                break
    return env


def _log_tail(path: Path, n: int = 8) -> str:
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
        return " | ".join(x.strip() for x in lines[-n:] if x.strip())
    except Exception:  # noqa: BLE001
        return ""


def _probe(timeout: float = 2.0) -> str | None:
    """Вернуть id модели, если сервер на порту уже отвечает."""
    try:
        import requests

        r = requests.get(base_url() + "/models", timeout=timeout)
        if r.status_code != 200:
            return None
        data = r.json().get("data") or []
        if not data:
            return None
        return str(data[0].get("id") or Path(str(data[0].get("id") or "")).name)
    except Exception:  # noqa: BLE001
        return None


def _log_path() -> Path:
    d = ROOT / "data"
    try:
        d.mkdir(parents=True, exist_ok=True)
    except OSError:
        return Path(os.environ.get("TEMP", ".")) / "autodj_llama_server.log"
    return d / "llama_server.log"


def _spawn(proc_box: dict) -> None:
    exe = exe_path()
    model = model_path()
    if exe is None or model is None:
        raise RuntimeError(
            "9B-рантайм не найден: нужны runtime/llama/llama-server.exe и "
            "models/Qwen3.5-9B-Q4_K_M.gguf (или AUTODJ_LLAMA_SERVER / "
            "AUTODJ_DIRECTOR_MODEL)")
    logp = _log_path()
    logf = open(logp, "ab")
    cmd = [
        str(exe), "--model", str(model).replace("\\", "/"),
        "--host", "127.0.0.1", "--port", str(port()),
        "-c", str(int(os.environ.get("AUTODJ_LLAMA_CTX") or DEFAULT_CTX)),
        "-ngl", str(int(os.environ.get("AUTODJ_LLAMA_NGL") or DEFAULT_NGL)),
        "-t", str(int(os.environ.get("AUTODJ_LLAMA_THREADS") or DEFAULT_THREADS)),
    ]
    lora = lora_path()
    if lora is not None:
        cmd += ["--lora", str(lora).replace("\\", "/")]
        try:
            with open(logp, "ab") as _lf:
                _lf.write(f"[autodj] using LoRA: {lora}\n".encode("utf-8"))
        except Exception:  # noqa: BLE001
            pass
    flags = 0
    if os.name == "nt":
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    proc = subprocess.Popen(
        cmd, cwd=str(exe.parent), env=_child_env(exe),
        stdin=subprocess.DEVNULL, stdout=logf, stderr=subprocess.STDOUT,
        creationflags=flags, close_fds=True)
    proc_box.update(proc=proc, logf=logf, log_path=logp)
    # ждём готовности (9B грузится ~40-60 с на GPU)
    deadline = time.time() + float(os.environ.get("AUTODJ_LLAMA_START_TIMEOUT") or 180)
    while time.time() < deadline:
        if proc.poll() is not None:
            tail = _log_tail(logp)
            raise RuntimeError(f"llama-server завершился с кодом {proc.returncode}: {tail}")
        mid = _probe(0.8)
        if mid:
            return
        time.sleep(0.5)
    try:
        proc.terminate()
    except Exception:  # noqa: BLE001
        pass
    tail = _log_tail(logp)
    raise RuntimeError(f"llama-server не поднялся за отведённое время: {tail}")


def ensure_server(timeout: float = 180.0) -> tuple[str, str]:
    """Гарантирует работающий сервер; возвращает (base_url, model_id)."""
    with _LOCK:
        mid = _probe(1.5)
        if mid:
            _STATE["model_id"] = mid
            _STATE["base"] = base_url()
            return base_url(), mid
        box: dict = {}
        prev = os.environ.get("AUTODJ_LLAMA_START_TIMEOUT")
        try:
            if timeout and timeout > 0 and prev is None:
                os.environ["AUTODJ_LLAMA_START_TIMEOUT"] = str(float(timeout))
            _spawn(box)
        finally:
            if prev is None:
                os.environ.pop("AUTODJ_LLAMA_START_TIMEOUT", None)
            elif prev is not None:
                os.environ["AUTODJ_LLAMA_START_TIMEOUT"] = prev
        mid = _probe(3.0)
        if not mid:
            tail = _log_tail(box.get("log_path") or _log_path())
            raise RuntimeError(f"llama-server не отвечает после старта: {tail}")
        _STATE.update(box)
        _STATE["model_id"] = mid
        _STATE["base"] = base_url()
        _STATE["owned"] = True
        return base_url(), mid


def generate(system: str, user: str, max_new_tokens: int = 400,
             temperature: float = 0.0, timeout: float = 180.0) -> str:
    """Запрос к 9B (thinking отключён). Возвращает content ответа."""
    import requests

    base, mid = ensure_server()
    payload = {
        "model": mid,
        "messages": [{"role": "system", "content": str(system)},
                     {"role": "user", "content": str(user)}],
        "temperature": float(temperature),
        "max_tokens": int(max_new_tokens),
        "chat_template_kwargs": {"enable_thinking": False},
    }
    r = requests.post(base + "/chat/completions", json=payload,
                      timeout=(6, float(timeout)))
    if r.status_code != 200:
        raise RuntimeError(f"9B HTTP {r.status_code}: {r.text[:200]}")
    try:
        data = r.json()
        choice = data["choices"][0]
        content = choice["message"].get("content") or ""
    except Exception as e:  # noqa: BLE001
        raise RuntimeError(f"неожиданный ответ 9B: {e}") from e
    if not str(content).strip():
        reason = choice.get("finish_reason")
        raise RuntimeError(f"9B вернула пустой ответ (finish_reason={reason})")
    return str(content)


def stop() -> bool:
    """Остановить сервер, запущенный этим процессом (внешний не трогаем)."""
    with _LOCK:
        proc = _STATE.get("proc")
        logf = _STATE.get("logf")
        owned = bool(_STATE.get("owned"))
        _STATE["proc"] = None
        _STATE["logf"] = None
        _STATE["owned"] = False
        _STATE["model_id"] = None
        if not owned or proc is None:
            if logf is not None:
                try:
                    logf.close()
                except Exception:  # noqa: BLE001
                    pass
            return False
        try:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=8)
                except Exception:  # noqa: BLE001
                    proc.kill()
        except Exception:  # noqa: BLE001
            pass
        if logf is not None:
            try:
                logf.close()
            except Exception:  # noqa: BLE001
                pass
        return True


def process_alive() -> bool | None:
    """True/False для нашего дочернего llama-server; None — сервер не наш."""
    proc = _STATE.get("proc")
    if proc is None:
        return None
    return proc.poll() is None


def running() -> bool:
    return bool(_STATE.get("proc") and _STATE["proc"].poll() is None) or bool(_probe(0.4))


def status() -> dict:
    exe, model = exe_path(), model_path()
    mid = _probe(0.4)
    return {
        "available": bool(exe and model),
        "exe": str(exe) if exe else None,
        "model": str(model) if model else None,
        "base": base_url(),
        "server_up": bool(mid),
        "model_id": mid or _STATE.get("model_id"),
        "owned": bool(_STATE.get("owned")),
        "cuda_dirs": _cuda_dirs(),
    }


atexit.register(stop)
