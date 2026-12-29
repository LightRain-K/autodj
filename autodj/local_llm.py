"""Локальный LLM-движок приложения (без LM Studio).

Грузит Qwen3-4B-Instruct-2507 в 4-bit (NF4) через transformers + PEFT,
опционально адаптер дирижёра (`data/conductor_lora`). Один экземпляр на
процесс; для описаний текстов адаптер временно отключается.

Пути моделей ищутся переносимо: env `AUTODJ_QWEN_BASE`, затем
`<проект>/models/Qwen3-4B-Instruct-2507-HF`, затем D:/AutoDJModels/...
"""
from __future__ import annotations

import os
import threading
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

_STATE: dict = {}
_LOCK = threading.RLock()


def _candidates(name: str) -> list[Path]:
    envp = os.environ.get("AUTODJ_QWEN_BASE") if "base" in name else \
        os.environ.get("AUTODJ_CONDUCTOR_LORA")
    out: list[Path] = []
    if envp:
        out.append(Path(envp))
    dirs: list[Path] = []
    if "base" in name:
        try:
            from .paths import app_dir

            dirs.append(Path(app_dir()) / "models" / "Qwen3-4B-Instruct-2507-HF")
        except Exception:  # noqa: BLE001
            pass
        dirs += [ROOT / "models" / "Qwen3-4B-Instruct-2507-HF",
                 Path("D:/AutoDJModels/Qwen3-4B-Instruct-2507-HF"),
                 Path.home() / "AutoDJModels" / "Qwen3-4B-Instruct-2507-HF"]
    else:
        dirs += [ROOT / "data" / "conductor_lora",
                 ROOT / "models" / "conductor_lora",
                 Path("D:/AutoDJModels/conductor_lora")]
    out += dirs
    return out


def base_dir() -> Path | None:
    for p in _candidates("base"):
        if not (p / "config.json").exists():
            continue
        # одного config.json мало: после обрыва загрузки весов модель
        # считается недоустановленной (иначе «Скачать» вернёт skipped)
        try:
            for pat in ("model*.safetensors", "pytorch_model*.bin"):
                for f in p.glob(pat):
                    if f.is_file() and f.stat().st_size >= 1024:
                        return p
        except OSError:
            continue
    return None


def adapter_dir() -> Path | None:
    for p in _candidates("adapter"):
        if (p / "adapter_config.json").exists():
            return p
    return None


def available() -> bool:
    return base_dir() is not None


def loaded() -> bool:
    return _STATE.get("model") is not None


def _load():
    with _LOCK:
        if _STATE.get("model") is not None:
            return _STATE
        bd = base_dir()
        if bd is None:
            raise RuntimeError(
                "Qwen3-4B-Instruct-2507-HF не найден (models/ или "
                "D:/AutoDJModels/Qwen3-4B-Instruct-2507-HF)")
        from .torch_env import ensure_torch

        torch = ensure_torch()
        try:
            from .lyrics import setup_cuda_dll_dirs

            setup_cuda_dll_dirs()
        except Exception:  # noqa: BLE001
            pass
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

        dev_cuda = bool(torch.cuda.is_available())
        if dev_cuda:
            qc = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=torch.float16)
            model = AutoModelForCausalLM.from_pretrained(
                str(bd), quantization_config=qc, device_map="auto",
                torch_dtype=torch.float16, local_files_only=True)
        else:
            model = AutoModelForCausalLM.from_pretrained(
                str(bd), device_map="cpu", torch_dtype=torch.float32,
                local_files_only=True)
        tok = AutoTokenizer.from_pretrained(str(bd), local_files_only=True)
        if tok.pad_token_id is None:
            tok.pad_token = tok.eos_token
        ad = adapter_dir()
        has_adapter = False
        if ad is not None:
            try:
                from peft import PeftModel

                model = PeftModel.from_pretrained(model, str(ad))
                has_adapter = True
            except Exception as e:  # noqa: BLE001
                print(f"LoRA не загружена ({e}), работаю на базе", flush=True)
        model.eval()
        _STATE.update({"model": model, "tok": tok, "torch": torch,
                       "base": bd, "adapter": ad, "has_adapter": has_adapter,
                       "device": "cuda" if dev_cuda else "cpu"})
        return _STATE


def generate(system: str, user: str, max_new_tokens: int = 400,
             use_adapter: bool = False, temperature: float = 0.0) -> str:
    """Сгенерировать ответ локальной моделью (LoRA только если use_adapter)."""
    with _LOCK:
        ctx = _load()
        tok, model, torch = ctx["tok"], ctx["model"], ctx["torch"]
        msgs = [{"role": "system", "content": system},
                {"role": "user", "content": user}]
        try:
            prompt = tok.apply_chat_template(msgs, tokenize=False,
                                             add_generation_prompt=True)
        except Exception:  # noqa: BLE001
            prompt = f"<|system|>\n{system}\n<|user|>\n{user}\n<|assistant|>\n"
        inp = tok(prompt, return_tensors="pt")
        inp = {k: v.to(model.device) for k, v in inp.items()}
        gen_kw = dict(max_new_tokens=int(max_new_tokens),
                      pad_token_id=tok.eos_token_id, eos_token_id=tok.eos_token_id)
        if temperature and temperature > 0:
            gen_kw.update(do_sample=True, temperature=float(temperature))
        else:
            gen_kw.update(do_sample=False)

        def _gen():
            with torch.no_grad():
                out = model.generate(**inp, **gen_kw)
            n_in = inp["input_ids"].shape[1]
            return tok.decode(out[0][n_in:], skip_special_tokens=True)

        if use_adapter and ctx.get("has_adapter"):
            return _gen()
        if ctx.get("has_adapter"):
            try:
                with model.disable_adapter():
                    return _gen()
            except Exception:  # noqa: BLE001
                pass
        return _gen()
