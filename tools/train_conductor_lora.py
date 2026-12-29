"""QLoRA-обучение «дирижёра» (Qwen3-4B-Instruct) на датасете описаний.

Требует HF-веса базовой модели (safetensors) и пакеты:
  pip install peft accelerate bitsandbytes
Запуск (после скачивания базы, например в D:/AutoDJModels/Qwen3-4B-Instruct-2507-HF):
  .venv\\Scripts\\python.exe -X utf8 tools\\train_conductor_lora.py \\
      --base D:/AutoDJModels/Qwen3-4B-Instruct-2507-HF --epochs 3
Адаптер: data/conductor_lora/. Для LM Studio adapter можно слить с базой и
конвертировать в GGUF (llama.cpp convert_lora_to_gguf.py) либо запускать
через transformers+peft.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from autodj.torch_env import ensure_torch  # noqa: E402


def build_system() -> str:
    from autodj.conductor import _templates_text

    return (
        "Ты — дирижёр DJ-сета. Выбери наиболее подходящий шаблон из списка и "
        "верни СТРОГО JSON без markdown:\n"
        '{"template": "ключ_шаблона", "n_tracks": целое_или_null, '
        '"reason": "краткое объяснение выбора на русском", '
        '"text_query": "краткий русский запрос для смыслового поиска по '
        'текстам песен (темы, настроение)"}\n'
        "n_tracks указывай только если в описании явно задано число треков "
        "или длительность; иначе null. Не выдумывай BPM.\n"
        "Шаблоны:\n" + _templates_text())


def _load_jsonl(path: Path):
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines()
            if x.strip()]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="D:/AutoDJModels/Qwen3-4B-Instruct-2507-HF")
    ap.add_argument("--data", default=str(ROOT / "data" / "conductor_dataset.jsonl"))
    ap.add_argument("--eval", default=str(ROOT / "data" / "conductor_dataset.eval.jsonl"))
    ap.add_argument("--out", default=str(ROOT / "data" / "conductor_lora"))
    ap.add_argument("--epochs", type=float, default=3.0)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--r", type=int, default=16)
    ap.add_argument("--max-len", type=int, default=1024)
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--no-4bit", action="store_true")
    args = ap.parse_args()

    torch = ensure_torch()
    try:
        from autodj.lyrics import setup_cuda_dll_dirs

        setup_cuda_dll_dirs()
    except Exception:  # noqa: BLE001
        pass
    from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments
    from peft import LoraConfig, get_peft_model

    base = Path(args.base)
    tok_src = str(base) if base.exists() else args.base
    tok = AutoTokenizer.from_pretrained(tok_src, local_files_only=base.exists())
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"
    kwargs = {}
    if not args.no_4bit:
        try:
            from transformers import BitsAndBytesConfig
            from peft import prepare_model_for_kbit_training

            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=torch.bfloat16)
            kwargs["device_map"] = "auto"
        except Exception as e:  # noqa: BLE001
            print("4-bit недоступен, гружу fp16:", e)
    model = AutoModelForCausalLM.from_pretrained(
        tok_src, torch_dtype=torch.bfloat16, local_files_only=base.exists(),
        **kwargs)
    if not args.no_4bit and kwargs.get("quantization_config") is not None:
        try:
            model = prepare_model_for_kbit_training(model)
        except Exception:  # noqa: BLE001
            pass
    model.config.use_cache = False
    lcfg = LoraConfig(
        r=args.r, lora_alpha=args.r * 2, lora_dropout=0.05, bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                        "up_proj", "down_proj", "gate_proj"])
    model = get_peft_model(model, lcfg)
    model.print_trainable_parameters()

    system = build_system()
    rows = _load_jsonl(Path(args.data))

    class DS(torch.utils.data.Dataset):
        def __len__(self):
            return len(rows)

        def __getitem__(self, i):
            r = rows[i]
            msgs = [{"role": "system", "content": system},
                    {"role": "user", "content": r["user"]}]
            try:
                prompt = tok.apply_chat_template(
                    msgs, tokenize=False, add_generation_prompt=True)
            except Exception:  # noqa: BLE001
                prompt = f"<|system|>\n{system}\n<|user|>\n{r['user']}\n"
                prompt += "<|assistant|>\n"
            ans = str(r["answer"]) + (tok.eos_token or "")
            p_ids = tok(prompt, add_special_tokens=False, truncation=True,
                        max_length=args.max_len).input_ids
            a_ids = tok(ans, add_special_tokens=False, truncation=True,
                        max_length=args.max_len).input_ids
            ids = (p_ids + a_ids)[: args.max_len]
            labels = ([-100] * len(p_ids) + a_ids)[: args.max_len]
            return {"input_ids": torch.tensor(ids, dtype=torch.long),
                    "attention_mask": torch.ones(len(ids), dtype=torch.long),
                    "labels": torch.tensor(labels, dtype=torch.long)}

    def collate(batch):
        mx = max(len(b["input_ids"]) for b in batch)
        out = {}
        for key, pad in (("input_ids", tok.pad_token_id),
                         ("attention_mask", 0), ("labels", -100)):
            arr = []
            for b in batch:
                v = b[key].tolist()
                arr.append(v + [pad] * (mx - len(v)))
            out[key] = torch.tensor(arr, dtype=torch.long)
        return out

    eval_ds = None
    if Path(args.eval).exists():
        erows = _load_jsonl(Path(args.eval))
        saved = rows
        rows = erows
        eval_ds = DS()
        rows = saved
    targs = TrainingArguments(
        output_dir=args.out, num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr, logging_steps=5, save_strategy="epoch",
        eval_strategy="epoch" if eval_ds is not None else "no",
        bf16=torch.cuda.is_available(), optim="paged_adamw_8bit"
        if (not args.no_4bit and torch.cuda.is_available()) else "adamw_torch",
        report_to=[], remove_unused_columns=False)
    trainer = Trainer(model=model, args=targs, train_dataset=DS(),
                      eval_dataset=eval_ds, data_collator=collate)
    trainer.train()
    model.save_pretrained(args.out)
    tok.save_pretrained(args.out)
    print("LoRA сохранена:", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
