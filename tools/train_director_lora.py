"""QLoRA-дообучение 9B-Дирижёра (Qwen3.5-9B HF) на SFT-датасете.

Особенности под 10 GiB VRAM / 16 GiB RAM:
- NF4 4-bit база + LoRA (all-linear, без lm_head);
- визуальная башня (checkpoint мультимодальный) не нужна и освобождается;
- embeddings остаются на CPU ( lookup дешёвый, экономит ~2 GiB VRAM);
- loss считается чанками только по позициям ответа (без полного [T, 248k] fp32),
  градиент в backbone идёт через `hidden.backward(grad_hidden)`;
- PagedAdamW8bit, gradient checkpointing, косинусный LR с разогревом.

Пример:
  .venv\\Scripts\\python.exe -X utf8 tools\\train_director_lora.py \\
    --base D:/AutoDJModels/Qwen3.5-9B-HF \\
    --data data/director_sft.jsonl --eval data/director_sft.eval.jsonl \\
    --out data/director_lora_9b --epochs 2 --max-len 2560
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import random
import sys
import time
from pathlib import Path

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _load_jsonl(path: Path, limit: int = 0):
    rows = []
    if not path.exists():
        return rows
    with path.open("r", encoding="utf-8") as f:
        for ln in f:
            if not ln.strip():
                continue
            rows.append(json.loads(ln))
            if limit and len(rows) >= limit:
                break
    return rows


def _locate(peft_model):
    """Найти текстовую модель, lm_head и embed в обёртке PEFT."""
    seen = []
    m = peft_model
    for _ in range(8):
        seen.append(m)
        nxt = getattr(m, "base_model", None)
        if nxt is None or nxt is m or any(nxt is x for x in seen):
            nxt = getattr(m, "model", None)
        if nxt is None or nxt is m or any(nxt is x for x in seen):
            break
        m = nxt
    # m — самая глубокая база; ищем text_model и lm_head по всей цепочке
    candidates = [peft_model] + seen + [m]
    text_model = None
    lm_head = None
    for obj in candidates:
        if hasattr(obj, "lm_head") and getattr(obj, "lm_head", None) is not None \
                and hasattr(obj.lm_head, "weight"):
            lm_head = obj.lm_head
        if hasattr(obj, "layers"):
            text_model = obj
        sub = getattr(obj, "model", None)
        if sub is not None and hasattr(sub, "layers"):
            text_model = text_model or sub
        if sub is not None and hasattr(sub, "lm_head") and lm_head is None:
            lm_head = sub.lm_head
    return text_model, lm_head, m


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="D:/AutoDJModels/Qwen3.5-9B-HF")
    ap.add_argument("--data", default=str(ROOT / "data" / "director_sft.jsonl"))
    ap.add_argument("--eval", default=str(ROOT / "data" / "director_sft.eval.jsonl"))
    ap.add_argument("--out", default=str(ROOT / "data" / "director_lora_9b"))
    ap.add_argument("--epochs", type=float, default=2.0)
    ap.add_argument("--lr", type=float, default=8e-5)
    ap.add_argument("--r", type=int, default=16)
    ap.add_argument("--max-len", type=int, default=1536)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--max-samples", type=int, default=0)
    ap.add_argument("--resume", default="")
    ap.add_argument("--save-every", type=int, default=10)
    ap.add_argument("--no-4bit", action="store_true")
    ap.add_argument("--seed", type=int, default=17)
    ap.add_argument("--keep-emb-gpu", action="store_true")
    ap.add_argument("--save-every-epoch", action="store_true", default=True)
    args = ap.parse_args()

    from autodj.torch_env import ensure_torch

    torch = ensure_torch()
    try:
        from autodj.lyrics import setup_cuda_dll_dirs

        setup_cuda_dll_dirs()
    except Exception:  # noqa: BLE001
        pass
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import LoraConfig, get_peft_model, PeftModel

    base_dir = Path(args.base)
    tok_src = str(base_dir) if base_dir.exists() else args.base
    tok = AutoTokenizer.from_pretrained(tok_src, local_files_only=base_dir.exists())
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"

    kwargs = {"local_files_only": base_dir.exists()}
    if not args.no_4bit:
        from transformers import BitsAndBytesConfig

        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16)
        kwargs["device_map"] = "auto"
    t0 = time.time()
    model = AutoModelForCausalLM.from_pretrained(
        tok_src, dtype=torch.bfloat16, **kwargs)
    print(f"loaded base in {time.time()-t0:.1f}s; "
          f"vram={torch.cuda.memory_allocated()/1e9:.2f} GB", flush=True)

    qwen, lm_head, deepest = _locate(model)
    print(f"model types: {type(model).__name__} -> {type(deepest).__name__}; "
          f"text_model={type(qwen).__name__ if qwen is not None else None}; "
          f"lm_head={'ok' if lm_head is not None else None}", flush=True)

    # 2) заморозка базы + LoRA (без prepare_model_for_kbit_training: он
    #    апкастит embed/lm_head в fp32 и съедает лишние ~4 GiB)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    resume_start = 0
    state_file = out_dir / "train_state.json"
    if args.resume == "auto":
        ckpt = out_dir / "checkpoint"
        if ckpt.exists() and state_file.exists():
            try:
                st0 = json.loads(state_file.read_text(encoding="utf-8"))
                resume_start = int(st0.get("step") or 0)
                args.resume = str(ckpt)
                print(f"resume auto: step={resume_start} ckpt={ckpt}", flush=True)
            except Exception as e:  # noqa: BLE001
                print("resume auto state warning:", e, flush=True)
                args.resume = ""
        else:
            args.resume = ""
    for p in model.parameters():
        p.requires_grad = False
    if args.resume:
        model = PeftModel.from_pretrained(model, args.resume, is_trainable=True)
    else:
        lcfg = LoraConfig(
            r=args.r, lora_alpha=args.r * 2, lora_dropout=0.05, bias="none",
            task_type="CAUSAL_LM", target_modules="all-linear",
            exclude_modules=["lm_head"])
        model = get_peft_model(model, lcfg)
    qwen, lm_head, deepest = _locate(model)
    emb = getattr(qwen, "embed_tokens", None) if qwen is not None else None
    if emb is None and qwen is not None:
        emb = getattr(getattr(qwen, "model", None), "embed_tokens", None)
    trainable = [p for p in model.parameters() if p.requires_grad]
    n_tr = sum(p.numel() for p in trainable)
    print(f"trainable params: {n_tr/1e6:.2f}M; "
          f"vram={torch.cuda.memory_allocated()/1e9:.2f} GB; "
          f"embed={type(emb).__name__ if emb is not None else None}; "
          f"layers={len(getattr(qwen, 'layers', []) or [])}", flush=True)
    # визуальная башня (если модель мультимодальная)
    for obj in (qwen, getattr(qwen, "model", None) if qwen is not None else None):
        try:
            if obj is not None and getattr(obj, "visual", None) is not None:
                obj.visual = None
                gc.collect()
                torch.cuda.empty_cache()
                print(f"visual dropped; vram={torch.cuda.memory_allocated()/1e9:.2f} GB",
                      flush=True)
        except Exception:  # noqa: BLE001
            pass

    # 3) training mode + gradient checkpointing (без train() слои не чекпоинтятся!)
    model.train()
    try:
        for m in model.modules():
            cfg = getattr(m, "config", None)
            if cfg is not None and hasattr(cfg, "use_cache"):
                try:
                    cfg.use_cache = False
                except Exception:  # noqa: BLE001
                    pass
        target = getattr(model, "base_model", None) or model
        try:
            if hasattr(target, "gradient_checkpointing_enable"):
                target.gradient_checkpointing_enable(
                    gradient_checkpointing_kwargs={"use_reentrant": False})
            else:
                raise AttributeError("no gradient_checkpointing_enable")
        except Exception:  # noqa: BLE001
            for obj in (deepest, qwen, getattr(qwen, "model", None)):
                if obj is not None and hasattr(obj, "gradient_checkpointing_enable"):
                    obj.gradient_checkpointing_enable(
                        gradient_checkpointing_kwargs={"use_reentrant": False})
                    break
        try:
            target.enable_input_require_grads()
        except Exception:  # noqa: BLE001
            pass
        lay = list(getattr(qwen, "layers", []) or [])
        flags = set(bool(getattr(l, "gradient_checkpointing", None)) for l in lay)
        print(f"grad checkpoint: enabled_layers={sum(1 for l in lay if getattr(l,'gradient_checkpointing',False))}/{len(lay)} "
              f"flags={flags} training={model.training}", flush=True)
    except Exception as e:  # noqa: BLE001
        print("grad checkpoint warning:", e, flush=True)

    # 4) embeddings на CPU (если не отключено флагом)
    dev = next(p.device for p in model.parameters() if p.device.type == "cuda")
    if not args.keep_emb_gpu and emb is not None:
        try:
            emb.to("cpu")
            F = torch.nn.functional

            def _cpu_embed_fwd(input_ids, _emb=emb, _dev=dev):
                out = F.embedding(input_ids.to("cpu"), _emb.weight)
                return out.to(_dev)

            # nn.Module.__call__ вызовет наш instance-forward и применит хуки
            emb.forward = _cpu_embed_fwd
            gc.collect()
            torch.cuda.empty_cache()
            print(f"embed on CPU; vram={torch.cuda.memory_allocated()/1e9:.2f} GB",
                  flush=True)
        except Exception as e:  # noqa: BLE001
            print("embed CPU offload warning:", e, flush=True)
    elif emb is None:
        print("embed not found warning", flush=True)

    # 5) данные
    rows = _load_jsonl(Path(args.data), args.max_samples)
    if not rows:
        print("no training rows", flush=True)
        return 2
    print(f"train rows: {len(rows)}; max_len={args.max_len}; "
          f"epochs={args.epochs}; grad_accum={args.grad_accum}", flush=True)

    def build_prompt(r: dict) -> str:
        msgs = [{"role": "system", "content": r["system"]},
                {"role": "user", "content": r["user"]}]
        try:
            return tok.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=True)
        except Exception:  # noqa: BLE001
            return (f"<|im_start|>system\n{r['system']}<|im_end|>\n"
                    f"<|im_start|>user\n{r['user']}<|im_end|>\n"
                    "<|im_start|>assistant\n")

    def encode_row(r: dict):
        full = build_prompt(r)
        ans = str(r["answer"]) + (tok.eos_token or "")
        a_ids = tok(ans, add_special_tokens=False).input_ids
        max_a = max(64, min(1024, args.max_len // 2))
        if len(a_ids) > max_a:
            a_ids = a_ids[:max_a]
        room = max(16, args.max_len - len(a_ids))
        # делим промпт на system / user / generation-prefix, чтобы при
        # сжатии сохранить системные инструкции и хвост запроса
        m_user = "<|im_start|>user\n"
        m_asst = "<|im_start|>assistant"
        try:
            i = full.index(m_user)
            j = full.rindex(m_asst)
            sys_ids = tok(full[:i], add_special_tokens=False).input_ids
            user_ids = tok(full[i:j], add_special_tokens=False).input_ids
            gen_ids = tok(full[j:], add_special_tokens=False).input_ids
        except Exception:  # noqa: BLE001
            p_ids = tok(full, add_special_tokens=False).input_ids
            head = min(192, room // 4)
            p_ids = p_ids[:head] + p_ids[-(room - head):]
            ids = (p_ids + a_ids)[: args.max_len]
            labels = ([-100] * len(p_ids) + a_ids)[: args.max_len]
            return (torch.tensor(ids, dtype=torch.long),
                    torch.tensor(labels, dtype=torch.long))
        gen_ids = gen_ids[:8]
        r_room = max(8, room - len(gen_ids))
        if len(sys_ids) + len(user_ids) <= r_room:
            p_ids = sys_ids + user_ids + gen_ids
        elif len(sys_ids) + 32 <= r_room:
            # системные инструкции целиком + хвост пользовательского контекста
            keep_u = r_room - len(sys_ids)
            p_ids = sys_ids + user_ids[-keep_u:] + gen_ids
        else:
            head = min(160, r_room // 5)
            tail = max(8, r_room - head)
            p_ids = sys_ids[:head] + sys_ids[-tail:] + gen_ids
        ids = (p_ids + a_ids)[: args.max_len]
        labels = ([-100] * len(p_ids) + a_ids)[: args.max_len]
        return (torch.tensor(ids, dtype=torch.long),
                torch.tensor(labels, dtype=torch.long))

    t_enc = time.time()
    encoded = [encode_row(r) for r in rows]
    lens = sorted(len(x[0]) for x in encoded)
    print(f"tokenized in {time.time()-t_enc:.1f}s; len p50={lens[len(lens)//2]} "
          f"p90={lens[int(len(lens)*0.9)]} max={lens[-1]}", flush=True)

    # 6) оптимизатор + расписание
    try:
        import bitsandbytes as bnb

        opt_cls = getattr(bnb.optim, "PagedAdamW8bit", None)
    except Exception:  # noqa: BLE001
        opt_cls = None
    if opt_cls is not None and torch.cuda.is_available():
        opt = opt_cls(trainable, lr=args.lr, weight_decay=0.01)
        print("optimizer: PagedAdamW8bit", flush=True)
    else:
        opt = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=0.01)
        print("optimizer: AdamW torch", flush=True)

    n_epochs = float(args.epochs)
    steps_per_epoch = max(1, int(math.ceil(len(encoded) / max(1, args.grad_accum))))
    total_steps = max(1, int(math.ceil(steps_per_epoch * n_epochs)))
    n_opt_steps = total_steps
    warmup = max(1, int(0.03 * n_opt_steps))

    def lr_at(step: int) -> float:
        if step < warmup:
            return args.lr * (step + 1) / warmup
        p = min(1.0, (step - warmup) / max(1, n_opt_steps - warmup))
        return args.lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * p)))

    out_dir.mkdir(parents=True, exist_ok=True)
    tok.save_pretrained(str(out_dir))

    F = torch.nn.functional
    V = int(lm_head.weight.shape[0])
    chunk = 128
    global_step = max(0, min(int(resume_start or 0), total_steps))
    seen = global_step * args.grad_accum
    t_start = time.time()
    log_loss = 0.0
    log_tokens = 0
    log_batches = 0
    log_t0 = time.time()
    last_ep = 0
    while global_step < total_steps:
        ep0 = global_step // steps_per_epoch
        step_in_ep = global_step % steps_per_epoch
        ep = ep0 + 1
        last_ep = ep
        rng = random.Random(int(args.seed) * 1000 + ep0)
        order = list(range(len(encoded)))
        rng.shuffle(order)
        i0 = step_in_ep * args.grad_accum
        if i0 >= len(order):
            global_step += 1
            continue
        group = order[i0:i0 + args.grad_accum]
        denom = float(len(group))
        opt.zero_grad(set_to_none=True)
        step_loss_sum = 0.0
        step_valid = 0
        for k, idx in enumerate(group):
            ids, labels = encoded[idx]
            ids = ids.unsqueeze(0).to(dev)
            labels = labels.unsqueeze(0).to(dev)
            out = qwen(input_ids=ids, attention_mask=None, use_cache=False)
            hidden = out.last_hidden_state if hasattr(out, "last_hidden_state") else out[0]
            if not getattr(build_prompt, "_dbg", False) and idx == group[0]:
                build_prompt._dbg = True
                print(f"  [dbg] forward ok T={ids.shape[1]} "
                      f"vram_alloc={torch.cuda.memory_allocated()/1e9:.2f} "
                      f"vram_res={torch.cuda.memory_reserved()/1e9:.2f} "
                      f"hidden_req_grad={hidden.requires_grad}", flush=True)
            shift_hidden = hidden[:, :-1, :]
            shift_labels = labels[:, 1:].contiguous()
            valid = shift_labels != -100
            n_valid = int(valid.sum().item())
            if n_valid == 0:
                continue
            valid_pos = valid.nonzero(as_tuple=False)[:, 1]
            start = int(valid_pos.min().item())
            end = int(valid_pos.max().item()) + 1
            grad_hidden = torch.zeros_like(shift_hidden)
            loss_sum = 0.0
            scale = 1.0 / (denom * n_valid)
            for s in range(start, end, chunk):
                e = min(end, s + chunk)
                y = shift_labels[:, s:e]
                if not bool((y != -100).any()):
                    continue
                h_c = shift_hidden[:, s:e].detach().contiguous().requires_grad_(True)
                logits = lm_head(h_c)  # [1, c, V] bf16
                lc = F.cross_entropy(
                    logits.float().reshape(-1, V), y.reshape(-1),
                    ignore_index=-100, reduction="sum")
                (lc * scale).backward()
                loss_sum += float(lc.item())
                if h_c.grad is not None:
                    grad_hidden[:, s:e].copy_(h_c.grad)
                del h_c, logits, lc
            grad_hidden = grad_hidden.to(shift_hidden.dtype)
            shift_hidden.backward(grad_hidden)
            if idx == group[0] and getattr(build_prompt, "_dbg2", False) is False:
                build_prompt._dbg2 = True
                print(f"  [dbg] backbone backward ok "
                      f"vram_alloc={torch.cuda.memory_allocated()/1e9:.2f} "
                      f"vram_peak={torch.cuda.max_memory_allocated()/1e9:.2f}", flush=True)
            del out, hidden, shift_hidden, grad_hidden
            torch.cuda.empty_cache()
            avg = loss_sum / max(1, n_valid)
            step_loss_sum += avg
            step_valid += n_valid
            log_loss += avg
            log_tokens += n_valid
            log_batches += 1
            seen += 1

        # шаг оптимизатора
        lr = lr_at(global_step)
        for g in opt.param_groups:
            g["lr"] = lr
        try:
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        except Exception:  # noqa: BLE001
            pass
        opt.step()
        opt.zero_grad(set_to_none=True)
        global_step += 1
        if global_step % 5 == 0 or global_step <= 2 or global_step >= total_steps:
            dt = max(1e-6, time.time() - log_t0)
            print(f"ep={ep} step={global_step}/{n_opt_steps} "
                  f"loss={log_loss/max(1,log_batches):.4f} "
                  f"lr={lr:.2e} ans_tok/s={log_tokens/dt:.0f} "
                  f"step_s={dt*len(group)/max(1,log_batches):.2f} "
                  f"elapsed={time.time()-t_start:.0f}s "
                  f"vram={torch.cuda.max_memory_allocated()/1e9:.2f}GB",
                  flush=True)
            log_loss = 0.0
            log_tokens = 0
            log_batches = 0
            log_t0 = time.time()
        # периодический чекпоинт: можно продолжить после падения/перезапуска
        save_now = (args.save_every > 0 and global_step % args.save_every == 0)
        epoch_end = (global_step % steps_per_epoch == 0) or global_step >= total_steps
        if save_now or epoch_end or global_step >= total_steps:
            try:
                ckpt_dir = out_dir / "checkpoint"
                model.save_pretrained(str(ckpt_dir))
                state_file.write_text(json.dumps({
                    "step": global_step, "epoch": ep, "seen": seen,
                    "total_steps": total_steps, "max_len": args.max_len,
                    "r": args.r, "lr": args.lr,
                    "elapsed_s": round(time.time() - t_start, 1),
                    "saved": time.strftime("%Y-%m-%dT%H:%M:%S"),
                }, ensure_ascii=False, indent=1), encoding="utf-8")
                if epoch_end or global_step >= total_steps:
                    model.save_pretrained(str(out_dir))
                    ep_dir = Path(str(out_dir) + f"_ep{ep}")
                    ep_dir.mkdir(parents=True, exist_ok=True)
                    model.save_pretrained(str(ep_dir))
                    tok.save_pretrained(str(ep_dir))
                    print(f"saved adapter: {out_dir} (epoch {ep}, "
                          f"step {global_step})", flush=True)
                else:
                    print(f"checkpoint: step {global_step}/{total_steps}", flush=True)
            except Exception as e:  # noqa: BLE001
                print("save warning:", e, flush=True)

    try:
        (out_dir / "train_meta.json").write_text(json.dumps({
            "epoch": last_ep, "step": global_step, "samples": seen,
            "max_len": args.max_len, "r": args.r, "lr": args.lr,
        }, ensure_ascii=False, indent=1), encoding="utf-8")
    except Exception:  # noqa: BLE001
        pass
    print("LoRA-дообучение завершено:", out_dir, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
