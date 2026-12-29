"""Оценка LLM-Дирижёра на held-out SFT-сценариях.

Метрики: валидность JSON, точное совпадение действий, action-type F1,
правильность value, непустой say, latency. Бэкенды:
- `llama` — наш llama-server (базовая 9B GGUF);
- `peft` — HF 9B + LoRA адаптер (in-process 4-bit) для проверки обученной LoRA.
Запуск:
  .venv\\Scripts\\python.exe -X utf8 tools\\eval_director_llm.py --limit 60
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from autodj import director, llama_runtime  # noqa: E402
from autodj.vibe import _extract_json  # noqa: E402


def _norm_actions(actions) -> list[tuple[str, str]]:
    out = []
    for a in actions or []:
        if not isinstance(a, dict):
            continue
        typ = str(a.get("type") or a.get("action") or "").strip().lower()
        if typ == "none":
            continue
        val = a.get("value")
        if val is None:
            vs = ""
        elif isinstance(val, float) and val.is_integer():
            vs = str(int(val))
        else:
            vs = str(val).strip().lower()
        out.append((typ, vs))
    return sorted(out)


def _gold_actions(rec: dict) -> list[tuple[str, str]]:
    try:
        ans = json.loads(rec.get("answer") or "{}")
    except Exception:  # noqa: BLE001
        return []
    return _norm_actions(ans.get("actions"))


def _value_ok(typ: str, gold: str, pred: str) -> bool:
    if not gold:
        return True
    if typ in ("extend_time", "delay_start", "set_phase"):
        try:
            return abs(float(gold) - float(pred)) <= 1.0
        except (TypeError, ValueError):
            return gold in pred or pred in gold
    if typ in ("set_query", "avoid"):
        return bool(pred) and (gold == pred or gold in pred or pred in gold
                               or len(set(gold.split()) & set(pred.split())) >= 1)
    if typ == "block":
        g = gold.replace("_", " ").replace("-", " ").strip()
        p = pred.replace("_", " ").replace("-", " ").strip()
        return bool(p) and (g in p or p in g or g[:18] in p)
    return True


class PeftBackend:
    def __init__(self, base: str, adapter: str):
        from autodj.torch_env import ensure_torch

        self.torch = ensure_torch()
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

        self.tok = AutoTokenizer.from_pretrained(base, local_files_only=True)
        if self.tok.pad_token_id is None:
            self.tok.pad_token = self.tok.eos_token
        qc = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=self.torch.bfloat16)
        model = AutoModelForCausalLM.from_pretrained(
            base, quantization_config=qc, device_map="auto",
            torch_dtype=self.torch.bfloat16, local_files_only=True)
        try:
            from peft import PeftModel

            model = PeftModel.from_pretrained(model, adapter)
        except Exception as e:  # noqa: BLE001
            print("adapter load:", e, flush=True)
        self.model = model.eval()

    def __call__(self, system: str, user: str, max_new_tokens: int = 320) -> str:
        tok, model = self.tok, self.model
        msgs = [{"role": "system", "content": system},
                {"role": "user", "content": user}]
        prompt = tok.apply_chat_template(msgs, tokenize=False,
                                         add_generation_prompt=True)
        inp = tok(prompt, return_tensors="pt", truncation=True,
                  max_length=4096)
        inp = {k: v.to(model.device) for k, v in inp.items()}
        with self.torch.no_grad():
            out = model.generate(**inp, max_new_tokens=max_new_tokens,
                                 do_sample=False, pad_token_id=tok.eos_token_id)
        n = inp["input_ids"].shape[1]
        return tok.decode(out[0][n:], skip_special_tokens=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "data" / "director_sft.eval.jsonl"))
    ap.add_argument("--limit", type=int, default=60)
    ap.add_argument("--backend", choices=["llama", "peft"], default="llama")
    ap.add_argument("--base", default="D:/AutoDJModels/Qwen3.5-9B-HF")
    ap.add_argument("--adapter", default="")
    ap.add_argument("--out", default=str(ROOT / "data" / "director_llm_eval.json"))
    args = ap.parse_args()
    rows = []
    with Path(args.data).open("r", encoding="utf-8") as f:
        for ln in f:
            if ln.strip():
                rows.append(json.loads(ln))
    if args.limit:
        rows = rows[:args.limit]
    be = (PeftBackend(args.base, args.adapter) if args.backend == "peft"
          else (lambda s, u, max_new_tokens=320: llama_runtime.generate(
              s, u, max_new_tokens=max_new_tokens, temperature=0.0)))
    valid = exact = 0
    tp = fp = fn = 0
    val_ok = val_tot = 0
    say_ok = 0
    lat = []
    per_type = Counter()
    errors = []
    details = []
    for i, r in enumerate(rows):
        t0 = time.time()
        try:
            raw = be(r["system"], r["user"], 300)
        except Exception as e:  # noqa: BLE001
            raw = ""
            errors.append(f"{i}: {type(e).__name__}: {e}")
        dt = time.time() - t0
        lat.append(dt)
        obj = None
        try:
            obj = _extract_json(raw)
            if isinstance(obj, dict) and ("say" in obj or "actions" in obj):
                valid += 1
        except Exception:  # noqa: BLE001
            obj = None
        gold = _gold_actions(r)
        pred = _norm_actions(obj.get("actions")) if obj else []
        gset = {(t, "") for t, _ in gold}
        pset = {(t, "") for t, _ in pred}
        tp += len(gset & pset)
        fp += len(pset - gset)
        fn += len(gset - pset)
        ok_action = (sorted(t for t, _ in gold) == sorted(t for t, _ in pred))
        if ok_action and gold:
            vv = all(_value_ok(t, v, dict(pred).get(t, "")) for t, v in gold)
            val_tot += 1
            val_ok += int(vv)
            ok_action = vv
        elif ok_action and not gold and not pred:
            pass
        if ok_action:
            exact += 1
        if obj and str(obj.get("say") or "").strip():
            say_ok += 1
        meta = (r.get("meta") or {}).get("intent", "")
        per_type[meta] += 1
        if len(details) < 30:
            details.append({
                "intent": meta, "gold": gold, "pred": pred,
                "exact": bool(ok_action), "sec": round(dt, 2),
                "say": str((obj or {}).get("say") or "")[:240],
                "raw_tail": raw[-160:] if obj is None else "",
            })
        if (i + 1) % 10 == 0:
            print(f"{i+1}/{len(rows)} valid={valid} exact={exact} "
                  f"say_ok={say_ok}", flush=True)
    n = max(1, len(rows))
    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    f1 = 2 * prec * rec / max(1e-9, prec + rec)
    res = {
        "backend": args.backend, "adapter": args.adapter, "n": len(rows),
        "json_valid": round(valid / n, 3),
        "exact_action_match": round(exact / n, 3),
        "action_type_f1": round(f1, 3),
        "action_type_precision": round(prec, 3),
        "action_type_recall": round(rec, 3),
        "value_acc": round(val_ok / max(1, val_tot), 3),
        "say_nonempty": round(say_ok / n, 3),
        "latency_s": {"mean": round(sum(lat) / n, 2),
                      "p50": round(sorted(lat)[len(lat) // 2], 2)},
        "errors": errors[:5],
        "details": details,
    }
    Path(args.out).write_text(json.dumps(res, ensure_ascii=False, indent=1),
                              encoding="utf-8")
    print(json.dumps({k: v for k, v in res.items()
                      if k not in ("details", "errors")},
                     ensure_ascii=False, indent=1), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
