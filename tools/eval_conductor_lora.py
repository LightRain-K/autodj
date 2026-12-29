"""Проверка LoRA-дирижёра: точность шаблона на eval + реальные запросы."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from autodj.torch_env import ensure_torch  # noqa: E402

torch = ensure_torch()
from autodj import conductor  # noqa: E402
from autodj.lyrics import setup_cuda_dll_dirs  # noqa: E402

setup_cuda_dll_dirs()
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig  # noqa: E402
from peft import PeftModel  # noqa: E402

BASE = Path("D:/AutoDJModels/Qwen3-4B-Instruct-2507-HF")
ADAPTER = ROOT / "data" / "conductor_lora"
EVAL = ROOT / "data" / "conductor_dataset.eval.jsonl"


def main() -> int:
    from train_conductor_lora import build_system

    system = build_system()
    tok = AutoTokenizer.from_pretrained(str(BASE), local_files_only=True)
    qc = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                            bnb_4bit_use_double_quant=True,
                            bnb_4bit_compute_dtype=torch.bfloat16)
    base = AutoModelForCausalLM.from_pretrained(
        str(BASE), quantization_config=qc, device_map="auto",
        torch_dtype=torch.bfloat16, local_files_only=True)
    model = PeftModel.from_pretrained(base, str(ADAPTER))
    model.eval()

    def ask(user: str) -> tuple[dict | None, float]:
        t0 = time.time()
        text = tok.apply_chat_template(
            [{"role": "system", "content": system},
             {"role": "user", "content": user}],
            tokenize=False, add_generation_prompt=True)
        inp = tok(text, return_tensors="pt").to(model.device)
        with torch.no_grad():
            out = model.generate(**inp, max_new_tokens=140, do_sample=False,
                                 pad_token_id=tok.eos_token_id)
        gen = tok.decode(out[0][inp["input_ids"].shape[1]:],
                         skip_special_tokens=True)
        try:
            return conductor._extract_json(gen), time.time() - t0
        except Exception as e:  # noqa: BLE001
            print("  parse error:", e, "raw:", gen[:160], flush=True)
            return None, time.time() - t0

    rows = [json.loads(x) for x in EVAL.read_text(encoding="utf-8").splitlines()
            if x.strip()]
    ok_t = ok_n = 0
    t0 = time.time()
    errs = []
    for i, r in enumerate(rows, 1):
        raw, dt = ask(r["user"])
        if raw:
            got = conductor._coerce_spec(raw, r["user"], "lora")
        else:
            got = {"template": None, "n_tracks": None}
        tm = got.get("template") == r["template"]
        exp_n = r.get("n_tracks")
        got_n = got.get("n_tracks")
        nm = (exp_n is None and got_n is None) or (exp_n == got_n)
        ok_t += int(tm)
        ok_n += int(nm)
        if not tm:
            errs.append((r["user"][:42], r["template"], got.get("template")))
        print(f"{i}/{len(rows)} {'OK' if tm else 'MISS'} {dt:.1f}s "
              f"exp={r['template']} got={got.get('template')} "
              f"n={exp_n}/{got_n}", flush=True)
    real = [
        "корпоратив 40+, 22:00–02:00, начать спокойно, к 23:30 танцпол, "
        "без тяжёлого рэпа, побольше русской попсы и диско",
        "нужна музыка про любовь и лето для романтического вечера",
        "новогодний корпоратив на 25 человек, много тематических песен",
        "клубная ночь с 23:00 до 06:00: разогрев, пик и afterparty",
    ]
    real_out = []
    print("\n--- real queries ---")
    for q in real:
        raw, dt = ask(q)
        spec = conductor._coerce_spec(raw, q, "lora") if raw else None
        print(f"{dt:.1f}s {q[:48]} -> {spec and spec.get('template')} "
              f"n={spec and spec.get('n_tracks')} | "
              f"{spec and spec.get('reason')}", flush=True)
        real_out.append({"query": q, "spec": spec, "sec": round(dt, 1)})
    metrics = {
        "n_eval": len(rows), "template_acc": round(ok_t / max(1, len(rows)), 3),
        "n_tracks_acc": round(ok_n / max(1, len(rows)), 3),
        "misses": errs[:10], "elapsed_s": round(time.time() - t0, 1),
        "real_queries": real_out,
    }
    (ROOT / "data" / "conductor_lora_metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=1), encoding="utf-8")
    print("\nMETRICS", {k: metrics[k] for k in ("n_eval", "template_acc",
                                               "n_tracks_acc", "elapsed_s")},
          flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
