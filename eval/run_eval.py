"""Evaluation: asks a model all questions in eval_set.json, checks the answers and saves them.

Run:  python3 eval/run_eval.py                    ->  eval/results/base.json
      python3 eval/run_eval.py --model sft-lora   ->  eval/results/sft-lora.json  (adapter from chat_ui/adapters/)
      python3 eval/run_eval.py --limit 5          ->  only the first 5 questions
"""
import argparse
import json
import re
from collections import Counter
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = Path(__file__).parent
ADAPTERS = HERE.parent / "chat_ui" / "adapters"   # trained LoRA / QLoRA adapters (same folder as the chat UI)

APOSTROPHES = str.maketrans({c: "'" for c in "‘’ʻʼ`"})   # o‘ = oʻ = o'


def norm(text):
    return text.translate(APOSTROPHES).lower()


def auto_check(item, answer):
    """True / False: the automatic check. Language and clean ending are not checked by code."""
    if "items" in item:   # "3 ta" -> exactly 3 numbered or bulleted lines
        n = len(re.findall(r"^\s*(?:\d+[.)]|[-•*])\s+\S", answer, flags=re.M))
        if n == 0:   # no list (e.g. "bitta gap tuz" -> one plain sentence): count sentences instead
            n = len(re.findall(r"[^.!?]+[.!?]+", answer))   # only real sentences ending with . ! ?
        return n == item["items"]
    # An answer that only repeats the question must not pass: remove the question text first.
    a = norm(answer).replace(norm(item["messages"][0]["content"]), " ")
    return any(norm(key) in a for key in item["accept"])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="base", help="'base' or an adapter folder name in chat_ui/adapters/")
    p.add_argument("--base", default="Qwen2.5-0.5B")
    p.add_argument("--name", help="result file name (default: --model)")
    p.add_argument("--limit", type=int)
    p.add_argument("--max-new-tokens", type=int, default=100)
    args = p.parse_args()

    items = json.loads((HERE / "eval_set.json").read_text(encoding="utf-8"))[:args.limit]

    # Mac GPU (MPS) -> NVIDIA GPU (CUDA) -> CPU
    if torch.backends.mps.is_available():
        device, dtype = "mps", torch.float16
    elif torch.cuda.is_available():
        device, dtype = "cuda", torch.float16
    else:
        device, dtype = "cpu", torch.float32

    base_path = HERE.parent / args.base
    tok = AutoTokenizer.from_pretrained(base_path)
    tok.pad_token = tok.pad_token or tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(base_path, dtype=dtype).to(device).eval()
    stop_ids = [tok.eos_token_id]
    if args.model != "base":
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, ADAPTERS / args.model).eval()
        stop_ids.append(tok.convert_tokens_to_ids("<|im_end|>"))   # a trained model ends its answer with this token

    results = []
    for i, item in enumerate(items, 1):
        user = item["messages"][0]
        if args.model == "base":
            # The base model does not know any chat format: raw text, like in the chat UI.
            prompt = user["content"]
        else:
            prompt = tok.apply_chat_template([user], tokenize=False, add_generation_prompt=True)
        inp = tok(prompt, return_tensors="pt").to(device)
        with torch.no_grad():
            out = model.generate(**inp, max_new_tokens=args.max_new_tokens, do_sample=False,
                                 repetition_penalty=1.1, pad_token_id=tok.pad_token_id, eos_token_id=stop_ids)
        answer = tok.decode(out[0][inp["input_ids"].shape[1]:], skip_special_tokens=True).strip()
        results.append({
            "id": item["id"],
            "task": item["task"],
            "messages": [user, {"role": "assistant", "content": answer}],
            "reference": item["messages"][1]["content"],
            "auto_pass": auto_check(item, answer),
        })
        print(f"[{i}/{len(items)}] {item['id']}: {'OK' if results[-1]['auto_pass'] else '--'}")

    name = args.name or args.model
    out_path = HERE / "results" / f"{name}.json"
    out_path.parent.mkdir(exist_ok=True)
    out_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")

    total, passed = Counter(r["task"] for r in results), Counter(r["task"] for r in results if r["auto_pass"])
    print(f"\n{name}: automatic check")
    for task in total:
        print(f"  {task:<12} {passed[task]}/{total[task]}")
    print(f"  {'total':<12} {sum(passed.values())}/{len(results)}")
    print("Saved:", out_path)


if __name__ == "__main__":
    main()
