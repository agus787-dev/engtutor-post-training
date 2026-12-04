"""DPO step 2: the SFT model writes several different answers to every prompt. Writes dpo/data/generations.jsonl

Sampling (do_sample=True, temperature 0.8) instead of greedy decoding: at every step the next token is drawn
at random from the model's probabilities, so the same question gets different answers - some good, some bad.
Step 3 (label.py) then picks a better (chosen) and a worse (rejected) answer.

Run:  python3 dpo/generate.py --base Qwen2.5-1.5B --adapter sft-lora-v3
      python3 dpo/generate.py --base Qwen2.5-0.5B --adapter sft-lora --limit 3 --n 2   (quick test)
"""
import argparse
import json
import time
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = Path(__file__).parent
ROOT = HERE.parent


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--base", default="Qwen2.5-1.5B")
    p.add_argument("--adapter", default="sft-lora-v3", help="adapter folder in chat_ui/adapters/ (the SFT model)")
    p.add_argument("--prompts", default=str(HERE / "data" / "prompts.jsonl"))
    p.add_argument("--out", default=str(HERE / "data" / "generations.jsonl"))
    p.add_argument("--n", type=int, default=8, help="answers per prompt")
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--max-new-tokens", type=int, default=100)
    p.add_argument("--prompts-per-batch", type=int, default=4, help="prompts generated together (x n answers)")
    p.add_argument("--limit", type=int, help="only the first N prompts (quick test)")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        device, dtype = "cuda", torch.float16
    elif torch.backends.mps.is_available():
        device, dtype = "mps", torch.float32   # float16 + batched sampling gives NaN probabilities on the Mac GPU
    else:
        device, dtype = "cpu", torch.float32

    tok = AutoTokenizer.from_pretrained(ROOT / args.base)
    tok.pad_token = tok.pad_token or tok.eos_token
    tok.padding_side = "left"   # generation with a batch of prompts needs padding on the left
    model = AutoModelForCausalLM.from_pretrained(ROOT / args.base, dtype=dtype).to(device)
    model = PeftModel.from_pretrained(model, ROOT / "chat_ui" / "adapters" / args.adapter).eval()
    stop_ids = [tok.eos_token_id, tok.convert_tokens_to_ids("<|im_end|>")]

    prompts = [json.loads(l) for l in Path(args.prompts).read_text(encoding="utf-8").splitlines() if l.strip()]
    prompts = prompts[:args.limit]
    out = open(args.out, "w", encoding="utf-8")
    start = time.time()
    for i in range(0, len(prompts), args.prompts_per_batch):
        batch = prompts[i:i + args.prompts_per_batch]
        texts = [tok.apply_chat_template([{"role": "user", "content": r["prompt"]}], tokenize=False,
                                         add_generation_prompt=True) for r in batch]
        inp = tok(texts, return_tensors="pt", padding=True).to(device)
        with torch.no_grad():
            gen = model.generate(**inp, do_sample=True, temperature=args.temperature, top_p=1.0,
                                 num_return_sequences=args.n, max_new_tokens=args.max_new_tokens,
                                 pad_token_id=tok.pad_token_id, eos_token_id=stop_ids)
        new = gen[:, inp["input_ids"].shape[1]:]
        for j, r in enumerate(batch):
            answers = []
            for seq in new[j * args.n:(j + 1) * args.n]:
                ids = seq.tolist()
                finished = any(t in stop_ids for t in ids)   # stopped by itself (not cut at max_new_tokens)
                answers.append({"text": tok.decode(ids, skip_special_tokens=True).strip(), "finished": finished})
            out.write(json.dumps({**r, "answers": answers}, ensure_ascii=False) + "\n")
        out.flush()
        done = min(i + args.prompts_per_batch, len(prompts))
        if done % 40 < args.prompts_per_batch or done == len(prompts):
            mins = (time.time() - start) / 60
            print(f"{done}/{len(prompts)} prompts | {mins:.1f} min | ~{mins / done * (len(prompts) - done):.0f} min left",
                  flush=True)
    out.close()
    print(f"Saved {len(prompts)} prompts x {args.n} answers -> {args.out}")


if __name__ == "__main__":
    main()
