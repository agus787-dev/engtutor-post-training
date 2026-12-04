"""SFT with LoRA or QLoRA: the base model is frozen, only a small LoRA adapter is trained.

  --method lora    base model in full precision (float32)
  --method qlora   base model compressed to 4-bit (needs an NVIDIA GPU: bitsandbytes does not run on CPU or Mac)

Both methods use the same settings, so the results can be compared fairly.

Run:  python3 sft/train_sft.py --method lora
      python3 sft/train_sft.py --method qlora
      python3 sft/train_sft.py --method lora --max-steps 3     (quick test: memory and speed, nothing is saved)
      python3 sft/train_sft.py --method lora --base Qwen2.5-1.5B --out sft-lora-1.5b --grad-ckpt   (SFT v2)
      python3 sft/train_sft.py --method lora --data sft_v3/data --out sft-lora-v3                    (SFT v3 data)
Out:  chat_ui/adapters/sft-<method>/                       adapter of the best epoch (lowest validation loss)
      chat_ui/adapters/sft-<method>/training_log.json      loss of every step, validation loss of every epoch
"""
import argparse
import json
import math
import random
import time
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import AutoModelForCausalLM, AutoTokenizer, get_linear_schedule_with_warmup

ROOT = Path(__file__).parent.parent


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--method", choices=["lora", "qlora"], required=True)
    p.add_argument("--base", default="Qwen2.5-0.5B")
    p.add_argument("--data", default="sft", help="folder with train.jsonl and val.jsonl (v1: sft, v3: sft_v3/data)")
    p.add_argument("--out", help="adapter folder name in chat_ui/adapters/ (default: sft-<method>)")
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--rank", type=int, default=16)
    p.add_argument("--alpha", type=int, default=32)
    p.add_argument("--dropout", type=float, default=0.05)
    p.add_argument("--max-len", type=int, default=256)
    p.add_argument("--max-steps", type=int, help="stop after this many steps (quick test, nothing is saved)")
    p.add_argument("--grad-ckpt", action="store_true",
                   help="gradient checkpointing: less GPU memory, a bit slower (for bigger models, e.g. 1.5B)")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def encode(tok, ex, max_len):
    """Chat template text; labels = -100 for the question part, so loss is computed only on the answer.

    <|im_start|>system ... <|im_start|>user ... <|im_start|>assistant   -> masked (-100)
    answer text <|endoftext|>                                            -> trained (answer AND stop)

    Why <|endoftext|> and not <|im_end|>: in the BASE model <|im_end|> was never trained (its embedding is
    weak and like many unused tokens). LoRA does not change embeddings, so the model cannot learn to pick
    <|im_end|> and writes random tokens instead (first run: 'FilterWhere', '겁'). <|endoftext|> was trained
    in pretraining, so the model can learn to stop with it.
    """
    user, assistant = ex["messages"]
    prompt = tok.apply_chat_template([user], tokenize=False, add_generation_prompt=True)
    prompt_ids = tok(prompt, add_special_tokens=False)["input_ids"]
    answer_ids = tok(assistant["content"], add_special_tokens=False)["input_ids"] + [tok.eos_token_id]
    ids = (prompt_ids + answer_ids)[:max_len]
    labels = ([-100] * len(prompt_ids) + answer_ids)[:max_len]
    return ids, labels


def batches(data, batch_size, pad_id, shuffle, rng):
    order = list(range(len(data)))
    if shuffle:
        rng.shuffle(order)
    for i in range(0, len(order), batch_size):
        chunk = [data[j] for j in order[i:i + batch_size]]
        width = max(len(ids) for ids, _ in chunk)
        ids = torch.full((len(chunk), width), pad_id)
        labels = torch.full((len(chunk), width), -100)
        mask = torch.zeros((len(chunk), width), dtype=torch.long)
        for k, (x, y) in enumerate(chunk):   # right padding
            ids[k, :len(x)] = torch.tensor(x)
            labels[k, :len(y)] = torch.tensor(y)
            mask[k, :len(x)] = 1
        yield ids, labels, mask


@torch.no_grad()
def val_loss(model, data, batch_size, pad_id, device):
    model.eval()
    total, n = 0.0, 0
    for ids, labels, mask in batches(data, batch_size, pad_id, False, None):
        out = model(input_ids=ids.to(device), attention_mask=mask.to(device), labels=labels.to(device))
        total += out.loss.item() * len(ids); n += len(ids)
    model.train()
    return total / n


def load_model(args, device):
    if args.method == "qlora":
        from transformers import BitsAndBytesConfig
        bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                                 bnb_4bit_compute_dtype=torch.float16)
        model = AutoModelForCausalLM.from_pretrained(ROOT / args.base, quantization_config=bnb,
                                                     device_map={"": 0})   # one GPU
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=args.grad_ckpt)
        n4 = sum(1 for m in model.modules() if m.__class__.__name__ == "Linear4bit")
        print(f"QLoRA: {n4} layers in 4-bit")
    else:
        model = AutoModelForCausalLM.from_pretrained(ROOT / args.base, dtype=torch.float32).to(device)
        if args.grad_ckpt:
            model.gradient_checkpointing_enable()
            model.enable_input_require_grads()   # needed when the base is frozen and only LoRA is trained
        print("LoRA: base model in float32" + (" | gradient checkpointing on" if args.grad_ckpt else ""))
    return model


def main():
    args = parse_args()
    args.out = args.out or f"sft-{args.method}"
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")

    tok = AutoTokenizer.from_pretrained(ROOT / args.base)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    load = lambda name: [encode(tok, json.loads(l), args.max_len)
                         for l in (ROOT / args.data / name).read_text(encoding="utf-8").splitlines() if l.strip()]
    train, val = load("train.jsonl"), load("val.jsonl")

    model = load_model(args, device)
    lora = LoraConfig(r=args.rank, lora_alpha=args.alpha, lora_dropout=args.dropout, task_type="CAUSAL_LM",
                      target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
    model = get_peft_model(model, lora)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"method {args.method} | device {device} | train {len(train)} | val {len(val)} | "
          f"trainable {trainable / 1e6:.1f}M of {total / 1e6:.0f}M ({100 * trainable / total:.2f}%)")

    steps_per_epoch = math.ceil(len(train) / args.batch)
    total_steps = args.max_steps or steps_per_epoch * args.epochs
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr)
    sched = get_linear_schedule_with_warmup(opt, int(0.03 * total_steps), total_steps)

    out_dir = ROOT / "chat_ui" / "adapters" / args.out
    log = {"settings": vars(args), "trainable_params": trainable, "steps": [], "epochs": []}

    def save_log():
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "training_log.json").write_text(json.dumps(log, indent=1), encoding="utf-8")

    if not args.max_steps:
        v0 = val_loss(model, val, args.batch, pad_id, device)
        print(f"before training | validation loss {v0:.3f}")
        log["epochs"].append({"epoch": 0, "val_loss": round(v0, 4)})

    best, step, start = float("inf"), 0, time.time()
    model.train()
    for epoch in range(1, args.epochs + 1):
        for ids, labels, mask in batches(train, args.batch, pad_id, True, rng):
            loss = model(input_ids=ids.to(device), attention_mask=mask.to(device), labels=labels.to(device)).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); opt.zero_grad()
            step += 1
            log["steps"].append({"step": step, "epoch": epoch, "loss": round(loss.item(), 4)})
            if step % 10 == 0 or step == 1 or args.max_steps:
                done = (time.time() - start) / 60
                left = done / step * (total_steps - step)
                print(f"step {step}/{total_steps} | epoch {epoch} | loss {loss.item():.3f} | "
                      f"{done:.1f} min passed | ~{left:.0f} min left", flush=True)
            if args.max_steps and step >= args.max_steps:
                mem = f" | GPU memory {torch.cuda.max_memory_allocated() / 1e9:.1f} GB" if device == "cuda" else ""
                print(f"Quick test OK: {step} steps in {time.time() - start:.0f} s{mem} (nothing saved)")
                return

        v = val_loss(model, val, args.batch, pad_id, device)
        saved = v < best
        if saved:
            best = v
            model.save_pretrained(out_dir)   # only the adapter (a few MB), not the whole model
        log["epochs"].append({"epoch": epoch, "val_loss": round(v, 4), "saved": saved})
        save_log()   # after every epoch: an interrupted run still leaves a log
        print(f"=== epoch {epoch} done | validation loss {v:.3f} | {'saved (best so far)' if saved else 'not saved'}",
              flush=True)

    log["minutes"] = round((time.time() - start) / 60, 1)
    log["best_val_loss"] = round(best, 4)
    save_log()
    print(f"Finished in {log['minutes']} min | best validation loss {best:.3f} | adapter: {out_dir}")


if __name__ == "__main__":
    main()
