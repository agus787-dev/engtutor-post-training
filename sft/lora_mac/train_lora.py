"""SFT with LoRA on a Mac (Apple GPU, MPS): the base model is frozen, only a small LoRA adapter is trained.

Run:  python3 sft/lora_mac/train_lora.py
Out:  chat_ui/adapters/sft-lora/         the adapter of the best epoch (lowest validation loss)
      sft/lora_mac/training_log.json     loss of every step and validation loss of every epoch
"""
import argparse
import json
import math
import random
import time
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, get_linear_schedule_with_warmup

HERE = Path(__file__).parent
ROOT = HERE.parent.parent


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--base", default="Qwen2.5-0.5B")
    p.add_argument("--out", default="sft-lora", help="adapter folder name in chat_ui/adapters/")
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--rank", type=int, default=16)
    p.add_argument("--alpha", type=int, default=32)
    p.add_argument("--dropout", type=float, default=0.05)
    p.add_argument("--max-len", type=int, default=256)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def encode(tok, ex, max_len):
    """Chat template text; labels = -100 for the question part, so loss is computed only on the answer.

    <|im_start|>user ... <|im_end|> <|im_start|>assistant   -> masked (-100)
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
def val_loss(model, data, args, pad_id, device):
    model.eval()
    total, n = 0.0, 0
    for ids, labels, mask in batches(data, args.batch, pad_id, False, None):
        out = model(input_ids=ids.to(device), attention_mask=mask.to(device), labels=labels.to(device))
        total += out.loss.item() * len(ids); n += len(ids)
    model.train()
    return total / n


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    device = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")

    tok = AutoTokenizer.from_pretrained(ROOT / args.base)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    load = lambda name: [encode(tok, json.loads(l), args.max_len)
                         for l in (ROOT / "sft" / name).read_text(encoding="utf-8").splitlines() if l.strip()]
    train, val = load("train.jsonl"), load("val.jsonl")

    # float32: the safest precision for training on a Mac GPU
    model = AutoModelForCausalLM.from_pretrained(ROOT / args.base, dtype=torch.float32).to(device)
    lora = LoraConfig(r=args.rank, lora_alpha=args.alpha, lora_dropout=args.dropout, task_type="CAUSAL_LM",
                      target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
    model = get_peft_model(model, lora)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"device {device} | train {len(train)} | val {len(val)} | "
          f"trainable {trainable / 1e6:.1f}M of {total / 1e6:.0f}M ({100 * trainable / total:.2f}%)")

    steps_per_epoch = math.ceil(len(train) / args.batch)
    total_steps = steps_per_epoch * args.epochs
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr)
    sched = get_linear_schedule_with_warmup(opt, int(0.03 * total_steps), total_steps)

    out_dir = ROOT / "chat_ui" / "adapters" / args.out
    log = {"settings": vars(args), "trainable_params": trainable, "steps": [], "epochs": []}
    v0 = val_loss(model, val, args, pad_id, device)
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
            if step % 10 == 0 or step == 1:
                done = (time.time() - start) / 60
                left = done / step * (total_steps - step)
                print(f"step {step}/{total_steps} | epoch {epoch} | loss {loss.item():.3f} | "
                      f"{done:.1f} min passed | ~{left:.0f} min left", flush=True)

        v = val_loss(model, val, args, pad_id, device)
        saved = v < best
        if saved:
            best = v
            model.save_pretrained(out_dir)   # only the adapter (a few MB), not the whole model
        log["epochs"].append({"epoch": epoch, "val_loss": round(v, 4), "saved": saved})
        print(f"=== epoch {epoch} done | validation loss {v:.3f} | {'saved (best so far)' if saved else 'not saved'}",
              flush=True)

    log["minutes"] = round((time.time() - start) / 60, 1)
    log["best_val_loss"] = round(best, 4)
    (HERE / "training_log.json").write_text(json.dumps(log, indent=1), encoding="utf-8")
    print(f"Finished in {log['minutes']} min | best validation loss {best:.3f} | adapter: {out_dir}")


if __name__ == "__main__":
    main()
