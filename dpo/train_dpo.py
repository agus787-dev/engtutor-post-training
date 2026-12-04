"""DPO step 4: train the SFT model on the chosen / rejected pairs.

  policy    = base model + SFT adapter, trained further (only the LoRA weights change)
  reference = the same model before training. Its log-probabilities are computed once at the start,
              so only one model is in memory.
  DPO loss  = -log sigmoid( beta * [ (log pi - log pi_ref)(chosen) - (log pi - log pi_ref)(rejected) ] )
              -> the chosen answer becomes more likely than the rejected one, compared with the reference.
  SFT loss  = average -log pi(chosen) per token, added with --sft-weight, so the chosen answer itself does
              not become less likely (a known DPO problem: both answers are pushed down).
Before training the validation DPO loss must be 0.693 (= ln 2), because policy and reference are identical.

Run:  python3 dpo/train_dpo.py --base Qwen2.5-1.5B --adapter sft-lora-v3 --out sft-lora-v3-dpo --grad-ckpt
      python3 dpo/train_dpo.py --base Qwen2.5-0.5B --adapter sft-lora --out test --max-steps 2   (quick test)
Out:  chat_ui/adapters/<out>/   adapter of the best epoch + training_log.json
"""
import argparse
import json
import math
import random
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, get_linear_schedule_with_warmup

HERE = Path(__file__).parent
ROOT = HERE.parent


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--base", default="Qwen2.5-1.5B")
    p.add_argument("--adapter", default="sft-lora-v3", help="the SFT adapter in chat_ui/adapters/ to start from")
    p.add_argument("--out", default="sft-lora-v3-dpo", help="new adapter folder in chat_ui/adapters/")
    p.add_argument("--data", default=str(HERE / "data"), help="folder with train.jsonl and val.jsonl (pairs)")
    p.add_argument("--beta", type=float, default=0.1)
    p.add_argument("--sft-weight", type=float, default=1.0)
    p.add_argument("--lr", type=float, default=5e-6)
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--batch", type=int, default=4, help="pairs per step")
    p.add_argument("--max-len", type=int, default=256)
    p.add_argument("--grad-ckpt", action="store_true")
    p.add_argument("--max-steps", type=int, help="quick test: stop after N steps, nothing is saved")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def encode(tok, prompt, answer, max_len):
    """Same format as SFT: chat template prompt (masked) + answer + <|endoftext|> (trained)."""
    p_ids = tok(tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False,
                                        add_generation_prompt=True), add_special_tokens=False)["input_ids"]
    a_ids = tok(answer, add_special_tokens=False)["input_ids"] + [tok.eos_token_id]
    return (p_ids + a_ids)[:max_len], ([-100] * len(p_ids) + a_ids)[:max_len]


def pad(seqs, pad_id):
    width = max(len(ids) for ids, _ in seqs)
    ids = torch.full((len(seqs), width), pad_id)
    labels = torch.full((len(seqs), width), -100)
    mask = torch.zeros((len(seqs), width), dtype=torch.long)
    for k, (x, y) in enumerate(seqs):
        ids[k, :len(x)], labels[k, :len(y)], mask[k, :len(x)] = torch.tensor(x), torch.tensor(y), 1
    return ids, labels, mask


def answer_logprobs(model, seqs, pad_id, device):
    """Sum of log-probabilities of the answer tokens, and the number of answer tokens, for every sequence."""
    ids, labels, mask = (t.to(device) for t in pad(seqs, pad_id))
    logits = model(input_ids=ids, attention_mask=mask).logits[:, :-1].float()
    labels = labels[:, 1:]
    keep = labels != -100
    lp = torch.gather(F.log_softmax(logits, -1), 2, labels.clamp(min=0).unsqueeze(-1)).squeeze(-1)
    return (lp * keep).sum(-1), keep.sum(-1)


def losses(model, batch, ref, pad_id, device, args):
    """batch: list of (chosen_seq, rejected_seq, index); ref: reference log-probs per index."""
    seqs = [b[0] for b in batch] + [b[1] for b in batch]
    lp, n = answer_logprobs(model, seqs, pad_id, device)
    k = len(batch)
    pc, pr, nc = lp[:k], lp[k:], n[:k]
    rc = torch.tensor([ref[b[2]][0] for b in batch], device=device)
    rr = torch.tensor([ref[b[2]][1] for b in batch], device=device)
    margin = args.beta * ((pc - rc) - (pr - rr))
    dpo = -F.logsigmoid(margin).mean()
    sft = -(pc / nc).mean()
    return dpo, sft, {"acc": (margin > 0).float().mean().item(),
                      "reward_chosen": (args.beta * (pc - rc)).mean().item(),
                      "reward_rejected": (args.beta * (pr - rr)).mean().item()}


@torch.no_grad()
def evaluate(model, data, ref, pad_id, device, args):
    model.eval()
    tot = {"dpo": 0.0, "sft": 0.0, "acc": 0.0, "reward_chosen": 0.0, "reward_rejected": 0.0}
    for i in range(0, len(data), args.batch):
        batch = data[i:i + args.batch]
        dpo, sft, m = losses(model, batch, ref, pad_id, device, args)
        w = len(batch) / len(data)
        tot["dpo"] += dpo.item() * w; tot["sft"] += sft.item() * w
        for key in m:
            tot[key] += m[key] * w
    model.train()
    return {k: round(v, 4) for k, v in tot.items()}


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    if torch.cuda.is_available():
        device = "cuda"
    elif torch.backends.mps.is_available():
        device = "mps"
    else:
        device = "cpu"

    tok = AutoTokenizer.from_pretrained(ROOT / args.base)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    load = lambda name: [json.loads(l) for l in (Path(args.data) / name).read_text(encoding="utf-8").splitlines() if l.strip()]
    train_rows, val_rows = load("train.jsonl"), load("val.jsonl")
    enc = lambda rows, off: [(encode(tok, r["prompt"], r["chosen"], args.max_len),
                              encode(tok, r["prompt"], r["rejected"], args.max_len), off + i) for i, r in enumerate(rows)]
    train, val = enc(train_rows, 0), enc(val_rows, len(train_rows))

    model = AutoModelForCausalLM.from_pretrained(ROOT / args.base, dtype=torch.float32).to(device)
    if args.grad_ckpt:
        model.gradient_checkpointing_enable()
        model.enable_input_require_grads()
    model = PeftModel.from_pretrained(model, ROOT / "chat_ui" / "adapters" / args.adapter, is_trainable=True)
    for m in model.modules():   # dropout off: policy and reference must give the same numbers at the start
        if isinstance(m, torch.nn.Dropout):
            m.p = 0.0
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"device {device} | pairs train {len(train)} val {len(val)} | start adapter {args.adapter} | "
          f"trainable {trainable / 1e6:.1f}M | beta {args.beta} | sft-weight {args.sft_weight} | lr {args.lr}")

    # reference log-probs: the model before training, computed once
    model.eval()
    ref = {}
    with torch.no_grad():
        for i in range(0, len(train + val), args.batch):
            batch = (train + val)[i:i + args.batch]
            lp, _ = answer_logprobs(model, [b[0] for b in batch] + [b[1] for b in batch], pad_id, device)
            for j, b in enumerate(batch):
                ref[b[2]] = (lp[j].item(), lp[len(batch) + j].item())
    model.train()

    steps_per_epoch = math.ceil(len(train) / args.batch)
    total_steps = args.max_steps or steps_per_epoch * args.epochs
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr)
    sched = get_linear_schedule_with_warmup(opt, int(0.1 * total_steps), total_steps)
    out_dir = ROOT / "chat_ui" / "adapters" / args.out
    log = {"settings": vars(args), "pairs": {"train": len(train), "val": len(val)}, "steps": [], "epochs": []}

    def save_log():
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "training_log.json").write_text(json.dumps(log, indent=1), encoding="utf-8")

    if val and not args.max_steps:
        v0 = evaluate(model, val, ref, pad_id, device, args)
        print(f"before training | val {v0}   (DPO loss must be 0.693)")
        log["epochs"].append({"epoch": 0, **v0})

    best, step, start = float("inf"), 0, time.time()
    for epoch in range(1, args.epochs + 1):
        rng.shuffle(train)
        for i in range(0, len(train), args.batch):
            dpo, sft, m = losses(model, train[i:i + args.batch], ref, pad_id, device, args)
            loss = dpo + args.sft_weight * sft
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); opt.zero_grad()
            step += 1
            log["steps"].append({"step": step, "epoch": epoch, "dpo": round(dpo.item(), 4), "sft": round(sft.item(), 4),
                                 **{k: round(v, 4) for k, v in m.items()}})
            if step % 10 == 0 or step == 1 or args.max_steps:
                print(f"step {step}/{total_steps} | epoch {epoch} | dpo {dpo.item():.3f} | sft {sft.item():.3f} | "
                      f"acc {m['acc']:.2f} | {(time.time() - start) / 60:.1f} min", flush=True)
            if args.max_steps and step >= args.max_steps:
                print(f"Quick test OK: {step} steps in {time.time() - start:.0f} s (nothing saved)")
                return
        v = evaluate(model, val, ref, pad_id, device, args) if val else {"dpo": 0.0, "sft": 0.0}
        score = v["dpo"] + args.sft_weight * v["sft"]
        saved = score < best
        if saved:
            best = score
            model.save_pretrained(out_dir)
        log["epochs"].append({"epoch": epoch, **v, "saved": saved})
        save_log()
        print(f"=== epoch {epoch} done | val {v} | {'saved (best so far)' if saved else 'not saved'}", flush=True)

    log["minutes"] = round((time.time() - start) / 60, 1)
    save_log()
    print(f"Finished in {log['minutes']} min | adapter: {out_dir}")


if __name__ == "__main__":
    main()
