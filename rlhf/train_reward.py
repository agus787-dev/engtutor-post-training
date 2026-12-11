"""RLHF step 2: train the reward model -> rlhf/models/<folder>/

On Kaggle (GPU):  python rlhf/train_reward.py
Local test:       python rlhf/train_reward.py --max-steps 2 --batch-size 2 --out /tmp/rm-test

Loss (Bradley-Terry):  -log sigmoid(score(chosen) - score(rejected))
  The more the chosen score exceeds the rejected score, the smaller the loss.
  At the start both scores are almost equal: difference ~0, loss = -log(0.5) = 0.693.
"""
import argparse
import json
import math
import random
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

import scalar_model

HERE = Path(__file__).parent
ROOT = HERE.parent
MAX_TOKENS = 384   # longer texts are truncated
# Tasks whose correct answer is naturally short (refusal, "Bilmayman"): skipped by the length check.
SHORT_ANSWER_TASKS = ("harmful", "cheating", "idk")


def encode(tok, prompt, answer):
    """Same format as SFT and DPO: the question in the chat template, <|endoftext|> after the answer."""
    text = tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True)
    ids = tok(text, add_special_tokens=False)["input_ids"] + tok(answer, add_special_tokens=False)["input_ids"]
    return (ids + [tok.eos_token_id])[:MAX_TOKENS]


def load_pairs(tok, path):
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    for row in rows:
        row["c"] = encode(tok, row["prompt"], row["chosen"])     # chosen tokens
        row["r"] = encode(tok, row["prompt"], row["rejected"])   # rejected tokens
    return rows


def pair_scores(model, batch, pad_id, device):
    """Score all chosen and rejected answers in one forward pass: first the chosen ones, then the rejected."""
    scores = scalar_model.last_scores(model, [p["c"] for p in batch] + [p["r"] for p in batch], pad_id, device)
    return scores[:len(batch)], scores[len(batch):]


@torch.no_grad()
def evaluate(model, data, batch_size, pad_id, device):
    """Loss and accuracy (accuracy = share of pairs where the chosen score is above the rejected score)."""
    model.eval()
    parts = [pair_scores(model, data[i:i + batch_size], pad_id, device) for i in range(0, len(data), batch_size)]
    model.train()
    sc, sr = torch.cat([c for c, _ in parts]), torch.cat([r for _, r in parts])
    return {"loss": -F.logsigmoid(sc - sr).mean().item(), "acc": (sc > sr).float().mean().item()}, sc, sr


def length_gate(data, sc, sr):
    """Did the reward model learn the false rule "shorter answer = better"?
    Within each pair: correlation of the score difference with the length difference. If it is strongly
    negative (< -0.3), the reward model rewards short answers and PPO will make the answers shorter."""
    keep = [i for i, p in enumerate(data) if p["task"] not in SHORT_ANSWER_TASKS]
    part = [data[i] for i in keep]
    unequal = [(i, p) for i, p in zip(keep, part) if len(p["chosen"]) != len(p["rejected"])]
    # how often the reward model picks the shorter answer, and how often the chosen answer is shorter in the data
    rm_shorter = sum((sc[i] > sr[i]).item() == (len(p["chosen"]) < len(p["rejected"])) for i, p in unequal)
    data_shorter = sum(len(p["chosen"]) < len(p["rejected"]) for _, p in unequal)
    n = max(1, len(unequal))
    diff = (sc[keep] - sr[keep]).float().cpu()
    dlen = torch.tensor([len(p["chosen"]) - len(p["rejected"]) for p in part], dtype=torch.float)
    corr = torch.corrcoef(torch.stack([diff, dlen]))[0, 1].item() if len(keep) > 1 and dlen.std() > 0 else 0.0
    gate = {"rm_picks_shorter": round(rm_shorter / n, 3), "data_chosen_shorter": round(data_shorter / n, 3),
            "pair_corr": round(corr, 3)}
    gate["ok"] = gate["rm_picks_shorter"] <= gate["data_chosen_shorter"] + 0.15 and corr >= -0.3
    return gate


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--base", default="Qwen2.5-0.5B")
    p.add_argument("--data", default="dpo/data", help="folder with train.jsonl and val.jsonl")
    p.add_argument("--out", default="1_base-0.5b", help="folder inside rlhf/models/, or an absolute path")
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--batch-size", type=int, default=8, help="preference pairs per step")
    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--rank", type=int, default=16)
    p.add_argument("--max-steps", type=int, help="for testing: only N steps")
    args = p.parse_args()

    random.seed(42)
    torch.manual_seed(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(ROOT / args.base)
    tok.pad_token = tok.pad_token or tok.eos_token
    pad = tok.pad_token_id

    train = load_pairs(tok, ROOT / args.data / "train.jsonl")
    val = load_pairs(tok, ROOT / args.data / "val.jsonl")
    if args.max_steps:
        train, val = train[:args.max_steps * args.batch_size], val[:args.batch_size]

    model = scalar_model.build(args.base, args.rank, device).train()
    model.backbone.print_trainable_parameters()
    params = [q for q in model.parameters() if q.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    total = args.max_steps or math.ceil(len(train) / args.batch_size) * args.epochs
    warmup = max(1, total // 10)   # lr rises during the first 10% of steps, then decreases linearly
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warmup if s < warmup else max(0.0, (total - s) / max(1, total - warmup)))

    out = Path(args.out) if Path(args.out).is_absolute() else HERE / "models" / args.out
    first, _, _ = evaluate(model, val, args.batch_size, pad, device)
    print(f"device {device} | train {len(train)} | val {len(val)} | start: val loss {first['loss']:.3f} "
          f"(~0.693 expected), val acc {first['acc']:.2f}", flush=True)
    log = [{"step": 0, "val": first}]
    step, start, best = 0, time.time(), float("inf")

    for epoch in range(1, args.epochs + 1):
        random.shuffle(train)
        for i in range(0, len(train), args.batch_size):
            sc, sr = pair_scores(model, train[i:i + args.batch_size], pad, device)
            loss = -F.logsigmoid(sc - sr).mean()          # Bradley-Terry
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sched.step()
            opt.zero_grad()
            step += 1
            acc = (sc > sr).float().mean().item()
            log.append({"step": step, "epoch": epoch, "loss": round(loss.item(), 4), "acc": round(acc, 4)})
            if step <= 3 or step % 10 == 0 or step == total:
                left = (time.time() - start) / step * (total - step) / 60
                print(f"step {step}/{total} | loss {loss.item():.3f} | acc {acc:.2f} | "
                      f"margin {(sc - sr).mean().item():+.2f} | ~{left:.0f} min left", flush=True)
            if step == total:
                break

        # check on val at the end of each epoch; the best model (lowest val loss) is saved
        v, _, _ = evaluate(model, val, args.batch_size, pad, device)
        log.append({"step": step, "epoch": epoch, "val": v})
        saved = v["loss"] < best
        if saved:
            best = v["loss"]
            # mean and std of the train scores: PPO uses the score as (score - mean) / std
            _, tc, tr = evaluate(model, train, args.batch_size, pad, device)
            all_scores = torch.cat([tc, tr])
            scalar_model.save(model, out, {
                "base": args.base, "mean": all_scores.mean().item(),
                "std": all_scores.std().item() if len(all_scores) > 1 else 1.0,
                "val_acc": v["acc"], "val_loss": v["loss"], "epoch": epoch})
        print(f"=== epoch {epoch} | val loss {v['loss']:.3f} | val acc {v['acc']:.2f}"
              + (" | saved" if saved else ""), flush=True)
        if step == total:
            break

    # reload the saved (best) model and run the length check
    model, meta = scalar_model.load(out, device)
    _, vc, vr = evaluate(model, val, args.batch_size, pad, device)
    meta["length_gate"] = length_gate(val, vc, vr)
    print("length gate:", meta["length_gate"],
          "" if meta["length_gate"]["ok"] else "-> FAILED: PPO will not start with this reward model")
    (out / "meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    (out / "training_log.json").write_text(json.dumps(log, indent=1), encoding="utf-8")
    print(f"done: {out} | best val loss {best:.3f} | {(time.time() - start) / 60:.1f} minutes")


if __name__ == "__main__":
    main()
