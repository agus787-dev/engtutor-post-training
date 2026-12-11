"""Train a scalar reward model on chosen/rejected preference pairs.

Run on a GPU:
    python3 rlhf/train_reward.py

Small local smoke test:
    python3 rlhf/train_reward.py --max-steps 2 --batch-size 2 --out /tmp/rm-smoke

Bradley-Terry loss:
    -log sigmoid(reward(chosen) - reward(rejected))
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
MAX_TOKENS = 384


def encode(tokenizer, prompt, answer):
    """Use the same chat prompt and EOS format as SFT and DPO."""
    prompt_text = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}],
        tokenize=False,
        add_generation_prompt=True,
    )
    prompt_ids = tokenizer(prompt_text, add_special_tokens=False)["input_ids"]
    answer_ids = tokenizer(answer, add_special_tokens=False)["input_ids"]
    return (prompt_ids + answer_ids + [tokenizer.eos_token_id])[:MAX_TOKENS]


def load_pairs(tokenizer, folder, name):
    path = folder / name
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    required = {"prompt", "chosen", "rejected"}
    for line_number, row in enumerate(rows, 1):
        missing = required - row.keys()
        if missing:
            raise ValueError(f"{path}:{line_number} is missing fields: {sorted(missing)}")
        row["c"] = encode(tokenizer, row["prompt"], row["chosen"])
        row["r"] = encode(tokenizer, row["prompt"], row["rejected"])
    return rows


def pair_scores(model, batch, pad_id, device):
    scores = scalar_model.last_scores(
        model,
        [pair["c"] for pair in batch] + [pair["r"] for pair in batch],
        pad_id,
        device,
    )
    return scores[: len(batch)], scores[len(batch) :]


@torch.no_grad()
def evaluate(model, data, batch_size, pad_id, device):
    model.eval()
    chosen_parts, rejected_parts = zip(
        *(
            pair_scores(model, data[i : i + batch_size], pad_id, device)
            for i in range(0, len(data), batch_size)
        )
    )
    chosen_scores = torch.cat(chosen_parts)
    rejected_scores = torch.cat(rejected_parts)
    model.train()
    metrics = {
        "loss": -F.logsigmoid(chosen_scores - rejected_scores).mean().item(),
        "acc": (chosen_scores > rejected_scores).float().mean().item(),
    }
    return metrics, chosen_scores, rejected_scores


def length_report(data, chosen_scores, rejected_scores):
    """Measure whether the reward model learned a shorter-is-better shortcut."""
    shorter = [
        (chosen > rejected) == (len(pair["chosen"]) < len(pair["rejected"]))
        for pair, chosen, rejected in zip(data, chosen_scores.tolist(), rejected_scores.tolist())
        if len(pair["chosen"]) != len(pair["rejected"])
    ]
    scores = chosen_scores.tolist() + rejected_scores.tolist()
    lengths = [len(pair["chosen"]) for pair in data] + [len(pair["rejected"]) for pair in data]
    correlation = torch.corrcoef(torch.tensor([scores, lengths], dtype=torch.float))[0, 1].item()
    return sum(shorter) / max(1, len(shorter)), correlation


def length_gate(data, chosen_scores, rejected_scores):
    """Reject a strongly length-biased reward model before online RL."""
    keep = [
        index
        for index, pair in enumerate(data)
        if pair.get("task", "unknown") not in ("harmful", "cheating", "unknown")
    ]
    if len(keep) < 2:
        return {"ok": True}

    subset = [data[index] for index in keep]
    shorter, _ = length_report(subset, chosen_scores[keep], rejected_scores[keep])
    unequal = [pair for pair in subset if len(pair["chosen"]) != len(pair["rejected"])]
    data_shorter = sum(len(pair["chosen"]) < len(pair["rejected"]) for pair in unequal) / max(1, len(unequal))

    reward_difference = (chosen_scores[keep] - rejected_scores[keep]).float().cpu()
    length_difference = torch.tensor(
        [len(pair["chosen"]) - len(pair["rejected"]) for pair in subset],
        dtype=torch.float,
    )
    correlation = (
        torch.corrcoef(torch.stack([reward_difference, length_difference]))[0, 1].item()
        if length_difference.std() > 0
        else 0.0
    )
    return {
        "rm_picks_shorter": round(shorter, 3),
        "data_chosen_shorter": round(data_shorter, 3),
        "pair_corr": round(correlation, 3),
        "ok": shorter <= data_shorter + 0.15 and correlation >= -0.3,
    }


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", default="Qwen2.5-0.5B")
    parser.add_argument("--sft-adapter", help="Optional SFT adapter used to initialise the judge")
    parser.add_argument("--data", default="dpo/data", help="Folder containing train.jsonl and val.jsonl")
    parser.add_argument("--out", default="1_base-0.5b", help="Folder name inside rlhf/models, or an absolute path")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=8, help="Preference pairs per step")
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--rank", type=int, default=16)
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def choose_device():
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def main():
    args = parse_args()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = choose_device()

    tokenizer = AutoTokenizer.from_pretrained(ROOT / args.base)
    tokenizer.pad_token = tokenizer.pad_token or tokenizer.eos_token
    pad_id = tokenizer.pad_token_id
    train = load_pairs(tokenizer, ROOT / args.data, "train.jsonl")
    val = load_pairs(tokenizer, ROOT / args.data, "val.jsonl")
    if args.max_steps:
        train = train[: args.max_steps * args.batch_size]
        val = val[: args.batch_size]

    model = scalar_model.build(args.base, args.sft_adapter, args.rank, device).train()
    model.backbone.print_trainable_parameters()
    parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=args.lr, weight_decay=0.0)
    total_steps = args.max_steps or math.ceil(len(train) / args.batch_size) * args.epochs
    warmup = max(1, total_steps // 10)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda step: (
            (step + 1) / warmup
            if step < warmup
            else max(0.0, (total_steps - step) / max(1, total_steps - warmup))
        ),
    )

    initial, _, _ = evaluate(model, val, args.batch_size, pad_id, device)
    print(
        f"device {device} | train {len(train)} | val {len(val)} | "
        f"initial val loss {initial['loss']:.3f} (~0.693 expected), val acc {initial['acc']:.2f}",
        flush=True,
    )
    requested_out = Path(args.out)
    out = requested_out if requested_out.is_absolute() else HERE / "models" / requested_out
    log = [{"step": 0, "val": initial}]
    step, start, best = 0, time.time(), float("inf")

    for epoch in range(1, args.epochs + 1):
        random.shuffle(train)
        for index in range(0, len(train), args.batch_size):
            chosen_scores, rejected_scores = pair_scores(
                model, train[index : index + args.batch_size], pad_id, device
            )
            loss = -F.logsigmoid(chosen_scores - rejected_scores).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(parameters, 1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()
            step += 1

            accuracy = (chosen_scores > rejected_scores).float().mean().item()
            log.append(
                {
                    "step": step,
                    "epoch": epoch,
                    "loss": round(loss.item(), 4),
                    "acc": round(accuracy, 4),
                }
            )
            if step <= 3 or step % 10 == 0 or step == total_steps:
                elapsed = time.time() - start
                remaining = elapsed / step * (total_steps - step) / 60
                print(
                    f"step {step}/{total_steps} | loss {loss.item():.3f} | acc {accuracy:.2f} | "
                    f"margin {(chosen_scores - rejected_scores).mean().item():+.2f} | ~{remaining:.0f} min left",
                    flush=True,
                )
            if step == total_steps:
                break

        validation, _, _ = evaluate(model, val, args.batch_size, pad_id, device)
        log.append({"step": step, "epoch": epoch, "val": validation})
        saved = validation["loss"] < best
        if saved:
            best = validation["loss"]
            _, train_chosen, train_rejected = evaluate(model, train, args.batch_size, pad_id, device)
            all_train_scores = torch.cat([train_chosen, train_rejected])
            scalar_model.save(
                model,
                out,
                {
                    "base": args.base,
                    "sft_adapter": args.sft_adapter,
                    "mean": all_train_scores.mean().item(),
                    "std": all_train_scores.std().item() if len(all_train_scores) > 1 else 1.0,
                    "val_acc": validation["acc"],
                    "val_loss": validation["loss"],
                    "epoch": epoch,
                },
            )
        print(
            f"=== epoch {epoch} | val loss {validation['loss']:.3f} | "
            f"val acc {validation['acc']:.2f}" + (" | saved" if saved else ""),
            flush=True,
        )
        if step == total_steps:
            break

    model, meta = scalar_model.load(out, device)
    final_scores = {}
    for name, data in (("train", train), ("val", val)):
        metrics, chosen_scores, rejected_scores = evaluate(model, data, args.batch_size, pad_id, device)
        final_scores[name] = (chosen_scores, rejected_scores)
        shorter, correlation = length_report(data, chosen_scores, rejected_scores)
        print(
            f"{name}: acc {metrics['acc']:.2f} | prefers shorter {shorter:.0%} | "
            f"reward/length corr {correlation:+.2f}"
        )

    val_chosen, val_rejected = final_scores["val"]
    gate = length_gate(val, val_chosen, val_rejected)
    meta["length_gate"] = gate
    print("length gate:", gate, "" if gate["ok"] else "-> FAILED: do not start online RL")
    (out / "meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    (out / "training_log.json").write_text(json.dumps(log, indent=1), encoding="utf-8")
    print(
        f"ready: {out} | best val loss {best:.3f} | score mean {meta['mean']:+.2f}, "
        f"std {meta['std']:.2f} | {(time.time() - start) / 60:.1f} minutes"
    )


if __name__ == "__main__":
    main()
