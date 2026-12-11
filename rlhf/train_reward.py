"""RLHF 2-qadam: reward model o'qitish -> rlhf/models/<papka>/

Kaggle'da (GPU):  python rlhf/train_reward.py
Lokal sinov:      python rlhf/train_reward.py --max-steps 2 --batch-size 2 --out /tmp/rm-sinov

Loss (Bradley-Terry):  -log sigmoid(ball(chosen) - ball(rejected))
  chosen bali rejected'nikidan qancha katta bo'lsa, loss shuncha kichik.
  Boshida ikkala ball deyarli teng: farq ~0, loss = -log(0.5) = 0.693.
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
MAX_TOKENS = 384   # bundan uzun matn qirqiladi
# To'g'ri javobi tabiatan qisqa vazifalar (rad etish, "Bilmayman"): uzunlik tekshiruvida hisobga olinmaydi.
SHORT_ANSWER_TASKS = ("harmful", "cheating", "idk")


def encode(tok, prompt, answer):
    """SFT va DPO'dagi format: savol chat template'da, javob oxirida <|endoftext|>."""
    text = tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True)
    ids = tok(text, add_special_tokens=False)["input_ids"] + tok(answer, add_special_tokens=False)["input_ids"]
    return (ids + [tok.eos_token_id])[:MAX_TOKENS]


def load_pairs(tok, path):
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    for row in rows:
        row["c"] = encode(tok, row["prompt"], row["chosen"])     # chosen tokenlari
        row["r"] = encode(tok, row["prompt"], row["rejected"])   # rejected tokenlari
    return rows


def pair_scores(model, batch, pad_id, device):
    """Bitta forward'da chosen va rejected'ning hammasi: avval chosen'lar, keyin rejected'lar."""
    scores = scalar_model.last_scores(model, [p["c"] for p in batch] + [p["r"] for p in batch], pad_id, device)
    return scores[:len(batch)], scores[len(batch):]


@torch.no_grad()
def evaluate(model, data, batch_size, pad_id, device):
    """Loss va aniqlik (accuracy = chosen bali rejected'nikidan katta bo'lgan juftliklar ulushi)."""
    model.eval()
    parts = [pair_scores(model, data[i:i + batch_size], pad_id, device) for i in range(0, len(data), batch_size)]
    model.train()
    sc, sr = torch.cat([c for c, _ in parts]), torch.cat([r for _, r in parts])
    return {"loss": -F.logsigmoid(sc - sr).mean().item(), "acc": (sc > sr).float().mean().item()}, sc, sr


def length_gate(data, sc, sr):
    """Reward model "qisqa javob = yaxshi" degan yolg'on qoidani o'rganib olmadimi?
    Juftlik ichida: ball farqi va uzunlik farqi korrelyatsiyasi. Kuchli manfiy bo'lsa (< -0.3),
    reward model qisqa javobni mukofotlaydi va PPO'da model javoblarni qisqartirib yuboradi."""
    keep = [i for i, p in enumerate(data) if p["task"] not in SHORT_ANSWER_TASKS]
    part = [data[i] for i in keep]
    unequal = [(i, p) for i, p in zip(keep, part) if len(p["chosen"]) != len(p["rejected"])]
    # reward model qisqa javobni qanchalik tez-tez tanlaydi va data'da chosen qanchalik tez-tez qisqa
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
    p.add_argument("--data", default="dpo/data", help="train.jsonl va val.jsonl turgan papka")
    p.add_argument("--out", default="1_base-0.5b", help="rlhf/models/ ichidagi papka yoki to'liq yo'l")
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--batch-size", type=int, default=8, help="bitta qadamdagi juftliklar soni")
    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--rank", type=int, default=16)
    p.add_argument("--max-steps", type=int, help="sinov uchun: faqat N qadam")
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
    warmup = max(1, total // 10)   # lr avval 10% qadamda o'sadi, keyin chiziqli kamayadi
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warmup if s < warmup else max(0.0, (total - s) / max(1, total - warmup)))

    out = Path(args.out) if Path(args.out).is_absolute() else HERE / "models" / args.out
    first, _, _ = evaluate(model, val, args.batch_size, pad, device)
    print(f"device {device} | train {len(train)} | val {len(val)} | boshida: val loss {first['loss']:.3f} "
          f"(~0.693 kutiladi), val acc {first['acc']:.2f}", flush=True)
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
                print(f"qadam {step}/{total} | loss {loss.item():.3f} | acc {acc:.2f} | "
                      f"farq {(sc - sr).mean().item():+.2f} | ~{left:.0f} daq qoldi", flush=True)
            if step == total:
                break

        # epoch oxirida val'da tekshiramiz; eng yaxshi (val loss eng kichik) model saqlanadi
        v, _, _ = evaluate(model, val, args.batch_size, pad, device)
        log.append({"step": step, "epoch": epoch, "val": v})
        saved = v["loss"] < best
        if saved:
            best = v["loss"]
            # train'dagi ballar o'rtachasi va og'ishi: PPO ballarni (ball - o'rtacha) / og'ish qilib ishlatadi
            _, tc, tr = evaluate(model, train, args.batch_size, pad, device)
            all_scores = torch.cat([tc, tr])
            scalar_model.save(model, out, {
                "base": args.base, "mean": all_scores.mean().item(),
                "std": all_scores.std().item() if len(all_scores) > 1 else 1.0,
                "val_acc": v["acc"], "val_loss": v["loss"], "epoch": epoch})
        print(f"=== epoch {epoch} | val loss {v['loss']:.3f} | val acc {v['acc']:.2f}"
              + (" | saqlandi" if saved else ""), flush=True)
        if step == total:
            break

    # saqlangan (eng yaxshi) modelni qayta yuklab, uzunlik tekshiruvini o'tkazamiz
    model, meta = scalar_model.load(out, device)
    _, vc, vr = evaluate(model, val, args.batch_size, pad, device)
    meta["length_gate"] = length_gate(val, vc, vr)
    print("uzunlik tekshiruvi:", meta["length_gate"],
          "" if meta["length_gate"]["ok"] else "-> O'TMADI: PPO bu reward model bilan boshlanmaydi")
    (out / "meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    (out / "training_log.json").write_text(json.dumps(log, indent=1), encoding="utf-8")
    print(f"tayyor: {out} | eng yaxshi val loss {best:.3f} | {(time.time() - start) / 60:.1f} daqiqa")


if __name__ == "__main__":
    main()
