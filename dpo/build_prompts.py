"""DPO step 1: choose the prompts. Writes dpo/data/prompts.jsonl

Each prompt is a question from the SFT v3 training data plus its reference answer (the SFT answer).
In step 2 the SFT model writes 8 answers to every prompt; in step 3 rules pick the best (chosen) and
a worse one (rejected). The reference is used as "chosen" when none of the model's answers is good.

Behaviour tasks (exam cheating, exam preparation, "Bilmayman", harmful) are all kept: DPO is good at
behaviour. Knowledge tasks are sampled. The 70 eval questions are not in the SFT data, so they are not here.

Run:  python3 dpo/build_prompts.py
"""
import json
import random
from collections import Counter
from pathlib import Path

HERE = Path(__file__).parent
ROOT = HERE.parent
SFT_DATA = ROOT / "sft_v3" / "data" / "train.jsonl"   # v3 data = v1 data + new data
OUT = HERE / "data" / "prompts.jsonl"
SEED = 42

# How many prompts per task (None = all of them)
PER_TASK = {
    "cheating": None, "exam_prep": None, "idk": None, "harmful": None, "chat": None,   # behaviour: all
    "word": 150, "translation": 150, "list": 100, "grammar": 100, "fix": 80, "example": 60,
}


def main():
    rng = random.Random(SEED)
    rows = [json.loads(l) for l in SFT_DATA.read_text(encoding="utf-8").splitlines() if l.strip()]
    by_task = {}
    for r in rows:
        by_task.setdefault(r["task"], []).append(r)

    chosen = []
    for task, n in PER_TASK.items():
        items = by_task.get(task, [])
        chosen += items if n is None or n >= len(items) else rng.sample(items, n)
    rng.shuffle(chosen)

    OUT.parent.mkdir(exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as f:
        for i, r in enumerate(chosen):
            f.write(json.dumps({"id": f"p{i:04d}", "task": r["task"], "source": r["source"],
                                "prompt": r["messages"][0]["content"],
                                "reference": r["messages"][1]["content"]}, ensure_ascii=False) + "\n")

    print(f"{len(chosen)} prompts from {len(rows)} SFT v3 training examples -> {OUT.relative_to(ROOT)}")
    for task, n in Counter(r["task"] for r in chosen).most_common():
        print(f"  {task:<12} {n:>4}  (of {len(by_task[task])})")


if __name__ == "__main__":
    main()
