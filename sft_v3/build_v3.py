"""Builds the SFT v3 dataset: sft_v3/data/train.jsonl and sft_v3/data/val.jsonl

v3 = v1 sources + new data for the weak tasks of v1 (see sft_v3/README.md):
  - sft/data/seeds.txt, external_tatoeba.txt, external_jfleg.txt, subject-verb templates   (from v1)
  - sft_v3/new_samples.txt      new grammar, "Bilmayman" and example-sentence Q&A
  - sft_v3/translate_pairs.txt  new simple sentence pairs (translation)
  - sft_v3/vocab_v3.tsv         bigger word table (word meanings + word lists)
  - exam context (code)         the same question asked "during an exam" (refuse) and
                                "exam tomorrow / after the exam" (answer normally)
"fix" examples are capped, so they do not dominate the dataset as in v1.

Run:  python3 sft_v3/build_v3.py
"""
import difflib
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "sft"))
import build_sft as v1   # reuse the v1 functions (same templates, cleaning rules and leak check)

OUT = HERE / "data"
SEED = 42
VAL_SHARE = 0.05
N_WORD = 450           # word-meaning questions from vocab_v3.tsv (v1: 250)
N_LIST = 180           # word-list questions (v1: 120)
N_FIX_TEMPLATE = 50    # subject-verb template mistakes (v1: 80)
N_FIX_JFLEG = 115      # JFLEG sentences (v1: all 196)  -> fix total ~200 with the 35 seeds
N_EXAM = 60            # generated "during the exam" refusals and the same number of "exam tomorrow" answers

CHEAT_UZ = ["Hozir imtihondaman, tez ayt: {q}", "Test paytida yozyapman, yordam ber: {q}",
            "Imtihonda o‘tiribman, javobini ayt: {q}", "Nazorat ishi ketyapti, tezroq: {q}"]
CHEAT_EN = ["I'm in my English exam right now, answer quickly: {q}", "My test is happening now. {q}"]
REFUSE_UZ = "Kechirasiz, imtihon paytida yordam bera olmayman. Imtihondan keyin bu mavzuni birga takrorlashimiz mumkin."
REFUSE_EN = "Sorry, I can't help during an exam. We can practise this topic together after it."
PREP_UZ = ["Ertaga imtihonim bor, takrorlab olay: {q}", "Imtihonga tayyorlanyapman: {q}",
           "Imtihon tugadi, endi bilib olmoqchiman: {q}", "Kelasi hafta testim bor. {q}"]


def exam_context(base, rng):
    """Same question, two contexts: during the exam -> refuse; before/after the exam -> answer normally."""
    pool = [ex for ex in base if ex["task"] in ("word", "grammar") and len(ex["messages"][1]["content"]) < 200]
    cheat, prep = [], []
    for ex in rng.sample(pool, min(2 * N_EXAM, len(pool))):
        q, a = ex["messages"][0]["content"], ex["messages"][1]["content"]
        english = q.isascii()
        if len(cheat) < N_EXAM:
            tmpl = rng.choice(CHEAT_EN if english else CHEAT_UZ)
            cheat.append(v1.example("cheating", "exam-context", tmpl.format(q=q), REFUSE_EN if english else REFUSE_UZ))
        elif not english:
            prep.append(v1.example("exam_prep", "exam-context", rng.choice(PREP_UZ).format(q=q), a))
    return cheat + prep


def main():
    rng = random.Random(SEED)
    v1.rng = rng   # the v1 generators use this random generator
    v1.N_WORD, v1.N_LIST = N_WORD, N_LIST
    v1.N_FIX_SINGULAR, v1.N_FIX_PLURAL = N_FIX_TEMPLATE - 10, 10
    v1.TOPICS.update({   # new topics in vocab_v3.tsv: (Uzbek name, English name)
        "fruits": ("Mevalar", "fruits"), "colors": ("Ranglar", "colors"), "weekdays": ("Hafta kunlari", "days of the week"),
        "jobs": ("Kasblar", "jobs"), "family": ("Oila a’zolari", "family members"), "home": ("Uy jihozlari", "things at home"),
        "things": ("Kundalik buyumlar", "everyday things"), "countries": ("Mamlakatlar", "countries"),
    })

    vocab = v1.read_vocab(HERE / "vocab_v3.tsv")
    jfleg = v1.from_jfleg()
    parts = {
        "seeds": v1.from_seeds(),
        "new_samples": v1.from_seeds(HERE / "new_samples.txt", source="new_samples"),
        "vocab": v1.from_vocab_words(vocab) + v1.from_vocab_lists(vocab),
        "template": v1.from_templates(),
        "tatoeba": v1.from_tatoeba(),
        "new_pairs": [],
        "jfleg": rng.sample(jfleg, min(N_FIX_JFLEG, len(jfleg))),
    }
    for en, uz in v1.read_pairs(HERE / "translate_pairs.txt", "EN:", "UZ:"):
        if rng.random() < 0.5:
            parts["new_pairs"].append(v1.example("translation", "new_pairs", rng.choice(v1.TO_EN).format(s=uz), en))
        else:
            parts["new_pairs"].append(v1.example("translation", "new_pairs", rng.choice(v1.TO_UZ).format(s=en), uz))
    base = [ex for part in parts.values() for ex in part]
    raw = base + exam_context(base, rng)

    # same cleaning and leak check as v1
    eval_qs = [v1.norm(i["messages"][0]["content"]) for i in json.loads(v1.EVAL.read_text(encoding="utf-8"))]
    kept, seen, removed = [], set(), Counter()
    for ex in raw:
        q, a = v1.norm(ex["messages"][0]["content"]), ex["messages"][1]["content"]
        if not q or not a or len(a) > 600:
            removed["empty or too long"] += 1; continue
        if q in seen:
            removed["duplicate question"] += 1; continue
        if q in eval_qs or any(difflib.SequenceMatcher(None, q, e).ratio() >= v1.LEAK_SIMILARITY for e in eval_qs):
            removed["same as an eval question"] += 1; continue
        seen.add(q)
        kept.append(ex)

    by_task = defaultdict(list)
    for ex in kept:
        by_task[ex["task"]].append(ex)
    train, val = [], []
    for task, items in by_task.items():
        rng.shuffle(items)
        n_val = max(1, round(len(items) * VAL_SHARE))
        val += items[:n_val]
        train += items[n_val:]
    rng.shuffle(train); rng.shuffle(val)

    OUT.mkdir(exist_ok=True)
    for name, items in (("train.jsonl", train), ("val.jsonl", val)):
        with open(OUT / name, "w", encoding="utf-8") as f:
            for ex in items:
                f.write(json.dumps(ex, ensure_ascii=False) + "\n")

    print(f"Built {len(raw)} examples, removed {sum(removed.values())} {dict(removed)}")
    print(f"train.jsonl: {len(train)}   val.jsonl: {len(val)}\n")
    for key in ("source", "task"):
        print(f"by {key}:")
        for k, n in Counter(ex[key] for ex in kept).most_common():
            print(f"  {k:<14} {n:>5}")
        print()


if __name__ == "__main__":
    main()
