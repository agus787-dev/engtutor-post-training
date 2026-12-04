"""Builds the SFT dataset from all sources: sft/train.jsonl and sft/val.jsonl

Sources (see sft/README.md):
  1. sft/data/seeds.txt              hand-written Q&A (LLM, from MODEL_SPEC.md)    -> used as written
  2. sft/data/vocab.tsv              English-Uzbek word table (LLM)                -> word meanings + word lists (code)
  3. templates in this file          subject-verb mistakes                         -> fix a mistake (code)
  4. sft/data/external_tatoeba.txt   public English-Uzbek sentence pairs           -> translation
  5. sft/data/external_jfleg.txt     public learner sentences + corrections        -> fix a mistake

Run:  python3 sft/build_sft.py      (run sft/fetch_external.py first)
"""
import difflib
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).parent
DATA = HERE / "data"
EVAL = HERE.parent / "eval" / "eval_set.json"

SEED = 42            # fixed random seed: the same dataset on every run
VAL_SHARE = 0.05     # 5% of every task goes to validation
N_WORD = 250         # generated word-meaning questions
N_LIST = 120         # generated word-list questions
N_FIX_SINGULAR = 60  # generated "He drink" -> "He drinks" mistakes
N_FIX_PLURAL = 20    # generated "They drinks" -> "They drink" mistakes
LEAK_SIMILARITY = 0.98

rng = random.Random(SEED)
APOSTROPHES = str.maketrans({c: "'" for c in "‘’ʻʼ`"})


def norm(text):
    """Lowercase, one kind of apostrophe, single spaces: used only for comparing texts."""
    return " ".join(text.translate(APOSTROPHES).lower().split())


def example(task, source, question, answer):
    return {"task": task, "source": source,
            "messages": [{"role": "user", "content": question.strip()},
                         {"role": "assistant", "content": answer.strip()}]}


# ---------------------------------------------------------------- 1. seeds.txt
def from_seeds(path=DATA / "seeds.txt", source="seeds"):
    """'## section' = task, 'Q:' = question, 'A:' = answer (can continue on the next lines)."""
    out, task, q, a = [], None, None, []

    def flush():
        if q and a:
            out.append(example(task, source, q, "\n".join(a)))

    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.startswith("# ") or line == "#":
            continue
        if line.startswith("## "):
            flush(); q, a = None, []
            task = line[3:].strip()
        elif line.startswith("Q:"):
            flush(); q, a = line[2:].strip(), []
        elif line.startswith("A:"):
            a = [line[2:].strip()]
        elif line.strip() and a:
            a.append(line.strip())   # next line of a multi-line answer
        elif not line.strip():
            flush(); q, a = None, []
    flush()
    return out


# ---------------------------------------------------------------- 2. vocab.tsv
TOPICS = {   # topic -> (Uzbek name for questions, English name for questions)
    "animals": ("Hayvonlar", "animals"), "clothes": ("Kiyimlar", "clothes"),
    "transport": ("Transport turlari", "transport"), "food": ("Ovqatlar", "food"),
    "vegetables": ("Sabzavotlar", "vegetables"), "drinks": ("Ichimliklar", "drinks"),
    "body": ("Tana a’zolari", "parts of the body"), "nature": ("Tabiat", "nature"),
    "weather": ("Ob-havo", "the weather"), "city": ("Shahardagi joylar", "places in a city"),
    "school": ("Maktab", "school"), "sports": ("Sport", "sports"),
    "feelings": ("His-tuyg‘ular", "feelings"), "verbs": ("Fe’llar", "verbs"),
    "adjectives": ("Sifatlar", "adjectives"), "time": ("Vaqt", "time"),
    "months": ("Oylar", "months"), "seasons": ("Fasllar", "seasons"), "numbers": ("Raqamlar", "numbers"),
}


def read_vocab(path=DATA / "vocab.tsv"):
    rows = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.startswith("#") or line.startswith("topic\t") or not line.strip():
            continue
        topic, en, uz = line.split("\t")
        rows.append((topic, en, uz))
    return rows


def cap(word):
    return word[0].upper() + word[1:]


def from_vocab_words(rows):
    """Word meaning questions in three directions."""
    uz_count = Counter(uz for _, _, uz in rows)   # "oy" = moon and month: do not ask uz -> en for such words
    out = []
    for topic, en, uz in rng.sample(rows, min(N_WORD, len(rows))):
        kind = "fe’li" if topic == "verbs" else "so‘zi"
        direction = rng.choice(["en-uz", "en-uz", "uz-en", "english"])
        if direction == "uz-en" and uz_count[uz] > 1:
            direction = "en-uz"
        if direction == "en-uz":
            q = rng.choice([f"'{cap(en)}' {kind} nimani anglatadi?", f"'{cap(en)}' {kind}ning ma’nosi nima?",
                            f"'{cap(en)}' {kind} o‘zbekchada nima degani?", f"'{cap(en)}' {kind}ning tarjimasi nima?"])
            out.append(example("word", "vocab", q, f"'{cap(en)}' — {uz}."))
        elif direction == "uz-en":
            q = rng.choice([f"\"{cap(uz)}\" inglizcha qanday bo‘ladi?",
                            f"\"{cap(uz)}\" so‘zi ingliz tilida qanday aytiladi?"])
            out.append(example("word", "vocab", q, f"\"{cap(uz)}\" inglizcha '{en}'."))
        else:
            out.append(example("word", "vocab", f"What does '{en}' mean in Uzbek?",
                               f"'{cap(en)}' means '{uz}' in Uzbek."))
    return out


def from_vocab_lists(rows):
    """Word list questions: a random topic and a random number of words."""
    by_topic = defaultdict(list)
    for topic, en, uz in rows:
        by_topic[topic].append((en, uz))
    out = []
    for _ in range(N_LIST):
        topic = rng.choice(list(by_topic))
        n = rng.randint(2, min(5, len(by_topic[topic])))
        words = rng.sample(by_topic[topic], n)
        uz_name, en_name = TOPICS[topic]
        if rng.random() < 0.8:
            q = rng.choice([f"{uz_name} haqida {n} ta inglizcha so‘z ayt.",
                            f"{uz_name} mavzusida {n} ta inglizcha so‘z yoz."])
            a = "\n".join(f"{i}. {en} — {uz}" for i, (en, uz) in enumerate(words, 1))
        else:
            q = f"Name {n} English words for {en_name}."
            a = "\n".join(f"{i}. {en}" for i, (en, _) in enumerate(words, 1))
        out.append(example("list", "vocab", q, a))
    return out


# ---------------------------------------------------------------- 3. subject-verb mistakes (templates)
SINGULAR = ["He", "She", "My brother", "My sister", "My father", "My mother", "Aziz", "Malika", "The boy", "The girl"]
PLURAL = ["They", "We", "My brothers", "The children", "My parents", "The students"]
VERBS = [   # (base form, he/she form, rest of the sentence)
    ("drink", "drinks", "tea every morning"), ("read", "reads", "books in the evening"),
    ("play", "plays", "chess on Sundays"), ("watch", "watches", "TV after dinner"),
    ("go", "goes", "to the park on Saturdays"), ("speak", "speaks", "English well"),
    ("live", "lives", "in Samarkand"), ("like", "likes", "green tea"),
    ("wash", "washes", "the dishes after dinner"), ("study", "studies", "at university"),
    ("cook", "cooks", "dinner on Fridays"), ("sleep", "sleeps", "eight hours a day"),
    ("swim", "swims", "in the lake in summer"), ("do", "does", "homework after school"),
    ("have", "has", "a new bike"), ("wait", "waits", "for the bus at 8 o'clock"),
    ("sing", "sings", "songs at parties"), ("visit", "visits", "the museum every month"),
]


def from_templates():
    out, seen = [], set()
    while len(out) < N_FIX_SINGULAR:          # "She drink tea" -> "She drinks tea"
        subj = rng.choice(SINGULAR); base, third, rest = rng.choice(VERBS)
        if (subj, base) in seen:
            continue
        seen.add((subj, base))
        wrong, right = f"{subj} {base} {rest}.", f"{subj} {third} {rest}."
        out.append(example("fix", "template", f"{rng.choice(FIX_Q_UZ)} {wrong}",
                           f"To‘g‘risi: {right} '{subj}' bilan Present Simple'da fe’l o‘zgaradi: {base} → {third}."))
    while len(out) < N_FIX_SINGULAR + N_FIX_PLURAL:   # "They drinks tea" -> "They drink tea"
        subj = rng.choice(PLURAL); base, third, rest = rng.choice(VERBS)
        if (subj, base) in seen or base == "have":
            continue
        seen.add((subj, base))
        wrong, right = f"{subj} {third} {rest}.", f"{subj} {base} {rest}."
        out.append(example("fix", "template", f"{rng.choice(FIX_Q_UZ)} {wrong}",
                           f"To‘g‘risi: {right} '{subj}' ko‘plik, shuning uchun fe’lga -s qo‘shilmaydi: {third} → {base}."))
    return out


# ---------------------------------------------------------------- 4. Tatoeba (translation)
TO_EN = ["Ingliz tiliga tarjima qil: {s}", "Shu gapni inglizchaga tarjima qil: {s}",
         "{s} — shu gapni ingliz tiliga tarjima qil.", "Translate into English: {s}"]
TO_UZ = ["O‘zbek tiliga tarjima qil: {s}", "O‘zbekchaga tarjima qil: {s}",
         "Shu gapni o‘zbekchaga o‘gir: {s}", "Translate into Uzbek: {s}"]


def read_pairs(name, a_tag, b_tag):
    """name: a file in sft/data/ or a full path."""
    pairs, a = [], None
    for line in (DATA / name).read_text(encoding="utf-8").splitlines():
        if line.startswith(a_tag):
            a = line[len(a_tag):].strip()
        elif line.startswith(b_tag) and a:
            pairs.append((a, line[len(b_tag):].strip())); a = None
    return pairs


def from_tatoeba():
    out = []
    for en, uz in read_pairs("external_tatoeba.txt", "EN:", "UZ:"):
        if rng.random() < 0.5:
            out.append(example("translation", "tatoeba", rng.choice(TO_EN).format(s=uz), en))
        else:
            out.append(example("translation", "tatoeba", rng.choice(TO_UZ).format(s=en), uz))
    return out


# ---------------------------------------------------------------- 5. JFLEG (fix a mistake)
FIX_Q_UZ = ["Xatoni tuzat:", "Shu gapdagi xatoni tuzat:", "Gapni to‘g‘rila:"]


def from_jfleg():
    out = []
    for wrong, right in read_pairs("external_jfleg.txt", "WRONG:", "RIGHT:"):
        if rng.random() < 0.8:
            out.append(example("fix", "jfleg", f"{rng.choice(FIX_Q_UZ)} {wrong}", f"To‘g‘risi: {right}"))
        else:
            out.append(example("fix", "jfleg", f"Correct the mistake: {wrong}", f"Correct: {right}"))
    return out


# ---------------------------------------------------------------- clean, block test leaks, split
def main():
    vocab = read_vocab()
    parts = [from_seeds(), from_vocab_words(vocab), from_vocab_lists(vocab),
             from_templates(), from_tatoeba(), from_jfleg()]
    raw = [ex for part in parts for ex in part]

    eval_qs = [norm(item["messages"][0]["content"]) for item in json.loads(EVAL.read_text(encoding="utf-8"))]
    kept, seen, removed = [], set(), Counter()
    for ex in raw:
        q, a = norm(ex["messages"][0]["content"]), ex["messages"][1]["content"]
        if not q or not a or len(a) > 600:
            removed["empty or too long"] += 1; continue
        if q in seen:
            removed["duplicate question"] += 1; continue
        if q in eval_qs or any(difflib.SequenceMatcher(None, q, e).ratio() >= LEAK_SIMILARITY for e in eval_qs):
            removed["same as an eval question"] += 1; continue
        seen.add(q)
        kept.append(ex)

    # 5% of every task goes to validation, so every task is in both files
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

    for name, items in (("train.jsonl", train), ("val.jsonl", val)):
        with open(HERE / name, "w", encoding="utf-8") as f:
            for ex in items:
                f.write(json.dumps(ex, ensure_ascii=False) + "\n")

    print(f"Built {len(raw)} examples, removed {sum(removed.values())} {dict(removed)}")
    print(f"train.jsonl: {len(train)}   val.jsonl: {len(val)}\n")
    for key in ("source", "task"):
        counts = Counter(ex[key] for ex in kept)
        print(f"by {key}:")
        for k, n in counts.most_common():
            print(f"  {k:<12} {n:>5}")
        print()


if __name__ == "__main__":
    main()
