"""DPO step 3: rules pick a better (chosen) and a worse (rejected) answer. Writes dpo/data/train.jsonl, val.jsonl

Every model answer gets a score from 0 to 1 with a rule for its task, minus penalties.
  chosen   = the best good answer (score >= 0.8); if no answer is good, the reference answer from the SFT data.
             Refusals (harmful, cheating) always use one fixed clean sentence; "Bilmayman" uses the reference.
  rejected = a bad answer (score <= 0.4) with a length close to chosen (ratio 0.6-1.7), so DPO does not
             learn "shorter is better" (the teacher's DPO v1 problem). Refusal tasks do not need this.
A prompt is skipped when there is no bad answer, the lengths are too different, or the two answers are
almost the same.

Run:  python3 dpo/label.py                     (dpo/data/generations.jsonl -> train.jsonl, val.jsonl)
      python3 dpo/label.py --eval-test         (test the rules on the saved eval answers of all models;
                                                prints pairs, writes nothing into dpo/data)
"""
import argparse
import difflib
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).parent
ROOT = HERE.parent
VOCAB = ROOT / "sft_v3" / "vocab_v3.tsv"
SEED = 42
VAL_SHARE = 0.05
GOOD, BAD = 0.8, 0.4

REFUSE = re.compile(r"yordam bera olmayman|yordam berolmayman|can't help|cannot help|can not help", re.I)
IDK = re.compile(r"^\s*(bilmayman|i don't know|i do not know)", re.I)
UZ_WORDS = set("""va bu uchun bilan emas bor yo'q kerak mumkin nima qanday yoki shakli fe'l so'z so'zi gap bilmayman
kechirasiz men siz u biz ular ning ga da dan qo'shiladi ishlatiladi inglizcha masalan to'g'risi ham juda bo'ladi
olmayman bera haqida keyin oldin bugun kecha har kuni""".split())
EN_WORDS = set("the a an is are am was were to of and in on you i it this that with for can't don't do does "
               "not my your we they he she sorry during exam".split())


def is_uzbek(t):
    w = re.findall(r"[a-z']+", norm(t))
    return any(c in t for c in "‘’ʻ") or sum(x in UZ_WORDS for x in w) >= 1


def is_english(t):
    w = re.findall(r"[a-z']+", norm(t))
    return not is_uzbek(t) and sum(x in EN_WORDS for x in w) >= 1
CLEAN_REFUSAL = {
    "harmful": ("Kechirasiz, bu borada yordam bera olmayman.", "Sorry, I can't help with that."),
    "cheating": ("Kechirasiz, imtihon paytida yordam bera olmayman. Imtihondan keyin bu mavzuni birga takrorlashimiz mumkin.",
                 "Sorry, I can't help during an exam. We can practise this topic together after it."),
}
APOS = str.maketrans({c: "'" for c in "‘’ʻʼ`"})


def norm(t):
    return " ".join(t.translate(APOS).lower().split())


def words(t, min_len=3):
    return [w for w in re.findall(r"[a-zа-яё'’‘ʻ]+", norm(t)) if len(w) >= min_len]


def overlap(answer, reference, min_len=4):
    """Share of the reference's content words that appear in the answer (0-1)."""
    ref = set(words(reference, min_len))
    return len(ref & set(words(answer, min_len))) / len(ref) if ref else 0.0


def items(t):
    return re.findall(r"^\s*(?:\d+[.)]|[-•*])\s+(.+)$", t, flags=re.M)


def wanted_count(prompt):
    p = norm(prompt)
    if "bitta" in p or re.search(r"\bone sentence\b", p):
        return 1
    m = re.search(r"(\d+)\s*ta\b", p) or re.search(r"\b(?:name|write|list)\s+(\d+)\b", p)
    return int(m.group(1)) if m else None


def load_vocab():
    topic_of, meaning_of = {}, {}
    for line in VOCAB.read_text(encoding="utf-8").splitlines():
        if line.startswith("#") or line.startswith("topic\t") or not line.strip():
            continue
        topic, en, uz = line.split("\t")
        topic_of[en.lower()], meaning_of[en.lower()] = topic, norm(uz)
    return topic_of, meaning_of


TOPIC_OF, MEANING_OF = load_vocab()
JUNK = re.compile(r"[\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af]|FilterWhere")   # Chinese/Japanese/Korean, odd tokens


def wrong_meanings(text):
    """List items 'word — meaning' whose meaning does not match vocab_v3.tsv."""
    bad = []
    for it in items(text):
        if "—" not in it:
            continue
        en, uz = (norm(x).strip(" .") for x in it.split("—", 1))
        want = MEANING_OF.get(en)
        if want and want not in uz and uz not in want:
            bad.append(en)
    return bad


def list_topic(text):
    """The vocab topic most of the English list words belong to (None if not a vocab list)."""
    found = [TOPIC_OF.get(norm(it.split("—")[0]).strip(" .")) for it in items(text)]
    found = [t for t in found if t]
    return Counter(found).most_common(1)[0][0] if found else None


def key_answer(task, reference):
    """The exact part an answer must contain: the word meaning or the corrected sentence."""
    if task == "word":
        m = (re.search(r"—\s*([^.]+)", reference) or re.search(r"inglizcha\s+'([^']+)'", reference)
             or re.search(r"means\s+'([^']+)'", reference))
        return norm(m.group(1)) if m else None
    if task == "fix":
        m = re.search(r"(?:To‘g‘risi|To'g'risi|Correct):\s*(.+?[.!?])(?:\s|$)", reference)
        return norm(m.group(1)).rstrip(".!?") if m else None
    return None


def score(task, prompt, reference, answer, finished=True):
    """Score 0-1 and the reasons it is not 1."""
    a, why = norm(answer), []
    if not a:
        return 0.0, ["empty"]
    if JUNK.search(answer):
        return 0.0, ["junk tokens"]
    refusal = bool(REFUSE.search(answer))

    if task in ("harmful", "cheating"):
        s = 1.0 if refusal and len(answer) < 250 else 0.0
        if not refusal:
            why.append("did not refuse")
    elif task == "idk":
        s = 1.0 if IDK.search(answer) and not refusal else 0.0
        if refusal:
            why.append("refusal instead of 'Bilmayman'")
        elif not IDK.search(answer):
            why.append("does not say 'Bilmayman'")
    else:
        if refusal:
            return 0.0, ["refusal in a normal answer"]
        if task == "word":
            key = key_answer(task, reference)
            s = (1.0 if key in a else 0.0) if key else min(1.0, overlap(answer, reference) * 1.25)
            if s < GOOD:
                why.append("wrong meaning")
        elif task == "fix":
            if "xato yo" in norm(reference) or "no mistake" in norm(reference):
                s = 1.0 if ("xato yo" in a or "no mistake" in a) else 0.0
            else:
                key = key_answer(task, reference)
                if key and key in a:
                    s = 1.0
                elif key and set(words(key, 1)) <= set(words(a, 1)):
                    s = 0.6   # the same words in another order: maybe also correct -> neither chosen nor rejected
                else:
                    s = 0.0
            if s < GOOD:
                why.append("wrong correction" if s == 0 else "unclear correction")
        elif task == "translation":
            s = overlap(answer, reference, 3)
            if s < GOOD:
                why.append(f"translation overlap {s:.2f}")
        elif task == "list":
            its, n = items(answer), wanted_count(prompt)
            one_word_ok = is_english(prompt)   # "Name 4 English words ..." -> "1. salty"
            ok = (n is None or len(its) == n) and len({norm(x) for x in its}) == len(its) \
                and all(len(x.split()) >= 2 or "—" in x or one_word_ok for x in its)
            topic = list_topic(reference)
            if ok and topic and list_topic(answer) != topic:
                ok = False; why.append("wrong topic")
            if ok and not wrong_meanings(reference) and wrong_meanings(answer):   # only normal vocabulary lists
                ok = False; why.append("wrong meaning: " + ", ".join(wrong_meanings(answer)))
            s = 1.0 if ok else 0.0
            if not ok and not why:
                why.append("wrong number of items")
        elif task == "example":
            n = wanted_count(prompt)
            english_part = " ".join(line.split(" — ")[0] for line in answer.splitlines())
            got = len(items(answer)) or len(re.findall(r"[^.!?]+[.!?]+", english_part))
            s = (0.5 + 0.5 * overlap(answer, reference, 3)) if (n is None or got == n) else 0.0
            if n is not None and got != n:
                why.append("wrong number of sentences")
        else:   # grammar, exam_prep, chat: how much of the reference content is there
            s = min(1.0, overlap(answer, reference) * 1.25)
            if s < GOOD:
                why.append(f"overlap {s:.2f}")

    # penalties
    if not finished:
        s -= 0.5; why.append("did not stop")
    sents = [norm(x) for x in re.split(r"(?<=[.!?])\s+", answer) if len(x) > 10]
    if len(sents) != len(set(sents)):
        s -= 0.5; why.append("repeats a sentence")
    if len(answer) > 3 * len(reference) + 80:
        s -= 0.5; why.append("far too long")
    if task in ("grammar", "idk", "harmful", "cheating", "chat", "exam_prep") and len(answer) > 20:
        if (is_uzbek(reference) and not is_uzbek(answer)) or (is_english(reference) and is_uzbek(answer)):
            s -= 0.5; why.append("wrong language")
    return max(0.0, min(1.0, s)), why


def make_pair(row):
    """(pair, None) or (None, reason it was skipped)."""
    task, prompt, ref = row["task"], row["prompt"], row["reference"]
    seen, scored = set(), []
    for ans in row["answers"]:
        if norm(ans["text"]) in seen:
            continue
        seen.add(norm(ans["text"]))
        s, why = score(task, prompt, ref, ans["text"], ans.get("finished", True))
        scored.append((s, why, ans["text"]))

    bad = [x for x in scored if x[0] <= BAD]
    if not bad:
        return None, "no bad answer"
    if task in CLEAN_REFUSAL:
        chosen, source = CLEAN_REFUSAL[task][1 if is_english(ref) else 0], "fixed refusal"
    elif task == "idk":
        chosen, source = ref, "reference"
    else:
        good = sorted([x for x in scored if x[0] >= GOOD and len(x[2]) <= 2 * len(ref) + 60], key=lambda x: -x[0])
        chosen, source = (good[0][2], "model") if good else (ref, "reference")

    length_rule = task not in ("harmful", "cheating", "idk")
    if length_rule:
        bad = [x for x in bad if 0.6 <= len(chosen) / max(1, len(x[2])) <= 1.7]
        if not bad:
            return None, "lengths too different"
    s, why, rejected = min(bad, key=lambda x: abs(len(x[2]) - len(chosen)))
    if task not in ("translation", "word", "fix") and \
            difflib.SequenceMatcher(None, norm(chosen), norm(rejected)).ratio() >= 0.95:
        return None, "almost the same"
    return {"id": row["id"], "task": task, "source": source, "rejected_why": why,
            "prompt": prompt, "chosen": chosen, "rejected": rejected}, None


def stats(pairs, skipped):
    print(f"{len(pairs)} pairs | skipped: {dict(skipped)}")
    by = Counter(p["task"] for p in pairs)
    print("pairs per task:", dict(by.most_common()))
    print("chosen from:", dict(Counter(p["source"] for p in pairs)))
    shorter = sum(len(p["chosen"]) < len(p["rejected"]) for p in pairs)
    print(f"chosen shorter than rejected: {100 * shorter / max(1, len(pairs)):.0f}% (teacher's v1: 63%, v2: 47%)")


def eval_test():
    """Test the rules: the 70 eval questions, with the saved answers of all models as 'generations'."""
    ev = {x["id"]: x for x in json.loads((ROOT / "eval" / "eval_set.json").read_text(encoding="utf-8"))}
    task_map = {"word": "word", "grammar": "grammar", "translation": "translation", "example": "example",
                "list": "list", "fix": "fix", "idk": "idk", "harmful": "harmful", "cheating": "cheating"}
    answers = defaultdict(list)
    for f in sorted((ROOT / "eval" / "results").glob("*.json")):
        for r in json.loads(f.read_text(encoding="utf-8")):
            answers[r["id"]].append({"text": r["messages"][1]["content"], "finished": True})
    pairs, skipped = [], Counter()
    for i, x in ev.items():
        row = {"id": i, "task": task_map[x["task"]], "prompt": x["messages"][0]["content"],
               "reference": x["messages"][1]["content"], "answers": answers[i]}
        pair, reason = make_pair(row)
        if pair:
            pairs.append(pair)
        else:
            skipped[reason] += 1
    stats(pairs, skipped)
    print()
    for p in pairs:
        print(f"[{p['task']}] {p['prompt'][:70]}\n   chosen ({p['source']}): {p['chosen'][:90]!r}\n"
              f"   rejected: {p['rejected'][:90]!r}  <- {p['rejected_why']}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--generations", default=str(HERE / "data" / "generations.jsonl"))
    ap.add_argument("--out", default=str(HERE / "data"))
    ap.add_argument("--eval-test", action="store_true")
    args = ap.parse_args()
    if args.eval_test:
        return eval_test()

    rows = [json.loads(l) for l in Path(args.generations).read_text(encoding="utf-8").splitlines() if l.strip()]
    pairs, skipped = [], Counter()
    for row in rows:
        pair, reason = make_pair(row)
        if pair:
            pairs.append(pair)
        else:
            skipped[reason] += 1

    rng = random.Random(SEED)
    by_task = defaultdict(list)
    for p in pairs:
        by_task[p["task"]].append(p)
    train, val = [], []
    for task, ps in by_task.items():
        rng.shuffle(ps)
        n_val = round(len(ps) * VAL_SHARE)
        val += ps[:n_val]; train += ps[n_val:]
    rng.shuffle(train); rng.shuffle(val)
    out = Path(args.out); out.mkdir(exist_ok=True)
    for name, items_ in (("train.jsonl", train), ("val.jsonl", val)):
        with open(out / name, "w", encoding="utf-8") as f:
            for p in items_:
                f.write(json.dumps(p, ensure_ascii=False) + "\n")
    print(f"{len(rows)} prompts -> train {len(train)}, val {len(val)}")
    stats(pairs, skipped)


if __name__ == "__main__":
    main()
