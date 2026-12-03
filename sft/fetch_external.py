"""Downloads two public datasets, filters them and writes them as text files for build_sft.py.

  1. Tatoeba English-Uzbek sentence pairs (OPUS)  -> sft/data/external_tatoeba.txt   (translation)
  2. JFLEG learner sentences + human corrections  -> sft/data/external_jfleg.txt     (fix a mistake)

Run:  python3 sft/fetch_external.py
Raw downloads are kept in sft/external/raw/ (not for git; this script can download them again).
Only the Python standard library is used (no extra packages).
"""
import difflib
import io
import json
import re
import urllib.request
import zipfile
from collections import Counter
from pathlib import Path

HERE = Path(__file__).parent
RAW = HERE / "external" / "raw"
DATA = HERE / "data"
EVAL = HERE.parent / "eval" / "eval_set.json"

TATOEBA_URL = "https://object.pouta.csc.fi/OPUS-Tatoeba/v2023-04-12/moses/en-uz.txt.zip"
JFLEG_URL = "https://datasets-server.huggingface.co/rows?dataset=jhu-clsp/jfleg&config=default&split={split}&offset={offset}&length=100"

APOSTROPHES = str.maketrans({c: "'" for c in "‘’ʻʼ`"})


def norm(text):
    """Lowercase, one kind of apostrophe, single spaces: used only for comparing texts."""
    return " ".join(text.translate(APOSTROPHES).lower().split())


def eval_texts():
    """All eval questions and reference answers, normalized: nothing from here may go into training."""
    items = json.loads(EVAL.read_text(encoding="utf-8"))
    return [norm(m["content"]) for item in items for m in item["messages"]]


def download(url, name):
    """Downloads url to RAW/name once; later runs reuse the saved file."""
    path = RAW / name
    if not path.exists():
        RAW.mkdir(parents=True, exist_ok=True)
        print("Downloading", url)
        req = urllib.request.Request(url, headers={"User-Agent": "engtutor-course-project"})
        with urllib.request.urlopen(req, timeout=60) as r:
            path.write_bytes(r.read())
    return path.read_bytes()


# ---------------------------------------------------------------- 1. Tatoeba
def fix_uz_apostrophes(text):
    """Uzbek Latin: o' / g' -> o‘ / g‘ (letters); any other apostrophe -> ’ (tutuq belgisi, e.g. ma’no)."""
    text = text.translate(APOSTROPHES)
    text = re.sub(r"([oOgG])'", lambda m: m.group(1) + "‘", text)
    return text.replace("'", "’")



def fetch_tatoeba(blocked):
    z = zipfile.ZipFile(io.BytesIO(download(TATOEBA_URL, "tatoeba-en-uz.zip")))
    names = z.namelist()
    en_file = next(n for n in names if n.endswith(".en"))
    uz_file = next(n for n in names if n.endswith(".uz"))
    en_lines = z.read(en_file).decode("utf-8").splitlines()
    uz_lines = z.read(uz_file).decode("utf-8").splitlines()

    kept, seen, why = [], set(), Counter()
    for en, uz in zip(en_lines, uz_lines):
        en, uz = en.strip(), fix_uz_apostrophes(uz.strip())
        if re.search(r"[А-Яа-яЁёЎўҚқҒғҲҳ]", uz):
            why["Cyrillic Uzbek"] += 1; continue
        if not (3 <= len(en.split()) <= 12 and 2 <= len(uz.split()) <= 12):
            why["too short or too long"] += 1; continue
        key = norm(en)
        if key in seen:
            why["duplicate"] += 1; continue
        if any(norm(en) in t or norm(uz) in t for t in blocked):
            why["in the eval set"] += 1; continue
        seen.add(key)
        kept.append((en, uz))

    out = DATA / "external_tatoeba.txt"
    with open(out, "w", encoding="utf-8") as f:
        f.write("# Tatoeba English-Uzbek sentence pairs (OPUS, CC BY 2.0 FR), filtered by fetch_external.py.\n")
        f.write("# Format: 'EN:' English sentence, 'UZ:' Uzbek sentence; pairs separated by a blank line.\n\n")
        for en, uz in kept:
            f.write(f"EN: {en}\nUZ: {uz}\n\n")
    print(f"Tatoeba: {len(kept)} kept of {len(en_lines)} pairs  | removed: {dict(why)}")
    return len(kept)


# ---------------------------------------------------------------- 2. JFLEG
def detok(text):
    """JFLEG text has spaces before punctuation ('car .'): join them back ('car.')."""
    text = re.sub(r"\s+([.,!?;:%])", r"\1", text.strip())
    text = re.sub(r"\s+n't\b", "n't", text)
    text = re.sub(r"\s+'(s|re|ve|ll|d|m)\b", r"'\1", text)
    return text


def changed_words(a, b):
    """How many words differ between two sentences (word-level diff)."""
    sm = difflib.SequenceMatcher(None, a.split(), b.split())
    return sum(max(i2 - i1, j2 - j1) for op, i1, i2, j1, j2 in sm.get_opcodes() if op != "equal")


def fetch_jfleg(blocked):
    rows = []
    for split in ("validation", "test"):
        offset = 0
        while True:
            page = json.loads(download(JFLEG_URL.format(split=split, offset=offset), f"jfleg-{split}-{offset}.json"))
            rows += [r["row"] for r in page["rows"]]
            offset += 100
            if offset >= page["num_rows_total"]:
                break

    kept, seen, why = [], set(), Counter()
    for row in rows:
        wrong = detok(row["sentence"])
        fixes = Counter(detok(c) for c in row["corrections"])
        right, votes = fixes.most_common(1)[0]
        if not wrong or not wrong[0].isupper():
            why["sentence fragment"] += 1; continue
        if len(wrong.split()) > 15:
            why["longer than 15 words"] += 1; continue
        if votes < 2:
            why["correctors did not agree"] += 1; continue
        if norm(right) == norm(wrong):
            why["no mistake"] += 1; continue
        if norm(re.sub(r"is(e|ing|ation)", r"iz\1", right.replace("our", "or"))) == \
                norm(re.sub(r"is(e|ing|ation)", r"iz\1", wrong.replace("our", "or"))):
            why["only British/American spelling"] += 1; continue
        if changed_words(wrong, right) > 2:
            why["more than 2 words changed"] += 1; continue
        if not right[0].isupper() or right[-1] not in ".!?":
            why["not a full sentence"] += 1; continue
        if norm(wrong) in seen or any(norm(wrong) in t for t in blocked):
            why["duplicate or in eval"] += 1; continue
        seen.add(norm(wrong))
        kept.append((wrong, right))

    out = DATA / "external_jfleg.txt"
    with open(out, "w", encoding="utf-8") as f:
        f.write("# JFLEG learner sentences with human corrections (Hugging Face jhu-clsp/jfleg, CC BY-NC-SA 4.0),\n")
        f.write("# filtered by fetch_external.py. Format: 'WRONG:' sentence with a mistake, 'RIGHT:' corrected sentence.\n\n")
        for wrong, right in kept:
            f.write(f"WRONG: {wrong}\nRIGHT: {right}\n\n")
    print(f"JFLEG:   {len(kept)} kept of {len(rows)} sentences  | removed: {dict(why)}")
    return len(kept)


if __name__ == "__main__":
    blocked = eval_texts()
    fetch_tatoeba(blocked)
    fetch_jfleg(blocked)
