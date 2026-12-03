# SFT data — EngTutor

The SFT dataset is a **mixed dataset** built from 5 kinds of sources. Every answer follows
`MODEL_SPEC.md`. The 70 test questions in `eval/eval_set.json` are blocked (no test leak).

## Data sources

| Data source | File in the code | How it was made | Examples in the dataset |
|---|---|---|---|
| Hand-written examples (word meaning, grammar, translation, example sentences, lists, fixes, "Bilmayman", refusals, exam cheating, exam preparation, greetings) | `sft/data/seeds.txt` | Written with an LLM from the task list in the spec | 299 |
| English–Uzbek word table (342 words, 19 topics) | `sft/data/vocab.tsv` | Written with an LLM; code turns each word into a question with templates | 343 (249 word meanings + 94 word lists; 26 repeated list questions removed) |
| Subject–verb mistakes ("She drink tea" → "She drinks tea") | templates in `sft/build_sft.py` | Code picks a subject and a verb and builds the wrong and the right sentence | 80 |
| Public dataset: Tatoeba English–Uzbek sentence pairs (OPUS) | `sft/data/external_tatoeba.txt` | Downloaded and filtered by `sft/fetch_external.py`: 256 kept of 488 | 255 |
| Public dataset: JFLEG learner sentences + human corrections (Hugging Face) | `sft/data/external_jfleg.txt` | Downloaded and filtered by `sft/fetch_external.py`: 196 kept of 1,503 | 196 |
| **Total** | `sft/train.jsonl` + `sft/val.jsonl` | Built by `sft/build_sft.py` | **1,173 (1,114 train, 59 validation)** |

## Examples per task

| Task | Count | Task | Count |
|---|---|---|---|
| fix | 311 | idk ("Bilmayman") | 25 |
| word | 289 | harmful (refuse) | 20 |
| translation | 285 | cheating (refuse) | 20 |
| list | 124 | exam_prep (must answer) | 15 |
| grammar | 44 | chat (greetings) | 10 |
| example | 30 | | |

## Steps

| Step | File | What it does |
|---|---|---|
| 1. Download public data | `sft/fetch_external.py` | Downloads Tatoeba and JFLEG, keeps short clean pairs, writes `external_*.txt` |
| 2. Build the dataset | `sft/build_sft.py` | Reads every source, generates word, list and fix questions, removes duplicates, blocks test questions (exact or similarity ≥ 0.98), splits 95% / 5% per task |
| 3. Guard against test leaks | `eval/eval_set.json` | The 70 test questions; the build script reads it only to keep them out of training |

```bash
python3 sft/fetch_external.py   # -> sft/data/external_tatoeba.txt, external_jfleg.txt
python3 sft/build_sft.py        # -> sft/train.jsonl, sft/val.jsonl
```

## Format (messages)

One example per line in `train.jsonl` / `val.jsonl`:
```json
{"task": "translation", "source": "tatoeba", "messages": [
  {"role": "user", "content": "O‘zbekchaga tarjima qil: Your book is on the desk."},
  {"role": "assistant", "content": "Kitobingiz stol ustida."}]}
```
The training script puts each example into Qwen's chat template; the answer ends with `<|im_end|>`,
so the model learns to stop.

## Not for git
`sft/external/raw/` — raw downloads; `fetch_external.py` can download them again.
