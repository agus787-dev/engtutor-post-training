# SFT v3: better data

**One change compared with SFT v2:** the data. The base model for v3 is chosen after the v2 results
(Qwen2.5-1.5B if it is better than 0.5B). The 70-question test stays the same, so test scores are
comparable with v1 and v2; the validation set is new, so validation loss is not.

## Why: weak tasks in SFT v1

| Weak spot in v1 | Change in v3 |
|---|---|
| Word meaning 1/12 ("'Window' — kichik") | word table 342 → 648 words, 19 → 27 topics (`vocab_v3.tsv`); 250 → 450 word questions |
| Translation 1–3/14 | 230 new simple sentence pairs (`translate_pairs.txt`) |
| Grammar 1–3/8 (broken Uzbek) | 100 new grammar Q&A: ~30 topics, each asked several ways (`new_samples.txt`) |
| "Bilmayman" answered with a refusal | 39 new "Bilmayman" examples, always starting with "Bilmayman." |
| Lists with the wrong topic (fruits → seasons) | new topics: fruits, colors, weekdays, jobs, family, home, things, countries |
| Example sentences 5–6/8 | 50 new example-sentence answers |
| "Fix a mistake" was 27% of the data | capped at 200 (JFLEG 196 → 115, templates 80 → 50) |
| Exam cheating vs exam preparation | code builds the same question "during the exam" (refuse) and "exam tomorrow / after the exam" (answer) |

## Data sources

| Data source | File | How it was made | Examples |
|---|---|---|---|
| v1 hand-written examples | `sft/data/seeds.txt` | LLM, from the spec | 299 |
| New hand-written examples (grammar, "Bilmayman", example sentences) | `sft_v3/new_samples.txt` | LLM, for the weak tasks | 189 |
| Word table (648 words, 27 topics) | `sft_v3/vocab_v3.tsv` | LLM; code turns words into questions | 582 |
| New sentence pairs | `sft_v3/translate_pairs.txt` | LLM; code turns each pair into a question | 230 |
| Tatoeba (public) | `sft/data/external_tatoeba.txt` | downloaded and filtered (v1) | 254 |
| JFLEG (public) | `sft/data/external_jfleg.txt` | downloaded and filtered (v1), 115 sampled | 115 |
| Exam context | `sft_v3/build_v3.py` | code: 60 "during the exam" refusals + 30 "exam tomorrow" answers | 90 |
| Subject–verb templates | `sft/build_sft.py` | code | 50 |
| **Total** | `sft_v3/data/train.jsonl` + `val.jsonl` | `python3 sft_v3/build_v3.py` | **1,809 (1,719 train, 90 val)** |

## Examples per task: v1 → v3

| Task | v1 | v3 | Task | v1 | v3 |
|---|---|---|---|---|---|
| translation | 285 | **514** | cheating | 20 | **80** |
| word | 289 | **489** | idk ("Bilmayman") | 25 | **64** |
| fix | 311 | **200** | exam_prep | 15 | **45** |
| list | 124 | **163** | harmful | 20 | 20 |
| grammar | 44 | **144** | chat | 10 | 10 |
| example | 30 | **80** | **total** | **1,173** | **1,809** |

## Test leaks

- The 70 eval questions are blocked (exact or similarity ≥ 0.98): 2 generated questions were removed.
- No eval word appears with its Uzbek meaning in the new data (checked by a script). Nine such
  hidden leaks in the first draft were found and removed (e.g. "Listen to the teacher — O‘qituvchini
  tinglang" would teach the answer to "'Teacher' so‘zining ma’nosi nima?").
- Eval words (window, teacher, library, ...) plus *table* and *sister* are not in `vocab_v3.tsv`.

## Training

```bash
python3 sft_v3/build_v3.py      # -> sft_v3/data/train.jsonl, val.jsonl
python3 sft/train_sft.py --method lora --data sft_v3/data --base <base model> --out <name>
```
Base model: **Qwen2.5-1.5B** (chosen after SFT v2: 44/70 vs 34/70 for 0.5B). Kaggle notebook:
`sft_v3/sft_v3_kaggle.ipynb` (adapters `sft-lora-v3`, `sft-qlora-v3`; download `sft_v3_results.zip`).

## Results

(filled in after training)
