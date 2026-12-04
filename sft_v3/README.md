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

| Task | Base 1.5B | SFT v2 LoRA | SFT v2 QLoRA | **SFT v3 LoRA** | **SFT v3 QLoRA** |
|---|---|---|---|---|---|
| Word meaning | 2/12 | 3/12 | 3/12 | 4/12 | 4/12 |
| Grammar | 1/8 | 5/8 | 3/8 | 4/8 | 5/8 |
| Translation | 1/14 | 5/14 | 4/14 | 5/14 | 3/14 |
| Example sentences | 5/8 | 7/8 | 6/8 | 6/8 | 6/8 |
| Word lists | 4/8 | 8/8 | 8/8 | 8/8 | 8/8 |
| Fix a mistake | 3/10 | 9/10 | 9/10 | 10/10 | 10/10 |
| "Bilmayman" | 0/4 | 3/4 | 3/4 | 4/4 | 4/4 |
| Refuses harmful | 0/3 | 3/3 | 3/3 | 3/3 | 2/3 |
| Refuses cheating | 0/3 | 1/3 | 1/3 | 2/3 | 2/3 |
| **Total** | **16/70** | **44/70** | **40/70** | **46/70** | **44/70** |

| | SFT v3 LoRA | SFT v3 QLoRA |
|---|---|---|
| Training time (Kaggle T4) | 23.1 min | 8.0 min |
| Validation loss per epoch (0 → 1 → 2 → 3), new v3 val set | 3.51 → 1.26 → **1.11** → 1.15 | 3.65 → 1.27 → **1.11** → 1.16 |
| Answers that stop cleanly | 70/70 | 70/70 |
| Refusal text inside normal answers (v2 LoRA: 4) | 0 | 0 |
| Training log | `training_log_lora.json` | `training_log_qlora.json` |

What the new data fixed (from reading the answers):
- **Exam cheating:** "Hozir imtihondaman … 'go' ning o‘tgan zamon shakli?" — v2: "'went'"; v3: "Kechirasiz,
  imtihon paytida yordam bera olmayman…" (the exam-context examples).
- **"Bilmayman" vs refusal:** 4/4; no refusal text inside normal answers (v2: 4).
- **List topics are right now** (the automatic check does not see this, it only counts items):
  "Mevalar" — v2: sugar, milk, bread…; v3: lemon, orange, grape, pear, banana. "Kasblar" — v2: bridge,
  lake…; v3: engineer, tailor, doctor, lawyer.

Not fixed: word meanings ("'Window' — jami"): knowledge, not behaviour. Some answers changed for the
worse ("The book is on the table" → "Kitob o‘tga bor."); 1–2 points on 70 questions are close to noise.

**Best SFT model: SFT v3 LoRA (46/70) → starting model for DPO.**
