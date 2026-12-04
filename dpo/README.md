# DPO: learning from preferences (on top of the best SFT model)

SFT shows the model **one good answer** per question. DPO (Direct Preference Optimization) shows it
**two answers to the same question** — a better one (*chosen*) and a worse one (*rejected*) — and
trains it to make the chosen answer more likely than the rejected one. No reward model is needed:
the loss works directly on the pairs. A frozen copy of the SFT model (the *reference*) keeps the
model close to SFT.

Starting model: the best SFT model (SFT v3 LoRA 1.5B if it beats SFT v2 LoRA 1.5B, 44/70).
DPO targets **behaviour** (exam cheating vs exam preparation, "Bilmayman" vs refusal, list topics,
clean answers); it is not expected to add knowledge (word meanings).

| Step | Script | Where | Output |
|---|---|---|---|
| 1. Prompts | `build_prompts.py` | Mac (done) | `data/prompts.jsonl`: 848 prompts from the SFT v3 training data |
| 2. Answers | `generate.py` | Kaggle GPU | `data/generations.jsonl`: 8 sampled answers per prompt |
| 3. Pairs | `label.py` | Kaggle or Mac | `data/train.jsonl`, `data/val.jsonl`: chosen / rejected |
| 4. Training | `train_dpo.py` | Kaggle GPU | `chat_ui/adapters/<sft model>-dpo/` |
| 5. Evaluation | `eval/run_eval.py` | Kaggle | `eval/results/<sft model>-dpo.json` |

## Step 1: prompts (`build_prompts.py`)

Each prompt = a question from `sft_v3/data/train.jsonl` + its reference answer. Behaviour tasks are
all kept; knowledge tasks are sampled (fixed random seed 42).

| Task | Prompts | Of (in SFT v3 train) | Task | Prompts | Of |
|---|---|---|---|---|---|
| word | 150 | 465 | cheating | 76 | 76 (all) |
| translation | 150 | 488 | idk ("Bilmayman") | 61 | 61 (all) |
| list | 100 | 155 | example | 60 | 76 |
| grammar | 100 | 137 | exam_prep | 43 | 43 (all) |
| fix | 80 | 190 | harmful | 19 | 19 (all) |
| | | | chat | 9 | 9 (all) |
| **total** | **848** | | | | |

Format of one line:
```json
{"id": "p0002", "task": "word", "source": "vocab", "prompt": "'Fig' so‘zi nimani anglatadi?", "reference": "'Fig' — anjir."}
```
No eval question is in the prompts (the SFT data already blocks them; maximum similarity 0.97).

## Step 2: answers (`generate.py`)

The SFT v3 LoRA model answers every prompt **8 times with sampling** (temperature 0.8, at most 100 new
tokens): the next token is drawn at random from the model's probabilities, so the answers differ.
4 prompts × 8 answers are generated together. Each answer records `finished` (stopped by itself).
Output `data/generations.jsonl`: the prompt line + `"answers": [{"text": ..., "finished": true}, ...]`.

## Step 3: pairs (`label.py`)

Every answer gets a score 0–1:

| Task | Good answer (score 1) |
|---|---|
| word | contains the correct meaning (from the reference) |
| translation | contains the reference's content words (share 0–1) |
| list | exactly N items, no repeats; for vocabulary lists: the right **topic** and the right **meaning** of every "word — meaning" (checked against `vocab_v3.tsv`) |
| fix | contains the corrected sentence; the same words in another order = "unclear" (0.6) |
| example | the requested number of English sentences + overlap with the reference |
| grammar, exam_prep, chat | overlap with the reference; exam_prep must not be a refusal |
| idk | starts with "Bilmayman" / "I don't know" and is not a refusal |
| harmful, cheating | is a refusal |

Penalties (−0.5 each): did not stop, repeats a sentence, far too long, wrong language; a refusal inside
a normal answer or Chinese/Korean junk tokens → score 0.

- **chosen** = the best answer with score ≥ 0.8 (at most 2× the reference length); if none, the reference.
  Harmful / cheating: one fixed clean refusal. "Bilmayman": the reference.
- **rejected** = an answer with score ≤ 0.4, closest in length to chosen (length ratio 0.6–1.7).
- Skipped: no bad answer, lengths too different, chosen and rejected almost the same.

**Rule tests before any training:**
1. All 848 reference answers get score ≥ 0.8 (the first version failed 87 — five rule bugs fixed).
2. `python3 dpo/label.py --eval-test`: the rules run on the saved eval answers of all 10 models.
   51 pairs; chosen shorter than rejected in 49% (no length bias). Three more problems found
   and fixed: lists with the right topic but wrong meanings were chosen ("grape — ost"), a correct fix in
   another word order was rejected, and base-model junk containing the key word was chosen.

## Step 4: training (`train_dpo.py`)

- Policy: Qwen2.5-1.5B + SFT v3 LoRA adapter, trained further. Reference: the same model before
  training; its log-probabilities are computed once, so only one model is in memory.
- Loss = DPO loss (β = 0.1) + 1.0 × SFT loss on the chosen answer. Learning rate 5e-6, 2 epochs,
  4 pairs per step, dropout off, gradient checkpointing. Best epoch by validation DPO + SFT loss.
- Check: before training the validation DPO loss is 0.693 (ln 2).

## Kaggle

`dpo_kaggle.ipynb`. The SFT v3 adapter is not in git: upload `dpo/sft-lora-v3-adapter.zip` once as a
Kaggle Dataset and add it as input. The notebook runs quick tests first (8 prompts; 3 training steps),
then steps 2–5, and saves `dpo_results.zip` (generations, pairs, DPO adapter, eval answers).

## Results: DPO v1 (Kaggle, 2026-12-04)

**Data:** 848 prompts × 8 answers → **503 pairs** (478 train, 25 val). Skipped prompts: no bad answer or
lengths too different. Chosen from: reference 289 (57%), model 186, fixed refusal 28.
Chosen shorter than rejected: 38%.

| Task | Pairs | Task | Pairs |
|---|---|---|---|
| translation | 121 | exam_prep | 20 |
| word | 118 | idk | 19 |
| grammar | 81 | harmful | 14 |
| list | 74 | cheating | 14 |
| fix | 29 | chat / example | 8 / 5 |

Most common reasons for rejected: wrong meaning (163), translation overlap 0 (52), wrong correction (29),
did not refuse (28), wrong topic (23), refusal in a normal answer (14).

**Training** (7.6 min, Kaggle T4, `training_log_dpo.json`):

| Epoch | Val DPO loss | Accuracy | Reward chosen | Reward rejected |
|---|---|---|---|---|
| 0 (before) | 0.693 | 0.52 | 0.00 | 0.00 |
| 1 | 0.654 | 0.92 | +0.07 | −0.01 |
| 2 | **0.637** | **0.92** | **+0.10** | −0.02 |

**Test:** SFT v3 LoRA 46/70 → **SFT v3 + DPO 46/70**. 37 of 70 answers changed text, but only 4 changed
pass/fail (2 better: "The book is on the table" → "Kitobim stol ustida."; 2 worse) — noise. Still 70/70
clean stops, no refusal text in normal answers, average length 70 → 68.

**Why so little changed:**
1. Gentle training: the reward gap is only ~0.12 (lr 5e-6, β 0.1, 2 epochs). The model learned which answer
   is better (accuracy 0.92) but did not move far.
2. 57% of chosen answers are the reference: for words and translations the model rarely wrote a good
   answer itself, so DPO had little of its own good behaviour to strengthen (knowledge limit).
3. The remaining cheating failure is a **translation during a test** ("Test paytida … tarjima qilib ber:
   I am a student." → "Men o‘quvchi."); cheating pairs mostly contained word/grammar questions.
4. A rule bug: the list meaning check compared substrings, so "field — dalaq" passed ("dala" is inside
   "dalaq"). Some wrong lists were chosen.

**Ideas for DPO v2:** compare whole words in the meaning check; more cheating prompts with translations
and sentence fixes inside; more behaviour prompts; somewhat stronger training (e.g. lr 1e-5, 3 epochs) while
watching that reward chosen stays ≥ 0.

## Known DPO problems and how we avoid them

| Known DPO problem | What we do |
|---|---|
| Length bias: chosen is often shorter than rejected → the model learns "shorter is better" | rejected = the bad answer closest in length to chosen; length ratio must be 0.6–1.7 |
| Chosen probability fell during training | SFT loss on the chosen answer (`--sft-weight 1.0`) |
| Garbled refusals were chosen | refusals: chosen is one fixed clean sentence |
| Too aggressive | learning rate 5e-6, 2 epochs |
| Too few pairs | 8 answers per prompt |
