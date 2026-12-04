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

## Lessons taken from the teacher's DPO (used from the start)

| Teacher's DPO v1 problem | What we do |
|---|---|
| Length bias: chosen shorter in 63% of pairs → "shorter is better" | rejected = the bad answer closest in length to chosen; length ratio must be 0.6–1.7 |
| Chosen probability fell during training | SFT loss on the chosen answer (`--sft-weight 1.0`) |
| Garbled refusals were chosen | refusals: chosen is one fixed clean sentence |
| Too aggressive | learning rate 5e-6, 2 epochs |
| Too few pairs | 8 answers per prompt |
