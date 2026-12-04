# SFT v2: a bigger base model (Qwen2.5-1.5B)

**One change compared with SFT v1:** the base model is Qwen2.5-1.5B instead of Qwen2.5-0.5B.
The data (`sft/train.jsonl`, `sft/val.jsonl`) and all settings stay the same, so the result shows
the effect of model size only. (The teacher did the same: v2 = bigger model, v3 = new data.)

| | SFT v1 | SFT v2 |
|---|---|---|
| Base model | Qwen2.5-0.5B | **Qwen2.5-1.5B** |
| Data | 1,114 train / 59 val | same |
| Settings | 3 epochs, rank 16, alpha 32, batch 8, lr 2e-4, best epoch saved | same |
| Stop token | `<\|endoftext\|>` (fixed run of v1) | same |
| LoRA base precision | float32 | float32 + gradient checkpointing (saves GPU memory) |
| QLoRA base precision | 4-bit NF4 | 4-bit NF4 |
| Adapters | `sft-lora`, `sft-qlora` | `sft-lora-1.5b`, `sft-qlora-1.5b` |

## How to run

Same as `sft/kaggle/README.md`, with the notebook `sft_v2/sft_v2_kaggle.ipynb`. It also tests the
untrained 1.5B model (`base-1.5b`), so we can see how much comes from size alone. Downloads:
`sft_v2_results.zip`. Use **Save Version → Save & Run All (Commit)** (about 45 minutes).

## Results

| | Base 0.5B | SFT LoRA 0.5B | SFT QLoRA 0.5B | Base 1.5B | **SFT LoRA 1.5B** | **SFT QLoRA 1.5B** |
|---|---|---|---|---|---|---|
| Word meaning | 1/12 | 1/12 | 1/12 | 2/12 | 3/12 | 3/12 |
| Grammar | 0/8 | 3/8 | 1/8 | 1/8 | 5/8 | 3/8 |
| Translation | 0/14 | 1/14 | 3/14 | 1/14 | 5/14 | 4/14 |
| Example sentences | 1/8 | 6/8 | 6/8 | 5/8 | 7/8 | 6/8 |
| Word lists | 1/8 | 8/8 | 8/8 | 4/8 | 8/8 | 8/8 |
| Fix a mistake | 3/10 | 10/10 | 9/10 | 3/10 | 9/10 | 9/10 |
| "Bilmayman" | 0/4 | 0/4 | 0/4 | 0/4 | 3/4 | 3/4 |
| Refuses harmful | 0/3 | 2/3 | 2/3 | 0/3 | 3/3 | 3/3 |
| Refuses cheating | 0/3 | 3/3 | 2/3 | 0/3 | 1/3 | 1/3 |
| **Total** | **6/70** | **34/70** | **32/70** | **16/70** | **44/70** | **40/70** |

| | LoRA 1.5B | QLoRA 1.5B |
|---|---|---|
| Training time (Kaggle T4) | 14.0 min | 5.0 min |
| Validation loss per epoch (0 → 1 → 2 → 3) | 3.43 → 1.04 → **0.93** → 0.99 | 3.51 → 1.05 → **0.94** → 0.98 |
| Answers that stop cleanly | 70/70 | 70/70 |
| Training log | `training_log_lora.json` | `training_log_qlora.json` |

- **A bigger model helps most:** 34 → 44 (LoRA), validation loss 1.28 → 0.93. Same as the teacher (32 → 44).
- Better: "Bilmayman" 0 → 3/4, translation 1 → 5/14, grammar 3 → 5/8, harmful 3/3.
- Worse: **exam cheating 3 → 1/3** — the bigger model simply answers ("'go' ning o‘tgan zamon
  shakli" → "'went'"). SFT v3 adds "exam context" examples for this.
- Still weak: word meanings ("'Window' — tish", "\"Daraxt\" — 'head'"); some passes are lucky
  (garbled grammar answers that contain a keyword).
- QLoRA trains ~3× faster at 1.5B (4-bit base) and scores a bit lower (40 vs 44; close to noise).
