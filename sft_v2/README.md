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

(filled in after the Kaggle run)
