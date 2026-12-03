# SFT on Kaggle: LoRA and QLoRA

Both adapters are trained on a free Kaggle GPU with `sft/train_sft.py`, using the same settings,
so LoRA and QLoRA can be compared fairly.

| | LoRA | QLoRA |
|---|---|---|
| Base model in memory | full precision (float32) | 4-bit (NF4), frozen |
| Trained | LoRA adapter only | LoRA adapter only |
| Runs on | CPU, Mac GPU or NVIDIA GPU | **NVIDIA GPU only** (`bitsandbytes`) |
| Command | `python sft/train_sft.py --method lora` | `python sft/train_sft.py --method qlora` |

Settings for both: 3 epochs, rank 16, alpha 32, dropout 0.05, batch 8, learning rate 2e-4,
loss only on the answer, best epoch (lowest validation loss) saved.

**Why Kaggle and not the Mac:** LoRA can run on a Mac, but with batch 8 the 8 GB Mac ran out of
memory (swap 4.7 of 5 GB, stuck before the first step). See `sft/lora_mac/`.

## How to run

1. Push the latest project to GitHub (the notebook clones
   `https://github.com/agus787-dev/engtutor-post-training`; the repository must be public).
2. kaggle.com → **Code → New Notebook → File → Import Notebook** → upload `sft/kaggle/sft_kaggle.ipynb`.
3. **Settings** on the right: **Accelerator → GPU T4 x2** (or GPU P100), **Internet → On**
   (the account must be phone-verified).
4. **Run All**. The notebook:
   1. checks the GPU,
   2. clones the repository and downloads Qwen2.5-0.5B from Hugging Face,
   3. runs a 3-step LoRA quick test (memory, speed), then trains LoRA and zips the adapter,
   4. trains QLoRA (the output must show `QLoRA: ... layers in 4-bit`) and zips the adapter,
   5. tests both models on the 70 eval questions and prints the comparison table.
5. Download `engtutor_results.zip` from **Output** and unzip it in the project folder:
   adapters go to `chat_ui/adapters/`, test answers to `eval/results/`.

## Results

| | LoRA | QLoRA |
|---|---|---|
| Training time (Kaggle T4) | 3.8 min | 2.7 min |
| Best validation loss (epoch 2 of 3) | 1.28 | 1.28 |
| Test score (70 questions; base 6/70) | 34/70 | 32/70 |
| Answers that stop cleanly | 70/70 | 70/70 |
| Training log | `training_log_lora.json` | `training_log_qlora.json` |

The first run ended answers with `<|im_end|>` and the models never stopped (logs:
`training_log_*-imend.json`). Details and lessons: `REPORT.md`, step 7.
