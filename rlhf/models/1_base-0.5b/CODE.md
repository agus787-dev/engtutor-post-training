# Code

Reward model training:

```bash
python3 rlhf/train_reward.py \
  --base Qwen2.5-0.5B \
  --data dpo/data \
  --out 1_base-0.5b \
  --epochs 2 \
  --batch-size 8 \
  --lr 5e-5 \
  --rank 16
```

Kaggle notebook:

```text
rlhf/models/1_base-0.5b/rlhf_kaggle.ipynb
```

The notebook checks the GPU, clones the repository, downloads the 0.5B base
model, runs a one-step smoke test, performs the full reward-model training, and
creates `reward_model_1_base_05b.zip`.

Local smoke test (writes only to `/tmp`):

```bash
python3 rlhf/train_reward.py \
  --max-steps 1 \
  --batch-size 1 \
  --out /tmp/rm-smoke-post-training
```

Outputs of a full run:

- `adapter_model.safetensors`: reward LoRA adapter;
- `head.pt`: scalar reward head;
- `meta.json`: base model, score normalisation, validation metrics and length gate;
- `training_log.json`: step and validation metrics.
