# RLHF: reward model + online reinforcement learning

This folder follows the structure of the reference `Post_Training/rlhf`
implementation. We will compare five judge strategies on the same preference
data and evaluation metrics.

```text
SFT v3 policy
    -> reward/judge
    -> PPO or RLOO online training
    -> held-out evaluation
```

## Planned experiments

| # | Folder | Judge | Reward model trained here? |
|---|---|---|---|
| 1 | `models/1_base-0.5b/` | Qwen2.5-0.5B base + LoRA + scalar head | yes |
| 2 | `models/2_sft-1.5b/` | Qwen2.5-1.5B + SFT v3 + scalar head | yes |
| 3 | `models/3_open-llm-7b/` | larger local open model | depends on experiment |
| 4 | `models/4_skywork-1.7b/` | ready-made Hugging Face reward model | no |
| 5 | `models/5_frontier-llm/` | frontier LLM through an API | no |

## Shared files

| File | Purpose |
|---|---|
| `judges.py` | shared judge contract; later ready-made and API judges |
| `eval_judge.py` | identical preference and length-bias evaluation for every judge |
| `scalar_model.py` | transformer + scalar reward head (next step) |
| `train_reward.py` | Bradley-Terry reward-model training (next step) |
| `train_ppo.py` | PPO/RLOO online training (after judge evaluation) |
| `build_rm_data.py` | larger, prompt-separated and length-balanced RM data (later) |
| `models/<experiment>/` | experiment description, code notes, results and artifacts |

The current starting data is `dpo/data/train.jsonl` (478 pairs) and
`dpo/data/val.jsonl` (25 pairs). It was labelled by task-specific rules rather
than human annotators, so it is a proxy for human feedback.

Every judge must assign a larger score to a better answer. Before any RL run,
`eval_judge.py` reports overall and per-task accuracy, reward margin, shorter
answer preference, and within-pair length/margin correlation.
