# 1. Reward model: Qwen2.5-0.5B base

The first experiment trains Qwen2.5-0.5B base + LoRA + a scalar reward head on
the existing chosen/rejected preference pairs. It establishes the smallest and
cheapest trained reward-model baseline.

Implementation: `rlhf/scalar_model.py` and `rlhf/train_reward.py`.

Status: the complete one-step CPU smoke test passed. The full training run has
not been started yet.
