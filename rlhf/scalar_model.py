"""Scalar model used by the reward model and, later, the PPO value model.

The language model's vocabulary head is removed. A single linear head maps each
token's hidden state to one number:

- reward model: the score at the final real token rates the whole answer;
- value model: every token score estimates the future return from that token.
"""

import json
from pathlib import Path

import torch
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoModelForCausalLM

ROOT = Path(__file__).parent.parent
ADAPTERS = ROOT / "chat_ui" / "adapters"
TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


class ScalarModel(torch.nn.Module):
    """Transformer backbone followed by one scalar head per token."""

    def __init__(self, backbone, hidden_size):
        super().__init__()
        self.backbone = backbone
        self.head = torch.nn.Linear(hidden_size, 1)

    def forward(self, input_ids, attention_mask):
        hidden = self.backbone(
            input_ids=input_ids,
            attention_mask=attention_mask,
            use_cache=False,
        ).last_hidden_state
        return self.head(hidden.float()).squeeze(-1)


def backbone_of(base, sft_adapter, device):
    """Load only the transformer, optionally with an SFT adapter merged into it."""
    causal = AutoModelForCausalLM.from_pretrained(ROOT / base, dtype=torch.float32)
    if sft_adapter:
        causal = PeftModel.from_pretrained(causal, ADAPTERS / sft_adapter).merge_and_unload()
    return causal.model.to(device), causal.config.hidden_size


def no_dropout(model):
    """The same answer must receive the same score on repeated calls."""
    for module in model.modules():
        if isinstance(module, torch.nn.Dropout):
            module.p = 0.0


def build(base, sft_adapter, rank, device):
    """Create a new trainable reward model with LoRA and a random scalar head."""
    backbone, hidden_size = backbone_of(base, sft_adapter, device)
    backbone.gradient_checkpointing_enable()
    backbone.enable_input_require_grads()
    backbone = get_peft_model(
        backbone,
        LoraConfig(
            r=rank,
            lora_alpha=2 * rank,
            lora_dropout=0.0,
            target_modules=TARGETS,
        ),
    )
    model = ScalarModel(backbone, hidden_size).to(device)
    torch.nn.init.normal_(model.head.weight, std=1 / (hidden_size + 1) ** 0.5)
    torch.nn.init.zeros_(model.head.bias)
    no_dropout(model)
    return model


def save(model, folder, meta):
    """Save the reward LoRA adapter, scalar head, and model metadata."""
    folder.mkdir(parents=True, exist_ok=True)
    model.backbone.save_pretrained(folder)
    torch.save(model.head.state_dict(), folder / "head.pt")
    (folder / "meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")


def load(folder, device, trainable=False, dtype=torch.float32):
    """Load a saved scalar model for scoring or continued value-model training."""
    meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
    backbone, hidden_size = backbone_of(meta["base"], meta["sft_adapter"], device)
    if trainable:
        backbone.gradient_checkpointing_enable()
        backbone.enable_input_require_grads()
    backbone = PeftModel.from_pretrained(backbone, folder, is_trainable=trainable)
    if not trainable:
        backbone = backbone.merge_and_unload().to(dtype)
    model = ScalarModel(backbone, hidden_size).to(device)
    model.head.load_state_dict(torch.load(folder / "head.pt", map_location=device, weights_only=True))
    model.head.requires_grad_(trainable)
    no_dropout(model)
    return model.train(trainable), meta


def pad_batch(sequences, pad_id, device):
    """Right-pad token lists and return input IDs plus an attention mask."""
    width = max(len(sequence) for sequence in sequences)
    input_ids = torch.tensor(
        [sequence + [pad_id] * (width - len(sequence)) for sequence in sequences],
        device=device,
    )
    attention_mask = torch.tensor(
        [[1] * len(sequence) + [0] * (width - len(sequence)) for sequence in sequences],
        device=device,
    )
    return input_ids, attention_mask


def last_scores(model, sequences, pad_id, device):
    """Return the scalar score at the final non-padding token of each sequence."""
    input_ids, attention_mask = pad_batch(sequences, pad_id, device)
    token_scores = model(input_ids, attention_mask)
    last_indices = attention_mask.sum(-1) - 1
    return token_scores[torch.arange(len(sequences), device=device), last_indices]
