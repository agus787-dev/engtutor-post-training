"""Scalar model: a language model + a "head" that outputs a single number.

Ordinary language model:  text -> transformer -> lm_head -> probabilities of 151k tokens (next token)
Scalar model:             text -> transformer -> head    -> ONE number per token

In the reward model we take the number at the answer's LAST token: by then the model has
"read" the whole answer, so this number is the score of the whole answer.
"""
import json
from pathlib import Path

import torch
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoModelForCausalLM

ROOT = Path(__file__).parent.parent
# Layers that get LoRA (the same as in SFT and DPO)
TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


class ScalarModel(torch.nn.Module):
    def __init__(self, backbone, hidden_size):
        super().__init__()
        self.backbone = backbone                         # transformer layers (without lm_head)
        self.head = torch.nn.Linear(hidden_size, 1)      # 896 numbers -> 1 number

    def forward(self, input_ids, attention_mask):
        hidden = self.backbone(input_ids=input_ids, attention_mask=attention_mask,
                               use_cache=False).last_hidden_state   # the cache is only needed for generation
        return self.head(hidden.float()).squeeze(-1)     # [batch, length]: one number per token


def backbone_of(base):
    """Load the base model and keep only the transformer part (lm_head is not needed)."""
    causal = AutoModelForCausalLM.from_pretrained(ROOT / base, dtype=torch.float32)
    return causal.model, causal.config.hidden_size


def no_dropout(model):
    """Turn dropout off: otherwise the same answer gets a different score every time."""
    for module in model.modules():
        if isinstance(module, torch.nn.Dropout):
            module.p = 0.0


def build(base, rank, device):
    """New reward model: base + new LoRA + random head. Training starts from here."""
    backbone, hidden_size = backbone_of(base)
    backbone.gradient_checkpointing_enable()     # saves memory
    backbone.enable_input_require_grads()
    backbone = get_peft_model(backbone, LoraConfig(r=rank, lora_alpha=2 * rank, lora_dropout=0.0,
                                                   target_modules=TARGETS))
    model = ScalarModel(backbone, hidden_size).to(device)
    torch.nn.init.normal_(model.head.weight, std=1 / (hidden_size + 1) ** 0.5)   # small scores at the start
    torch.nn.init.zeros_(model.head.bias)
    no_dropout(model)
    return model


def save(model, folder, meta):
    """LoRA adapter + head + meta (base name, score mean, etc.)."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    model.backbone.save_pretrained(folder)
    torch.save(model.head.state_dict(), folder / "head.pt")
    (folder / "meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")


def load(folder, device, trainable=False):
    """A saved model. trainable=False: for scoring only (the reward model in PPO)."""
    folder = Path(folder)
    meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
    backbone, hidden_size = backbone_of(meta["base"])
    backbone = PeftModel.from_pretrained(backbone, folder, is_trainable=trainable)
    if not trainable:
        backbone = backbone.merge_and_unload()   # merge LoRA into the base weights: faster
    model = ScalarModel(backbone, hidden_size).to(device)
    model.head.load_state_dict(torch.load(folder / "head.pt", map_location=device, weights_only=True))
    model.head.requires_grad_(trainable)
    no_dropout(model)
    return model.train(trainable), meta


def pad_batch(sequences, pad_id, device):
    """Bring token lists of different lengths to one length (right-padded with pad_id).
    attention_mask: 1 = real token, 0 = padding (the model ignores it)."""
    width = max(len(s) for s in sequences)
    input_ids = torch.tensor([s + [pad_id] * (width - len(s)) for s in sequences], device=device)
    attention_mask = torch.tensor([[1] * len(s) + [0] * (width - len(s)) for s in sequences], device=device)
    return input_ids, attention_mask


def last_scores(model, sequences, pad_id, device):
    """The number at each text's LAST real token = the score of that answer."""
    input_ids, attention_mask = pad_batch(sequences, pad_id, device)
    token_scores = model(input_ids, attention_mask)        # [batch, length]
    last = attention_mask.sum(-1) - 1                       # position of the last real token in each row
    return token_scores[torch.arange(len(sequences), device=device), last]
