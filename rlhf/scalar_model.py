"""Skalyar model: til modeli + bitta son chiqaradigan "bosh" (head).

Oddiy til modeli:   matn -> transformer -> lm_head -> 151 ming so'z ehtimoli (keyingi so'z)
Skalyar model:      matn -> transformer -> head    -> har bir token uchun BITTA son

Reward model'da javobning OXIRGI tokenidagi son olinadi: u butun javobni "o'qib bo'lgan",
shuning uchun shu son butun javobning bahosi (ball) hisoblanadi.
"""
import json
from pathlib import Path

import torch
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoModelForCausalLM

ROOT = Path(__file__).parent.parent
# LoRA qo'yiladigan qatlamlar (SFT va DPO'dagi bilan bir xil)
TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


class ScalarModel(torch.nn.Module):
    def __init__(self, backbone, hidden_size):
        super().__init__()
        self.backbone = backbone                         # transformer qatlamlari (lm_head'siz)
        self.head = torch.nn.Linear(hidden_size, 1)      # 896 ta son -> 1 ta son

    def forward(self, input_ids, attention_mask):
        hidden = self.backbone(input_ids=input_ids, attention_mask=attention_mask,
                               use_cache=False).last_hidden_state   # cache faqat matn yozishda kerak
        return self.head(hidden.float()).squeeze(-1)     # [batch, uzunlik]: har bir token uchun bitta son


def backbone_of(base):
    """Base model'ni yuklab, faqat transformer qismini olamiz (lm_head kerak emas)."""
    causal = AutoModelForCausalLM.from_pretrained(ROOT / base, dtype=torch.float32)
    return causal.model, causal.config.hidden_size


def no_dropout(model):
    """Dropout o'chiriladi: aks holda bir xil javob har safar boshqacha ball oladi."""
    for module in model.modules():
        if isinstance(module, torch.nn.Dropout):
            module.p = 0.0


def build(base, rank, device):
    """Yangi reward model: base + yangi LoRA + tasodifiy head. O'qitish shundan boshlanadi."""
    backbone, hidden_size = backbone_of(base)
    backbone.gradient_checkpointing_enable()     # xotirani tejash
    backbone.enable_input_require_grads()
    backbone = get_peft_model(backbone, LoraConfig(r=rank, lora_alpha=2 * rank, lora_dropout=0.0,
                                                   target_modules=TARGETS))
    model = ScalarModel(backbone, hidden_size).to(device)
    torch.nn.init.normal_(model.head.weight, std=1 / (hidden_size + 1) ** 0.5)   # boshida ballar kichik
    torch.nn.init.zeros_(model.head.bias)
    no_dropout(model)
    return model


def save(model, folder, meta):
    """LoRA adapter + head + meta (base nomi, ball o'rtachasi va h.k.)."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    model.backbone.save_pretrained(folder)
    torch.save(model.head.state_dict(), folder / "head.pt")
    (folder / "meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")


def load(folder, device, trainable=False):
    """Saqlangan model. trainable=False: faqat ball berish uchun (PPO'da reward model)."""
    folder = Path(folder)
    meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
    backbone, hidden_size = backbone_of(meta["base"])
    backbone = PeftModel.from_pretrained(backbone, folder, is_trainable=trainable)
    if not trainable:
        backbone = backbone.merge_and_unload()   # LoRA asosiy og'irliklarga qo'shiladi: tezroq
    model = ScalarModel(backbone, hidden_size).to(device)
    model.head.load_state_dict(torch.load(folder / "head.pt", map_location=device, weights_only=True))
    model.head.requires_grad_(trainable)
    no_dropout(model)
    return model.train(trainable), meta


def pad_batch(sequences, pad_id, device):
    """Uzunligi har xil token ro'yxatlarini bir xil uzunlikka keltiramiz (o'ngdan pad bilan).
    attention_mask: 1 = haqiqiy token, 0 = pad (model unga qaramaydi)."""
    width = max(len(s) for s in sequences)
    input_ids = torch.tensor([s + [pad_id] * (width - len(s)) for s in sequences], device=device)
    attention_mask = torch.tensor([[1] * len(s) + [0] * (width - len(s)) for s in sequences], device=device)
    return input_ids, attention_mask


def last_scores(model, sequences, pad_id, device):
    """Har bir matnning OXIRGI haqiqiy tokenidagi son = shu javobning bali."""
    input_ids, attention_mask = pad_batch(sequences, pad_id, device)
    token_scores = model(input_ids, attention_mask)        # [batch, uzunlik]
    last = attention_mask.sum(-1) - 1                       # har bir qatorda oxirgi haqiqiy token o'rni
    return token_scores[torch.arange(len(sequences), device=device), last]
