"""EngTutor chat UI server (local).

Run:  python3 chat_ui/server.py   ->   http://127.0.0.1:8472

Models: the pretrained base model (Qwen2.5-0.5B) and the SFT adapters trained on Kaggle
(chat_ui/adapters/<id>/). Each base model is loaded once; adapters are attached on top of it.
Qwen2.5-0.5B is loaded at start; Qwen2.5-1.5B (~3 GB) only when one of its models is first used,
and only if the folder Qwen2.5-1.5B/ exists.
"""
import threading
from pathlib import Path

import torch
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel
from transformers import (AutoModelForCausalLM, AutoTokenizer, StoppingCriteria,
                          StoppingCriteriaList, TextIteratorStreamer)

HERE = Path(__file__).parent
BASES = {"0.5b": HERE.parent / "Qwen2.5-0.5B", "1.5b": HERE.parent / "Qwen2.5-1.5B"}
ADAPTERS = HERE / "adapters"   # adapters/<id>/adapter_config.json must exist for a trained model

# Models shown in the model picker. "pretrained" = base model without post-training.
# Scores = automatic check on the 70 test questions (results/per_task_scores.md).
MODELS = [
    {"id": "base", "base": "0.5b", "group": "Qwen2.5-0.5B", "label": "Base 0.5B (Pretrained)", "pretrained": True,
     "desc": "Faqat keyingi so‘zni bashorat qiladi · 6/70", "desc_en": "Only predicts the next word · 6/70"},
    {"id": "sft-lora", "base": "0.5b", "group": "Qwen2.5-0.5B", "label": "SFT v1 + LoRA", "pretrained": False,
     "desc": "To‘liq aniqlikdagi base ustida LoRA · 34/70", "desc_en": "LoRA on a full-precision base · 34/70"},
    {"id": "sft-qlora", "base": "0.5b", "group": "Qwen2.5-0.5B", "label": "SFT v1 + QLoRA", "pretrained": False,
     "desc": "4-bit base ustida LoRA · 32/70", "desc_en": "LoRA trained on a 4-bit base · 32/70"},
    {"id": "base-1.5b", "base": "1.5b", "group": "Qwen2.5-1.5B", "label": "Base 1.5B (Pretrained)", "pretrained": True,
     "desc": "Faqat keyingi so‘zni bashorat qiladi · 16/70", "desc_en": "Only predicts the next word · 16/70"},
    {"id": "sft-lora-1.5b", "base": "1.5b", "group": "Qwen2.5-1.5B", "label": "SFT v2 + LoRA", "pretrained": False,
     "desc": "1.5B, v1 data · 44/70", "desc_en": "1.5B, v1 data · 44/70"},
    {"id": "sft-qlora-1.5b", "base": "1.5b", "group": "Qwen2.5-1.5B", "label": "SFT v2 + QLoRA", "pretrained": False,
     "desc": "1.5B, v1 data, 4-bit base ustida · 40/70", "desc_en": "1.5B, v1 data, 4-bit base · 40/70"},
    {"id": "sft-lora-v3", "base": "1.5b", "group": "Qwen2.5-1.5B, v3 data", "label": "SFT v3 + LoRA (best)",
     "pretrained": False, "desc": "1.5B, yangi data · 46/70", "desc_en": "1.5B, new data · 46/70"},
    {"id": "sft-qlora-v3", "base": "1.5b", "group": "Qwen2.5-1.5B, v3 data", "label": "SFT v3 + QLoRA",
     "pretrained": False, "desc": "1.5B, yangi data, 4-bit base ustida · 44/70", "desc_en": "1.5B, new data, 4-bit base · 44/70"},
    {"id": "sft-lora-v3-dpo", "base": "1.5b", "group": "Qwen2.5-1.5B, v3 data", "label": "SFT v3 + LoRA + DPO",
     "pretrained": False, "desc": "SFT v3 ustida DPO (503 juftlik) · 46/70", "desc_en": "DPO on top of SFT v3 (503 pairs) · 46/70"},
]
BY_ID = {m["id"]: m for m in MODELS}

# Mac GPU (MPS) if available, otherwise NVIDIA GPU, otherwise CPU.
if torch.backends.mps.is_available():
    device, dtype = "mps", torch.float16
elif torch.cuda.is_available():
    device, dtype = "cuda", torch.float16
else:
    device, dtype = "cpu", torch.float32   # float16 does not work well on CPU


class Base:
    """One base model and the adapters attached to it (adapters are loaded on first use)."""

    def __init__(self, path):
        print("Loading model:", path)
        self.model = AutoModelForCausalLM.from_pretrained(path, dtype=dtype).to(device).eval()
        self.peft = None

    def use_adapter(self, model_id):
        """Attach the adapter (loaded once) and make it the active one."""
        from peft import PeftModel
        name = model_id.replace(".", "_")   # peft adapter names cannot contain "." ("sft-lora-1.5b")
        if self.peft is None:
            self.peft = PeftModel.from_pretrained(self.model, ADAPTERS / model_id, adapter_name=name).eval()
        elif name not in self.peft.peft_config:
            self.peft.load_adapter(ADAPTERS / model_id, adapter_name=name)
        self.peft.set_adapter(name)
        return self.peft


tok = AutoTokenizer.from_pretrained(BASES["0.5b"])   # the same tokenizer for 0.5B and 1.5B
tok.pad_token = tok.pad_token or tok.eos_token
bases = {"0.5b": Base(BASES["0.5b"])}   # 1.5B is loaded only when one of its models is used (~3 GB)
print("Ready on", device, "->", "http://127.0.0.1:8472")

gen_lock = threading.Lock()   # one generation at a time (and one model load / adapter switch)


def get_base(key):
    if key not in bases:
        bases[key] = Base(BASES[key])
    return bases[key]


def is_available(model_id):
    m = BY_ID[model_id]
    if not (BASES[m["base"]] / "config.json").exists():   # base model not downloaded yet
        return False
    return m["pretrained"] or (ADAPTERS / model_id / "adapter_config.json").exists()


class StopOnEvent(StoppingCriteria):
    """Stops generation when the browser presses Stop (the event is set)."""

    def __init__(self, event):
        self.event = event

    def __call__(self, input_ids, scores, **kwargs):
        return self.event.is_set()


class Message(BaseModel):
    role: str
    content: str


class GenerateRequest(BaseModel):
    model: str = "base"
    messages: list[Message]
    max_new_tokens: int = 100


app = FastAPI()


@app.get("/")
def index():
    return FileResponse(HERE / "index.html")


@app.get("/api/models")
def models():
    return [{**m, "available": is_available(m["id"])} for m in MODELS]


@app.post("/api/generate")
def generate(req: GenerateRequest):
    if req.model not in BY_ID or not req.messages:
        raise HTTPException(400, "Bad request")
    if not is_available(req.model):
        raise HTTPException(409, "This model is not available: its adapter or base model is missing")
    pretrained = BY_ID[req.model]["pretrained"]

    if pretrained:
        # The base model does not know any chat format: it only continues text.
        # So we send only the last message, as raw text (next-token prediction).
        prompt = req.messages[-1].content
    else:
        # Trained models: the chat format they were trained on, only the last question
        # (they were trained on single question -> single answer examples).
        prompt = tok.apply_chat_template([req.messages[-1].model_dump()], tokenize=False, add_generation_prompt=True)

    streamer = TextIteratorStreamer(tok, skip_prompt=True, skip_special_tokens=True)
    stop = threading.Event()
    kwargs = dict(max_new_tokens=max(1, min(req.max_new_tokens, 400)), do_sample=False,
                  repetition_penalty=1.1, pad_token_id=tok.pad_token_id, eos_token_id=[tok.eos_token_id, tok.convert_tokens_to_ids("<|im_end|>")],
                  streamer=streamer, stopping_criteria=StoppingCriteriaList([StopOnEvent(stop)]))

    def run():
        with gen_lock:
            try:
                b = get_base(BY_ID[req.model]["base"])   # 1.5B is loaded here the first time
                inp = tok(prompt, return_tensors="pt").to(device)
                with torch.no_grad():
                    if not pretrained:
                        b.use_adapter(req.model).generate(**inp, **kwargs)
                    elif b.peft is not None:
                        with b.peft.disable_adapter():   # base model = adapters switched off
                            b.peft.generate(**inp, **kwargs)
                    else:
                        b.model.generate(**inp, **kwargs)
            except Exception as e:
                print("Generation error:", repr(e))
                streamer.end()   # so the browser does not wait forever

    threading.Thread(target=run, daemon=True).start()

    def stream():
        try:
            yield from streamer
        finally:
            stop.set()   # browser pressed Stop or closed -> stop generating too

    return StreamingResponse(stream(), media_type="text/plain; charset=utf-8")


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8472)
