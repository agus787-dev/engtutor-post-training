"""EngTutor chat UI server (local).

Run:  python3 chat_ui/server.py   ->   http://127.0.0.1:8472

Models: the pretrained base model (Qwen2.5-0.5B) and the SFT adapters trained on Kaggle
(chat_ui/adapters/<id>/). The base model is loaded once; adapters are attached on top of it.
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
BASE_PATH = HERE.parent / "Qwen2.5-0.5B"
ADAPTERS = HERE / "adapters"   # adapters/<id>/adapter_config.json must exist for a trained model

# Models shown in the model picker. "pretrained" = base model without post-training.
# Scores = automatic check on the 70 test questions (results/per_task_scores.md).
MODELS = [
    {"id": "base", "group": "Qwen2.5-0.5B", "label": "Base 0.5B (Pretrained)", "pretrained": True,
     "desc": "Faqat keyingi so‘zni bashorat qiladi · 6/70", "desc_en": "Only predicts the next word · 6/70"},
    {"id": "sft-lora", "group": "SFT (trained on Kaggle)", "label": "SFT + LoRA", "pretrained": False,
     "desc": "To‘liq aniqlikdagi base ustida LoRA · 34/70", "desc_en": "LoRA on a full-precision base · 34/70"},
    {"id": "sft-qlora", "group": "SFT (trained on Kaggle)", "label": "SFT + QLoRA", "pretrained": False,
     "desc": "4-bit base ustida LoRA · 32/70", "desc_en": "LoRA trained on a 4-bit base · 32/70"},
]
BY_ID = {m["id"]: m for m in MODELS}

# Mac GPU (MPS) if available, otherwise NVIDIA GPU, otherwise CPU.
if torch.backends.mps.is_available():
    device, dtype = "mps", torch.float16
elif torch.cuda.is_available():
    device, dtype = "cuda", torch.float16
else:
    device, dtype = "cpu", torch.float32   # float16 does not work well on CPU

print("Loading model:", BASE_PATH)
tok = AutoTokenizer.from_pretrained(BASE_PATH)
tok.pad_token = tok.pad_token or tok.eos_token
model = AutoModelForCausalLM.from_pretrained(BASE_PATH, dtype=dtype).to(device).eval()
print("Ready on", device, "->", "http://127.0.0.1:8472")

gen_lock = threading.Lock()   # one generation at a time (and one adapter switch)
peft_model = None             # created when a trained model is used for the first time


def is_available(model_id):
    return BY_ID[model_id]["pretrained"] or (ADAPTERS / model_id / "adapter_config.json").exists()


def use_adapter(model_id):
    """Attach the adapter (loaded once) and make it the active one."""
    global peft_model
    from peft import PeftModel
    if peft_model is None:
        peft_model = PeftModel.from_pretrained(model, ADAPTERS / model_id, adapter_name=model_id).eval()
    elif model_id not in peft_model.peft_config:
        peft_model.load_adapter(ADAPTERS / model_id, adapter_name=model_id)
    peft_model.set_adapter(model_id)
    return peft_model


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
        raise HTTPException(409, "This model is not trained yet")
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
                inp = tok(prompt, return_tensors="pt").to(device)
                with torch.no_grad():
                    if not pretrained:
                        use_adapter(req.model).generate(**inp, **kwargs)
                    elif peft_model is not None:
                        with peft_model.disable_adapter():   # base model = adapters switched off
                            peft_model.generate(**inp, **kwargs)
                    else:
                        model.generate(**inp, **kwargs)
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
