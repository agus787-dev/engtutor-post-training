"""EngTutor chat UI server (local).

Run:  python3 chat_ui/server.py   ->   http://127.0.0.1:8472

For now only the pretrained base model (Qwen2.5-0.5B). Trained models (LoRA / QLoRA adapters)
will be added to MODELS later.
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

# Models shown in the model picker. "pretrained" = base model without post-training.
MODELS = [
    {"id": "base", "group": "Qwen2.5-0.5B", "label": "Base 0.5B (Pretrained)", "pretrained": True,
     "desc": "Faqat keyingi so‘zni bashorat qiladi", "desc_en": "Only predicts the next word"},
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

gen_lock = threading.Lock()   # one generation at a time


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
    return [{**m, "available": True} for m in MODELS]


@app.post("/api/generate")
def generate(req: GenerateRequest):
    if req.model not in BY_ID or not req.messages:
        raise HTTPException(400, "Bad request")

    # The base model does not know any chat format: it only continues text.
    # So we send only the last message, as raw text (next-token prediction).
    prompt = req.messages[-1].content

    streamer = TextIteratorStreamer(tok, skip_prompt=True, skip_special_tokens=True)
    stop = threading.Event()
    kwargs = dict(max_new_tokens=max(1, min(req.max_new_tokens, 400)), do_sample=False,
                  repetition_penalty=1.1, pad_token_id=tok.pad_token_id, eos_token_id=[tok.eos_token_id],
                  streamer=streamer, stopping_criteria=StoppingCriteriaList([StopOnEvent(stop)]))

    def run():
        with gen_lock:
            try:
                inp = tok(prompt, return_tensors="pt").to(device)
                with torch.no_grad():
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
