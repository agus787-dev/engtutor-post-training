"""Minimal local text-completion UI for a base causal LM (default: ../Qwen2.5-0.5B).

The model just continues whatever text you give it (next-token prediction),
no chat template is applied.

Run:  python3 chat_ui/completion.py            -> open http://127.0.0.1:7860
      python3 chat_ui/completion.py --model /path/to/other/model --port 8000

No extra dependencies beyond torch + transformers.
"""
import argparse
import json
import os
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, TextIteratorStreamer

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_MODEL = os.path.join(HERE, "..", "Qwen2.5-0.5B")

parser = argparse.ArgumentParser()
parser.add_argument("--model", default=DEFAULT_MODEL)
parser.add_argument("--port", type=int, default=7860)
args = parser.parse_args()

device = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
dtype = torch.float16 if device != "cpu" else torch.float32
print(f"Loading {os.path.abspath(args.model)} on {device} ...")
tok = AutoTokenizer.from_pretrained(args.model)
model = AutoModelForCausalLM.from_pretrained(args.model, dtype=dtype).to(device).eval()
MODEL_NAME = os.path.basename(os.path.abspath(args.model))
gen_lock = threading.Lock()


def generate_stream(req):
    """Stream the model's continuation of req['prompt']."""
    inputs = tok(req["prompt"], return_tensors="pt").to(device)
    streamer = TextIteratorStreamer(tok, skip_prompt=True, skip_special_tokens=True)
    temperature = float(req.get("temperature", 0.7))
    kwargs = dict(
        **inputs,
        streamer=streamer,
        max_new_tokens=int(req.get("max_new_tokens", 128)),
        do_sample=temperature > 0,
        repetition_penalty=float(req.get("repetition_penalty", 1.1)),
        pad_token_id=tok.eos_token_id,
    )
    if temperature > 0:
        kwargs.update(temperature=temperature, top_p=float(req.get("top_p", 0.9)))

    def run():
        try:
            model.generate(**kwargs)
        except Exception as e:  # make sure the streamer ends instead of hanging
            print("generation error:", repr(e))
            streamer.end()

    t = threading.Thread(target=run)
    t.start()
    for piece in streamer:
        yield piece
    t.join()


@torch.no_grad()
def next_tokens(prompt, k=10):
    """Top-k candidates for the single next token after `prompt`."""
    ids = tok(prompt, return_tensors="pt").to(device)
    logits = model(**ids).logits[0, -1].float()
    probs = torch.softmax(logits, dim=-1)
    top = torch.topk(probs, k)
    return [
        {"token": tok.decode([i]), "prob": round(p, 4)}
        for p, i in zip(top.values.tolist(), top.indices.tolist())
    ]


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_GET(self):
        if self.path != "/":
            return self.send_error(404)
        with open(os.path.join(HERE, "completion.html"), "rb") as f:
            body = f.read().replace(b"{{MODEL_NAME}}", MODEL_NAME.encode())
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if not req.get("prompt"):
            return self.send_error(400, "empty prompt")
        if self.path == "/next_tokens":
            with gen_lock:
                body = json.dumps(next_tokens(req["prompt"], int(req.get("k", 10)))).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        elif self.path == "/generate":
            self.send_response(200)
            self.send_header("Content-Type", "text/plain; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            with gen_lock:
                try:
                    for chunk in generate_stream(req):
                        if chunk:
                            self.wfile.write(chunk.encode())
                            self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError):
                    pass
        else:
            self.send_error(404)


print(f"Ready: http://127.0.0.1:{args.port}")
ThreadingHTTPServer(("127.0.0.1", args.port), Handler).serve_forever()
