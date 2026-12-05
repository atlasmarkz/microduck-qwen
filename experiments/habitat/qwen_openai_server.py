"""OpenAI-compatible chat-completions endpoint serving the frozen Qwen3-VL-4B (4-bit, as in every MicroDuck experiment),
so codebases that call GPT-4o through the OpenAI client (Co-NavGPT2) use Qwen instead (OPENAI_BASE_URL).

    python experiments/habitat/qwen_openai_server.py --port 8000      # runtime Python, repository root on sys.path

Accepts system/user/assistant messages whose content is a string or a list of {"type": "text"} and
{"type": "image_url", "image_url": {"url": "data:image/...;base64,..."}} parts. Decoding is greedy (deterministic);
the request's temperature is recorded but not used. Every request is appended to --log (JSON lines, no images).
"""

import argparse
import base64
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
from pathlib import Path
import sys
import threading
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def to_qwen(messages):
    """OpenAI messages -> (Qwen chat messages, PIL images in order)."""
    from PIL import Image

    out, images = [], []
    for m in messages:
        content = m["content"]
        parts = [{"type": "text", "text": content}] if isinstance(content, str) else content
        qparts = []
        for part in parts:
            if part.get("type") == "text":
                qparts.append({"type": "text", "text": part["text"]})
            elif part.get("type") == "image_url":
                url = part["image_url"]["url"]
                data = base64.b64decode(url.split(",", 1)[1])
                images.append(Image.open(io.BytesIO(data)).convert("RGB"))
                qparts.append({"type": "image"})
        out.append({"role": m["role"], "content": qparts})
    return out, images


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--log", type=Path, default=Path("/content/qwen-server.jsonl"))
    parser.add_argument("--max-input-tokens", type=int, default=12000)
    args = parser.parse_args()
    import torch
    from microduck_qwen.vision_torch import MODEL, load_model

    model, processor = load_model()
    lock = threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            messages, images = to_qwen(body["messages"])
            text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            inputs = processor(text=[text], images=images or None, return_tensors="pt")
            inputs.pop("token_type_ids", None)
            n_in = int(inputs["input_ids"].shape[1])
            if n_in > args.max_input_tokens:
                self.send_error(400, f"input of {n_in} tokens exceeds {args.max_input_tokens}")
                return
            started = time.perf_counter()
            with lock, torch.inference_mode():
                output = model.generate(**inputs.to(model.device), max_new_tokens=int(body.get("max_tokens") or 300),
                                        do_sample=False, use_cache=True)
            raw = processor.tokenizer.decode(output[0, n_in:], skip_special_tokens=True)
            latency = time.perf_counter() - started
            with args.log.open("a", encoding="utf-8") as f:
                f.write(json.dumps({"time": time.time(), "images": len(images), "input_tokens": n_in,
                                    "latency_s": round(latency, 3), "requested_temperature": body.get("temperature"),
                                    "output": raw}) + "\n")
            reply = {"id": "qwen-%d" % int(time.time() * 1000), "object": "chat.completion", "created": int(time.time()),
                     "model": MODEL, "choices": [{"index": 0, "finish_reason": "stop",
                                                  "message": {"role": "assistant", "content": raw}}],
                     "usage": {"prompt_tokens": n_in, "completion_tokens": int(output.shape[1] - n_in),
                               "total_tokens": int(output.shape[1])}}
            data = json.dumps(reply).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    print(f"QWEN SERVER READY port {args.port}", flush=True)
    ThreadingHTTPServer(("127.0.0.1", args.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
