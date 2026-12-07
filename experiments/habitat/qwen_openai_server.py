"""OpenAI-compatible chat-completions endpoint serving the frozen Qwen3-VL-4B (4-bit, as in every MicroDuck experiment),
so codebases that call GPT-4o through the OpenAI client (Co-NavGPT2) use Qwen instead (OPENAI_BASE_URL).

    python experiments/habitat/qwen_openai_server.py --port 8000      # runtime Python, repository root on sys.path

Accepts system/user/assistant messages whose content is a string or a list of {"type": "text"} and
{"type": "image_url", "image_url": {"url": "data:image/...;base64,..."}} parts. Decoding is greedy (deterministic);
the request's temperature is recorded but not used. Every request is appended to --log (JSON lines, no images).
JSON mode (response_format json_object, as Co-NavGPT2 requests of GPT-4o): a reply cut off by max_tokens inside its
trailing free text is closed into a valid object (close_json; logged as repaired), so the decision fields Qwen did
generate reach the caller instead of failing to parse.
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


def close_json(raw):
    """JSON mode (response_format json_object): a reply cut off by max_tokens is closed (open string, then open
    objects) when that makes it a valid JSON object and the cut fell in free text, not in a "robot_i" value;
    otherwise it is returned unchanged. Returns (text, repaired)."""
    try:
        if isinstance(json.loads(raw), dict):
            return raw, False
    except ValueError:
        pass
    text, depth, in_str, esc = raw.rstrip(), 0, False, False
    for ch in text:
        if in_str:
            esc = (ch == "\\") and not esc
            if ch == '"' and not esc:
                in_str = False
        elif ch == '"':
            in_str, esc = True, False
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
    if in_str:
        text = (text[:-1] if esc else text) + '"'
    text = text.rstrip().rstrip(",")
    text += "}" * max(depth, 0)
    try:
        obj = json.loads(text)
    except ValueError:
        return raw, False
    # only free text may be cut: a truncated decision value ("robot_i": "fron...) is not passed on as complete
    if not isinstance(obj, dict) or (in_str and obj and str(list(obj)[-1]).startswith("robot_")):
        return raw, False
    return text, True


STRING_SETS = {"[Yes, No]": ["Yes", "No"], "[A, B, C, D]": ["A", "B", "C", "D"],
               "[a, b, c, d]": [chr(ord("a") + i) for i in range(26)]}


def string_scores(tokenizer, logits, asked):
    """MCoCoNav's answer scores: softmax of the first generated token's logits, restricted to the requested strings'
    tokens and renormalised. As in its GLM server, the space-prefixed tokens (" Yes", " A", " a") are used when the
    plain ones carry no probability at all. Greedy decoding, so the logits are unprocessed (the GLM server sampled
    at temperature 0.8, top-p 0.8, which zeroes most tokens and is why it needed that fallback)."""
    import torch

    strings = STRING_SETS[asked]
    probs = torch.softmax(logits.float(), dim=-1)

    def pick(texts):
        return probs[[tokenizer.encode(t, add_special_tokens=False)[0] for t in texts]]

    p = pick(strings)
    if float(p.sum()) == 0.0:
        p = pick([" " + s for s in strings])
    if float(p.sum()) == 0.0:
        return [1.0 / len(strings)] * len(strings)   # the GLM server drew random scores here; uniform is deterministic
    return (p / p.sum()).tolist()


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

        def do_GET(self):  # health check for the launch scripts (a probe must never start a second server)
            if self.path != "/health":
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header("Content-Length", "2")
            self.end_headers()
            self.wfile.write(b"ok")

        def reply_json(self, obj):
            data = json.dumps(obj).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def score(self, body):
            """POST /v1/score {"messages": [...], "choices": ["Yes", "No"]}: probabilities of the answer's first token
            over the closed set of choices, from one forward pass (no generation). Each choice must start with a
            distinct token. Used by CoVer-Nav as a calibrated sensor (yes/no verification, frontier labels)."""
            messages, images = to_qwen(body["messages"])
            choices = [str(c) for c in body["choices"]]
            ids = [processor.tokenizer.encode(c, add_special_tokens=False)[0] for c in choices]
            if len(set(ids)) != len(ids):
                self.send_error(400, "choices must start with distinct tokens")
                return
            text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            inputs = processor(text=[text], images=images or None, return_tensors="pt")
            inputs.pop("token_type_ids", None)
            started = time.perf_counter()
            with lock, torch.inference_mode():
                logits = model(**inputs.to(model.device)).logits[0, -1].float()
            logp = torch.log_softmax(logits, dim=-1)
            chosen = logp[ids]
            probs = torch.softmax(chosen, dim=-1).tolist()
            latency = time.perf_counter() - started
            with args.log.open("a", encoding="utf-8") as f:
                f.write(json.dumps({"time": time.time(), "endpoint": "score", "images": len(images),
                                    "input_tokens": int(inputs["input_ids"].shape[1]), "latency_s": round(latency, 3),
                                    "choices": choices, "probs": [round(p, 5) for p in probs],
                                    "mass": round(float(chosen.exp().sum()), 5)}) + "\n")
            self.reply_json({"choices": choices, "probs": probs, "mass": float(chosen.exp().sum())})

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            if self.path.rstrip("/").endswith("/score"):
                self.score(body)
                return
            messages, images = to_qwen(body["messages"])
            text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            inputs = processor(text=[text], images=images or None, return_tensors="pt")
            inputs.pop("token_type_ids", None)
            n_in = int(inputs["input_ids"].shape[1])
            if n_in > args.max_input_tokens:
                self.send_error(400, f"input of {n_in} tokens exceeds {args.max_input_tokens}")
                return
            max_new = int(body.get("max_tokens") or 300)
            # MCoCoNav's GLM-4V server protocol: the last message may carry "return_string_probabilities" ("[Yes, No]",
            # "[A, B, C, D]" or "[a, b, c, d]", the last meaning all 26 letters); the reply's message then has "scores",
            # the first generated token's probabilities over those strings, renormalised (string_scores)
            asked = body["messages"][-1].get("return_string_probabilities")
            started = time.perf_counter()
            with lock, torch.inference_mode():
                output = model.generate(**inputs.to(model.device), max_new_tokens=max_new,
                                        do_sample=False, use_cache=True,
                                        output_scores=bool(asked), return_dict_in_generate=True)
            scores = string_scores(processor.tokenizer, output.scores[0][0], asked) if asked else None
            output = output.sequences
            raw = processor.tokenizer.decode(output[0, n_in:], skip_special_tokens=True)
            latency = time.perf_counter() - started
            n_out = int(output.shape[1] - n_in)
            content, repaired = raw, False
            json_mode = (body.get("response_format") or {}).get("type") == "json_object"
            if json_mode:
                content, repaired = close_json(raw)
            with args.log.open("a", encoding="utf-8") as f:
                f.write(json.dumps({"time": time.time(), "images": len(images), "input_tokens": n_in,
                                    "output_tokens": n_out, "max_tokens": max_new, "latency_s": round(latency, 3),
                                    "requested_temperature": body.get("temperature"),
                                    "json_mode": json_mode, "string_probabilities": asked,
                                    "scores": scores and [round(s, 5) for s in scores],
                                    "repaired": repaired, "output": raw}) + "\n")
            message = {"role": "assistant", "content": content}
            if asked is not None or "return_string_probabilities" in body["messages"][-1]:
                message["scores"] = scores if scores is not None else [0, 0]   # as the GLM server without a request
            reply = {"id": "qwen-%d" % int(time.time() * 1000), "object": "chat.completion", "created": int(time.time()),
                     "model": MODEL, "choices": [{"index": 0, "finish_reason": "length" if n_out >= max_new else "stop",
                                                  "message": message}],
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
