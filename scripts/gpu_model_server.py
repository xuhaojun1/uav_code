"""Local-only transformers server; one model process per visible GPU."""

import argparse
import base64
import copy
import io
import threading
import time

import torch
import uvicorn
from fastapi import FastAPI, HTTPException
from PIL import Image
from pydantic import BaseModel, Field
from transformers import (
    AutoModelForCausalLM,
    AutoProcessor,
    AutoTokenizer,
    Qwen2_5_VLForConditionalGeneration,
)

parser = argparse.ArgumentParser()
parser.add_argument("--model", required=True)
parser.add_argument("--kind", choices=["vision", "code"], required=True)
parser.add_argument("--port", type=int, required=True)
args = parser.parse_args()
torch.manual_seed(0)
if args.kind == "vision":
    processor = AutoProcessor.from_pretrained(args.model, max_pixels=384 * 384)
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        args.model, torch_dtype=torch.bfloat16, device_map={"": "cuda:0"}, attn_implementation="sdpa"
    )
else:
    processor = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch.bfloat16, device_map={"": "cuda:0"}, attn_implementation="sdpa"
    )
model.eval()
app, lock = FastAPI(), threading.Lock()


class GenerateRequest(BaseModel):
    messages: list[dict]
    image_b64: str | None = None
    max_new_tokens: int = Field(default=650, ge=1, le=1200)


@app.get("/health")
def health():
    return {
        "ready": True,
        "kind": args.kind,
        "model": args.model,
        "device": torch.cuda.get_device_name(0),
        "memory_allocated": torch.cuda.memory_allocated(),
    }


@app.post("/generate")
def generate(request: GenerateRequest):
    if len(str(request.messages)) > 80000 or (request.image_b64 and len(request.image_b64) > 8000000):
        raise HTTPException(413, "Request budget exceeded")
    start = time.monotonic()
    with lock, torch.inference_mode():
        messages = copy.deepcopy(request.messages)
        if args.kind == "vision":
            image = None
            if request.image_b64:
                image = Image.open(io.BytesIO(base64.b64decode(request.image_b64))).convert("RGB")
                messages[-1]["content"] = [
                    {"type": "image", "image": image},
                    {"type": "text", "text": messages[-1]["content"]},
                ]
            text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            kwargs = {"images": [image]} if image is not None else {}
            inputs = processor(text=[text], return_tensors="pt", **kwargs).to("cuda:0")
        else:
            if request.image_b64:
                raise HTTPException(400, "Code model is text-only")
            text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            inputs = processor(text, return_tensors="pt", truncation=True, max_length=16000).to("cuda:0")
        length = inputs["input_ids"].shape[1]
        generated = model.generate(
            **inputs, max_new_tokens=request.max_new_tokens, do_sample=False, use_cache=True
        )
        answer_ids = generated[:, length:]
        answer = processor.batch_decode(answer_ids, skip_special_tokens=True)[0]
    return {
        "text": answer,
        "usage": {
            "input_tokens": length,
            "output_tokens": answer_ids.shape[1],
            "latency_s": time.monotonic() - start,
        },
    }


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=args.port, log_level="info")
