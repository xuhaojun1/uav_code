import argparse
import json
import os
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("--root", required=True)
parser.add_argument("--endpoint", default="https://hf-mirror.com")
parser.add_argument("--source", choices=["huggingface", "modelscope"], default="huggingface")
args = parser.parse_args()
root = Path(args.root).resolve()
os.environ["HF_ENDPOINT"] = args.endpoint
os.environ["HF_HOME"] = str(root / "runtime/cache/huggingface")
os.environ["HF_HUB_DISABLE_XET"] = "1"
models = {"vision": "Qwen/Qwen2.5-VL-7B-Instruct", "code": "Qwen/Qwen2.5-Coder-7B-Instruct"}
manifest = {}
for kind, name in models.items():
    target = root / "models" / kind
    print(json.dumps({"downloading": name, "directory": str(target)}), flush=True)
    patterns = ["*.json", "*.safetensors", "*.txt", "*.model", "*.tiktoken", "LICENSE*", "README.md"]
    if args.source == "modelscope":
        from modelscope.hub.snapshot_download import snapshot_download

        path = snapshot_download(name, local_dir=str(target), allow_file_pattern=patterns, max_workers=4)
    else:
        from huggingface_hub import snapshot_download

        path = snapshot_download(name, local_dir=target, allow_patterns=patterns, max_workers=4)
    manifest[kind] = {
        "repo": name,
        "path": path,
        "source": args.source,
        "endpoint": args.endpoint if args.source == "huggingface" else "https://www.modelscope.cn",
    }
    (root / "runtime/model_manifest.json").write_text(json.dumps(manifest, indent=2))
print(json.dumps(manifest), flush=True)
