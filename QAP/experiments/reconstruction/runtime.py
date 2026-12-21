"""Paths, artifact I/O and the frozen model used in the Qwen MLP study."""
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
import sys
sys.path.insert(0, str(ROOT / "src"))
RAW = ROOT / "runs/single_mlp_qap"
BROWN = ROOT / "runs/data/brown.zip"
BROWN_SHA256 = "9b275f9b3b95d7bd66ccfb7cd259f445a13bbe5d1f4107aba09fd3e8364bafa6"
QWEN = dict(key="qwen", id="Qwen/Qwen2.5-1.5B", revision="8faed761d45a263340a0528343f099c05c9a4323")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


@contextmanager
def frozen_qwen():
    import torch
    from huggingface_hub import snapshot_download
    from transformers import AutoModelForCausalLM, AutoTokenizer

    local_cache = ROOT / "runs/data/model-hub"
    snapshot = snapshot_download(QWEN["id"], revision=QWEN["revision"], cache_dir=local_cache, local_files_only=True)
    tokenizer = AutoTokenizer.from_pretrained(snapshot, use_fast=True, local_files_only=True)
    if not tokenizer.is_fast:
        raise ValueError("Brown word alignment requires a fast tokenizer")
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(snapshot, dtype=torch.bfloat16, use_safetensors=True,
                                                attn_implementation="sdpa", local_files_only=True)
    model.to("cuda").eval().requires_grad_(False)
    yield SimpleNamespace(model=model, tokenizer=tokenizer, layers=model.model.layers)
