"""Runs ON a Colab T4: download insept_1b.pt from HF, convert to GGUF via
llama.cpp GPT2 route, and upload the GGUF back to HF.

No pretrained model. No merge. The source checkpoint is my own scratch model.
"""
import json
import os
import subprocess
import sys
from pathlib import Path

assert Path("/content").exists(), "Run on the Colab runtime"
WORK = Path("/content/gguf_1b"); WORK.mkdir(parents=True, exist_ok=True)
HF_REPO = "Jjanklsmom/insept"
HF_TOKEN = os.environ.get("HF_TOKEN", "")
CKPT = WORK / "insept_1b.pt"
TOK = WORK / "tokenizer.json"
LLAMA = Path("/content/llama.cpp")


def run(cmd, **kw):
    print("+", " ".join(map(str, cmd)), flush=True)
    p = subprocess.run([str(c) for c in cmd], text=True, capture_output=True, **kw)
    if p.returncode:
        print(p.stdout[-3000:]); print(p.stderr[-4000:], file=sys.stderr); raise SystemExit(p.returncode)
    return p


from huggingface_hub import hf_hub_download

if not CKPT.exists():
    print("downloading checkpoint ...", flush=True)
    hf_hub_download(repo_id=HF_REPO, filename="insept_1b.pt", repo_type="model", local_dir=str(WORK), token=HF_TOKEN)
    (WORK / "insept_1b.pt").rename(CKPT) if (WORK / "insept_1b.pt").exists() else None
if not TOK.exists():
    hf_hub_download(repo_id=HF_REPO, filename="tokenizer.json", repo_type="model", local_dir=str(WORK), token=HF_TOKEN)

if not LLAMA.exists():
    run(["git", "clone", "--depth", "1", "https://github.com/ggml-org/llama.cpp.git", str(LLAMA)])

# Install gguf-py only (no compilation needed for conversion).
run([sys.executable, "-m", "pip", "install", "-q", "--no-deps", str(LLAMA / "gguf-py")])
# Make sure transformers/numpy are present.
print(run([sys.executable, "-c", "import transformers, numpy, torch; print('deps ok', transformers.__version__)"]).stdout, flush=True)

sys.path.insert(0, "/content/thai_roleplay/scripts")
from export_any_scratch_to_gguf import convert

out_gguf = WORK / "insept_1b_f16.gguf"
convert(CKPT, TOK, out_gguf, LLAMA, WORK / "hf", outtype="f16", name="insept_1b")
print("converted:", out_gguf, out_gguf.stat().st_size, "bytes", flush=True)

from huggingface_hub import HfApi
api = HfApi(token=HF_TOKEN)
api.upload_file(path_or_fileobj=str(out_gguf), path_in_repo=out_gguf.name, repo_id=HF_REPO, repo_type="model")
print("uploaded", out_gguf.name, "to", HF_REPO, flush=True)
