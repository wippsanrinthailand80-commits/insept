#!/usr/bin/env python3
"""Convert ANY `ScratchGPT`-compatible checkpoint to GGUF (GPT2 route).

Works for original, Q&A, tiny GPU and other checkpoints with:
  model keys like ScratchGPT (tok/pos/blocks/ln/head) + config
  vocab_size/dim/layers/heads/seq

Reuses scratch_large_model_salvaged.pt tokenizer.json by default (--tokenizer).
No pretrained model. No merge. Output quality is whatever checkpoint learned.
"""
import argparse
import json
import runpy
import sys
from pathlib import Path

import torch
from transformers import GPT2Config, GPT2LMHeadModel, PreTrainedTokenizerFast

ROOT = Path(__file__).resolve().parent.parent


def convert(checkpoint: Path, tokenizer_json: Path, out_gguf: Path, llama_cpp: Path,
            workdir: Path, outtype: str = "f16", name: str | None = None) -> None:
    ck = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)
    cfg = ck["config"]; sd = ck.get("model") or ck.get("state_dict") or ck
    d = int(cfg["dim"]); V = int(cfg["vocab_size"]); L = int(cfg["layers"])
    H = int(cfg["heads"]); seq = int(cfg["seq"])

    hf_dir = workdir / (name or checkpoint.stem); hf_dir.mkdir(parents=True, exist_ok=True)
    model = GPT2LMHeadModel(GPT2Config(
        vocab_size=V, n_embd=d, n_layer=L, n_head=H, n_positions=seq, n_inner=d * 4,
        activation_function="gelu", bos_token_id=1, eos_token_id=2, pad_token_id=0,
        tie_word_embeddings=False,
    ))
    model.transformer.wte.weight.data.copy_(sd["tok.weight"])
    model.transformer.wpe.weight.data.copy_(sd["pos.weight"])
    def get(*names):
        for n in names:
            if n in sd:
                return sd[n]
        raise KeyError(f"none of {names} in checkpoint")

    for i in range(L):
        s = f"blocks.{i}."; h = model.transformer.h[i]
        h.ln_1.weight.data.copy_(get(s + "norm1.weight")); h.ln_1.bias.data.copy_(get(s + "norm1.bias"))
        h.attn.c_attn.weight.data.copy_(get(s + "self_attn.in_proj_weight", s + "attn.in_proj_weight").T)
        h.attn.c_attn.bias.data.copy_(get(s + "self_attn.in_proj_bias", s + "attn.in_proj_bias"))
        h.attn.c_proj.weight.data.copy_(get(s + "self_attn.out_proj.weight", s + "attn.out_proj.weight").T)
        h.attn.c_proj.bias.data.copy_(get(s + "self_attn.out_proj.bias", s + "attn.out_proj.bias"))
        h.ln_2.weight.data.copy_(get(s + "norm2.weight")); h.ln_2.bias.data.copy_(get(s + "norm2.bias"))
        h.mlp.c_fc.weight.data.copy_(get(s + "linear1.weight", s + "ff.0.weight").T)
        h.mlp.c_fc.bias.data.copy_(get(s + "linear1.bias", s + "ff.0.bias"))
        h.mlp.c_proj.weight.data.copy_(get(s + "linear2.weight", s + "ff.2.weight").T)
        h.mlp.c_proj.bias.data.copy_(get(s + "linear2.bias", s + "ff.2.bias"))
    model.transformer.ln_f.weight.data.copy_(sd["ln.weight"]); model.transformer.ln_f.bias.data.copy_(sd["ln.bias"])
    model.lm_head.weight.data.copy_(sd["head.weight"]); model.eval()
    model.save_pretrained(hf_dir, safe_serialization=True)

    hf_cfg_path = hf_dir / "config.json"; hf_cfg = json.loads(hf_cfg_path.read_text()); hf_cfg["n_ctx"] = seq; hf_cfg_path.write_text(json.dumps(hf_cfg, indent=2))
    tok = PreTrainedTokenizerFast(
        tokenizer_file=str(tokenizer_json), unk_token="[UNK]", pad_token="[PAD]", bos_token="[BOS]",
        eos_token="[EOS]", mask_token="[MASK]", cls_token="[CLS]", sep_token="[SEP]",
    )
    tok.save_pretrained(hf_dir)

    sys.path.insert(0, str(llama_cpp)); import conversion.base as base  # type: ignore
    base.TextModel.get_vocab_base_pre = lambda self, tokenizer: "gpt-2"
    sys.argv = ["convert_hf_to_gguf.py", str(hf_dir), "--outfile", str(out_gguf), "--outtype", outtype]
    runpy.run_path(str(llama_cpp / "convert_hf_to_gguf.py"), run_name="__main__")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--tokenizer", type=Path, default=ROOT / "tokenizer" / "tokenizer.json")
    ap.add_argument("--llama-cpp", type=Path, default=Path("/tmp/llama.cpp"))
    ap.add_argument("--workdir", type=Path, default=Path("/tmp/opencode/scratch-any-gguf"))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--outtype", default="f16", choices=["f16", "f32", "q8_0"])
    ap.add_argument("--name", default=None)
    args = ap.parse_args()
    convert(args.checkpoint, args.tokenizer, args.out, args.llama_cpp, args.workdir, args.outtype, args.name)


if __name__ == "__main__":
    main()
