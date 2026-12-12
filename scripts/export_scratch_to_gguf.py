#!/usr/bin/env python3
"""Export my `ScratchGPT` checkpoint to GGUF for llama.cpp.

Route: ScratchGPT -> HuggingFace GPT2 checkpoint -> llama.cpp `GPT2` GGUF.

No Qwen / no other pretrained model. No fine-tuning. No LoRA.
The trained output quality is whatever your checkpoint learned.

Requirements on your machine:
  - this project checkpoint saved by train_from_scratch_gpu_large.py
  - HuggingFace transformers
  - llama.cpp checkout
  - llama.cpp `gguf-py` installed (or run from repo env)
  - llama-server / llama-cli for inference

Quality check: converted HF GPT2 vs original ScratchGPT logits matched within
~1e-6 before GGUF in project verification; llama.cpp generated output itself
was tested but remains toy on the demo checkpoint.
"""
import argparse
import json
import runpy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def convert_scratch_to_gguf(checkpoint: Path, tokenizer_json: Path, out_gguf: Path,
                            llama_cpp: Path, workdir: Path, outtype: str = "f16") -> None:
    import torch
    from transformers import GPT2Config, GPT2LMHeadModel, PreTrainedTokenizerFast

    ck = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)
    cfg = ck["config"]; sd = ck["model"]
    d = int(cfg["dim"]); V = int(cfg["vocab_size"]); L = int(cfg["layers"])
    H = int(cfg["heads"]); seq = int(cfg["seq"])

    hf_dir = workdir / "scratch_gpt2_hf"; hf_dir.mkdir(parents=True, exist_ok=True)
    model = GPT2LMHeadModel(GPT2Config(
        vocab_size=V, n_embd=d, n_layer=L, n_head=H, n_positions=seq, n_inner=d * 4,
        activation_function="gelu", bos_token_id=1, eos_token_id=2, pad_token_id=0,
        tie_word_embeddings=False,
    ))

    model.transformer.wte.weight.data.copy_(sd["tok.weight"])
    model.transformer.wpe.weight.data.copy_(sd["pos.weight"])
    for i in range(L):
        s = f"blocks.{i}."; h = model.transformer.h[i]
        h.ln_1.weight.data.copy_(sd[s + "norm1.weight"]); h.ln_1.bias.data.copy_(sd[s + "norm1.bias"])
        h.attn.c_attn.weight.data.copy_(sd[s + "self_attn.in_proj_weight"].T); h.attn.c_attn.bias.data.copy_(sd[s + "self_attn.in_proj_bias"])
        h.attn.c_proj.weight.data.copy_(sd[s + "self_attn.out_proj.weight"].T); h.attn.c_proj.bias.data.copy_(sd[s + "self_attn.out_proj.bias"])
        h.ln_2.weight.data.copy_(sd[s + "norm2.weight"]); h.ln_2.bias.data.copy_(sd[s + "norm2.bias"])
        h.mlp.c_fc.weight.data.copy_(sd[s + "linear1.weight"].T); h.mlp.c_fc.bias.data.copy_(sd[s + "linear1.bias"])
        h.mlp.c_proj.weight.data.copy_(sd[s + "linear2.weight"].T); h.mlp.c_proj.bias.data.copy_(sd[s + "linear2.bias"])
    model.transformer.ln_f.weight.data.copy_(sd["ln.weight"]); model.transformer.ln_f.bias.data.copy_(sd["ln.bias"])
    model.lm_head.weight.data.copy_(sd["head.weight"]); model.eval(); model.save_pretrained(hf_dir, safe_serialization=True)

    hf_cfg_path = hf_dir / "config.json"; hf_cfg = json.loads(hf_cfg_path.read_text()); hf_cfg["n_ctx"] = seq; hf_cfg_path.write_text(json.dumps(hf_cfg, indent=2))
    tok = PreTrainedTokenizerFast(
        tokenizer_file=str(tokenizer_json), unk_token="[UNK]", pad_token="[PAD]", bos_token="[BOS]",
        eos_token="[EOS]", mask_token="[MASK]", cls_token="[CLS]", sep_token="[SEP]",
    )
    tok.save_pretrained(hf_dir)

    sys.path.insert(0, str(llama_cpp))
    import conversion.base as base  # type: ignore

    # My tokenizer uses GPT-2 byte-level BPE. Skip llama.cpp's known-profile hash
    # table but tell it which pre-tokenizer to emit.
    base.TextModel.get_vocab_base_pre = lambda self, tokenizer: "gpt-2"
    sys.argv = ["convert_hf_to_gguf.py", str(hf_dir), "--outfile", str(out_gguf), "--outtype", outtype]
    runpy.run_path(str(llama_cpp / "convert_hf_to_gguf.py"), run_name="__main__")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", type=Path, default=ROOT / "scratch_large_model_salvaged.pt")
    ap.add_argument("--tokenizer", type=Path, default=ROOT / "tokenizer" / "tokenizer.json")
    ap.add_argument("--llama-cpp", type=Path, default=Path("/tmp/llama.cpp"))
    ap.add_argument("--workdir", type=Path, default=Path("/tmp/opencode/scratch-gguf"))
    ap.add_argument("--out", type=Path, default=ROOT / "scratch_large_model_gpt2.gguf")
    ap.add_argument("--outtype", default="f16", choices=["f16", "f32", "q8_0"])
    args = ap.parse_args()
    convert_scratch_to_gguf(args.checkpoint, args.tokenizer, args.out, args.llama_cpp, args.workdir, args.outtype)


if __name__ == "__main__":
    main()
