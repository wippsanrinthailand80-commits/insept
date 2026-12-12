#!/usr/bin/env python3
"""Generate Qwen2-style model configs sized for our tokenizer.

This creates ARCHITECTURE CONFIGS, not trained weights. Training a 1B-3B model
needs a GPU/cloud and real conversation data; it cannot be done on the
CPU-only device this project was built on.
"""
import argparse
from pathlib import Path

from tokenizers import Tokenizer
from transformers import Qwen2Config

SIZES = {
    "0.5B": dict(hidden_size=896, intermediate_size=4864, num_hidden_layers=24,
                 num_attention_heads=14, num_key_value_heads=2),
    "1B": dict(hidden_size=1536, intermediate_size=8192, num_hidden_layers=28,
               num_attention_heads=12, num_key_value_heads=2),
    "3B": dict(hidden_size=2048, intermediate_size=11008, num_hidden_layers=36,
               num_attention_heads=16, num_key_value_heads=2),
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokenizer", type=Path, default=Path("tokenizer/tokenizer.json"))
    ap.add_argument("--size", choices=list(SIZES), default="1B")
    ap.add_argument("--context", type=int, default=32768)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    tok = Tokenizer.from_file(str(args.tokenizer))
    cfg = Qwen2Config(
        vocab_size=tok.get_vocab_size(),
        max_position_embeddings=args.context,
        bos_token_id=tok.token_to_id("[BOS]"),
        eos_token_id=tok.token_to_id("[EOS]"),
        **SIZES[args.size],
    )
    out = args.out or Path("configs") / f"qwen2_{args.size}_{args.context}"
    out.mkdir(parents=True, exist_ok=True)
    cfg.save_pretrained(str(out))
    print(f"Saved {args.size} config (vocab {cfg.vocab_size:,}, layers {cfg.num_hidden_layers}, "
          f"hidden {cfg.hidden_size}, context {cfg.max_position_embeddings:,}) to {out}")
    print("NOTE: config only. No trained weights. Training needs GPU/cloud + real data.")


if __name__ == "__main__":
    main()
