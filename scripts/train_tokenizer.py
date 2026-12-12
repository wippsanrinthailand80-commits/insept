#!/usr/bin/env python3
"""Train a shared Thai + English byte-level BPE tokenizer with HF tokenizers.

Byte-level BPE is a good fit here because:
  - it can encode ANY Unicode text (Thai included) without an unknown token,
  - it merges frequent Thai subsequences, so common Thai words cost fewer tokens,
  - it shares one vocabulary between Thai and English (balanced code-switching).

Chat/roleplay control tokens are included so you can format conversations
without special-casing them in your data pipeline.
"""
import argparse
import json
from pathlib import Path

from tokenizers import Tokenizer, decoders, models, normalizers, pre_tokenizers, processors, trainers

from emoji_set import EMOJIS

SPECIAL_TOKENS = [
    "[PAD]", "[UNK]", "[BOS]", "[EOS]", "[CLS]", "[SEP]", "[MASK]",
    "<|user|>", "<|assistant|>", "<|system|>", "<|end|>",
    "<|image|>", "<|action|>", "<|poem|>", "<|markdown|>",
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", type=Path, nargs="+",
                    default=[Path("data/seed_corpus.txt"), Path("data/enriched_corpus.txt")])
    ap.add_argument("--out", type=Path, default=Path("tokenizer/tokenizer.json"))
    ap.add_argument("--vocab-size", type=int, default=65536)
    ap.add_argument("--min-frequency", type=int, default=2)
    args = ap.parse_args()

    for c in args.corpus:
        if not c.exists():
            raise SystemExit(f"Corpus not found: {c}. Run build_corpus.py / build_enriched_corpus.py first.")

    tok = Tokenizer(models.BPE(unk_token="[UNK]"))
    tok.normalizer = normalizers.NFC()
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()

    trainer = trainers.BpeTrainer(
        vocab_size=args.vocab_size,
        min_frequency=args.min_frequency,
        show_progress=True,
        special_tokens=SPECIAL_TOKENS,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )
    print(f"Training byte-level BPE on {[str(c) for c in args.corpus]} -> vocab {args.vocab_size} ...")
    tok.train([str(c) for c in args.corpus], trainer)

    # Emojis become exactly 1 token each and are NOT "special", so they survive
    # decoding with skip_special_tokens=True.
    # Strings added with add_tokens() are non-special in this tokenizers version,
    # so they are preserved by skip_special_tokens=True.
    tok.add_tokens(list(EMOJIS))

    bos = tok.token_to_id("[BOS]")
    eos = tok.token_to_id("[EOS]")
    tok.post_processor = processors.TemplateProcessing(
        single="[BOS] $A [EOS]",
        pair="[BOS] $A [EOS] $B:1 [EOS]:1",
        special_tokens=[("[BOS]", bos), ("[EOS]", eos)],
    )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    tok.save(str(args.out))

    meta = {
        "model": "byte-level BPE",
        "vocab_size": tok.get_vocab_size(),
        "languages": ["th", "en"],
        "special_tokens": SPECIAL_TOKENS,
        "corpus": [str(c) for c in args.corpus],
        "emoji_tokens": len(EMOJIS),
        "note": "Tokenizer trained on Thai/English word lists + synthetic compounds, poems, and expressive roleplay lines. Emojis are single non-special added tokens. Retrain on real dialogue data for a production model.",
    }
    args.out.with_name("tokenizer_meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"Saved {args.out} (vocab size {tok.get_vocab_size()})")


if __name__ == "__main__":
    main()
