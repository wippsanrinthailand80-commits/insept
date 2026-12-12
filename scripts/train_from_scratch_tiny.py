#!/usr/bin/env python3
"""Train a TINY language model from REAL random initialization on this CPU.

This produces genuine weights (model.pt) trained from scratch -- but it is a
DEMO, not your roleplay assistant. It has ~1M parameters and ~100k tokens of
training data, so its text will be mostly gibberish. It exists to prove the
from-scratch pipeline works and to make the compute gap concrete.

For a usable assistant, use notebooks/finetune_colab.ipynb instead.
"""
import argparse
import math
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

ROOT = Path(__file__).resolve().parent.parent


class TinyGPT(nn.Module):
    def __init__(self, vocab_size: int, d: int, layers: int, heads: int, seq: int):
        super().__init__()
        self.seq = seq
        self.tok = nn.Embedding(vocab_size, d)
        self.pos = nn.Embedding(seq, d)
        self.blocks = nn.ModuleList([
            nn.TransformerEncoderLayer(d, heads, d * 4, dropout=0.0, batch_first=True,
                                       norm_first=True, activation="gelu")
            for _ in range(layers)
        ])
        self.ln = nn.LayerNorm(d)
        self.head = nn.Linear(d, vocab_size, bias=False)
        self.apply(self._init)

    @staticmethod
    def _init(m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, std=0.02)

    def forward(self, x):
        t = torch.arange(x.size(1), device=x.device)
        h = self.tok(x) + self.pos(t)
        mask = torch.triu(torch.ones(x.size(1), x.size(1), dtype=torch.bool, device=x.device), 1)
        for block in self.blocks:
            h = block(h, src_mask=mask, is_causal=False)
        return self.head(self.ln(h))


def build_small_tokenizer(corpus: Path, out: Path, vocab: int) -> Tokenizer:
    tok = Tokenizer(models.BPE(unk_token="[UNK]"))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab, min_frequency=2,
        special_tokens=["[PAD]", "[UNK]", "[BOS]", "[EOS]"],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )
    tok.train([str(corpus)], trainer)
    tok.save(str(out))
    return tok


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", type=Path, default=ROOT / "data" / "enriched_corpus.txt")
    ap.add_argument("--out", type=Path, default=ROOT / "tiny_model")
    ap.add_argument("--vocab", type=int, default=4096)
    ap.add_argument("--max-tokens", type=int, default=120_000)
    ap.add_argument("--steps", type=int, default=600)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--seq", type=int, default=128)
    ap.add_argument("--dim", type=int, default=128)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    args.out.mkdir(parents=True, exist_ok=True)

    tok_path = args.out / "tokenizer.json"
    if not tok_path.exists():
        print(f"Training a small {args.vocab}-token BPE (separate from the main tokenizer) ...")
        build_small_tokenizer(args.corpus, tok_path, args.vocab)
    tok = Tokenizer.from_file(str(tok_path))
    vocab_size = tok.get_vocab_size()

    print("Encoding corpus subset ...")
    ids: list[int] = []
    with args.corpus.open(encoding="utf-8") as f:
        for line in f:
            ids.extend(tok.encode(line).ids)
            if len(ids) >= args.max_tokens:
                break
    data = torch.tensor(ids[: args.max_tokens], dtype=torch.long)
    print(f"Tokens available: {len(data):,}")

    model = TinyGPT(vocab_size, args.dim, args.layers, args.heads, args.seq)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Tiny model: {n_params:,} parameters (random init, from scratch)")
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
    model.train()
    t0 = time.time()
    for step in range(1, args.steps + 1):
        starts = torch.randint(0, len(data) - args.seq - 1, (args.batch,))
        x = torch.stack([data[i:i + args.seq] for i in starts])
        y = torch.stack([data[i + 1:i + 1 + args.seq] for i in starts])
        logits = model(x)
        loss = F.cross_entropy(logits.reshape(-1, vocab_size), y.reshape(-1))
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step == 1 or step % 50 == 0:
            print(f"step {step:4d}/{args.steps} loss {loss.item():.4f} "
                  f"({time.time()-t0:.1f}s elapsed)")

    ckpt = {
        "model": model.state_dict(),
        "config": {"vocab_size": vocab_size, "dim": args.dim, "layers": args.layers,
                   "heads": args.heads, "seq": args.seq},
        "params": n_params, "steps": args.steps, "final_loss": loss.item(),
        "note": "TINY DEMO trained from scratch on CPU. Not a usable assistant.",
    }
    torch.save(ckpt, args.out / "model.pt")
    print(f"Saved REAL from-scratch weights to {args.out/'model.pt'} "
          f"({(args.out/'model.pt').stat().st_size/1e6:.1f} MB)")

    # Sample a few tokens to show what a 1M-param from-scratch model can do.
    model.eval()
    start = data[: args.seq].unsqueeze(0)
    out = start.clone()
    with torch.no_grad():
        for _ in range(40):
            logits = model(out[:, -args.seq:])[:, -1] / 0.8
            p = F.softmax(logits, dim=-1)
            nxt = torch.multinomial(p, 1)
            out = torch.cat([out, nxt], dim=1)
    print("\nSample generation (expect gibberish — this is a demo):")
    print(tok.decode(out[0].tolist(), skip_special_tokens=False)[:600])


if __name__ == "__main__":
    main()
