#!/usr/bin/env python3
"""Overfit 10 chat examples from random init to verify label shifting is correct.

This script:
1. Creates a tiny ScratchGPT model from random init
2. Uses the 10 shortest chat examples from the training data
3. Trains for enough steps to memorize them
4. Generates answers and prints raw outputs

Usage:
    colab run scripts/test_overfit.py
    # or locally with GPU:
    python scripts/test_overfit.py --out /tmp/overfit_10_examples
"""
import argparse
import json
import math
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from chat_masking import encode_chat_assistant_only


class ScratchGPT(nn.Module):
    def __init__(self, vocab_size: int, d: int, layers: int, heads: int, seq: int):
        super().__init__()
        self.seq = seq
        self.tok = nn.Embedding(vocab_size, d)
        self.pos = nn.Embedding(seq, d)
        self.blocks = nn.ModuleList(
            [
                nn.TransformerEncoderLayer(d, heads, d * 4, dropout=0.0, batch_first=True, norm_first=True, activation="gelu")
                for _ in range(layers)
            ]
        )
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


def generate(model, tok, prompt_ids, max_new_tokens=100, temperature=0.8, top_p=0.9):
    model.eval()
    generated = prompt_ids.clone()
    with torch.no_grad():
        for _ in range(max_new_tokens):
            if generated.size(1) >= model.seq:
                inp = generated[:, -model.seq :]
            else:
                inp = generated
            logits = model(inp)[:, -1] / temperature
            probs = F.softmax(logits, dim=-1)
            # Top-p filtering
            sorted_probs, sorted_idx = torch.sort(probs, descending=True)
            cumsum = torch.cumsum(sorted_probs, dim=-1)
            cutoff_mask = cumsum > top_p
            sorted_probs[cutoff_mask] = 0
            probs = torch.zeros_like(probs).scatter_(1, sorted_idx, sorted_probs)
            next_token = torch.multinomial(probs, 1)
            generated = torch.cat([generated, next_token], dim=1)
            if next_token.item() == tok.token_to_id("<|end|>"):
                break
    return generated


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=ROOT / "data" / "train_full.jsonl")
    parser.add_argument("--tokenizer", type=Path, default=ROOT / "tokenizer" / "tokenizer.json")
    parser.add_argument("--out", type=Path, default=ROOT / "checkpoints" / "overfit_10_examples")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=0.01)  # Higher LR for quick overfitting
    parser.add_argument("--seq", type=int, default=512)
    parser.add_argument("--dim", type=int, default=256)
    parser.add_argument("--layers", type=int, default=4)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--lm-prob", type=float, default=0.0, help="Set to 0 as requested for from-scratch test")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[overfit] device={device} seq={args.seq} dim={args.dim} layers={args.layers}", flush=True)

    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(args.tokenizer))
    vocab_size = tok.get_vocab_size()
    print(f"[overfit] tokenizer vocab={vocab_size}")

    # Load data and find 10 shortest examples
    rows = []
    for line in args.data.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if "messages" in row:
            rows.append(row)

    # Sort by token count and take 10 shortest
    encoded_rows = []
    for row in rows[:1000]:  # limit for speed
        try:
            enc = encode_chat_assistant_only(row["messages"], tok)
            encoded_rows.append((len(enc["input_ids"]), row, enc))
        except ValueError:
            continue

    encoded_rows.sort(key=lambda x: x[0])
    top_10 = encoded_rows[:10]

    print(f"[overfit] selected {len(top_10)} examples (shortest by token count)")
    for i, (n, row, enc) in enumerate(top_10):
        role = row["messages"][-1]["role"] if row["messages"] else "?"
        preview = row["messages"][0].get("content", "")[:40]
        print(f"  {i+1}. {n} tokens ({role}): {preview}...")

    if args.dry_run:
        print("[overfit] dry-run only; use --epochs N to train")
        return

    # Encode all 10 examples
    examples = []
    for _, row, enc in top_10:
        examples.append(enc)

    model = ScratchGPT(vocab_size, args.dim, args.layers, args.heads, args.seq).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[overfit] params={n_params:,} ({n_params/1e6:.1f}M) random init")

    print(f"[overfit] expected first loss ~= ln(vocab) = {math.log(vocab_size):.3f}")

    # Training
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    pad_id = tok.token_to_id("[PAD]") or 0
    t0 = torch.cuda.Event(enable_sync=True) if device == "cuda" else None
    t1 = torch.cuda.Event(enable_sync=True) if device == "cuda" else None

    if t0:
        torch.cuda.synchronize()
        t0.record()

    model.train()
    total_steps = 0
    for epoch in range(1, args.epochs + 1):
        for i in range(0, len(examples), args.batch_size):
            batch = examples[i : i + args.batch_size]
            # Collate with shift
            maxlen = max(len(x["input_ids"]) for x in batch)
            inputs, labels = [], []
            for x in batch:
                ids, lab = x["input_ids"], x["labels"]
                pad = maxlen - len(ids)
                inputs.append(ids + [pad_id] * pad)
                labels.append(lab[1:] + [-100] * (pad + 1))  # SHIFT HERE

            batch_dict = {
                "input_ids": torch.tensor(inputs, dtype=torch.long, device=device),
                "labels": torch.tensor(labels, dtype=torch.long, device=device),
            }

            logits = model(batch_dict["input_ids"])
            loss = F.cross_entropy(
                logitsreshape(-1, vocab_size), batch_dict["labels"].reshape(-1), ignore_index=-100
            )

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total_steps += 1

            if total_steps % 100 == 0 or (epoch == 1 and i == 0):
                print(f"  step {total_steps} epoch {epoch} loss {float(loss):.4f}", flush=True)

        if epoch % 10 == 0 or args.epochs <= 10:
            val_loss = 0.0
            for ex in examples:
                ids = torch.tensor([ex["input_ids"]], dtype=torch.long, device=device)
                lab = torch.tensor([ex["labels"][1:] + [-100]], dtype=torch.long, device=device)
                with torch.no_grad():
                    loss = F.cross_entropy(
                        model(ids)[:, :-1].reshape(-1, vocab_size), lab[:, :-1].reshape(-1),
                        ignore_index=-100
                    )
                val_loss += float(loss)
            print(f"[overfit] epoch {epoch}, train loss {float(loss):.4f}, avg val loss {val_loss/len(examples):.4f}", flush=True)

    if t1:
        t1.record()
        torch.cuda.synchronize()
        elapsed = t1.elapsed_time(t0) / 1000
        print(f"[overfit] training time = {elapsed:.1f}s", flush=True)

    # Save model
    args.out.mkdir(parents=True, exist_ok=True)
    torch.save({
        "model": model.state_dict(),
        "config": {"vocab_size": vocab_size, "dim": args.dim, "layers": args.layers,
                   "heads": args.heads, "seq": args.seq, "n_params": n_params},
        "training": {"epochs": args.epochs, "steps": total_steps},
        "note": "Overfit test on 10 shortest chat examples; labels shifted for next-token prediction"
    }, args.out / "overfit_model.pt")

    # Generate answers
    print("\n" + "=" * 60)
    print("GENERATED ANSWERS (overfit model):")
    print("=" * 60)

    model.eval()
    for idx, (_, row, enc) in enumerate(top_10):
        prompt = row["messages"][-1]["content"][:50]
        user_msg = row["messages"][0].get("content", "")[:40]
        assistant_msg = row["messages"][-1].get("content", "")[:40] if row["messages"][-1]["role"] == "assistant" else ""

        # Generate continuation
        input_ids = torch.tensor([enc["input_ids"]], dtype=torch.long, device=device)
        with torch.no_grad():
            generated = generate(model, tok, input_ids, max_new_tokens=40, temperature=0.5)

        gen_text = tok.decode(generated[0].tolist(), skip_special_tokens=False)
        # Remove the prompt prefix
        gen_content = gen_text.replace("<|assistant|>", "").replace("<|end|>", "").strip()

        print(f"\n--- Example {idx + 1} ---")
        print(f"User: {user_msg}...")
        if assistant_msg:
            print(f"Reference assistant: {assistant_msg[:60]}...")
        print(f"Generated continuation: {gen_content[:120]}")

    print("\n" + "=" * 60)
    print("OVERFIT TEST COMPLETE")
    print("=" * 60)


if __name__ == "__main__":
    main()