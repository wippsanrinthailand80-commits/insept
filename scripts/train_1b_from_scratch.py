"""Train a ~1B-parameter `insept_1b` ScratchGPT from scratch on a T4.

Memory strategy for a 15.6 GB T4:
  - FP16 model weights (~2 GB), FP16 grads (~2 GB)
  - plain SGD, no momentum -> no optimizer state
  - gradient checkpointing
  - batch 1, short sequence

This is a real 1B-param random-init model with real weights, but a SHORT run
on toy/synthetic data -> output is not a usable assistant. Open weights only.
Runs ON the Colab GPU runtime. No pretrained/Qwen/LoRA.
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from tokenizers import Tokenizer

DEFAULT_CORPUS = ["/content/data/seed_corpus.txt", "/content/data/enriched_corpus.txt",
                  "/content/data/conversations.jsonl", "/content/data/conversations_qa.jsonl"]


class Block(nn.Module):
    def __init__(self, d, heads):
        super().__init__()
        self.norm1 = nn.LayerNorm(d); self.attn = nn.MultiheadAttention(d, heads, dropout=0.0, batch_first=True)
        self.norm2 = nn.LayerNorm(d)
        self.ff = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))

    def forward(self, x, mask):
        h = self.norm1(x)
        x = x + self.attn(h, h, h, attn_mask=mask, need_weights=False)[0]
        return x + self.ff(self.norm2(x))


class ScratchGPT1B(nn.Module):
    def __init__(self, vocab, d, layers, heads, seq):
        super().__init__(); self.seq = seq
        self.tok = nn.Embedding(vocab, d); self.pos = nn.Embedding(seq, d)
        self.blocks = nn.ModuleList([Block(d, heads) for _ in range(layers)])
        self.ln = nn.LayerNorm(d); self.head = nn.Linear(d, vocab, bias=False)
        self.checkpointing = True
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
            if self.checkpointing and self.training:
                h = checkpoint(block, h, mask, use_reentrant=False, preserve_rng_state=False)
            else:
                h = block(h, mask)
        return self.head(self.ln(h))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokenizer", default="/content/tokenizer/tokenizer.json")
    ap.add_argument("--corpus", nargs="*", default=DEFAULT_CORPUS)
    ap.add_argument("--out", default="/content/insept_1b/insept_1b.pt")
    ap.add_argument("--dim", type=int, default=1536)
    ap.add_argument("--layers", type=int, default=28)
    ap.add_argument("--heads", type=int, default=12)
    ap.add_argument("--seq", type=int, default=256)
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--max-tokens", type=int, default=200_000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--upload-repo", default=None)
    ap.add_argument("--hf-token", default=None)
    ap.add_argument("--upload-name", default="insept_1b.pt")
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("device", device, torch.cuda.get_device_name(0) if device == "cuda" else "", flush=True)

    tok = Tokenizer.from_file(args.tokenizer)
    vocab = tok.get_vocab_size()
    ids: list[int] = []
    for path in args.corpus:
        p = Path(path)
        if not p.exists():
            continue
        for line in p.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            ids.extend(tok.encode(line, add_special_tokens=False).ids)
            if len(ids) >= args.max_tokens:
                break
        if len(ids) >= args.max_tokens:
            break
    if len(ids) < args.seq + 2:
        raise SystemExit("not enough tokens")
    data = torch.tensor(ids[: args.max_tokens], dtype=torch.long)
    print("training tokens", len(data), flush=True)

    model = ScratchGPT1B(vocab, args.dim, args.layers, args.heads, args.seq).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"params {n_params:,} ({n_params/1e9:.3f}B) random init FROM SCRATCH", flush=True)
    print(f"fp16 weights ~{n_params*2/1e9:.2f} GB", flush=True)

    model.half()
    opt = torch.optim.SGD(model.parameters(), lr=args.lr)  # no momentum -> no optimizer state
    model.train()
    t0 = time.time()
    loss = None
    for step in range(1, args.steps + 1):
        starts = torch.randint(0, len(data) - args.seq - 1, (1,))
        x = torch.stack([data[i:i + args.seq] for i in starts]).to(device)
        y = torch.stack([data[i + 1:i + args.seq + 1] for i in starts]).to(device)
        opt.zero_grad(set_to_none=True)
        logits = model(x)
        loss = F.cross_entropy(logits.reshape(-1, vocab).float(), y.reshape(-1))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step == 1 or step % 5 == 0:
            print(f"step {step}/{args.steps} loss {loss.item():.4f} ({time.time()-t0:.1f}s) "
                  f"cuda_alloc {torch.cuda.memory_allocated()/1e9:.2f} GB", flush=True)

    out = Path(args.out); out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "model": model.state_dict(),
        "config": {"vocab_size": vocab, "dim": args.dim, "layers": args.layers,
                   "heads": args.heads, "seq": args.seq},
        "architecture": "ScratchGPT", "params": n_params, "steps": args.steps,
        "final_loss": float(loss) if loss is not None else None,
        "note": "1B random-init scratch, short run, toy data. Real weights, not a real assistant.",
    }, out)
    print("saved", out, flush=True)

    if args.upload_repo and args.hf_token:
        from huggingface_hub import HfApi
        api = HfApi(token=args.hf_token)
        api.create_repo(args.upload_repo, repo_type="model", exist_ok=True)
        api.upload_file(path_or_fileobj=str(out), path_in_repo=args.upload_name,
                        repo_id=args.upload_repo, repo_type="model")
        print("uploaded", args.upload_name, "to", args.upload_repo, flush=True)


if __name__ == "__main__":
    main()
