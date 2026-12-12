"""Runs ON a Colab GPU runtime. LARGER from-scratch GPT. No pretrained weights.

Not fine-tuning. Not LoRA/QLoRA. The whole model trains from random init.
"""
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from tokenizers import Tokenizer

# ---- knobs (override with globals before exec()) ----
TOKENIZER = globals().get("TOKENIZER", "/content/tokenizer.json")
CORPUS = globals().get("CORPUS", "/content/corpus_all.txt")
CONVERSATIONS = globals().get("CONVERSATIONS", "/content/conversations.jsonl")
OUT = globals().get("OUT", "/content/scratch_large_model.pt")
MAX_TOKENS = int(globals().get("MAX_TOKENS", 1_000_000))
D_MODEL = int(globals().get("D_MODEL", 768))
N_LAYERS = int(globals().get("N_LAYERS", 12))
N_HEADS = int(globals().get("N_HEADS", 12))
SEQ = int(globals().get("SEQ", 256))
BATCH = int(globals().get("BATCH", 8))
STEPS = int(globals().get("STEPS", 800))
LR = float(globals().get("LR", 3e-4))
SEED = 42

torch.manual_seed(SEED)
device = "cuda" if torch.cuda.is_available() else "cpu"
print("device:", device, torch.cuda.get_device_name(0) if device == "cuda" else "")

tok = Tokenizer.from_file(TOKENIZER)
vocab_size = tok.get_vocab_size()
print("vocab_size:", vocab_size)

# ---- data ----
ids: list[int] = []

def add_line(line: str) -> None:
    global ids
    ids.extend(tok.encode(line).ids)

if Path(CORPUS).exists():
    with open(CORPUS, encoding="utf-8") as f:
        for line in f:
            add_line(line)
            if len(ids) >= MAX_TOKENS * 0.7:
                break

if Path(CONVERSATIONS).exists():
    import json
    with open(CONVERSATIONS, encoding="utf-8") as f:
        for line in f:
            if len(ids) >= MAX_TOKENS:
                break
            if not line.strip():
                continue
            row = json.loads(line)
            for m in row.get("messages", []):
                add_line(m.get("content", ""))
                if len(ids) >= MAX_TOKENS:
                    break

if not ids:
    raise SystemExit("no training tokens found")

data = torch.tensor(ids[:MAX_TOKENS], dtype=torch.long, device="cpu")
print(f"training tokens: {len(data):,}")


class ScratchGPT(nn.Module):
    def __init__(self, vocab_size, d, layers, heads, seq):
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


model = ScratchGPT(vocab_size, D_MODEL, N_LAYERS, N_HEADS, SEQ).to(device)
n_params = sum(p.numel() for p in model.parameters())
print(f"params: {n_params:,} ({n_params/1e6:.1f}M) random init, FROM SCRATCH (no pretrained/LoRA)")

opt = torch.optim.AdamW(model.parameters(), lr=LR, fused=device == "cuda")
use_amp = device == "cuda"
scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

model.train()
t0 = time.time()
for step in range(1, STEPS + 1):
    starts = torch.randint(0, len(data) - SEQ - 1, (BATCH,))
    x = torch.stack([data[i:i + SEQ] for i in starts]).to(device)
    y = torch.stack([data[i + 1:i + 1 + SEQ] for i in starts]).to(device)
    opt.zero_grad(set_to_none=True)
    with torch.autocast(device_type=device, dtype=torch.float16, enabled=use_amp):
        logits = model(x)
        loss = F.cross_entropy(logits.reshape(-1, vocab_size), y.reshape(-1))
    scaler.scale(loss).backward()
    scaler.step(opt)
    scaler.update()
    if step == 1 or step % 50 == 0:
        print(f"step {step:4d}/{STEPS} loss {loss.item():.4f} ({time.time()-t0:.1f}s)")

torch.save({
    "model": model.state_dict(),
    "config": {"vocab_size": vocab_size, "dim": D_MODEL, "layers": N_LAYERS,
               "heads": N_HEADS, "seq": SEQ},
    "params": n_params, "steps": STEPS, "final_loss": loss.item(),
    "note": "LARGER FROM-SCRATCH GPU model. Real random-init weights, no pretrained, no LoRA.",
}, OUT)
print("saved", OUT)

model.eval()
start = data[:SEQ].unsqueeze(0).to(device)
out = start.clone()
with torch.no_grad():
    for _ in range(60):
        logits = model(out[:, -SEQ:])[:, -1] / 0.8
        p = F.softmax(logits, dim=-1)
        nxt = torch.multinomial(p, 1)
        out = torch.cat([out, nxt], dim=1)
print("\nSample:")
print(tok.decode(out[0].tolist(), skip_special_tokens=False)[:800])
