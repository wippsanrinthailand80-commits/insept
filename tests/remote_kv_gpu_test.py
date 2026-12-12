"""Run remote on Colab T4: KV-cache correctness + speed + memory test."""
import sys
import time

sys.path.insert(0, "/content")

import torch

from scratch_kv_cache import load_kv_model

CK = "/content/scratch_large_model.pt"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
N = 50

model, cfg = load_kv_model(CK, device=DEVICE)
SEQ = cfg["seq"]
print("device", DEVICE, torch.cuda.get_device_name(0) if DEVICE == "cuda" else "", flush=True)
print("loaded", cfg, flush=True)


class RefScratch(torch.nn.Module):
    def __init__(self, cfg):
        super().__init__()
        d = cfg["dim"]
        self.tok = torch.nn.Embedding(cfg["vocab_size"], d)
        self.pos = torch.nn.Embedding(cfg["seq"], d)
        self.blocks = torch.nn.ModuleList([
            torch.nn.TransformerEncoderLayer(
                d, cfg["heads"], d * 4, dropout=0.0, batch_first=True,
                norm_first=True, activation="gelu"
            )
            for _ in range(cfg["layers"])
        ])
        self.ln = torch.nn.LayerNorm(d)
        self.head = torch.nn.Linear(d, cfg["vocab_size"], bias=False)
        self.seq = cfg["seq"]

    def forward(self, x):
        t = torch.arange(x.size(1), device=x.device)
        h = self.tok(x) + self.pos(t)
        mask = torch.triu(torch.ones(x.size(1), x.size(1), dtype=torch.bool, device=x.device), 1)
        for b in self.blocks:
            h = b(h, src_mask=mask, is_causal=False)
        return self.head(self.ln(h))


ck = torch.load(CK, map_location="cpu", weights_only=True, mmap=True)
ref = RefScratch(cfg).to(DEVICE)
ref.load_state_dict(ck["model"], strict=True)
ref.eval()


def sync():
    if DEVICE == "cuda":
        torch.cuda.synchronize()


def naive(ids, n):
    out = list(ids)
    start = len(out)
    for _ in range(n):
        x = torch.tensor([out[-SEQ:]], device=DEVICE)
        with torch.no_grad():
            logits = ref(x)[:, -1, :]
        out.append(int(logits.argmax(dim=-1)[0]))
    return out[start:]


def kv(ids, n, return_caches=False):
    if not ids:
        ids = [0]
    prompt = torch.tensor([ids], device=DEVICE)
    with torch.no_grad():
        logits, caches = model.prefill(prompt)
        nxt = int(logits[0, -1].argmax())
        pos = prompt.size(1)
        produced = [nxt]
        for _ in range(n - 1):
            token = torch.tensor([[nxt]], device=DEVICE)
            logits, caches = model.step(token, caches, pos)
            pos += 1
            nxt = int(logits[0, -1].argmax())
            produced.append(nxt)
    return (produced, caches) if return_caches else produced


# Token ids supplied locally by caller, but keep simple standalone Thai/EN samples.
tests = [
    ("thai", [1, 2, 3, 4, 5]),
    ("english", [10, 11, 12]),
    ("emotion", [20, 21, 22, 23]),
    ("qramola", [30, 31, 32, 33, 34, 35]),
]

# Better real tokenization if tokenizer.json is available; otherwise synthetic ids above.
try:
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file("/content/tokenizer.json")
    raw_tests = [
        ("thai", "สวัสดีครับ วันนี้เป็นอย่างไรบ้าง"),
        ("english", "Hello! How are you today?"),
        ("emotion", "[joy] *smiles* I missed you 😊"),
        ("qramola", "k1=1^2(1)|k2=4^3(2)|k3=9^1()"),
        ("thai_teen", "เฟลมากเลยใช่ไหม เจ๋งนะ"),
        ("partner", "ที่รัก ฉันคิดถึงเธอ"),
    ]
    tests = [(name, (tok.encode(text).ids[:32] or [0])) for name, text in raw_tests]
except Exception as e:
    print("tokenizer fallback:", e, flush=True)


print("\n=== token-for-token equivalence + speed + output match ===", flush=True)
for name, ids in tests:
    sync(); t0 = time.time(); a = naive(ids, N); sync(); t1 = time.time(); b = kv(ids, N); sync(); t2 = time.time()
    match = a == b
    print(f"{name:12} len={len(ids):2} match={match} naive={t1-t0:.3f}s kv={t2-t1:.3f}s speedup={(t1-t0)/max(t2-t1,1e-9):.2f}x", flush=True)
    if not match:
        for i, (x, y) in enumerate(zip(a, b)):
            if x != y:
                print(" first diff at", i, x, y, flush=True)
                break

print("\n=== KV memory shape + per-token cost ===", flush=True)
ids = tests[0][1][:32] or [0]
_, caches = kv(ids, N, return_caches=True)
k0, v0 = caches[0]
klen = k0.size(2)
layers = len(caches)
H = k0.size(1)
D = k0.size(3)
total_elems = sum(k.numel() + v.numel() for k, v in caches)
elem_size = k0.element_size()
total_bytes = total_elems * elem_size
per_tok = layers * H * D * 2 * elem_size
print("layers", layers, "K", tuple(k0.shape), "V", tuple(v0.shape), flush=True)
print("dtype", k0.dtype, "element_size", elem_size, flush=True)
print("context_len", klen, "prompt", len(ids[:32]), "generated", N - 1, flush=True)
print("KV_total_bytes_actual", total_bytes, flush=True)
print("KV_total_bytes_formula_per_token*context", per_tok * klen, flush=True)
print("KV_per_token_bytes", per_tok, flush=True)
print("CUDA_memory_allocated", torch.cuda.memory_allocated() if DEVICE == "cuda" else "n/a", flush=True)
print("CUDA_max_memory_allocated", torch.cuda.max_memory_allocated() if DEVICE == "cuda" else "n/a", flush=True)
print("\nProjected KV totals using per-token", per_tok, "bytes:", flush=True)
for C in [256, 4096, 32768, 131072, 1_000_000]:
    print(f"  C={C:,}: {per_tok*C/1e9:.3f} GB  ({per_tok*C/1024**3:.3f} GiB)", flush=True)

# Same speed/memory test in fp16 (T4 native). Correctness was checked in fp32 above.
if DEVICE == "cuda":
    print("\n=== FP16 speed + KV memory check ===", flush=True)
    model.half(); ref.half(); sync()
    ids = tests[0][1][:32] or [0]
    t0 = time.time(); _ = kv(ids, N); sync(); t1 = time.time()
    _, caches16 = kv(ids, N, return_caches=True); sync()
    k16, v16 = caches16[0]; pt16 = layers * k16.size(1) * k16.size(3) * 2 * k16.element_size()
    print("KV FP16 per-token bytes", pt16, flush=True)
    print("KV FP16 total bytes currently held", sum(k.numel() + v.numel() for k, v in caches16) * k16.element_size(), flush=True)
    print("FP16 KV generate time", round(t1 - t0, 3), "s", flush=True)
