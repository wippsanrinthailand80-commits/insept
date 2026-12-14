"""KV-cache inference for ScratchGPT checkpoints trained in this project.

Loads checkpoints saved by scripts/train_from_scratch_gpu_large.py (or the
salvaged checkpoint). Replaces full-prefix recomputation with per-layer K/V
caches. Caches K/V *projections*; QKV projection for new tokens + attention +
MLP still run, just not recomputed for old tokens.

No pretrained/fine-tuning/LoRA. Same weights, same learned absolute positions.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class KVBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.norm1 = nn.LayerNorm(d_model)
        self.self_attn = nn.MultiheadAttention(d_model, n_heads, dropout=0.0, batch_first=True)
        self.norm2 = nn.LayerNorm(d_model)
        self.linear1 = nn.Linear(d_model, d_model * 4)
        self.linear2 = nn.Linear(d_model * 4, d_model)

    def _shape(self, x: torch.Tensor) -> torch.Tensor:
        b, t, _ = x.shape
        return x.reshape(b, t, self.n_heads, self.head_dim).transpose(1, 2)  # B,H,T,Dh

    def _project(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        b, t, _ = x.shape
        qkv = F.linear(x, self.self_attn.in_proj_weight, self.self_attn.in_proj_bias)
        q, k, v = qkv.chunk(3, dim=-1)
        return self._shape(q), self._shape(k), self._shape(v)

    def _merge_attn(self, attn: torch.Tensor) -> torch.Tensor:
        b, h, t, dh = attn.shape
        attn = attn.transpose(1, 2).reshape(b, t, h * dh)
        return F.linear(attn, self.self_attn.out_proj.weight, self.self_attn.out_proj.bias)

    def forward_full(self, x: torch.Tensor) -> torch.Tensor:
        t = x.size(1)
        residual = x
        h = self.norm1(x)
        q, k, v = self._project(h)
        mask = torch.triu(torch.ones(t, t, dtype=torch.bool, device=x.device), 1)
        attn = F.scaled_dot_product_attention(q, k, v, attn_mask=~mask)
        x = residual + self._merge_attn(attn)
        x = x + self.linear2(F.gelu(self.linear1(self.norm2(x))))
        return x

    def prefill(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Returns output + K/V caches for all currently processed tokens."""
        t = x.size(1)
        residual = x
        h = self.norm1(x)
        q, k, v = self._project(h)
        mask = torch.triu(torch.ones(t, t, dtype=torch.bool, device=x.device), 1)
        attn = F.scaled_dot_product_attention(q, k, v, attn_mask=~mask)
        x = residual + self._merge_attn(attn)
        x = x + self.linear2(F.gelu(self.linear1(self.norm2(x))))
        return x, k, v

    def step(self, x: torch.Tensor, k_cache: torch.Tensor, v_cache: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """x: B,1,D; caches: B,H,past,Dh. Returns out + new full caches."""
        residual = x
        h = self.norm1(x)
        q, k_new, v_new = self._project(h)
        k_full = torch.cat([k_cache, k_new], dim=2)
        v_full = torch.cat([v_cache, v_new], dim=2)
        attn = F.scaled_dot_product_attention(q, k_full, v_full)  # query at last pos sees all past + self
        x = residual + self._merge_attn(attn)
        x = x + self.linear2(F.gelu(self.linear1(self.norm2(x))))
        return x, k_full, v_full


class ScratchGPTKV(nn.Module):
    def __init__(self, vocab_size: int, d_model: int, layers: int, heads: int, seq: int):
        super().__init__()
        self.seq = seq
        self.tok = nn.Embedding(vocab_size, d_model)
        self.pos = nn.Embedding(seq, d_model)
        self.blocks = nn.ModuleList([KVBlock(d_model, heads) for _ in range(layers)])
        self.ln = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size, bias=False)

    def forward_full(self, x: torch.Tensor) -> torch.Tensor:
        t = torch.arange(x.size(1), device=x.device)
        h = self.tok(x) + self.pos(t)
        for block in self.blocks:
            h = block.forward_full(h)
        return self.head(self.ln(h))

    def prefill(self, tokens: torch.Tensor) -> tuple[torch.Tensor, list[tuple[torch.Tensor, torch.Tensor]]]:
        t = torch.arange(tokens.size(1), device=tokens.device)
        h = self.tok(tokens) + self.pos(t)
        caches: list[tuple[torch.Tensor, torch.Tensor]] = []
        for block in self.blocks:
            h, k, v = block.prefill(h)
            caches.append((k, v))
        logits = self.head(self.ln(h))
        return logits, caches

    def step(self, token: torch.Tensor, caches: list[tuple[torch.Tensor, torch.Tensor]], pos_id: int) -> tuple[torch.Tensor, list[tuple[torch.Tensor, torch.Tensor]]]:
        if token.ndim == 1:
            token = token.unsqueeze(1)
        p = torch.tensor([pos_id], device=token.device)
        h = self.tok(token) + self.pos(p).unsqueeze(1)
        new_caches: list[tuple[torch.Tensor, torch.Tensor]] = []
        for block, (k_cache, v_cache) in zip(self.blocks, caches):
            h, k_full, v_full = block.step(h, k_cache, v_cache)
            new_caches.append((k_full, v_full))
        logits = self.head(self.ln(h))
        return logits, new_caches

    def kv_bytes(self, caches: list[tuple[torch.Tensor, torch.Tensor]], dtype_bytes: int = 2) -> int:
        total = 0
        for k, v in caches:
            total += k.numel() + v.numel()
        return total * dtype_bytes


def _remap_legacy_keys(state: dict) -> dict:
    """Accept both published (attn/ff) and trainer (self_attn/linear) layouts.

    Published V3 checkpoints use `blocks.N.attn.*` + `blocks.N.ff.{0,2}.*`
    (HF GPT-2 style); `ScratchGPTKV` uses `self_attn.*` + `linear1/2.*`.
    The GGUF exporter already accepts both; the loader must too.
    """
    out = {}
    for key, value in state.items():
        new_key = key
        if ".attn." in new_key:
            new_key = new_key.replace(".attn.", ".self_attn.")
        new_key = new_key.replace(".ff.0.", ".linear1.").replace(".ff.2.", ".linear2.")
        out[new_key] = value
    return out


def load_kv_model(checkpoint_path: str, device: str | None = None) -> tuple[ScratchGPTKV, dict]:
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(checkpoint_path, map_location="cpu", weights_only=True, mmap=True)
    cfg = ck["config"]
    model = ScratchGPTKV(
        vocab_size=cfg["vocab_size"],
        d_model=cfg["dim"],
        layers=cfg["layers"],
        heads=cfg["heads"],
        seq=cfg["seq"],
    ).to(device)
    model.load_state_dict(_remap_legacy_keys(ck["model"]), strict=True)
    model.eval()
    return model, cfg
