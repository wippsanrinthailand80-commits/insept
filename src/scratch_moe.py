"""Separate proper transformer Mixture-of-Experts model `insept_moe`.

Unlike src/moe.py output-level mixture, this replaces each transformer FFN
with sparse top-k MoE FFN inside every block. Bigger TOTAL params can coexist
with ~original active params per token when top_k=1.

No checkpoint merging. Random-init/full scratch training only.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class MoEConfig:
    vocab_size: int = 65_636
    dim: int = 768
    layers: int = 12
    heads: int = 12
    seq: int = 512
    num_experts: int = 4
    top_k: int = 1
    expert_mult: int = 4
    gradient_checkpointing: bool = False
    dropout: float = 0.0
    aux_loss_weight: float = 0.01


class MoEFeedForward(nn.Module):
    """Sparse top-k expert FFN + Switch-style router load-balancing aux loss."""

    def __init__(self, d_model: int, d_ff: int | None = None, num_experts: int = 4,
                 top_k: int = 1, aux_loss_weight: float = 0.01):
        super().__init__(); d_ff = d_ff or d_model * 4; self.d_model = d_model; self.d_ff = d_ff; self.num_experts = num_experts; self.top_k = max(1, min(top_k, num_experts)); self.aux_loss_weight = aux_loss_weight; self.router = nn.Linear(d_model, num_experts); self.experts = nn.ModuleList([nn.Sequential(nn.Linear(d_model, d_ff), nn.GELU(), nn.Linear(d_ff, d_model)) for _ in range(num_experts)]); self.aux_loss: torch.Tensor = torch.tensor(0.0); self.last_router_probs: torch.Tensor | None = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, d = x.shape; flat = x.reshape(-1, d); probs = torch.softmax(self.router(flat), dim=-1); k = self.top_k; top_weights, top_indices = probs.topk(k, dim=-1); top_weights = top_weights / top_weights.sum(dim=-1, keepdim=True).clamp_min(1e-9); 
        # Aux loss encourages balanced expert usage. `dispatch` = fraction tokens
        # routed to each expert; `probs_mean` = mean router probability.
        with torch.no_grad(): scratch = torch.zeros_like(probs); scratch.scatter_(1, top_indices, 1.0); dispatch = scratch.mean(dim=0); 
        probs_mean = probs.mean(dim=0); self.aux_loss = self.num_experts * torch.sum(dispatch * probs_mean); self.last_router_probs = probs.detach(); 
        out = torch.zeros_like(flat); 
        for expert_id, expert in enumerate(self.experts):
            hits = top_indices == expert_id                       # N,K
            chosen_any = hits.any(dim=1)                          # N
            if not bool(chosen_any.any()): continue
            token_indices = chosen_any.nonzero(as_tuple=False).flatten(); weights = (top_weights * hits).sum(dim=1)[token_indices].unsqueeze(1); expert_in = flat[token_indices]; contrib = expert(expert_in) * weights; out = out.index_add(0, token_indices, contrib)
        return out.reshape(b, t, d)


class MoEBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, *, num_experts: int, top_k: int, expert_mult: int = 4,
                 dropout: float = 0.0, aux_loss_weight: float = 0.01):
        super().__init__(); self.norm1 = nn.LayerNorm(d_model); self.self_attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True); self.norm2 = nn.LayerNorm(d_model); self.moe = MoEFeedForward(d_model, d_model * expert_mult, num_experts, top_k, aux_loss_weight)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        h = self.norm1(x); attn = self.self_attn(h, h, h, attn_mask=mask, need_weights=False, is_causal=False)[0]; x = x + attn; x = x + self.moe(self.norm2(x)); return x


class ScratchMoEGPT(nn.Module):
    def __init__(self, cfg: MoEConfig):
        super().__init__(); self.cfg = cfg; self.seq = cfg.seq; self.tok = nn.Embedding(cfg.vocab_size, cfg.dim); self.pos = nn.Embedding(cfg.seq, cfg.dim); self.blocks = nn.ModuleList([MoEBlock(cfg.dim, cfg.heads, num_experts=cfg.num_experts, top_k=cfg.top_k, expert_mult=cfg.expert_mult, dropout=cfg.dropout, aux_loss_weight=cfg.aux_loss_weight) for _ in range(cfg.layers)]); self.ln = nn.LayerNorm(cfg.dim); self.head = nn.Linear(cfg.dim, cfg.vocab_size, bias=False); self.apply(self._init)

    @staticmethod
    def _init(m):
        if isinstance(m, (nn.Linear, nn.Embedding)): nn.init.normal_(m.weight, std=0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        t = torch.arange(x.size(1), device=x.device); h = self.tok(x) + self.pos(t); mask = torch.triu(torch.ones(x.size(1), x.size(1), dtype=torch.bool, device=x.device), 1); 
        from torch.utils.checkpoint import checkpoint
        for block in self.blocks:
            if self.cfg.gradient_checkpointing and self.training:
                h = checkpoint(block, h, mask, use_reentrant=False)
            else:
                h = block(h, mask)
        return self.head(self.ln(h))

    def aux_loss(self) -> torch.Tensor:
        losses = [block.moe.aux_loss for block in self.blocks]; 
        if not losses: return self.tok.weight.sum() * 0
        return torch.stack(losses).mean() * self.cfg.aux_loss_weight

    def total_loss(self, input_ids: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        logits = self(input_ids); ce = F.cross_entropy(logits.reshape(-1, logits.size(-1)), labels.reshape(-1), ignore_index=-100); return ce + self.aux_loss()

    def n_params(self) -> int: return sum(p.numel() for p in self.parameters())

    def router_utilization(self) -> list[list[float]]:
        """Mean router probabilities per layer from last forward; diagnostic only."""
        out = []; 
        for block in self.blocks:
            p = block.moe.last_router_probs; out.append([] if p is None else [float(x) for x in p.mean(dim=0).cpu()])
        return out


def insept_moe_big_config(vocab_size: int = 65_636) -> MoEConfig:
    """~420M-total param separate MoE target; bigger than original 186M,
    Q&A 93M, tiny 36.8M, tiny-CPU 1.45M, and attempted remote 285M in repo."""
    return MoEConfig(
        vocab_size=vocab_size, dim=768, layers=12, heads=12, seq=512,
        num_experts=4, top_k=1, expert_mult=4, aux_loss_weight=0.01,
    )


def estimate_params_on_meta(cfg: MoEConfig) -> int:
    with torch.device("meta"):
        model = ScratchMoEGPT(cfg); n = model.n_params(); del model; return n
