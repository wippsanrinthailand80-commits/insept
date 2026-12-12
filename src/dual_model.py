"""Combine two same-vocabulary scratch checkpoints WITHOUT merging weights.

Supported inference-level combinations:
  - ensemble:   weighted average of logits
  - vocab_split: take shard [0..split) from A and [split..V) from B
  - router:     choose model A or B per query

Cannot merge state_dicts across different hidden sizes. If both checkpoints
share tokenizer + vocab, their output logits can be combined; weights cannot.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))

import torch

from chat_masking import render_chat
from scratch_kv_cache import ScratchGPTKV, load_kv_model

MODES = {"ensemble", "vocab_split", "router"}


def combine_logits(logits_a: torch.Tensor, logits_b: torch.Tensor, *, mode: str = "ensemble",
                   weight_a: float = 0.5, vocab_split: int | None = None) -> torch.Tensor:
    """Combine equal-shaped logits. `vocab_split` takes halves by vocab id."""
    if logits_a.shape != logits_b.shape: raise ValueError("Logit shapes differ; can't combine outputs")
    if mode not in MODES - {"router"}: raise ValueError(f"mode must be one of {sorted(MODES)}")
    if mode == "ensemble": return weight_a * logits_a + (1.0 - weight_a) * logits_b
    if mode == "vocab_split":
        v = logits_a.size(-1); split = vocab_split if vocab_split is not None else v // 2
        if not 0 < split < v: raise ValueError("vocab_split must be inside vocab range")
        out = logits_a.clone(); out[..., :split] = logits_a[..., :split]; out[..., split:] = logits_b[..., split:]; return out
    raise AssertionError


def checkpoint_compatible(a_checkpoint: str | Path, b_checkpoint: str | Path) -> dict:
    """Inspect whether two checkpoints can share tokenizer + output vocab, not hidden state."""
    a = torch.load(a_checkpoint, map_location="cpu", weights_only=True, mmap=True); b = torch.load(b_checkpoint, map_location="cpu", weights_only=True, mmap=True); ca = a.get("config", {}); cb = b.get("config", {}); ka = a.get("model", a.get("state_dict", a)); kb = b.get("model", b.get("state_dict", b)); 
    report = {
        "same_vocab_size": int(ca.get("vocab_size", ka["tok.weight"].shape[0])) == int(cb.get("vocab_size", kb["tok.weight"].shape[0])),
        "same_hidden_size": int(ca.get("dim", ka["tok.weight"].shape[1])) == int(cb.get("dim", kb["tok.weight"].shape[1])),
        "same_seq": int(ca.get("seq", -1)) == int(cb.get("seq", -1)),
        "same_output_head": ka["head.weight"].shape == kb["head.weight"].shape,
        "same_embedding": ka["tok.weight"].shape == kb["tok.weight"].shape,
        "same_keys": set(ka) == set(kb),
        "shared_state_merge_possible": set(ka) == set(kb) and all(ka[k].shape == kb[k].shape for k in ka.keys() & kb.keys()),
    }
    return report


class DualScratchKV:
    def __init__(self, checkpoint_a: str | Path, checkpoint_b: str | Path, *, device: str | None = None,
                 mode: str = "ensemble", weight_a: float = 0.5, vocab_split: int | None = None):
        if mode not in MODES: raise ValueError(f"mode must be one of {sorted(MODES)}")
        self.a, self.cfg_a = load_kv_model(str(checkpoint_a), device=device); self.b, self.cfg_b = load_kv_model(str(checkpoint_b), device=device); self.mode = mode; self.weight_a = weight_a; self.vocab_split = vocab_split
        va = self.a.tok.num_embeddings; vb = self.b.tok.num_embeddings; oa = self.a.head.out_features; ob = self.b.head.out_features; ia = self.a.head.in_features; ib = self.b.head.in_features
        if va != vb or oa != ob or va != oa: raise ValueError("Checkpoints don't share full vocabulary")
        self.vocab_size = va

    def _sample(self, logits: torch.Tensor, temperature: float) -> int:
        if temperature <= 0: return int(logits.argmax(dim=-1)[0])
        p = torch.softmax(logits / temperature, dim=-1); return int(torch.multinomial(p[0], 1)[0])

    def _combine(self, la: torch.Tensor, lb: torch.Tensor, which: str | None = None) -> torch.Tensor:
        if self.mode == "router":
            return la if (which or "a") == "a" else lb
        if self.mode == "ensemble": return combine_logits(la, lb, mode="ensemble", weight_a=self.weight_a)
        return combine_logits(la, lb, mode="vocab_split", vocab_split=self.vocab_split)

    @torch.no_grad()
    def generate_text(self, messages_or_prompt: str | list[dict[str, str]], tokenizer, *,
                      max_new_tokens: int = 60, temperature: float = 0.0,
                      router_choice: str = "a") -> str:
        if isinstance(messages_or_prompt, str): rendered = messages_or_prompt
        else: rendered = render_chat(messages_or_prompt, add_generation_prompt=True)
        ids = tokenizer.encode(rendered, add_special_tokens=False).ids or [0]
        generated = self.generate_ids(ids, max_new_tokens=max_new_tokens, temperature=temperature, router_choice=router_choice)
        return tokenizer.decode(generated, skip_special_tokens=True)

    @torch.no_grad()
    def generate_ids(self, ids: list[int], *, max_new_tokens: int = 60, temperature: float = 0.0,
                     router_choice: str = "a", tokenizer=None) -> list[int]:
        if not ids: ids = [0]
        if router_choice not in ("a", "b"): raise ValueError("router_choice must be 'a' or 'b'")
        device = str(next(self.a.parameters()).device); max_new_tokens = max(1, max_new_tokens); 
        # Respect each model's own context separately; KV caches stay separate.
        a_take = max(1, self.a.seq - max_new_tokens - 1); b_take = max(1, self.b.seq - max_new_tokens - 1); a_ids = ids[-a_take:]; b_ids = ids[-b_take:]; 
        pa = torch.tensor([a_ids], device=device); pb = torch.tensor([b_ids], device=device); 
        if self.mode == "router":
            chosen = self.a if router_choice == "a" else self.b; take = a_take if router_choice == "a" else b_take; p = pa if router_choice == "a" else pb; prompt_ids = ids[-take:]; prompt = p; logits, caches = chosen.prefill(prompt); pos = len(prompt_ids); nxt = self._sample(logits[:, -1, :], temperature); produced = []; 
            for _ in range(max_new_tokens):
                produced.append(nxt); logits, caches = chosen.step(torch.tensor([[nxt]], device=device), caches, pos); pos += 1; nxt = self._sample(logits[:, -1, :], temperature)
            return produced

        la, ca = self.a.prefill(pa); lb, cb = self.b.prefill(pb); pos_a = len(a_ids); pos_b = len(b_ids); first = la[:, -1, :]; second = lb[:, -1, :]; nxt = self._sample(self._combine(first, second, router_choice), temperature); produced = []
        for _ in range(max_new_tokens):
            produced.append(nxt); token_a = torch.tensor([[nxt]], device=device); token_b = torch.tensor([[nxt]], device=device); la, ca = self.a.step(token_a, ca, pos_a); lb, cb = self.b.step(token_b, cb, pos_b); pos_a += 1; pos_b += 1; nxt = self._sample(self._combine(la[:, -1, :], lb[:, -1, :], router_choice), temperature)
        return produced
