"""Mixture-of-Experts inference + router training for two `ScratchGPTKV` experts.

Because hidden sizes differ, this is OUTPUT-LEVEL MoE over shared vocabulary,
not merging internal transformer experts. Two checkpoint experts run separately;
a learned query-conditioned router outputs mixture weights for expert logits.

Modes:
  - soft:  weighted mixture of A/B logits
  - top1:  pick higher router weight (still runs both experts here)
  - train_router(): train query->preferred-expert router from real labels OR
           outputs + references scored with token F1; experts stay frozen.
"""
from __future__ import annotations

import json
import math
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))

import torch
import torch.nn as nn

from chat_masking import render_chat
from scratch_kv_cache import ScratchGPTKV, load_kv_model

THAI_RE = re.compile(r"[\u0E00-\u0E7F]")
QUESTION_RE = re.compile(r"(?i)(\?|ไหม|มั้ย|ใคร|อะไร|อ่าไร|ทำไม|เมื่อไร|ที่ไหน|อย่างไร|มากไหม|what|who|when|where|why|how|which|can|could|would|explain|answer)")
EMOTION_RE = re.compile(r"\[(joy|love|sad|shy|playful|calm|surprise|curious|anger|fear|proud|neutral)\]|\*|😊|🥰|😭|😳|😂|💕")
QRAMOLA_RE = re.compile(r"\bk\d+=\d(?:\^\d+)?(?:\(\d*\))?(?:\|k\d+=\d(?:\^\d+)?(?:\(\d*\))?)*\b")
CODE_RE = re.compile(r"```|def |class |function |import |SELECT |python|javascript|typescript|json|sql", re.I)
CONTEXT_RE = re.compile(r"(?i)(context:|retrieved context|provided context|reference|document|บทความ|ข้อมูล|จาก.*นี้)")

FEATURE_DIM = 12

FEATURE_NAMES = [
    "bias_length_scaled", "thai_ratio", "ascii_ratio", "question_mark", "question_words",
    "emotion_or_action", "qramola", "code", "roleplay", "has_context", "long_prompt", "mixed_language",
]


def prompt_features(text: str) -> list[float]:
    s = text or ""; n = max(len(s), 1); thai = len(THAI_RE.findall(s)); ascii_count = len(re.findall(r"[A-Za-z0-9]", s)); lower = s.lower(); 
    return [
        min(math.log1p(len(s)) / 8.0, 1.0),
        min(thai / n, 1.0),
        min(ascii_count / n, 1.0),
        float("?" in s or "ไหม" in s or "มั้ย" in s),
        float(bool(QUESTION_RE.search(s))),
        float(bool(EMOTION_RE.search(s))),
        float(bool(QRAMOLA_RE.search(s)) or "QRaMola" in s),
        float(bool(CODE_RE.search(s))),
        float("roleplay" in lower or "[roleplay" in lower or "[joy" in lower or "ที่รัก" in s or "i miss" in lower),
        float(bool(CONTEXT_RE.search(s))),
        float(len(s) > 512),
        float(thai > 0 and ascii_count > 0),
    ]


class PromptRouter(nn.Module):
    """Small learned query-conditioned router over frozen experts."""
    def __init__(self, feature_dim: int = FEATURE_DIM, num_experts: int = 2):
        super().__init__(); self.feature_dim = feature_dim; self.num_experts = num_experts; self.linear = nn.Linear(feature_dim, num_experts); 
        # Neutral starting point; trained checkpoint can replace it.
        nn.init.zeros_(self.linear.weight); nn.init.zeros_(self.linear.bias)

    def forward(self, query: str) -> torch.Tensor:
        x = torch.tensor([prompt_features(query)], dtype=self.linear.weight.dtype, device=self.linear.weight.device); return torch.softmax(self.linear(x), dim=-1)[0]

    def weights(self, query: str) -> list[float]: return [float(x) for x in self.forward(query).detach().cpu()]

    def save(self, path: str | Path, *, experts: list[str] | None = None, extra: dict | None = None) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True); torch.save({"model": self.state_dict(), "feature_dim": self.feature_dim, "num_experts": self.num_experts, "feature_names": FEATURE_NAMES, "experts": experts or ["original", "qa"], "extra": extra or {}}, path)

    @classmethod
    def load(cls, path: str | Path) -> "PromptRouter":
        ck = torch.load(path, map_location="cpu", weights_only=True); router = cls(ck.get("feature_dim", FEATURE_DIM), ck.get("num_experts", 2)); router.load_state_dict(ck["model"]); router.eval(); return router


def combine_experts(logits_a: torch.Tensor, logits_b: torch.Tensor, weights: torch.Tensor | list[float], *, mode: str = "soft") -> torch.Tensor:
    """Weighted output-level MoE. `weights` are two expert weights summing to 1."""
    if logits_a.shape != logits_b.shape: raise ValueError("Expert logit shapes differ; shared output vocabulary required")
    if len(weights) != 2: raise ValueError("Two experts require two weights")
    w = torch.as_tensor(weights, dtype=logits_a.dtype, device=logits_a.device); w = w / w.sum().clamp_min(1e-9); 
    if mode == "soft": return w[0] * logits_a + w[1] * logits_b
    if mode == "top1":
        chosen = int(torch.as_tensor(weights).argmax().item()); return logits_a if chosen == 0 else logits_b
    raise ValueError("mode must be 'soft' or 'top1'")


@dataclass
class MoEOutput:
    """MoE inference over two checkpoint experts + learned query router."""
    checkpoint_a: str | Path
    checkpoint_b: str | Path
    router_checkpoint: str | Path | None = None
    device: str | None = None
    mode: str = "soft"

    def __post_init__(self):
        self.a, self.cfg_a = load_kv_model(str(self.checkpoint_a), device=self.device); self.b, self.cfg_b = load_kv_model(str(self.checkpoint_b), device=self.device); self.router = PromptRouter(); 
        if self.router_checkpoint and Path(self.router_checkpoint).exists(): self.router = PromptRouter.load(self.router_checkpoint); 
        # shared full vocab
        if self.a.tok.num_embeddings != self.b.tok.num_embeddings or self.a.head.out_features != self.b.head.out_features: raise ValueError("Experts don't share output vocabulary")
        if self.mode not in ("soft", "top1"): raise ValueError("mode must be soft/top1")

    def router_weights(self, query: str) -> list[float]: return self.router.weights(query)

    def _sample(self, logits: torch.Tensor, temperature: float) -> int:
        if temperature <= 0: return int(logits.argmax(dim=-1)[0])
        p = torch.softmax(logits / temperature, dim=-1); return int(torch.multinomial(p[0], 1)[0])

    @torch.no_grad()
    def generate_ids(self, ids: list[int], query_for_router: str = "", *, max_new_tokens: int = 60,
                     temperature: float = 0.0) -> tuple[list[int], list[float]]:
        if not ids: ids = [0]
        max_new_tokens = max(1, max_new_tokens); query = query_for_router or ""; weights = self.router_weights(query); device = str(next(self.a.parameters()).device); max_new_tokens = max(1, max_new_tokens); 
        a_take = max(1, self.a.seq - max_new_tokens - 1); b_take = max(1, self.b.seq - max_new_tokens - 1); a_ids = ids[-a_take:]; b_ids = ids[-b_take:]; pa = torch.tensor([a_ids], device=device); pb = torch.tensor([b_ids], device=device); 
        la, ca = self.a.prefill(pa); lb, cb = self.b.prefill(pb); pos_a = len(a_ids); pos_b = len(b_ids); combined = combine_experts(la[:, -1, :], lb[:, -1, :], weights, mode=self.mode); nxt = self._sample(combined, temperature); produced = []
        for _ in range(max_new_tokens):
            produced.append(nxt); token = torch.tensor([[nxt]], device=device); la, ca = self.a.step(token, ca, pos_a); lb, cb = self.b.step(token, cb, pos_b); pos_a += 1; pos_b += 1; combined = combine_experts(la[:, -1, :], lb[:, -1, :], weights, mode=self.mode); nxt = self._sample(combined, temperature)
        return produced, weights

    @torch.no_grad()
    def generate_text(self, query: str, tokenizer, *, max_new_tokens: int = 60, temperature: float = 0.0,
                      system_prompt: str = "Answer accurately. If unsure, say don't know.") -> tuple[str, list[float]]:
        messages = [{"role": "system", "content": system_prompt}, {"role": "user", "content": query}]; rendered = render_chat(messages, add_generation_prompt=True); ids = tokenizer.encode(rendered, add_special_tokens=False).ids or [0]; generated, weights = self.generate_ids(ids, query, max_new_tokens=max_new_tokens, temperature=temperature); return tokenizer.decode(generated, skip_special_tokens=True), weights


def token_f1(prediction: str, reference: str) -> float:
    """Small local scorer for router labels; no external judge."""
    def tokens(s): return re.findall(r"[\u0E00-\u0E7F]|[a-z0-9]+", (s or "").lower())
    p, r = tokens(prediction), tokens(reference); 
    if not p and not r: return 1.0
    if not p or not r: return 0.0
    from collections import Counter
    overlap = Counter(p) & Counter(r); common = sum(overlap.values()); 
    if not common: return 0.0
    prec = common / len(p); rec = common / len(r); return 2 * prec * rec / (prec + rec)


def preferred_expert(row: dict[str, Any]) -> int:
    """0=original/A, 1=Q&A/B. Real labels preferred; outputs scored if present."""
    if row.get("preferred_expert") in ("a", "original", 0, "0"): return 0
    if row.get("preferred_expert") in ("b", "qa", 1, "1"): return 1
    if row.get("preferred") in ("a", "original", 0, "0"): return 0
    if row.get("preferred") in ("b", "qa", 1, "1"): return 1
    pred_a = row.get("prediction_a") or row.get("output_a") or ""; pred_b = row.get("prediction_b") or row.get("output_b") or ""; reference = row.get("reference") or row.get("answer") or row.get("gold") or ""; 
    if pred_a or pred_b:
        score_a = token_f1(pred_a, reference); score_b = token_f1(pred_b, reference); return 1 if score_b > score_a else 0
    raise ValueError("Row needs preferred_expert/preferred OR prediction_a + prediction_b + reference")


def query_of(row: dict[str, Any]) -> str:
    return row.get("query") or row.get("question") or row.get("prompt") or row.get("input") or ""


def train_router(router: PromptRouter, rows: list[dict[str, Any]], *, epochs: int = 200, lr: float = 1e-3,
                 seed: int = 42) -> list[float]:
    if not rows: raise ValueError("No router training examples")
    torch.manual_seed(seed); X = torch.tensor([prompt_features(query_of(r)) for r in rows], dtype=torch.float32); y = torch.tensor([preferred_expert(r) for r in rows], dtype=torch.long); opt = torch.optim.AdamW(router.parameters(), lr=lr); history = []; router.train(); 
    for epoch in range(1, epochs + 1):
        opt.zero_grad(set_to_none=True); logits = router.linear(X); loss = torch.nn.functional.cross_entropy(logits, y); loss.backward(); opt.step(); 
        if epoch == 1 or epoch % 50 == 0 or epoch == epochs: history.append(float(loss)); print(f"router epoch {epoch} loss {float(loss):.4f}")
    router.eval(); return history
