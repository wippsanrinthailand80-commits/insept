"""Text-to-text generators for the RAG pipeline.

The retriever runs first; a generator only sees the question + rendered context.

Backends
--------
* ``echo``         — deterministic extractive answerer (no model, no torch).
                     Useful for tests/offline demos; it quotes retrieved text.
* ``insept``       — the project's ScratchGPT checkpoint through `InseptChat`.
* ``transformers`` — any HF causal LM (e.g. Qwen2.5-1.5B-Instruct) on GPU.
"""
from __future__ import annotations

import re
from typing import Protocol, Sequence

from rag._paths import ROOT_DIR  # noqa: F401
from rag.config import RagConfig
from rag.prompt import render_insept_prompt

_CITATION_SECTION = re.compile(r"(\[source:[^\]]+\])\s*\n(.+?)(?=\n\n\[source:|\Z)", re.S)
ABSTAIN = "ไม่ทราบ / cannot verify: the retrieved context does not support an answer."


class TextGenerator(Protocol):
    name: str

    def generate(self, messages: Sequence[dict[str, str]], *, max_new_tokens: int = 256, temperature: float = 0.0) -> str:
        ...


# ---------------------------------------------------------------------------
# Echo / extractive backend
# ---------------------------------------------------------------------------
class EchoGenerator:
    """Deterministic extractive baseline: returns the best matching context
    sentence with its citation tag. Never claims knowledge outside context."""

    name = "echo"

    def generate(self, messages: Sequence[dict[str, str]], *, max_new_tokens: int = 256, temperature: float = 0.0) -> str:
        from retrieval import tokenize

        question = next((m["content"] for m in reversed(messages) if m["role"] == "user"), "")
        context = next((m["content"] for m in messages if m["role"] == "system"), "")
        sections = [(cite, body.strip()) for cite, body in _CITATION_SECTION.findall(context)]
        if not sections:
            return ABSTAIN
        qterms = set(tokenize(question))
        best = (0.0, "", "")
        for cite, body in sections:
            for sentence in re.split(r"(?<=[.!?。\n])\s*|\n", body):
                sentence = sentence.strip()
                if len(sentence) < 8:
                    continue
                sterms = set(tokenize(sentence))
                if not qterms or not sterms:
                    continue
                overlap = len(qterms & sterms) / len(qterms)
                if overlap > best[0]:
                    best = (overlap, sentence, cite)
        if best[0] == 0.0:
            return ABSTAIN
        _, sentence, cite = best
        if len(sentence) > max_new_tokens * 4:
            sentence = sentence[: max_new_tokens * 4].rstrip() + "…"
        return f"{sentence} {cite}"


# ---------------------------------------------------------------------------
# insept ScratchGPT backend
# ---------------------------------------------------------------------------
class InseptGenerator:
    name = "insept"

    def __init__(self, checkpoint: str, tokenizer_path: str, *, device: str | None = None):
        if not checkpoint or not tokenizer_path:
            raise ValueError("insept generator needs generator_checkpoint + generator_tokenizer")
        self.checkpoint = checkpoint
        self.tokenizer_path = tokenizer_path
        self.device = device
        self._chat = None

    def _load(self):
        if self._chat is not None:
            return self._chat
        from tokenizers import Tokenizer

        from insept_chat import InseptChat

        tokenizer = Tokenizer.from_file(self.tokenizer_path)
        self._chat = InseptChat(self.checkpoint, tokenizer, device=self.device, retrieval=None)
        return self._chat

    def generate(self, messages: Sequence[dict[str, str]], *, max_new_tokens: int = 256, temperature: float = 0.0) -> str:
        chat = self._load()
        return chat.generate_from_messages(list(messages), max_new_tokens=max_new_tokens, temperature=temperature)

    def reply(self, question: str, *, max_new_tokens: int = 256, temperature: float = 0.0) -> str:
        chat = self._load()
        return chat.reply(question, max_new_tokens=max_new_tokens, temperature=temperature)


# ---------------------------------------------------------------------------
# HF transformers backend
# ---------------------------------------------------------------------------
class TransformersGenerator:
    name = "transformers"

    def __init__(self, model_name: str, *, device: str | None = None, load_in_4bit: bool = False):
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as exc:  # pragma: no cover - Colab installs this
            raise ImportError("install torch + transformers for generator='transformers'") from exc
        self.torch = torch
        self.model_name = model_name
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        kwargs: dict = {"device_map": "auto" if self.device == "cuda" else None}
        if load_in_4bit and self.device == "cuda":
            from transformers import BitsAndBytesConfig

            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.bfloat16,
            )
        else:
            kwargs["torch_dtype"] = torch.float16 if self.device == "cuda" else torch.float32
        self.model = AutoModelForCausalLM.from_pretrained(model_name, **kwargs)
        self.model.eval()
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

    def _render(self, messages: Sequence[dict[str, str]]) -> str:
        if getattr(self.tokenizer, "chat_template", None):
            return self.tokenizer.apply_chat_template(list(messages), tokenize=False, add_generation_prompt=True)
        return render_insept_prompt(messages)

    def generate(self, messages: Sequence[dict[str, str]], *, max_new_tokens: int = 256, temperature: float = 0.0) -> str:
        torch = self.torch
        prompt = self._render(messages)
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)
        gen_kwargs = {
            "max_new_tokens": max_new_tokens,
            "pad_token_id": self.tokenizer.pad_token_id,
            "eos_token_id": self.tokenizer.eos_token_id,
        }
        if temperature and temperature > 0:
            gen_kwargs.update(do_sample=True, temperature=temperature, top_p=0.9)
        else:
            gen_kwargs.update(do_sample=False)
        with torch.no_grad():
            out = self.model.generate(**inputs, **gen_kwargs)
        new_tokens = out[0][inputs["input_ids"].shape[1] :]
        return self.tokenizer.decode(new_tokens, skip_special_tokens=True).strip()


def load_generator(cfg: RagConfig) -> TextGenerator:
    kind = cfg.generator.lower()
    if kind == "echo":
        return EchoGenerator()
    if kind == "insept":
        return InseptGenerator(cfg.generator_checkpoint, cfg.generator_tokenizer, device=cfg.device or None)
    if kind == "transformers":
        return TransformersGenerator(cfg.generator_model, device=cfg.device or None, load_in_4bit=cfg.load_in_4bit)
    raise ValueError(f"unknown generator: {cfg.generator}")
