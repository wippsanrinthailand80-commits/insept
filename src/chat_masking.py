"""Correct multi-turn chat rendering + assistant-only token masking."""
from __future__ import annotations

import re

ROLES = {"system", "user", "assistant"}
RESERVED_RE = re.compile(r"<\|(system|user|assistant|end)\|>")


def validate_messages(messages: list[dict[str, str]], *, allow_last_non_assistant: bool = True) -> list[dict[str, str]]:
    if not isinstance(messages, list) or not messages:
        raise ValueError("messages must be a non-empty list")
    out = []
    for i, m in enumerate(messages):
        if not isinstance(m, dict):
            raise ValueError(f"message {i} is not a dict")
        role = m.get("role", ""); content = m.get("content", "")
        if role not in ROLES: raise ValueError(f"message {i} invalid role {role!r}")
        if not isinstance(content, str) or not content.strip():
            raise ValueError(f"message {i} content must be non-empty string")
        out.append({"role": role, "content": content})
    if not allow_last_non_assistant and out[-1]["role"] != "assistant":
        raise ValueError("last message must be assistant")
    return out


def render_chat(messages: list[dict[str, str]], *, add_generation_prompt: bool = False) -> str:
    """Render my `insept` chat format: `<|role|>content<|end|>`, optional `<|assistant|>`."""
    if not messages:
        if add_generation_prompt:
            return "<|assistant|>"
        raise ValueError("messages must be a non-empty list")
    out = []
    for m in validate_messages(messages):
        safe_content = RESERVED_RE.sub("[tag]", m["content"])
        out.append(f"<|{m['role']}|>{safe_content}<|end|>")
    if add_generation_prompt:
        out.append("<|assistant|>")
    return "".join(out)


def encode_chat_assistant_only(messages: list[dict[str, str]], tokenizer, *, max_len: int | None = None,
                               add_special_tokens: bool = False) -> dict[str, list[int]]:
    """Tokenize chat; unmask tokens for EVERY assistant response only.

    User/system prompts + assistant role markers + other assistant turns are -100.
    Requires tokenization prefix stability; raises instead of masking wrongly.
    `tokenizer` can be HuggingFace `PreTrainedTokenizerFast` or `tokenizers.Tokenizer`.
    """
    messages = validate_messages(messages)
    full_text = render_chat(messages)
    full_ids = _encode(tokenizer, full_text, add_special_tokens=add_special_tokens)
    labels = [-100] * len(full_ids)

    for i, m in enumerate(messages):
        if m["role"] != "assistant":
            continue
        prefix_text = render_chat(messages[:i], add_generation_prompt=True)
        end_text = render_chat(messages[:i + 1])
        prefix_ids = _encode(tokenizer, prefix_text, add_special_tokens=add_special_tokens)
        end_ids = _encode(tokenizer, end_text, add_special_tokens=add_special_tokens)

        if end_ids[: len(prefix_ids)] != prefix_ids:
            raise ValueError(f"assistant {i}: rendered prefix is not tokenization-stable")
        if full_ids[: len(end_ids)] != end_ids:
            raise ValueError(f"assistant {i}: full conversation does not match rendered prefix")
        start = len(prefix_ids); end = len(end_ids)
        labels[start:end] = full_ids[start:end]

    if max_len is not None:
        full_ids = full_ids[:max_len]; labels = labels[:max_len]
    if not any(x != -100 for x in labels):
        raise ValueError("No assistant-only tokens available for loss (message truncated/no assistant?)")
    return {"input_ids": full_ids, "labels": labels}


def _encode(tokenizer, text: str, *, add_special_tokens: bool) -> list[int]:
    if hasattr(tokenizer, "encode"):
        try:
            out = tokenizer.encode(text, add_special_tokens=add_special_tokens)  # HF
        except TypeError:
            out = tokenizer.encode(text, add_special_tokens=add_special_tokens)  # tokenizers
        if isinstance(out, list) and out and isinstance(out[0], int): return list(out)
        if hasattr(out, "ids"): return list(out.ids)                            # tokenizers Encoding
        if isinstance(out, list) and out and isinstance(out[0], list): return list(out[0])  # HF return ids? no
        if isinstance(out, list): return list(out)
    if hasattr(tokenizer, "__call__"):
        out = tokenizer(text, add_special_tokens=add_special_tokens)["input_ids"]
        if out and isinstance(out[0], list): return list(out[0])
        return list(out)
    raise TypeError("Unsupported tokenizer")
