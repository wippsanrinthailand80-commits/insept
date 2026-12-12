"""QRaMola <-> KV cache integration.

QRaMola is treated as context text, not a KV-cache format itself. KV cache
stores numeric K/V vectors. QRaMola can reduce KV memory only when it reduces
the number of tokens sent to the model.

This module adds:
  - QRaMola `Key=Base^Vowel(Tone)` line parsing / rendering,
  - prefix-safe incremental KV prefill for append-only QRaMola lines.

Rules follow the supplied QRaMola form:
  one dataset per line, pairs separated by `|`, value = Base^Vowel(Tone)
  Base: 0-9
  Vowel: optional numeric vowel code
  Tone: optional 0-99 (Thai commonly 0-26), `()` or omitted means no tone
  keys are short key names / reference codes
"""
from __future__ import annotations

import re
from dataclasses import dataclass

PAIR_RE = re.compile(r"^([A-Za-z0-9_.-]+)=(\d)(?:\^(\d+))?(?:\((\d*)\))?$")
KEY_RE = re.compile(r"^[A-Za-z0-9_.-]+$")


@dataclass(frozen=True)
class QRaMolaPair:
    key: str
    base: int
    vowel: int | None = None
    tone: int | None = None

    def render(self) -> str:
        vowel = "" if self.vowel is None else f"^{self.vowel}"
        tone = "" if self.tone is None else f"({self.tone})"
        # `k3=9^1()` style: explicit empty tone `()` is valid in QRaMola,
        # but renderer uses omission when no tone. `render(..., explicit_empty_tone)`
        # can preserve `()` if needed.
        return f"{self.key}={self.base}{vowel}{tone}"


def parse_pair(text: str, *, tone_max: int = 99) -> QRaMolaPair:
    m = PAIR_RE.match(text.strip())
    if not m:
        raise ValueError(f"Invalid QRaMola pair: {text!r}. Expected Key=Base^Vowel(Tone), Base 0-9.")
    key, base_s, vowel_s, tone_s = m.groups()
    base = int(base_s)
    vowel = int(vowel_s) if vowel_s is not None else None
    # `(Tone)` present but empty means no tone.
    tone = int(tone_s) if tone_s not in (None, "") else None
    if tone is not None and not (0 <= tone <= tone_max):
        raise ValueError(f"Tone out of range 0-{tone_max}: {tone}")
    if vowel is not None and vowel < 0:
        raise ValueError("Vowel code must be >= 0")
    return QRaMolaPair(key=key, base=base, vowel=vowel, tone=tone)


def parse_qramola_line(line: str, *, tone_max: int = 99) -> list[QRaMolaPair]:
    """Parse one full QRaMola dataset line into key=value pairs."""
    line = line.strip()
    if not line:
        return []
    if "\n" in line or "\r" in line:
        raise ValueError("QRaMola requires exactly one dataset per line")
    return [parse_pair(part, tone_max=tone_max) for part in line.split("|")]


def render_qramola(pairs: list[QRaMolaPair], *, explicit_empty_tone: bool = False) -> str:
    rendered = []
    for p in pairs:
        vowel = "" if p.vowel is None else f"^{p.vowel}"
        if p.tone is None:
            tone = "()" if explicit_empty_tone and p.vowel is not None else ""
        else:
            tone = f"({p.tone})"
        rendered.append(f"{p.key}={p.base}{vowel}{tone}")
    return "|".join(rendered)


class QRaMolaPrefixKV:
    """Append-only QRaMola context with prefix-safe KV reuse.

    Typical:
        session = QRaMolaPrefixKV(model, encode, decode?)
        session.append('k1=1^2(1)')
        session.append('|k2=4^3(2)')
        session.append('|k3=9^1()')

    `append_fragment()` checks tokenization prefix stability. If appending text
    would alter already-tokenized bytes, it rebuilds KV from scratch rather than
    silently producing wrong output.
    """

    def __init__(self, model, tokenizer, *, add_special_tokens: bool = False):
        self.model = model
        self.tokenizer = tokenizer
        self.add_special_tokens = add_special_tokens
        self.rendered = ""
        self.ids: list[int] = []
        self.caches: list[tuple] | None = None
        self.pos = 0
        self.logits = None

    def _tokenize(self, text: str) -> list[int]:
        return self.tokenizer.encode(text, add_special_tokens=self.add_special_tokens).ids

    def _rebuild(self, rendered: str, ids: list[int]) -> dict:
        import torch

        if not ids:
            self.caches = None
            self.pos = 0
            self.logits = None
            self.rendered = rendered
            self.ids = []
            return {"mode": "empty", "added": 0, "reused": 0, "rebuilt": 0}

        prompt = torch.tensor([ids], device=_model_device(self.model))
        with torch.no_grad():
            logits, caches = self.model.prefill(prompt)
        self.caches = caches
        self.pos = len(ids)
        self.logits = logits[0, -1]
        self.rendered = rendered
        self.ids = list(ids)
        return {"mode": "rebuild", "added": len(ids), "reused": 0, "rebuilt": len(ids)}

    def append_fragment(self, fragment: str) -> dict:
        """Append raw QRaMola fragment, e.g. `k1=...` then `|k2=...`."""
        import torch

        old_ids = list(self.ids)
        old_len = len(old_ids)
        rendered = self.rendered + fragment
        new_ids = self._tokenize(rendered)

        if not new_ids:
            self.rendered = rendered
            self.ids = []
            self.caches = None
            self.pos = 0
            self.logits = None
            return {"mode": "empty", "added": 0, "reused": 0, "rebuilt": 0}

        can_reuse = (
            self.caches is not None
            and old_len > 0
            and self.pos == old_len
            and len(new_ids) > old_len
            and new_ids[:old_len] == old_ids
        )
        if not can_reuse:
            result = self._rebuild(rendered, new_ids)
            result["rendered"] = rendered
            return result

        suffix = new_ids[old_len:]
        device = _model_device(self.model)
        with torch.no_grad():
            for token_id in suffix:
                token = torch.tensor([[token_id]], device=device)
                logits, self.caches = self.model.step(token, self.caches, self.pos)
                self.pos += 1
                self.logits = logits[0, -1]

        self.rendered = rendered
        self.ids = list(new_ids)
        return {
            "mode": "reuse",
            "added": len(suffix),
            "reused": old_len,
            "rebuilt": 0,
            "rendered": rendered,
        }

    def append_qramola_fragment(self, key: str, value: str, *, separator: bool | None = None) -> dict:
        """Append `key=value`; separator defaults to `|` if content exists."""
        if not KEY_RE.match(key):
            raise ValueError(f"Invalid QRaMola key: {key!r}")
        # Validate value after `key=`.
        parse_pair(f"{key}={value}")
        if separator is None:
            separator = bool(self.rendered)
        return self.append_fragment(("|" if separator else "") + f"{key}={value}")

    def full_prefill_match(self) -> float:
        """Max logit diff between current state and rebuilding current rendered line."""
        import torch

        if self.caches is None or self.logits is None:
            raise RuntimeError("No QRaMola content prefilled")
        ids = self._tokenize(self.rendered)
        prompt = torch.tensor([ids], device=_model_device(self.model))
        with torch.no_grad():
            full_logits, _ = self.model.prefill(prompt)
        return float(torch.max(torch.abs(full_logits[0, -1] - self.logits)).item())


def _model_device(model) -> str:
    try:
        return str(next(model.parameters()).device)
    except StopIteration:
        return "cpu"
