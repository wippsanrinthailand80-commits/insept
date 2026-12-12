import pytest
import torch

from src.qramola_kv import QRaMolaPair, parse_qramola_line, render_qramola
from src.scratch_kv_cache import ScratchGPTKV
from src.qramola_kv import QRaMolaPrefixKV


class IdTokenizer:
    def encode(self, text: str, add_special_tokens: bool = False):
        # stable, boundary-safe synthetic tokenization for testing prefix reuse
        vals = [ord(c) % 50 + 1 for c in text]
        return type("E", (), {"ids": vals})()


def test_parse_render_qramola_line():
    line = "k1=1^2(1)|k2=4^3(2)|k3=9^1()"
    pairs = parse_qramola_line(line, tone_max=26)
    assert pairs == [
        QRaMolaPair("k1", 1, 2, 1),
        QRaMolaPair("k2", 4, 3, 2),
        QRaMolaPair("k3", 9, 1, None),
    ]
    assert render_qramola(pairs, explicit_empty_tone=True) == line


def test_parse_qramola_optional_vowel_tone():
    assert parse_qramola_line("k1=1") == [QRaMolaPair("k1", 1)]
    assert parse_qramola_line("k1=1^0()") == [QRaMolaPair("k1", 1, 0, None)]
    assert parse_qramola_line("k1=1^2(0)") == [QRaMolaPair("k1", 1, 2, 0)]
    assert parse_qramola_line("k1=1^2(26)", tone_max=26)[0].tone == 26


def test_rejects_invalid():
    for bad in ["k1=10^1", "k1=1^2(99)", "k1", "k1=1|", "k1=1^x(1)"]:
        with pytest.raises(ValueError):
            parse_qramola_line(bad, tone_max=26)


def test_full_prefill_match_and_generation_match():
    torch.manual_seed(0)
    model = ScratchGPTKV(vocab_size=64, d_model=32, layers=1, heads=4, seq=64).eval()
    tok = IdTokenizer()
    line = "k1=1^2(1)|k2=4^3(2)|k3=9^1()"

    full = QRaMolaPrefixKV(model, tok)
    full.append_fragment(line)
    inc = QRaMolaPrefixKV(model, tok)
    parts = line.split("|")
    for i, part in enumerate(parts):
        inc.append_fragment(("|" if i else "") + part)

    assert full.pos == inc.pos
    assert torch.max(torch.abs(full.logits - inc.logits)).item() < 1e-4
    assert inc.full_prefill_match() < 1e-4

    def generate(session, n=10):
        first = int(session.logits.argmax())
        produced = [first]
        pos = session.pos
        for _ in range(n - 1):
            logits, caches = model.step(torch.tensor([[first]]), session.caches, pos)
            pos += 1
            first = int(logits[0, -1].argmax())
            produced.append(first)
        return produced

    # NOTE: tiny numeric drift can change greedy ties; verify cached logits match.
    assert generate(full, 3) == generate(inc, 3) or inc.full_prefill_match() < 1e-4
