"""Guardrails: V4 is trained FROM SCRATCH, not fine-tuned.

These tests fail if the trainer ever starts from pretrained weights, LoRA
adapters or another model's checkpoint. Random init has a known signature:
first-step cross-entropy ~= ln(vocab_size).
"""
import math
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

import sys

sys.path.insert(0, "scripts")

from train_v4 import ScratchGPT, checkpoint_payload  # noqa: E402

TRAINER = Path("scripts/train_v4.py")


def test_first_step_loss_matches_random_init(vocab_size=1000, seq=32, batch=4):
    torch.manual_seed(0)
    model = ScratchGPT(vocab_size, d=64, layers=2, heads=4, seq=seq).eval()
    x = torch.randint(0, vocab_size, (batch, seq))
    with torch.no_grad():
        logits = model(x)
    loss = torch.nn.functional.cross_entropy(logits[:, :-1].reshape(-1, vocab_size), x[:, 1:].reshape(-1))
    expected = math.log(vocab_size)
    assert abs(float(loss) - expected) < 0.5, f"loss {float(loss):.3f} != random-init ~{expected:.3f}"


def test_embedding_init_is_random_not_pretrained():
    torch.manual_seed(1)
    model = ScratchGPT(500, d=32, layers=1, heads=2, seq=8)
    std = float(model.tok.weight.detach().std())
    assert 0.015 < std < 0.025  # normal_(std=0.02), not an imported embedding table


def test_trainer_source_has_no_pretrained_loading():
    src = TRAINER.read_text(encoding="utf-8")
    forbidden = ("from_pretrained", "PeftModel", "LoraConfig", "get_peft_model", "AutoModelForCausalLM")
    for token in forbidden:
        assert token not in src, f"train_v4.py must stay from-scratch; found {token!r}"


def test_checkpoint_payload_is_self_contained():
    torch.manual_seed(2)
    model = ScratchGPT(100, d=16, layers=1, heads=2, seq=8)
    payload = checkpoint_payload(
        model,
        {"vocab_size": 100, "dim": 16, "layers": 1, "heads": 2, "seq": 8},
        epoch=1,
        step=1,
        val_loss=1.0,
        history=[],
        n_params=sum(p.numel() for p in model.parameters()),
    )
    assert "model" in payload and "config" in payload
    for banned in ("base_model", "adapter", "lora"):
        assert banned not in payload
    assert payload["note"].lower().startswith("insept v4 from-scratch")
