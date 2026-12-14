"""Checkpoint layout compatibility: published V3 (attn/ff) vs trainer (self_attn/linear)."""
import pytest

torch = pytest.importorskip("torch")

import sys

sys.path.insert(0, "src")

from scratch_kv_cache import ScratchGPTKV, _remap_legacy_keys, load_kv_model  # noqa: E402


def _legacy_state(model: ScratchGPTKV) -> dict:
    """Rewrite a trainer-layout state dict into the published V3 key names."""
    out = {}
    for key, value in model.state_dict().items():
        key = key.replace(".self_attn.", ".attn.")
        key = key.replace(".linear1.", ".ff.0.").replace(".linear2.", ".ff.2.")
        out[key] = value
    return out


def test_remap_legacy_keys():
    state = {
        "blocks.0.attn.in_proj_weight": 1,
        "blocks.0.ff.0.weight": 2,
        "blocks.0.ff.2.weight": 3,
        "tok.weight": 4,
        "blocks.0.self_attn.out_proj.bias": 5,
    }
    remapped = _remap_legacy_keys(state)
    assert "blocks.0.self_attn.in_proj_weight" in remapped
    assert "blocks.0.linear1.weight" in remapped
    assert "blocks.0.linear2.weight" in remapped
    assert "tok.weight" in remapped
    # already-modern keys are untouched (no double remap)
    assert "blocks.0.self_attn.out_proj.bias" in remapped


def test_legacy_checkpoint_loads_and_matches(tmp_path):
    torch.manual_seed(0)
    model = ScratchGPTKV(vocab_size=64, d_model=32, layers=2, heads=4, seq=16).eval()
    payload = {
        "model": _legacy_state(model),
        "config": {"vocab_size": 64, "dim": 32, "layers": 2, "heads": 4, "seq": 16},
    }
    path = tmp_path / "v3_style.pt"
    torch.save(payload, path)

    loaded, cfg = load_kv_model(str(path), device="cpu")
    assert cfg["seq"] == 16
    x = torch.randint(0, 64, (1, 8))
    with torch.no_grad():
        assert torch.allclose(model.forward_full(x), loaded.forward_full(x), atol=1e-6)


def test_modern_checkpoint_still_loads(tmp_path):
    torch.manual_seed(1)
    model = ScratchGPTKV(vocab_size=32, d_model=16, layers=1, heads=2, seq=8).eval()
    path = tmp_path / "v4_style.pt"
    torch.save({"model": model.state_dict(), "config": {"vocab_size": 32, "dim": 16, "layers": 1, "heads": 2, "seq": 8}}, path)
    loaded, _ = load_kv_model(str(path), device="cpu")
    x = torch.randint(0, 32, (1, 4))
    with torch.no_grad():
        assert torch.allclose(model.forward_full(x), loaded.forward_full(x), atol=1e-6)
