import torch

from src.dual_model import checkpoint_compatible, combine_logits, DualScratchKV
from src.scratch_kv_cache import ScratchGPTKV


def test_combine_logits_ensemble_and_vocab_split():
    a = torch.tensor([[1.0, 2.0, 3.0, 4.0]]); b = torch.tensor([[5.0, 6.0, 7.0, 8.0]])
    assert torch.equal(combine_logits(a, b, mode="ensemble", weight_a=.25), a * .25 + b * .75)
    assert torch.equal(combine_logits(a, b, mode="vocab_split", vocab_split=2), torch.tensor([[1., 2., 7., 8.]]))
    assert torch.equal(combine_logits(a, b, mode="vocab_split"), torch.tensor([[1., 2., 7., 8.]]))
    with __import__("pytest").raises(ValueError): combine_logits(a, b, mode="router")


def test_checkpoint_compatible_reports_weight_merge_truth(tmp_path):
    v = 32; pa = tmp_path / "a.pt"; pb = tmp_path / "b.pt"
    def save(p, d, **extra):
        m = ScratchGPTKV(v, d, 1, 4, 32).eval(); torch.save({"model": m.state_dict(), "config": {"vocab_size": v, "dim": d, "layers": 1, "heads": 4, "seq": 32}, **extra}, p)
    save(pa, 16); save(pb, 32)
    report = checkpoint_compatible(pa, pb); assert report["same_vocab_size"] and not report["same_hidden_size"] and not report["shared_state_merge_possible"]
    pb2 = tmp_path / "b2.pt"; save(pb2, 16); report2 = checkpoint_compatible(pa, pb2); assert report2["shared_state_merge_possible"]


def test_dual_scratch_modes(tmp_path):
    v = 32; cfg = {"vocab_size": v, "dim": 16, "layers": 1, "heads": 4, "seq": 32}; pa = tmp_path / "a.pt"; pb = tmp_path / "b.pt"
    ma = ScratchGPTKV(v, 16, 1, 4, 32); mb = ScratchGPTKV(v, 16, 1, 4, 32); torch.save({"model": ma.state_dict(), "config": cfg}, pa); torch.save({"model": mb.state_dict(), "config": cfg}, pb)
    for mode in ["ensemble", "vocab_split", "router"]:
        dual = DualScratchKV(pa, pb, device="cpu", mode=mode); out = dual.generate_ids([1, 2, 3], max_new_tokens=3, temperature=0.0); assert len(out) == 3 and all(0 <= x < v for x in out)
