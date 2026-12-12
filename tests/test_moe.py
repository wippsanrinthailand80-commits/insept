import torch

from src.moe import MoEOutput, PromptRouter, combine_experts, preferred_expert, prompt_features, train_router
from src.scratch_kv_cache import ScratchGPTKV


def test_prompt_features_and_combine():
    q = "[joy] สวัสดี 😊"; x = prompt_features(q); assert len(x) == 12 and all(isinstance(v, float) for v in x)
    a = torch.tensor([[1., 2.]]); b = torch.tensor([[3., 4.]]); assert torch.equal(combine_experts(a, b, [1, 0]), a); assert torch.equal(combine_experts(a, b, [0, 1]), b); assert torch.equal(combine_experts(a, b, [.5, .5]), (a + b) / 2); assert torch.equal(combine_experts(a, b, [1, 0], mode="top1"), a); assert torch.equal(combine_experts(a, b, [0, 1], mode="top1"), b)


def test_router_training_preferred_and_saved_outputs(tmp_path):
    rows = [
        {"query": "What is 2+2? Answer.", "preferred_expert": "b"},
        {"query": "Who is...?", "preferred_expert": "qa"},
        {"query": "[joy] *smiles* hello", "preferred_expert": "a"},
        {"query": "k1=1^2(1)|k2=4^3(2)", "preferred_expert": "original"},
    ] * 10
    r = PromptRouter(); hist = train_router(r, rows, epochs=100, lr=.05); assert len(hist) >= 3 and hist[-1] < hist[0]; assert r.weights("What is 2+2? Answer.")[1] > r.weights("What is 2+2? Answer.")[0]; assert abs(sum(r.weights("x")) - 1) < 1e-5
    p = tmp_path / "router.pt"; r.save(p, experts=["original", "qa"]); r2 = PromptRouter.load(p); assert r2.weights("What is 2+2? Answer.") == r.weights("What is 2+2? Answer.")


def test_preferred_expert_scores_real_outputs():
    assert preferred_expert({"query": "2+2?", "prediction_a": "no", "prediction_b": "4", "reference": "4"}) == 1; assert preferred_expert({"query": "x", "prediction_a": "hello", "prediction_b": "no", "reference": "hello"}) == 0; assert preferred_expert({"query": "x", "preferred": "original"}) == 0


def test_moe_two_experts(tmp_path):
    v = 32; cfg = {"vocab_size": v, "dim": 16, "layers": 1, "heads": 4, "seq": 32}; pa = tmp_path / "a.pt"; pb = tmp_path / "b.pt"; ma = ScratchGPTKV(v, 16, 1, 4, 32); mb = ScratchGPTKV(v, 16, 1, 4, 32); torch.save({"model": ma.state_dict(), "config": cfg}, pa); torch.save({"model": mb.state_dict(), "config": cfg}, pb); router = PromptRouter(); rp = tmp_path / "router.pt"; router.save(rp)
    moe = MoEOutput(pa, pb, rp, device="cpu", mode="soft"); out, weights = moe.generate_ids([1, 2, 3], "What?", max_new_tokens=3); assert len(out) == 3 and len(weights) == 2 and abs(sum(weights) - 1) < 1e-5; assert all(0 <= t < v for t in out)
