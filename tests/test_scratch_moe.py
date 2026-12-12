import torch

from src.scratch_moe import MoEConfig, MoEFeedForward, ScratchMoEGPT, insept_moe_big_config, estimate_params_on_meta


def test_moe_ffn_sparse_top1_routing_and_backward():
    torch.manual_seed(0); m = MoEFeedForward(8, 32, num_experts=4, top_k=1); x = torch.randn(2, 3, 8); y = m(x); assert y.shape == x.shape; assert float(m.aux_loss) >= 0
    # Force expert 0 at probability ~1; output should equal expert 0.
    m.router.weight.data.zero_(); m.router.bias.data.fill_(-20); m.router.bias.data[0] = 20; expected = m.experts[0](x); actual = m(x); assert torch.max(torch.abs(expected - actual)).item() < 1e-5
    (actual.sum() + m.aux_loss).backward(); assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in m.experts[0].parameters()); assert any(p.grad is not None for p in m.router.parameters())


def test_moe_topk_and_aux_balancing():
    m = MoEFeedForward(8, 32, num_experts=4, top_k=2); x = torch.randn(4, 5, 8); _ = m(x); assert m.top_k == 2; assert m.last_router_probs is not None and m.last_router_probs.shape == (20, 4); assert float(m.aux_loss) >= 0
    # Uniform router + uniform dispatch is balanced-ish; loss exists.
    m.router.weight.data.zero_(); m.router.bias.data.zero_(); _ = m(x); print('aux', float(m.aux_loss))


def test_scratch_moe_model_checkpoint_and_larger_config(tmp_path):
    cfg = MoEConfig(vocab_size=128, dim=32, layers=2, heads=4, seq=32, num_experts=4, top_k=1); m = ScratchMoEGPT(cfg); ids = torch.randint(0, 128, (2, 16)); logits = m(ids); assert logits.shape == (2, 16, 128); loss = m.total_loss(ids, ids); loss.backward(); print('n_params', m.n_params()); print('router_util', m.router_utilization()); p = tmp_path / "m.pt"; torch.save({"model": m.state_dict(), "config": cfg.__dict__, "architecture": "ScratchMoEGPT", "note": "test"}, p); ck = torch.load(p, map_location="cpu", weights_only=True); m2 = ScratchMoEGPT(MoEConfig(**ck["config"])); m2.load_state_dict(ck["model"], strict=True)
    big = insept_moe_big_config(); print('big total params', estimate_params_on_meta(big)); assert estimate_params_on_meta(big) > 186_069_504; assert estimate_params_on_meta(big) > 285_841_408; assert big.num_experts == 4 and big.top_k == 1
