"""Explicit H200 gate for the fp32/TF32 + forced efficient-attention recipe. Skipped by default."""
import os
import pytest
import torch
from zca_rae.dit import DiT
from zca_rae.rebuttal_training import accumulate_gradients, draw_flow_batch

pytestmark = pytest.mark.skipif(os.environ.get("RUN_REBUTTAL_CUDA_ACCEPTANCE") != "1",
                                reason="GPU execution has not been requested")


def test_real_FP32_efficient_forward_backward_and_kernel_trace():
    assert torch.cuda.is_available()
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.set_float32_matmul_precision("high")
    m = DiT(in_dim=16, hidden=128, depth=2, heads=2, attention_backend="efficient").cuda()
    with torch.no_grad(): m.final_layer.linear.weight.normal_(std=0.02)
    y = torch.randn(2, 256, 16, device="cuda")
    t, noise, labels = draw_flow_batch(y, torch.tensor([1, 2], device="cuda"), 0.1,
                                       torch.Generator(device="cuda").manual_seed(7))
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                           torch.profiler.ProfilerActivity.CUDA]) as prof:
        loss = accumulate_gradients(m, y, t, noise, labels, 1, precision="fp32")
    assert torch.isfinite(loss)
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in m.parameters())
    names = [e.key for e in prof.key_averages()]
    assert any("efficient_attention" in n and "backward" not in n for n in names), names
    assert any("efficient_attention" in n and "backward" in n for n in names), names
    assert not any("_scaled_dot_product_attention_math" in n for n in names), names
    assert not any("flash_attention" in n for n in names), names
    assert all(b.attn.last_execution["qkv_dtype"] == "torch.float32" for b in m.blocks)
    opt = torch.optim.AdamW(m.parameters(), lr=2e-4, fused=True)
    torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
    opt.step()
    assert all(p.dtype == torch.float32 for p in m.parameters())
    assert all(s["exp_avg"].dtype == torch.float32 and s["exp_avg_sq"].dtype == torch.float32
               for s in opt.state.values())
