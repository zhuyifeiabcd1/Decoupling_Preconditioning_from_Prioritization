"""CPU contracts; no real data, CUDA, large-model allocation or training job."""
from copy import deepcopy
from pathlib import Path
import math
import pytest
import torch
from torch import nn

from zca_rae.attention import Attention
from zca_rae.dit import DiT
from zca_rae.loss_weight import SpectralWeighter
from zca_rae.rebuttal_training import (
    ReplayImages, epoch_indices, validate_config, lr_at, draw_flow_batch,
    accumulate_gradients, ForeachEMA, TrainState, optimizer_step,
    save_checkpoint, restore_checkpoint,
)
from zca_rae.utils import load_config

ROOT = Path(__file__).resolve().parents[1]
torch.set_num_threads(2)


def test_production_configs_and_pair_parity():
    for scale in ["b", "l"]:
        eq = load_config(ROOT / f"configs/rebuttal_{scale}_equal_bf16.yaml")
        cov = load_config(ROOT / f"configs/rebuttal_{scale}_covalign_bf16.yaml")
        validate_config(eq); validate_config(cov)
        assert eq["train"]["precision"] == "bf16"
        assert eq["model"]["attention_backend"] == "flash"
        eq.pop("run_id"); cov.pop("run_id")
        eq.pop("loss_weight"); cov.pop("loss_weight")
        assert eq == cov


def test_L_parameter_count_without_allocating_weights():
    with torch.device("meta"):
        m = DiT(hidden=1024, depth=24, heads=16, attention_backend="flash")
    assert sum(p.numel() for p in m.parameters()) == 459365120
    assert len(m.blocks) == 24


def test_attention_matches_explicit_original_formula_and_gradients():
    torch.manual_seed(3)
    attention = Attention(16, num_heads=4, qkv_bias=True, backend="math").double()
    x = torch.randn(2, 7, 16, dtype=torch.float64, requires_grad=True)
    output = attention(x)
    q, k, v = attention.qkv(x).reshape(2, 7, 3, 4, 4).permute(2, 0, 3, 1, 4).unbind(0)
    ref = ((q * (4 ** -0.5)) @ k.transpose(-2, -1)).softmax(-1) @ v
    ref = attention.proj(ref.transpose(1, 2).reshape(2, 7, 16))
    torch.testing.assert_close(output, ref, atol=1e-12, rtol=1e-12)
    grad1 = torch.autograd.grad(output.square().sum(), [x, attention.qkv.weight], retain_graph=True)
    grad2 = torch.autograd.grad(ref.square().sum(), [x, attention.qkv.weight])
    for a, b in zip(grad1, grad2):
        torch.testing.assert_close(a, b, atol=1e-11, rtol=1e-11)


def test_flash_mode_never_silently_falls_back_on_CPU():
    m = Attention(16, num_heads=4, backend="flash")
    with pytest.raises(RuntimeError, match="requires CUDA BF16"):
        m(torch.randn(2, 4, 16))


class TinyFlow(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1, self.fc2 = nn.Linear(4, 9), nn.Linear(9, 4)

    def forward(self, x, t, labels):
        return self.fc2(torch.tanh(self.fc1(x))) + t[:, None, None] * 0.1


def metric():
    return SpectralWeighter("fixed_profile", basis=torch.eye(4), w=torch.tensor([0.1, 0.3, 1.0, 2.6]))


@pytest.mark.parametrize("weighted", [False, True])
def test_accumulated_gradient_matches_global_mean(weighted):
    torch.manual_seed(4)
    full = TinyFlow(); chunk = deepcopy(full)
    y = torch.randn(5, 3, 4)
    t, noise, labels = draw_flow_batch(y, torch.arange(5), 0.1, torch.Generator().manual_seed(7))
    w = metric() if weighted else None
    a = accumulate_gradients(full, y, t, noise, labels, 5, w, precision="fp32")
    b = accumulate_gradients(chunk, y, t, noise, labels, 2, w, precision="fp32")
    torch.testing.assert_close(a, b)
    for p, q in zip(full.parameters(), chunk.parameters()):
        assert p.grad.abs().sum() > 0
        torch.testing.assert_close(p.grad, q.grad, rtol=3e-6, atol=3e-7)


def test_spectral_loss_reduction_stays_FP32_under_BF16_autocast():
    class Spy:
        def loss(self, err, progress):
            assert err.dtype == torch.float32
            assert not torch.is_autocast_enabled("cpu")
            projection = err @ torch.eye(4)
            assert projection.dtype == torch.float32
            return projection.square().mean()
    y = torch.randn(2, 3, 4)
    t, noise, labels = draw_flow_batch(y, torch.arange(2), 0.1, torch.Generator().manual_seed(8))
    loss = accumulate_gradients(TinyFlow(), y, t, noise, labels, 1, Spy(), precision="bf16")
    assert loss.dtype == torch.float32 and torch.isfinite(loss)


class Images:
    def __len__(self): return 12
    def __getitem__(self, idx): return torch.arange(6).reshape(1, 2, 3).float() + idx, idx


def test_data_cursor_and_flips_replay_after_restart():
    ep, all_indices = epoch_indices(12, 4, 9, 0)
    ep2, remaining = epoch_indices(12, 4, 9, 8)
    assert ep == ep2 == 0 and remaining == all_indices[8:]
    before = ReplayImages(Images(), 9, ep)
    torch.manual_seed(999)
    after = ReplayImages(Images(), 9, ep2)
    for i in remaining:
        assert torch.equal(before[i][0], after[i][0])
    assert epoch_indices(12, 4, 9, 12)[0] == 1


def test_schedule_horizon_does_not_change_at_midpoint_stop():
    cfg = load_config(ROOT / "configs/rebuttal_l_equal_bf16.yaml")
    assert lr_at(cfg, 99999) == pytest.approx(2e-5, abs=1e-12)
    assert lr_at(cfg, 50000) > 1e-4
    assert lr_at(cfg, 0) == pytest.approx(2e-4 / 4000)


def make_training():
    m = TinyFlow()
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3, betas=(0.9, 0.95), weight_decay=0)
    return m, opt, ForeachEMA(m, decay=0.9), TrainState(), torch.Generator().manual_seed(77)


def small_update(parts, cfg):
    model, opt, ema, state, gen = parts
    y = torch.arange(24).reshape(2, 3, 4).float() / 20
    t, noise, labels = draw_flow_batch(y, torch.arange(2), 0.1, gen)
    opt.zero_grad(set_to_none=True)
    accumulate_gradients(model, y, t, noise, labels, 1, metric(), precision="fp32")
    optimizer_step(model, opt, ema, state, cfg["train"])


def test_exact_resume_preserves_Adam_EMA_rng_cursor_and_guard(tmp_path):
    cfg = {"train": {"grad_clip": 1.0, "grad_skip_factor": 4.0, "grad_skip_warmup": 0, "batch_size": 2}}
    torch.manual_seed(11)
    parts = make_training()
    small_update(parts, cfg); small_update(parts, cfg)
    m, opt, ema, state, gen = parts
    save_checkpoint(tmp_path / "last.pt", m, ema, opt, state, cfg, gen, metric(), "data-v1")
    small_update(parts, cfg)
    torch.manual_seed(123)
    m2, opt2, ema2, _, gen2 = make_training()
    state2 = restore_checkpoint(tmp_path / "last.pt", m2, ema2, opt2, cfg, gen2, metric(), "data-v1")
    small_update((m2, opt2, ema2, state2, gen2), cfg)
    assert state == state2
    for p, q in zip(m.parameters(), m2.parameters()):
        torch.testing.assert_close(p, q, atol=0, rtol=0)
    for name in ema.shadow:
        torch.testing.assert_close(ema.shadow[name], ema2.shadow[name], atol=0, rtol=0)
    assert torch.equal(gen.get_state(), gen2.get_state())
    with pytest.raises(ValueError, match="mismatch"):
        restore_checkpoint(tmp_path / "last.pt", m2, ema2, opt2, cfg, gen2, metric(), "changed-data")
    with pytest.raises(ValueError, match="mismatch"):
        restore_checkpoint(tmp_path / "last.pt", m2, ema2, opt2, {"train": cfg["train"], "changed_metric": True}, gen2, metric(), "data-v1")


def test_nonfinite_gradient_is_skipped_without_moving_parameters():
    m, opt, ema, state, _ = make_training()
    original = deepcopy(m.state_dict())
    for p in m.parameters(): p.grad = torch.full_like(p, float("nan"))
    _, skipped = optimizer_step(m, opt, ema, state, {"grad_clip": 1.0, "grad_skip_factor": 4,
                                                    "grad_skip_warmup": 1000, "batch_size": 2})
    assert skipped and state.updates == 0 and state.skipped_steps == 1
    assert state.samples_seen == 2 and state.grad_ema is None
    for name, value in m.state_dict().items(): assert torch.equal(value, original[name])


def test_activation_checkpoint_matches_eager_model():
    torch.manual_seed(14)
    m = DiT(in_dim=4, hidden=16, depth=2, heads=4, num_classes=3, attention_backend="math")
    with torch.no_grad():
        m.final_layer.linear.weight.normal_(std=0.05)
        for block in m.blocks: block.adaLN_modulation[-1].weight.normal_(std=0.05)
    cp = deepcopy(m); cp.checkpoint_blocks = True
    x, t, labels = torch.randn(2, 256, 4), torch.rand(2), torch.tensor([1, 2])
    a, b = m(x, t, labels), cp(x, t, labels)
    torch.testing.assert_close(a, b)
    a.square().mean().backward(); b.square().mean().backward()
    for p, q in zip(m.parameters(), cp.parameters()):
        torch.testing.assert_close(p.grad, q.grad)
