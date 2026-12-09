"""Rectified-flow matching in whitened latent coordinates.

★ FULLY IMPLEMENTED — do not modify the math. See CODE_PLAN.md §3.2.

Convention: t=0 is DATA, t=1 is NOISE.
    x_t = (1 - t) * y + t * eps,   eps ~ N(0, I)
    target velocity v* = dx_t/dt = eps - y
Sampling integrates t: 1 -> 0 with Euler steps:
    x_{t - dt} = x_t - dt * v(x_t, t, c)
Time shift (frozen after R004): t_shifted = alpha * t / (1 + (alpha - 1) * t).
"""

from __future__ import annotations

import torch


def sample_t(batch: int, device, kind: str = "uniform", generator=None) -> torch.Tensor:
    """t in (0, 1), shape (B,). kind: uniform | lognorm (logit-normal(0,1))."""
    if kind == "uniform":
        return torch.rand(batch, device=device, generator=generator)
    if kind == "lognorm":
        n = torch.randn(batch, device=device, generator=generator)
        return torch.sigmoid(n)
    raise ValueError(kind)


def training_loss(
    model: torch.nn.Module,
    y: torch.Tensor,
    labels: torch.Tensor,
    t_kind: str = "uniform",
    generator=None,
    weighter=None,
    progress: float = 0.0,
) -> torch.Tensor:
    """Flow-matching loss; plain MSE unless a SpectralWeighter is given.

    y: (B, N, D) whitened tokens; labels: (B,) int64 class ids (null id allowed).
    model(x_t, t, labels) -> v_hat with shape (B, N, D).
    weighter: optional zca_rae.loss_weight.SpectralWeighter; progress = step /
    total_steps drives its gamma schedule. weighter=None is byte-identical to
    the original locked behavior (RNG consumption unchanged either way).
    """
    b = y.shape[0]
    t = sample_t(b, y.device, t_kind, generator)      # (B,)
    eps = torch.randn(y.shape, device=y.device, dtype=y.dtype, generator=generator)
    t_ = t.view(b, 1, 1)
    x_t = (1.0 - t_) * y + t_ * eps
    v_target = eps - y
    v_hat = model(x_t, t, labels)
    err = v_hat - v_target
    if weighter is None:
        return torch.mean(err**2)
    return weighter.loss(err, progress)


def shift_t(t: torch.Tensor, alpha: float) -> torch.Tensor:
    """Time-shift reparameterization; alpha=1 is identity."""
    return alpha * t / (1.0 + (alpha - 1.0) * t)


@torch.no_grad()
def euler_sample(
    model: torch.nn.Module,
    shape: tuple,
    labels: torch.Tensor,
    steps: int = 50,
    cfg_scale: float = 1.0,
    null_label: int = 1000,
    shift_alpha: float = 1.0,
    device: str = "cuda",
    generator=None,
) -> torch.Tensor:
    """Euler sampler in whitened space. Returns y_0 with `shape` = (B, N, D).

    cfg_scale=1.0 means NO classifier-free guidance (single forward per step).
    """
    b = shape[0]
    x = torch.randn(shape, device=device, generator=generator)
    # uniform grid on [0,1], then shifted; integrate from t=1 down to t=0
    grid = torch.linspace(1.0, 0.0, steps + 1, device=device)
    grid = shift_t(grid, shift_alpha)
    for i in range(steps):
        t_cur, t_next = grid[i], grid[i + 1]
        dt = t_cur - t_next  # positive
        t_vec = torch.full((b,), t_cur.item(), device=device)
        if cfg_scale == 1.0:
            v = model(x, t_vec, labels)
        else:
            null = torch.full_like(labels, null_label)
            v_cond = model(x, t_vec, labels)
            v_uncond = model(x, t_vec, null)
            v = v_uncond + cfg_scale * (v_cond - v_uncond)
        x = x - dt * v
    return x
