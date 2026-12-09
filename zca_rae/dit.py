"""Token-space DiT-B for flow matching. SKELETON — CODE_PLAN §3.3.

Adapt facebookresearch/DiT models.py, REMOVING patchify/unpatchify (inputs are
already tokens). Keep DiT's blocks, adaLN-Zero conditioning, and its exact
initialization scheme (zero-init adaLN modulation + zero-init final linear).

Contract:
    DiT(in_dim, hidden=768, depth=12, heads=12, num_classes=1000)
    forward(x: (B, 256, in_dim), t: (B,) float in [0,1], y: (B,) int64 labels
            where label NULL_CLASS_ID = 1000 is the CFG null)
        -> v_hat (B, 256, in_dim)

Details that MUST match:
- input_proj: Linear(in_dim -> hidden). in_dim=768 for RAE arms, 16 for VAE arm.
- pos emb: fixed 2D sin-cos for a 16x16 grid, NOT learned (DiT's
  get_2d_sincos_pos_embed).
- timestep embedding: DiT's sinusoidal TimestepEmbedder; feed t*1000.0 so the
  frequencies operate in their designed range.
- class embedding: nn.Embedding(num_classes + 1, hidden); index 1000 = null.
  Label dropout happens in the TRAINING LOOP (s03), not inside the model.
- conditioning vector c = t_emb + y_emb, drives adaLN-Zero in every block and
  the final layer.
- final layer: adaLN-modulated LayerNorm + Linear(hidden -> in_dim), zero-init.
- variant "learned" (R011 only): a LearnedAffineWrapper module owning
  W (in_dim x in_dim, init=I) and b (init=0), applied as y=W(z-mu_hat)+b before
  the DiT and inverted with torch.linalg.solve after sampling; mu_hat is the
  (constant) mu from the diag whitener. Implement as a separate wrapper class
  here, keeping DiT itself byte-identical.
"""

from __future__ import annotations

import math

import numpy as np
import torch
from torch import nn
from .attention import Attention, Mlp
from torch.utils.checkpoint import checkpoint


def modulate(x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    return x * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)


def get_1d_sincos_pos_embed(embed_dim: int, pos: np.ndarray) -> np.ndarray:
    assert embed_dim % 2 == 0
    omega = np.arange(embed_dim // 2, dtype=np.float64)
    omega /= embed_dim / 2.0
    omega = 1.0 / (10000 ** omega)
    out = np.einsum("m,d->md", pos.reshape(-1), omega)
    return np.concatenate([np.sin(out), np.cos(out)], axis=1)


def get_2d_sincos_pos_embed(embed_dim: int, grid_size: int) -> np.ndarray:
    assert embed_dim % 2 == 0
    grid_h = np.arange(grid_size, dtype=np.float64)
    grid_w = np.arange(grid_size, dtype=np.float64)
    grid = np.meshgrid(grid_w, grid_h)
    grid = np.stack(grid, axis=0).reshape(2, 1, grid_size, grid_size)
    emb_h = get_1d_sincos_pos_embed(embed_dim // 2, grid[0])
    emb_w = get_1d_sincos_pos_embed(embed_dim // 2, grid[1])
    return np.concatenate([emb_h, emb_w], axis=1)


class TimestepEmbedder(nn.Module):
    def __init__(self, hidden: int, freq_dim: int = 256):
        super().__init__()
        self.freq_dim = freq_dim
        self.mlp = nn.Sequential(
            nn.Linear(freq_dim, hidden, bias=True),
            nn.SiLU(),
            nn.Linear(hidden, hidden, bias=True),
        )

    @staticmethod
    def timestep_embedding(t: torch.Tensor, dim: int, max_period: int = 10000) -> torch.Tensor:
        half = dim // 2
        freqs = torch.exp(
            -math.log(max_period)
            * torch.arange(start=0, end=half, dtype=torch.float32, device=t.device)
            / half
        )
        args = t[:, None].float() * freqs[None]
        emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        if dim % 2:
            emb = torch.cat([emb, torch.zeros_like(emb[:, :1])], dim=-1)
        return emb

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        return self.mlp(self.timestep_embedding(t, self.freq_dim).to(dtype=self.mlp[0].weight.dtype))


class DiTBlock(nn.Module):
    def __init__(self, hidden: int, heads: int, mlp_ratio: float = 4.0, attention_backend: str = "auto"):
        super().__init__()
        self.norm1 = nn.LayerNorm(hidden, elementwise_affine=False, eps=1e-6)
        self.attn = Attention(hidden, num_heads=heads, qkv_bias=True, backend=attention_backend)
        self.norm2 = nn.LayerNorm(hidden, elementwise_affine=False, eps=1e-6)
        mlp_hidden = int(hidden * mlp_ratio)
        approx_gelu = lambda: nn.GELU(approximate="tanh")
        self.mlp = Mlp(in_features=hidden, hidden_features=mlp_hidden, act_layer=approx_gelu, drop=0)
        self.adaLN_modulation = nn.Sequential(nn.SiLU(), nn.Linear(hidden, 6 * hidden, bias=True))

    def forward(self, x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = (
            self.adaLN_modulation(c).chunk(6, dim=1)
        )
        x = x + gate_msa.unsqueeze(1) * self.attn(modulate(self.norm1(x), shift_msa, scale_msa))
        x = x + gate_mlp.unsqueeze(1) * self.mlp(modulate(self.norm2(x), shift_mlp, scale_mlp))
        return x


class FinalLayer(nn.Module):
    def __init__(self, hidden: int, out_dim: int):
        super().__init__()
        self.norm_final = nn.LayerNorm(hidden, elementwise_affine=False, eps=1e-6)
        self.linear = nn.Linear(hidden, out_dim, bias=True)
        self.adaLN_modulation = nn.Sequential(nn.SiLU(), nn.Linear(hidden, 2 * hidden, bias=True))

    def forward(self, x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        shift, scale = self.adaLN_modulation(c).chunk(2, dim=1)
        x = modulate(self.norm_final(x), shift, scale)
        return self.linear(x)


class DiT(nn.Module):
    def __init__(self, in_dim: int = 768, hidden: int = 768, depth: int = 12,
                 heads: int = 12, num_classes: int = 1000,
                 attention_backend: str = "auto", checkpoint_blocks: bool = False):
        super().__init__()
        self.in_dim = in_dim
        self.hidden = hidden
        self.depth = depth
        self.heads = heads
        self.num_classes = num_classes
        self.num_tokens = 256
        self.checkpoint_blocks = checkpoint_blocks

        self.input_proj = nn.Linear(in_dim, hidden, bias=True)
        self.t_embedder = TimestepEmbedder(hidden)
        self.y_embedder = nn.Embedding(num_classes + 1, hidden)
        pos_embed = get_2d_sincos_pos_embed(hidden, int(self.num_tokens ** 0.5))
        self.register_buffer("pos_embed", torch.from_numpy(pos_embed).float().unsqueeze(0), persistent=True)
        self.blocks = nn.ModuleList([DiTBlock(hidden, heads, mlp_ratio=4.0, attention_backend=attention_backend) for _ in range(depth)])
        self.final_layer = FinalLayer(hidden, in_dim)
        self.initialize_weights()

    def initialize_weights(self) -> None:
        def basic_init(module: nn.Module) -> None:
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)

        self.apply(basic_init)
        nn.init.xavier_uniform_(self.input_proj.weight)
        nn.init.constant_(self.input_proj.bias, 0)
        nn.init.normal_(self.y_embedder.weight, std=0.02)
        nn.init.normal_(self.t_embedder.mlp[0].weight, std=0.02)
        nn.init.normal_(self.t_embedder.mlp[2].weight, std=0.02)

        for block in self.blocks:
            nn.init.constant_(block.adaLN_modulation[-1].weight, 0)
            nn.init.constant_(block.adaLN_modulation[-1].bias, 0)
        nn.init.constant_(self.final_layer.adaLN_modulation[-1].weight, 0)
        nn.init.constant_(self.final_layer.adaLN_modulation[-1].bias, 0)
        nn.init.constant_(self.final_layer.linear.weight, 0)
        nn.init.constant_(self.final_layer.linear.bias, 0)

    def forward(self, x: torch.Tensor, t: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        assert x.dim() == 3 and x.shape[1] == self.num_tokens and x.shape[2] == self.in_dim, x.shape
        x = self.input_proj(x) + self.pos_embed.to(dtype=x.dtype, device=x.device)
        c = self.t_embedder(t.float() * 1000.0) + self.y_embedder(y)
        for block in self.blocks:
            if self.checkpoint_blocks and self.training and torch.is_grad_enabled():
                x = checkpoint(block, x, c, use_reentrant=False, preserve_rng_state=True)
            else:
                x = block(x, c)
        return self.final_layer(x, c)


class LearnedAffineWrapper(nn.Module):
    """R011 only. Trainable global affine pre-conditioner around a frozen-
    structure DiT. See docstring above. TODO(impl)."""

    def __init__(self, dit: DiT, in_dim: int, mu_hat: torch.Tensor):
        super().__init__()
        self.dit = dit
        self.in_dim = in_dim
        self.W = nn.Parameter(torch.eye(in_dim))
        self.b = nn.Parameter(torch.zeros(in_dim))
        self.register_buffer("mu_hat", mu_hat.float().reshape(in_dim))

    def precondition(self, z: torch.Tensor) -> torch.Tensor:
        return (z.float() - self.mu_hat) @ self.W.T + self.b

    def inverse(self, y: torch.Tensor) -> torch.Tensor:
        flat = (y.float() - self.b).reshape(-1, self.in_dim)
        solved = torch.linalg.solve(self.W, flat.T).T
        return solved.reshape_as(y) + self.mu_hat

    def forward(self, x: torch.Tensor, t: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        return self.dit(x, t, y)
