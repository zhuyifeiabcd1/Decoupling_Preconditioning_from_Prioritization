"""Checkpoint-compatible timm-style attention with an explicit SDPA backend.

Production configs force one CUDA kernel and never fall back:
``efficient`` (FP32 Q/K/V, memory-efficient SDPA; the fp32/TF32 recipe of the
paper's 400k runs, whose timm attention could not use Flash in FP32) or
``flash`` (BF16 Q/K/V). ``math`` exists solely for explicit CPU/reference
checks; legacy configs may choose ``auto``.
"""
from __future__ import annotations

from contextlib import nullcontext
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel


class Attention(nn.Module):
    def __init__(self, dim, num_heads=8, qkv_bias=False, backend="auto"):
        super().__init__()
        if dim % num_heads:
            raise ValueError("hidden size must be divisible by heads")
        if backend not in {"flash", "efficient", "math", "auto"}:
            raise ValueError(f"unknown attention backend: {backend}")
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.backend = backend
        self.qkv = nn.Linear(dim, 3 * dim, bias=qkv_bias)
        self.proj = nn.Linear(dim, dim)
        self.last_execution = None

    def forward(self, x):
        b, n, c = x.shape
        q, k, v = self.qkv(x).reshape(b, n, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4).unbind(0)
        if self.backend == "flash":
            if not q.is_cuda or q.dtype != torch.bfloat16:
                raise RuntimeError(
                    "flash mode requires CUDA BF16 Q/K/V. Use BF16 autocast; "
                    "no attention fallback is permitted."
                )
            context = sdpa_kernel(backends=[SDPBackend.FLASH_ATTENTION])
        elif self.backend == "efficient":
            if not q.is_cuda or q.dtype != torch.float32:
                raise RuntimeError(
                    "efficient mode requires CUDA FP32 Q/K/V. Disable autocast; "
                    "no attention fallback is permitted."
                )
            context = sdpa_kernel(backends=[SDPBackend.EFFICIENT_ATTENTION])
        elif self.backend == "math":
            context = sdpa_kernel(backends=[SDPBackend.MATH])
        else:
            context = nullcontext()
        # With a single backend enabled, an unsupported input/build fails.
        with context:
            out = F.scaled_dot_product_attention(q, k, v, dropout_p=0.0, is_causal=False)
        if self.last_execution is None:
            self.last_execution = {
                "requested_backend": self.backend,
                "flash_only_completed_forward": self.backend == "flash",
                "forced_backend_completed_forward": self.backend in {"flash", "efficient"},
                "qkv_dtype": str(q.dtype), "device": str(q.device),
                "head_dim": self.head_dim, "tokens": n,
            }
        return self.proj(out.transpose(1, 2).reshape(b, n, c))


class Mlp(nn.Module):
    """The original timm Mlp's two linear layers; identical parameter names."""
    def __init__(self, in_features, hidden_features, act_layer=nn.GELU, drop=0.0):
        super().__init__()
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = act_layer()
        self.drop1 = nn.Dropout(drop)
        self.fc2 = nn.Linear(hidden_features, in_features)
        self.drop2 = nn.Dropout(drop)

    def forward(self, x):
        return self.drop2(self.fc2(self.drop1(self.act(self.fc1(x)))))
