"""EMA of model weights. SKELETON (standard; keep it simple).

Contract:
    ema = EMA(model, decay=0.9999)   # deep-copies params to fp32 shadow
    ema.update(model)                # every optimizer step
    with ema.swap(model): ...        # context manager: load shadow weights for
                                     # eval/sampling, restore originals on exit
    ema.state_dict() / load_state_dict()  # for checkpointing
"""

from __future__ import annotations

from contextlib import contextmanager

import torch
from torch import nn


class EMA:
    def __init__(self, model: nn.Module, decay: float = 0.9999):
        self.decay = float(decay)
        self.shadow = {
            name: p.detach().float().clone()
            for name, p in model.named_parameters()
            if p.requires_grad
        }

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        params = dict(model.named_parameters())
        for name, avg in self.shadow.items():
            if name not in params:
                raise KeyError(f"EMA parameter missing from model: {name}")
            p = params[name].detach()
            if avg.device != p.device:
                avg = avg.to(device=p.device)
                self.shadow[name] = avg
            avg.mul_(self.decay).add_(p.float(), alpha=1.0 - self.decay)

    @contextmanager
    def swap(self, model: nn.Module):
        params = dict(model.named_parameters())
        backup = {}
        try:
            for name, avg in self.shadow.items():
                if name not in params:
                    raise KeyError(f"EMA parameter missing from model: {name}")
                p = params[name]
                backup[name] = p.detach().clone()
                p.data.copy_(avg.to(device=p.device, dtype=p.dtype))
            yield
        finally:
            for name, value in backup.items():
                params[name].data.copy_(value)

    def state_dict(self) -> dict:
        return {"decay": self.decay, "shadow": self.shadow}

    def load_state_dict(self, sd: dict) -> None:
        self.decay = float(sd["decay"])
        self.shadow = {k: v.detach().float().clone() for k, v in sd["shadow"].items()}
