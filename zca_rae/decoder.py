"""Frozen decoder for DINOv2 tokens -> 256x256 image. SKELETON.

Two paths (scripts/s00_setup_decoder.py decides which, CODE_PLAN §4/s00):

A. Official RAE decoder (preferred): load checkpoint from bytetriper/RAE
   release/HF hub for the DINOv2-B encoder. Wrap so the interface below holds.

B. Fallback ViTDecoder trained by us (L1 + 0.5*LPIPS(vgg), 100k steps, bs 256,
   lr 2e-4 cosine, AdamW). Both experiment arms share whichever decoder exists,
   so relative conclusions are unaffected. Record the chosen path in NOTES.md.

Interface contract (used by s03 eval / s04 sample):
    class Decoder(nn.Module):
        def forward(tokens: (B, 256, 768) RAW z-space) -> img (B, 3, 256, 256) in [-1, 1]
IMPORTANT: the decoder consumes RAW z (un-whitened). Generation pipeline is
    y --Whitener.inverse--> z --Decoder--> img.

ViTDecoder architecture (fallback):
  - input proj Linear(768 -> 768), add learned 2D pos emb (16x16)
  - 12 pre-norm transformer blocks, width 768, heads 12, mlp_ratio 4
  - head: LayerNorm + Linear(768 -> 16*16*3), unpatchify to (3, 256, 256), tanh
"""

from __future__ import annotations

import torch
from einops import rearrange
from torch import nn
from torch.utils.checkpoint import checkpoint

from .utils import DATA_ROOT


class ViTDecoder(nn.Module):
    def __init__(self, token_dim: int = 768, depth: int = 12, width: int = 768):
        super().__init__()
        self.token_dim = token_dim
        self.width = width
        self.input_proj = nn.Linear(token_dim, width)
        self.pos_embed = nn.Parameter(torch.zeros(1, 256, width))
        layer = nn.TransformerEncoderLayer(
            d_model=width,
            nhead=12,
            dim_feedforward=width * 4,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.blocks = nn.TransformerEncoder(layer, num_layers=depth)
        self.norm = nn.LayerNorm(width)
        self.head = nn.Linear(width, 16 * 16 * 3)
        nn.init.trunc_normal_(self.pos_embed, std=0.02)

    def forward(self, tokens: torch.Tensor, checkpoint_blocks: bool = False) -> torch.Tensor:
        assert tokens.shape[1:] == (256, self.token_dim), tokens.shape
        x = self.input_proj(tokens.float()) + self.pos_embed
        if checkpoint_blocks and self.training and x.requires_grad:
            for block in self.blocks.layers:
                x = checkpoint(block, x, use_reentrant=False, preserve_rng_state=False)
            if self.blocks.norm is not None:
                x = self.blocks.norm(x)
        else:
            x = self.blocks(x)
        patches = self.head(self.norm(x))
        img = rearrange(patches, "b (h w) (p q c) -> b c (h p) (w q)", h=16, w=16, p=16, q=16, c=3)
        return torch.tanh(img)


class OfficialRAEDecoder(nn.Module):
    """Wrap Diffusers AutoencoderRAE decoder so it consumes raw DINO tokens."""

    def __init__(self, model_id_or_path: str, device: str = "cuda"):
        super().__init__()
        from diffusers import AutoencoderRAE

        from .encoder import load_rae_strict

        self.rae = load_rae_strict(model_id_or_path)
        self.rae.requires_grad_(False)
        self.to(device)

    @torch.no_grad()
    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        assert tokens.shape[1:] == (256, 768), tokens.shape
        with torch.autocast(device_type=tokens.device.type, dtype=torch.bfloat16, enabled=tokens.is_cuda):
            logits = self.rae.decoder(tokens.float(), return_dict=True).logits
            img01 = self.rae.decoder.unpatchify(logits)
            img01 = self.rae._denormalize_image(img01)
        return img01.float().clamp(0, 1).mul(2.0).sub(1.0)


class ProjOfficialDecoder(nn.Module):
    """Decode r-dim projected latents through the OFFICIAL decoder by embedding
    back into raw token space (pseudo-inverse of P; zero-fill of the deleted
    complement). For the PCA t0 arm the quality ceiling is the measured band
    curve (r=192: rFID 7.72, top-1 82.1%) — no decoder training needed."""

    def __init__(self, proj_arm: str, device: str = "cuda"):
        super().__init__()
        proj = torch.load(DATA_ROOT / "tokenizer" / proj_arm / "proj.pt",
                          map_location="cpu", weights_only=True)
        if "P_inv" in proj:
            # std-metric right-inverse saved by s21 finalize (validated band path)
            self.register_buffer("embed", proj["P_inv"].T.float())     # (r,768)
        else:
            p = proj["P"].double()
            self.register_buffer("embed", torch.linalg.pinv(p).T.float())
        self.register_buffer("mu", proj["mu"].float().view(1, 1, -1))
        self.official = load_decoder(device=device)
        self.to(device)

    @torch.no_grad()
    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        z = self.mu + tokens.float() @ self.embed
        return self.official(z)


def load_proj_decoder(proj_arm: str, device: str = "cuda") -> nn.Module:
    """U-campaign phase 3: ViTDecoder trained by s21 on r-dim projected latents.
    Consumes RAW projected latents y_r (un-whitened), returns img in [-1, 1]."""
    ckpt_path = DATA_ROOT / "tokenizer" / proj_arm / "last.pt"
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model = ViTDecoder(token_dim=int(ckpt["r"]))
    model.load_state_dict(ckpt["decoder"])
    model.eval().requires_grad_(False)
    return model.to(device)


def load_decoder(device: str = "cuda") -> nn.Module:
    """Load whichever decoder s00 installed under DATA_ROOT/decoder/ (official/
    or fallback/last.pt). Error out with a clear message if neither exists."""
    decoder_root = DATA_ROOT / "decoder"
    official = decoder_root / "official"
    fallback = decoder_root / "fallback" / "last.pt"
    prefer_fallback = (decoder_root / "USE_FALLBACK").exists()
    if prefer_fallback and fallback.exists():
        model = ViTDecoder()
        ckpt = torch.load(fallback, map_location="cpu", weights_only=False)
        state = ckpt.get("model", ckpt)
        model.load_state_dict(state)
        model.eval().requires_grad_(False)
        return model.to(device)
    if official.exists():
        return OfficialRAEDecoder(str(official), device=device)
    if fallback.exists():
        model = ViTDecoder()
        ckpt = torch.load(fallback, map_location="cpu", weights_only=False)
        state = ckpt.get("model", ckpt)
        model.load_state_dict(state)
        model.eval().requires_grad_(False)
        return model.to(device)
    raise FileNotFoundError(
        f"no decoder found under {DATA_ROOT / 'decoder'}. Run scripts/s00_setup_decoder.py first."
    )


def load_rae_decoder(kind: str = "dinov2", device: str = "cuda") -> nn.Module:
    """Frozen official decoder paired with latent kind dinov2 | mae | siglip2
    (raw 256x768 tokens -> img in [-1, 1]). dinov2 keeps load_decoder's rules."""
    if kind == "dinov2":
        return load_decoder(device=device)
    from .encoder import rae_source

    return OfficialRAEDecoder(rae_source(kind), device=device)
