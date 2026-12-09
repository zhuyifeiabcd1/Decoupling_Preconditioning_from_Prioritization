"""Frozen latent encoders.

Two kinds, selected by config `latent.kind`:

1. "dinov2" (RAE arms): the INTERNAL encoder of the official RAE checkpoint
   (nyu-visionx/RAE-dinov2-wReg-base-ViTXL-n08, installed by s00 under
   DATA_ROOT/decoder/official). This is DINOv2-B WITH REGISTERS plus RAE's
   exact preprocessing (bicubic 224 resize WITHOUT antialias, ImageNet
   mean/std) and token stripping (1 CLS + 4 registers -> 256 patch tokens).
   It MUST stay paired with the official decoder: feeding tokens from plain
   facebook/dinov2-base produces garbage reconstructions (verified 2026-07-05:
   L1 0.30 vs 0.086, rFID 217) — that mismatch is what falsely "rejected" the
   official decoder during the first build.
   - input: img (B, 3, 256, 256) in [-1, 1]
   - output: RAW patch tokens (B, 256, 768), fp32, BEFORE any latents_std
     normalization (whitening variants are our replacement for it)
   - frozen, eval mode, autocast bf16, torch.no_grad.

2. "sdvae" (R010 arm): stabilityai/sd-vae-ft-ema.
   - encode 256x256 -> latent (B, 4, 32, 32), multiply 0.18215
   - 2x2 patchify -> (B, 256, 16)   [einops rearrange 'b c (h p) (w q) -> b (h w) (p q c)']
   - decode(): inverse patchify, /0.18215, vae.decode -> (B, 3, 256, 256) in [-1, 1]

3. "mae" / "siglip2" (rebuttal E5, second encoders): the INTERNAL encoder of
   the official nyu-visionx/RAE-mae-base-p16-ViTXL-n08 and
   nyu-visionx/RAE-siglip2-base-p16-i256-ViTXL-n08 checkpoints (installed
   under DATA_ROOT/decoder/<kind>, else fetched from the hub). Both take the
   256x256 image directly (encoder_input_size 256, patch 16 -> 256 tokens, so
   RAE's bicubic resize is a no-op) with their own config normalization (MAE:
   ImageNet mean/std; SigLIP2: 0.5/0.5), applied by the same RAE
   _resize_and_normalize as the dinov2 path. MAE runs unmasked (identity
   patch order, CLS stripped); SigLIP2 has no CLS. Same output contract as
   "dinov2": RAW tokens (B, 256, 768) fp32, bf16 autocast, frozen; decoding
   via zca_rae.decoder.load_rae_decoder(kind).

Contract for all:
    class LatentCoder(nn.Module):
        token_dim: int              # 768 or 16
        num_tokens: int             # 256
        def encode(img) -> tokens   # (B, N, D) float32
        def decode(tokens) -> img   # ONLY for sdvae; dinov2 decoding lives in decoder.py
Keep the exact patchify order documented above — decoder.py and s04 depend on it.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from einops import rearrange
from torch import nn


def load_rae_strict(source):
    """AutoencoderRAE with every checkpoint key matched. low_cpu_mem_usage=False: the meta-device path breaks the
    vendored DINOv2 init under transformers 4.x, and transformers 5.x renames the encoder attention keys, which
    would leave those weights random. Raise instead of training on a partly random encoder."""
    from diffusers import AutoencoderRAE

    # diffusers builds the vendored transformers encoder inside its no-init context (torch.nn.init.* return None),
    # which transformers 4.x DINOv2 _init_weights cannot handle. Every weight comes from the checkpoint and the
    # key check below proves it, so skip transformers' random init while loading.
    try:
        from transformers.modeling_utils import PreTrainedModel
    except ImportError:
        PreTrainedModel = None
    saved = getattr(PreTrainedModel, "_initialize_weights", None) if PreTrainedModel is not None else None
    if saved is not None:
        PreTrainedModel._initialize_weights = lambda self, module: None
    try:
        rae, info = AutoencoderRAE.from_pretrained(str(source), low_cpu_mem_usage=False, output_loading_info=True)
    finally:
        if saved is not None:
            PreTrainedModel._initialize_weights = saved
    bad = {k: v for k, v in info.items() if k in ("missing_keys", "unexpected_keys", "mismatched_keys") and v}
    if bad:
        raise RuntimeError(f"RAE checkpoint {source} does not match the model: "
                           + "; ".join(f"{k}: {len(v)} e.g. {list(v)[:3]}" for k, v in bad.items()))
    return rae.eval()


class DINOv2Coder(nn.Module):
    token_dim = 768
    num_tokens = 256

    def __init__(self, device: str = "cuda"):
        super().__init__()
        from diffusers import AutoencoderRAE

        from .utils import DATA_ROOT

        official = DATA_ROOT / "decoder" / "official"
        if not (official / "config.json").exists():
            raise FileNotFoundError(
                f"official RAE checkpoint missing at {official}; run scripts/s00_setup_decoder.py first"
            )
        rae = load_rae_strict(official)
        rae.requires_grad_(False)
        del rae.decoder  # only the encoder path is needed here; frees ~1.1GB params
        self.rae = rae
        self.to(device)

    @torch.no_grad()
    def encode(self, img: torch.Tensor) -> torch.Tensor:
        x = (img.float() + 1.0) * 0.5  # rae preprocessing expects [0, 1]
        x = self.rae._resize_and_normalize(x)
        with torch.autocast(device_type=x.device.type, dtype=torch.bfloat16, enabled=x.is_cuda):
            tokens = self.rae._encoder_forward_fn(self.rae.encoder, x)
        assert tokens.shape[1:] == (self.num_tokens, self.token_dim), tokens.shape
        return tokens.float()

    def decode(self, tokens: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError("DINOv2 decoding is provided by zca_rae.decoder.load_decoder")


# Second-encoder RAEs for E5. The dinov2 checkpoint keeps its historical
# location (DATA_ROOT/decoder/official) and loader above.
RAE_REPOS = {
    "mae": "nyu-visionx/RAE-mae-base-p16-ViTXL-n08",
    "siglip2": "nyu-visionx/RAE-siglip2-base-p16-i256-ViTXL-n08",
}


def rae_source(kind: str) -> str:
    """Local install DATA_ROOT/decoder/<kind> if present, else the hub id."""
    from .utils import DATA_ROOT

    if kind == "dinov2":
        return str(DATA_ROOT / "decoder" / "official")
    if kind not in RAE_REPOS:
        raise ValueError(f"no official RAE for kind {kind}")
    local = DATA_ROOT / "decoder" / kind
    return str(local) if (local / "config.json").exists() else RAE_REPOS[kind]


class SecondRAECoder(nn.Module):
    """Frozen encoder of the official MAE-B / SigLIP2-B RAE (see module doc, kind 3)."""

    token_dim = 768
    num_tokens = 256

    def __init__(self, kind: str, device: str = "cuda"):
        super().__init__()
        from diffusers import AutoencoderRAE

        rae = load_rae_strict(rae_source(kind))
        if rae.config.encoder_type != kind:
            raise ValueError(f"{rae_source(kind)} has encoder_type {rae.config.encoder_type}, expected {kind}")
        if int(rae.config.encoder_input_size) != 256 or int(rae.config.encoder_patch_size) != 16:
            raise ValueError("E5 second encoders must map 256x256 images to 16x16 tokens")
        rae.requires_grad_(False)
        del rae.decoder  # decoding lives in zca_rae.decoder.load_rae_decoder
        self.kind = kind
        self.rae = rae
        self.to(device)

    @torch.no_grad()
    def encode(self, img: torch.Tensor) -> torch.Tensor:
        x = (img.float() + 1.0) * 0.5  # rae preprocessing expects [0, 1]
        x = self.rae._resize_and_normalize(x)
        with torch.autocast(device_type=x.device.type, dtype=torch.bfloat16, enabled=x.is_cuda):
            if self.kind == "mae":
                tokens = self.rae._encoder_forward_fn(self.rae.encoder, x, self.rae.config.encoder_patch_size)
            else:
                tokens = self.rae._encoder_forward_fn(self.rae.encoder, x)
        assert tokens.shape[1:] == (self.num_tokens, self.token_dim), tokens.shape
        return tokens.float()

    def decode(self, tokens: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError("second-RAE decoding is provided by zca_rae.decoder.load_rae_decoder")


class SDVAECoder(nn.Module):
    token_dim = 16
    num_tokens = 256
    scale = 0.18215

    def __init__(self, device: str = "cuda"):
        super().__init__()
        from diffusers import AutoencoderKL

        self.vae = AutoencoderKL.from_pretrained("stabilityai/sd-vae-ft-ema").eval()
        self.vae.requires_grad_(False)
        self.to(device)

    @torch.no_grad()
    def encode(self, img: torch.Tensor) -> torch.Tensor:
        with torch.autocast(device_type=img.device.type, dtype=torch.bfloat16, enabled=img.is_cuda):
            dist = self.vae.encode(img.float()).latent_dist
            if hasattr(dist, "mode"):
                lat = dist.mode()
            else:
                lat = dist.mean
        lat = lat.float() * self.scale
        tok = rearrange(lat, "b c (h p) (w q) -> b (h w) (p q c)", p=2, q=2)
        assert tok.shape[1:] == (self.num_tokens, self.token_dim), tok.shape
        return tok

    @torch.no_grad()
    def decode(self, tokens: torch.Tensor) -> torch.Tensor:
        lat = rearrange(tokens.float(), "b (h w) (p q c) -> b c (h p) (w q)", h=16, w=16, p=2, q=2, c=4)
        lat = lat / self.scale
        with torch.autocast(device_type=tokens.device.type, dtype=torch.bfloat16, enabled=tokens.is_cuda):
            img = self.vae.decode(lat).sample
        return img.float().clamp(-1, 1)


class DINOv2ProjCoder(nn.Module):
    """U-campaign phase 3: frozen DINOv2 tokens through a FIXED linear map
    y_r = (z - mu) @ P^T learned by s21_train_tokenizer (t0: PCA / t1: shaped).
    Reads DATA_ROOT/tokenizer/<arm>/proj.pt {P (r,768), mu (768,), r}."""

    num_tokens = 256

    def __init__(self, proj_arm: str, device: str = "cuda"):
        super().__init__()
        from .utils import DATA_ROOT

        proj = torch.load(DATA_ROOT / "tokenizer" / proj_arm / "proj.pt",
                          map_location="cpu", weights_only=True)
        self.token_dim = int(proj["r"])
        self.register_buffer("P", proj["P"].float())
        self.register_buffer("mu", proj["mu"].float().view(1, 1, -1))
        self.base = DINOv2Coder(device=device)
        self.to(device)

    @torch.no_grad()
    def encode(self, img: torch.Tensor) -> torch.Tensor:
        z = self.base.encode(img)
        return (z - self.mu) @ self.P.T

    def decode(self, tokens: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError("proj decoding is provided by zca_rae.decoder.load_proj_decoder")


def build_coder(kind: str, device: str = "cuda", proj_arm: str | None = None) -> nn.Module:
    """kind: dinov2 | sdvae | dinov2_proj | mae | siglip2. Returns frozen LatentCoder on device."""
    if kind == "dinov2":
        return DINOv2Coder(device=device)
    if kind in RAE_REPOS:
        return SecondRAECoder(kind, device=device)
    if kind == "sdvae":
        return SDVAECoder(device=device)
    if kind == "dinov2_proj":
        assert proj_arm, "latent.proj_arm required for kind dinov2_proj"
        return DINOv2ProjCoder(proj_arm, device=device)
    raise ValueError(f"unknown latent coder kind: {kind}")
