#!/usr/bin/env python
"""Generate decoded samples from a checkpoint."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from PIL import Image
from tqdm import tqdm

from zca_rae.decoder import load_decoder
from zca_rae.dit import DiT, LearnedAffineWrapper
from zca_rae.ema import EMA
from zca_rae.encoder import build_coder
from zca_rae.flow import euler_sample
from zca_rae.utils import DATA_ROOT, NULL_CLASS_ID, load_config, seed_everything
from zca_rae.whitening import Whitener


def build_model_and_preconditioner(cfg: dict, device: str):
    in_dim = int(cfg["latent"]["token_dim"])
    model = DiT(
        in_dim=in_dim,
        hidden=int(cfg["model"]["hidden"]),
        depth=int(cfg["model"]["depth"]),
        heads=int(cfg["model"]["heads"]),
        num_classes=int(cfg["model"]["num_classes"]),
        attention_backend=cfg["model"].get("attention_backend", "auto"),
        checkpoint_blocks=bool(cfg["model"].get("checkpoint_blocks", False)),
    )
    variant = cfg["whitening"]["variant"]
    stats_dir = DATA_ROOT / cfg["whitening"]["stats_dir"]
    # sdvae latents (16-dim) have their own stats files; never mix with the
    # 768-dim DINOv2 whiteners (shape mismatch would be silent nonsense).
    prefix = "whitener_sdvae" if cfg["latent"]["kind"] == "sdvae" else "whitener"
    if variant == "learned":
        diag = torch.load(stats_dir / f"{prefix}_diag.pt", map_location="cpu", weights_only=True)
        model = LearnedAffineWrapper(model, in_dim=in_dim, mu_hat=diag["mu"])
        preconditioner = model
    else:
        preconditioner = Whitener.load(str(stats_dir / f"{prefix}_{variant}.pt")).to(device)
    return model.to(device), preconditioner


def load_checkpoint_model(cfg: dict, ckpt_path: Path, device: str, use_ema: bool = True):
    model, preconditioner = build_model_and_preconditioner(cfg, device)
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model"])
    model.eval()
    if use_ema and "ema" in ckpt:
        ema = EMA(model, decay=float(cfg["train"]["ema_decay"]))
        ema.load_state_dict(ckpt["ema"])
        return model, preconditioner, ema
    return model, preconditioner, None


def class_balanced_labels(n: int, num_classes: int = 1000) -> torch.Tensor:
    if n % num_classes == 0:
        labels = torch.arange(num_classes).repeat_interleave(n // num_classes)
    else:
        labels = torch.arange(n) % num_classes
    return labels.long()


def save_image_tensor(img: torch.Tensor, path: Path) -> None:
    arr = img.detach().float().clamp(-1, 1)
    arr = ((arr + 1.0) * 127.5).round().clamp(0, 255).byte()
    arr = arr.permute(1, 2, 0).cpu().numpy()
    Image.fromarray(arr).save(path)


def batch_seed(seed: int, start: int) -> int:
    """Initial-noise seed of the batch starting at sample index `start` (sharded sampling)."""
    return seed * 1_000_003 + start


def shard_starts(n: int, batch_size: int, shard: tuple[int, int] | None) -> list[int]:
    """Batch start indices handled by shard (k, n_shards): every n_shards-th batch, so all shards stay balanced."""
    starts = list(range(0, n, batch_size))
    if shard is None:
        return starts
    k, n_shards = shard
    if not 0 <= k < n_shards:
        raise ValueError(f"shard {k}/{n_shards} out of range")
    return starts[k::n_shards]


@torch.no_grad()
def generate_samples(
    cfg: dict,
    ckpt_path: str | Path,
    out_dir: str | Path,
    n: int,
    cfg_scale: float,
    seed: int,
    device: str = "cuda:0",
    batch_size: int = 125,
    use_ema: bool = True,
    shard: tuple[int, int] | None = None,
) -> Path:
    """shard=None keeps the original single-stream sampling (one generator over all batches). With shard=(k, n),
    this process writes every n-th batch and seeds each batch's initial noise with batch_seed(seed, start), so the
    union of all shards is the same set of samples for any n (it differs from the shard=None stream)."""
    seed_everything(seed)
    if (cfg["train"].get("precision") == "fp32" and cfg["model"].get("attention_backend") == "efficient"
            and torch.device(device).type == "cuda"):
        # Rebuttal fp32 configs sample with the same fp32/TF32 numerics they train with.
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.set_float32_matmul_precision("high")
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    if shard is None:
        existing = list(out.glob("*.png"))
        if len(existing) >= n:
            return out
    starts = shard_starts(n, batch_size, shard)
    if all((out / f"{min(s + batch_size, n) - 1:06d}.png").exists() for s in starts):
        return out

    model, preconditioner, ema = load_checkpoint_model(cfg, Path(ckpt_path), device, use_ema=use_ema)
    if cfg["latent"]["kind"] == "sdvae":
        decoder = build_coder("sdvae", device=device)
    elif cfg["latent"]["kind"] == "dinov2_proj":
        if cfg["latent"].get("proj_decode", "trained") == "official_zerofill":
            from zca_rae.decoder import ProjOfficialDecoder

            decoder = ProjOfficialDecoder(cfg["latent"]["proj_arm"], device=device)
        else:
            from zca_rae.decoder import load_proj_decoder

            decoder = load_proj_decoder(cfg["latent"]["proj_arm"], device=device)
    elif cfg["latent"]["kind"] in ("mae", "siglip2"):
        from zca_rae.decoder import load_rae_decoder

        decoder = load_rae_decoder(cfg["latent"]["kind"], device=device)
    else:
        decoder = load_decoder(device=device)

    labels_all = class_balanced_labels(n, int(cfg["model"]["num_classes"]))
    gen = torch.Generator(device=device).manual_seed(seed)
    sampler_steps = int(cfg["eval"]["sampler_steps"])
    shift_alpha = float(cfg["eval"]["shift_alpha"])
    in_dim = int(cfg["latent"]["token_dim"])
    num_tokens = int(cfg["latent"]["num_tokens"])

    def run_batch(labels: torch.Tensor) -> torch.Tensor:
        y = euler_sample(
            model,
            (labels.shape[0], num_tokens, in_dim),
            labels.to(device),
            steps=sampler_steps,
            cfg_scale=cfg_scale,
            null_label=NULL_CLASS_ID,
            shift_alpha=shift_alpha,
            device=device,
            generator=gen,
        )
        with torch.autocast(device_type=torch.device(device).type, enabled=False):
            z = preconditioner.inverse(y.float())  # undo whitening in FP32
        if cfg["latent"]["kind"] == "sdvae":
            return decoder.decode(z)
        return decoder(z)

    context = ema.swap(model) if ema is not None else torch.no_grad()
    with context:
        desc = f"sample cfg={cfg_scale} seed={seed}" + (f" shard {shard[0]}/{shard[1]}" if shard else "")
        for start in tqdm(starts, desc=desc):
            end = min(start + batch_size, n)
            if (out / f"{end - 1:06d}.png").exists():
                continue
            if shard is not None:
                gen.manual_seed(batch_seed(seed, start))
            # Flash-only checkpoints also require BF16 during sampling. Keep
            # Euler state and decoder interface FP32 (flow.py / decoder.py).
            with torch.autocast(device_type=torch.device(device).type, dtype=torch.bfloat16,
                                enabled=cfg["train"].get("precision") == "bf16"):
                imgs = run_batch(labels_all[start:end])
            for i, img in enumerate(imgs, start=start):
                save_image_tensor(img, out / f"{i:06d}.png")
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--n", type=int, default=10000)
    parser.add_argument("--cfg", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=125)
    parser.add_argument("--use-ema", action="store_true", default=True)
    parser.add_argument("--shard", default=None, help="k/n: write every n-th batch from batch k (per-batch seeds)")
    args = parser.parse_args()

    shard = tuple(int(x) for x in args.shard.split("/")) if args.shard else None
    cfg = load_config(args.config)
    generate_samples(
        cfg,
        args.ckpt,
        args.out,
        n=args.n,
        cfg_scale=args.cfg,
        seed=args.seed,
        device=args.device,
        batch_size=args.batch_size,
        use_ema=args.use_ema,
        shard=shard,
    )


if __name__ == "__main__":
    main()
