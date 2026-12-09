#!/usr/bin/env python
"""R002: install the frozen decoder (official RAE ckpt, else train fallback)."""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
import torch.distributed as dist
import torch.nn.functional as F
from cleanfid import fid
from PIL import Image
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, DistributedSampler
from torch.utils.checkpoint import checkpoint
from tqdm import tqdm

from zca_rae.data import ImageNet256
from zca_rae.decoder import OfficialRAEDecoder, ViTDecoder, load_decoder
from zca_rae.encoder import build_coder
from zca_rae.utils import DATA_ROOT, seed_everything

OFFICIAL_ID = "nyu-visionx/RAE-dinov2-wReg-base-ViTXL-n08"
VAL_REF_NAME = "in256_val10k"


def init_distributed(requested_device: str) -> tuple[str, int, int, bool]:
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if world_size == 1:
        return requested_device, 0, 1, False
    if not torch.cuda.is_available():
        raise RuntimeError("distributed fallback decoder training requires CUDA")
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    dist.init_process_group(backend="nccl")
    return f"cuda:{local_rank}", dist.get_rank(), dist.get_world_size(), True


def main_process() -> bool:
    return not (dist.is_available() and dist.is_initialized()) or dist.get_rank() == 0


def save_image_tensor(img: torch.Tensor, path: Path) -> None:
    arr = img.detach().float().clamp(-1, 1)
    arr = ((arr + 1.0) * 127.5).round().clamp(0, 255).byte()
    arr = arr.permute(1, 2, 0).cpu().numpy()
    Image.fromarray(arr).save(path)


def try_install_official(model_id: str, device: str) -> bool:
    official_dir = DATA_ROOT / "decoder" / "official"
    if (official_dir / "config.json").exists():
        print(f"official decoder already installed: {official_dir}")
        return True
    try:
        from diffusers import AutoencoderRAE

        model = AutoencoderRAE.from_pretrained(model_id).eval()
        official_dir.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(official_dir)
        # Smoke-load through the raw-token wrapper.
        _ = OfficialRAEDecoder(str(official_dir), device=device)
        return True
    except Exception as exc:
        print(f"official decoder install failed: {type(exc).__name__}: {exc}")
        return False


def train_fallback(
    steps: int,
    batch_size: int,
    microbatch: int,
    num_workers: int,
    device: str,
    checkpoint_decoder: bool = False,
    checkpoint_lpips: bool = False,
) -> None:
    distributed = dist.is_available() and dist.is_initialized()
    rank = dist.get_rank() if distributed else 0
    world_size = dist.get_world_size() if distributed else 1
    if batch_size % world_size != 0:
        raise ValueError(f"batch_size={batch_size} must be divisible by world_size={world_size}")
    per_rank_batch = batch_size // world_size
    if microbatch > per_rank_batch:
        microbatch = per_rank_batch
    if microbatch <= 0 or microbatch > batch_size:
        raise ValueError(f"microbatch must be in [1, batch_size], got microbatch={microbatch}, batch_size={batch_size}")
    out_dir = DATA_ROOT / "decoder" / "fallback"
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_dir / "last.pt"
    coder = build_coder("dinov2", device=device)
    decoder = ViTDecoder().to(device)
    start = 0
    ckpt = None
    if ckpt_path.exists():
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        ckpt_steps = ckpt.get("target_steps")
        if ckpt_steps is None or int(ckpt_steps) != steps:
            raise RuntimeError(
                f"fallback checkpoint target_steps={ckpt_steps} does not match requested steps={steps}; "
                f"move or delete {ckpt_path} before starting a different decoder schedule"
            )
        decoder.load_state_dict(ckpt["model"])
        start = int(ckpt["step"])
    if distributed:
        decoder = DistributedDataParallel(decoder, device_ids=[torch.cuda.current_device()])
    opt = torch.optim.AdamW(decoder.parameters(), lr=2e-4, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
    if ckpt is not None:
        opt.load_state_dict(ckpt["opt"])
        sched.load_state_dict(ckpt["sched"])
    import lpips

    perceptual = lpips.LPIPS(net="vgg").to(device).eval()
    perceptual.requires_grad_(False)

    ds = ImageNet256("train", hflip=True)
    sampler = (
        DistributedSampler(ds, num_replicas=world_size, rank=rank, shuffle=True, seed=0, drop_last=True)
        if distributed
        else None
    )
    loader = DataLoader(
        ds,
        batch_size=per_rank_batch,
        shuffle=sampler is None,
        sampler=sampler,
        drop_last=True,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=num_workers > 0,
        generator=torch.Generator().manual_seed(0),
    )
    epoch = 0
    if sampler is not None:
        sampler.set_epoch(epoch)
    it = iter(loader)
    decoder.train()
    step_range = range(start, steps)
    if rank == 0:
        step_range = tqdm(step_range, desc="train fallback decoder")
    for step in step_range:
        try:
            img, _ = next(it)
        except StopIteration:
            epoch += 1
            if sampler is not None:
                sampler.set_epoch(epoch)
            it = iter(loader)
            img, _ = next(it)
        opt.zero_grad(set_to_none=True)
        total_loss = torch.zeros((), device=device)
        img = img.to(device, non_blocking=True)
        batch_n = img.shape[0]
        for img_mb in img.split(microbatch, dim=0):
            weight = img_mb.shape[0] / batch_n
            with torch.no_grad():
                z = coder.encode(img_mb)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=device.startswith("cuda")):
                rec = decoder(z, checkpoint_blocks=checkpoint_decoder)
                l1 = F.l1_loss(rec, img_mb)
                if checkpoint_lpips and rec.requires_grad:
                    lp = checkpoint(
                        lambda a, b: perceptual(a, b).mean(),
                        rec.float(),
                        img_mb.float(),
                        use_reentrant=False,
                        preserve_rng_state=False,
                    )
                else:
                    lp = perceptual(rec.float(), img_mb.float()).mean()
                loss = l1 + 0.5 * lp
            (loss * weight).backward()
            total_loss = total_loss + loss.detach() * weight
        opt.step()
        sched.step()
        if rank == 0 and step % 50 == 0:
            tqdm.write(f"step={step + 1} loss={float(total_loss):.6f}")
        if rank == 0 and ((step + 1) % 1000 == 0 or step + 1 == steps):
            model = decoder.module if distributed else decoder
            torch.save(
                {
                    "model": model.state_dict(),
                    "opt": opt.state_dict(),
                    "sched": sched.state_dict(),
                    "step": step + 1,
                    "target_steps": steps,
                    "batch_size": batch_size,
                    "per_rank_batch": per_rank_batch,
                    "microbatch": microbatch,
                    "checkpoint_decoder": checkpoint_decoder,
                    "checkpoint_lpips": checkpoint_lpips,
                    "world_size": world_size,
                },
                ckpt_path,
            )
    if distributed:
        dist.barrier()


def make_val_ref() -> None:
    if fid.test_stats_exists(VAL_REF_NAME, mode="clean"):
        return
    ref_dir = DATA_ROOT / "decoder" / "val10k_ref"
    ref_dir.mkdir(parents=True, exist_ok=True)
    if len(list(ref_dir.glob("*.jpg"))) < 10_000:
        val_paths = sorted((DATA_ROOT / "imagenet256" / "val").rglob("*.jpg"))[:10_000]
        if len(val_paths) != 10_000:
            raise RuntimeError("need prepared ImageNet256 val split before decoder rFID")
        for i, src in enumerate(val_paths):
            dst = ref_dir / f"{i:06d}.jpg"
            if not dst.exists():
                os.symlink(src.resolve(), dst)
    fid.make_custom_stats(VAL_REF_NAME, str(ref_dir), mode="clean", num_workers=8, batch_size=64)


@torch.no_grad()
def evaluate_decoder(device: str, batch_size: int, num_workers: int) -> dict:
    decoder = load_decoder(device=device)
    coder = build_coder("dinov2", device=device)
    ds = ImageNet256("val", hflip=False)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)
    recon_dir = DATA_ROOT / "decoder" / "recon_val10k"
    recon_dir.mkdir(parents=True, exist_ok=True)
    grid_imgs = []
    written = len(list(recon_dir.glob("*.png")))
    for img, _ in tqdm(loader, total=(10_000 + batch_size - 1) // batch_size, desc="decoder eval"):
        # keep filling the visual grid even when recon PNGs already exist
        # (resume path previously produced an empty all-black grid)
        if written >= 10_000 and len(grid_imgs) >= 32:
            break
        img = img.to(device, non_blocking=True)
        z = coder.encode(img)
        rec = decoder(z)
        if len(grid_imgs) < 16:
            for a, b in zip(img.cpu(), rec.cpu()):
                grid_imgs.extend([a, b])
                if len(grid_imgs) >= 32:
                    break
        for rec_img in rec:
            if written >= 10_000:
                break
            save_image_tensor(rec_img, recon_dir / f"{written:06d}.png")
            written += 1

    grid_path = DATA_ROOT / "decoder" / "recon_grid.png"
    grid = Image.new("RGB", (8 * 256, 4 * 256))
    for i, img in enumerate(grid_imgs[:32]):
        arr = ((img.clamp(-1, 1) + 1) * 127.5).round().byte().permute(1, 2, 0).numpy()
        grid.paste(Image.fromarray(arr), ((i % 8) * 256, (i // 8) * 256))
    grid.save(grid_path)
    make_val_ref()
    rfid = fid.compute_fid(
        str(recon_dir),
        dataset_name=VAL_REF_NAME,
        dataset_split="custom",
        mode="clean",
        num_workers=8,
        batch_size=64,
    )
    return {"recon_grid": str(grid_path), "rfid_val10k": float(rfid), "recon_dir": str(recon_dir)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--official-id", default=OFFICIAL_ID)
    parser.add_argument("--force-fallback", action="store_true")
    parser.add_argument("--fallback-steps", type=int, default=100_000)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--fallback-microbatch", type=int, default=64)
    parser.add_argument("--checkpoint-decoder", action="store_true")
    parser.add_argument("--checkpoint-lpips", action="store_true")
    parser.add_argument("--skip-eval", action="store_true")
    parser.add_argument("--num-workers", type=int, default=8)
    args = parser.parse_args()

    args.device, rank, world_size, distributed = init_distributed(args.device)
    seed_everything(0)
    decoder_root = DATA_ROOT / "decoder"
    decoder_root.mkdir(parents=True, exist_ok=True)
    notes = decoder_root / "NOTES.md"

    path = None
    marker = decoder_root / "USE_FALLBACK"
    official_ok = False
    if not args.force_fallback:
        if rank == 0:
            official_ok = try_install_official(args.official_id, args.device)
        if distributed:
            obj = [official_ok]
            dist.broadcast_object_list(obj, src=0)
            official_ok = bool(obj[0])
    if official_ok:
        path = "official"
        if rank == 0 and marker.exists():
            marker.unlink()
    else:
        train_fallback(
            args.fallback_steps,
            args.batch_size,
            args.fallback_microbatch,
            args.num_workers,
            args.device,
            checkpoint_decoder=args.checkpoint_decoder,
            checkpoint_lpips=args.checkpoint_lpips,
        )
        path = "fallback"
        if rank == 0 and not args.skip_eval:
            marker.write_text("fallback decoder selected; official decoder was unavailable or rejected.\n")

    if distributed:
        dist.barrier()
        if rank != 0:
            dist.destroy_process_group()
            return
        dist.destroy_process_group()

    if args.skip_eval:
        print(json.dumps({"path": path, "skipped_eval": True}, indent=2))
        return

    metrics = evaluate_decoder(args.device, min(args.batch_size, 128), args.num_workers)
    notes.write_text(
        "# Decoder Setup\n\n"
        f"- path: {path}\n"
        f"- official_id: {args.official_id if path == 'official' else 'n/a'}\n"
        f"- fallback_effective_batch: {args.batch_size if path == 'fallback' else 'n/a'}\n"
        f"- fallback_world_size: {world_size if path == 'fallback' else 'n/a'}\n"
        f"- fallback_per_rank_batch: {args.batch_size // world_size if path == 'fallback' else 'n/a'}\n"
        f"- fallback_microbatch: {args.fallback_microbatch if path == 'fallback' else 'n/a'}\n"
        f"- checkpoint_decoder: {args.checkpoint_decoder if path == 'fallback' else 'n/a'}\n"
        f"- checkpoint_lpips: {args.checkpoint_lpips if path == 'fallback' else 'n/a'}\n"
        f"- recon_grid: {metrics['recon_grid']}\n"
        f"- rfid_val10k: {metrics['rfid_val10k']}\n"
        f"- recon_dir: {metrics['recon_dir']}\n"
    )
    print(json.dumps({"path": path, **metrics}, indent=2))


if __name__ == "__main__":
    main()
