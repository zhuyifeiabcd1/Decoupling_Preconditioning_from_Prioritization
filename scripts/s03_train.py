#!/usr/bin/env python
"""Main training script (R004-R012)."""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from s04_sample import build_model_and_preconditioner, generate_samples
from zca_rae.data import CachedSDVAETokens, ImageNet256
from zca_rae.ema import EMA
from zca_rae.encoder import build_coder
from zca_rae.fid import compute_fid
from zca_rae.flow import training_loss
from zca_rae.loss_weight import build_weighter
from zca_rae.utils import DATA_ROOT, NULL_CLASS_ID, append_metrics, load_config, run_dir, seed_everything


def rng_state() -> dict:
    return {
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        "numpy": np.random.get_state(),
        "random": random.getstate(),
    }


def restore_rng(sd: dict) -> None:
    torch.set_rng_state(sd["torch"])
    if torch.cuda.is_available() and sd.get("cuda") is not None:
        torch.cuda.set_rng_state_all(sd["cuda"])
    np.random.set_state(sd["numpy"])
    random.setstate(sd["random"])


def autocast_ctx(cfg: dict, device: str):
    """bf16 autocast (default) or plain fp32/TF32 when train.precision == fp32."""
    precision = str(cfg["train"].get("precision", "bf16"))
    enabled = device.startswith("cuda") and precision == "bf16"
    return torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=enabled)


def lr_at(cfg: dict, step: int) -> float:
    """Stateless per-step lr (resume-safe). Default: constant train.lr."""
    base = float(cfg["train"]["lr"])
    schedule = str(cfg["train"].get("lr_schedule", "const"))
    warmup = int(cfg["train"].get("warmup_steps", 0))
    total = int(cfg["train"]["steps"])
    if warmup > 0 and step < warmup:
        return base * (step + 1) / warmup
    if schedule == "const":
        return base
    if schedule == "cosine":
        final = float(cfg["train"].get("lr_final", 0.0))
        t = min(max(step - warmup, 0) / max(total - warmup, 1), 1.0)
        return final + 0.5 * (base - final) * (1.0 + math.cos(math.pi * t))
    raise ValueError(f"unknown lr_schedule: {schedule}")


def apply_label_dropout(labels: torch.Tensor, p: float, device: str) -> torch.Tensor:
    labels = labels.to(device, non_blocking=True).long()
    if p <= 0:
        return labels
    drop = torch.rand(labels.shape, device=device) < p
    return torch.where(drop, torch.full_like(labels, NULL_CLASS_ID), labels)


def make_epoch_loader(ds: ImageNet256, cfg: dict, epoch: int, offset: int = 0) -> DataLoader:
    batch_size = int(cfg["train"]["batch_size"])
    usable = (len(ds) // batch_size) * batch_size
    if offset >= usable:
        offset = 0
    seed_base = int(cfg["train"].get("resume_reseed") or cfg["seed"])
    g = torch.Generator().manual_seed(seed_base + epoch)
    perm = torch.randperm(len(ds), generator=g)[:usable]
    indices = perm[offset:].tolist()
    return DataLoader(
        Subset(ds, indices),
        batch_size=batch_size,
        shuffle=False,
        drop_last=True,
        num_workers=int(cfg["train"]["num_workers"]),
        pin_memory=True,
        persistent_workers=int(cfg["train"]["num_workers"]) > 0,
    )


def epoch_position(samples_seen: int, ds_len: int, batch_size: int) -> tuple[int, int]:
    usable = (ds_len // batch_size) * batch_size
    if usable <= 0:
        raise RuntimeError(f"dataset length {ds_len} is smaller than batch size {batch_size}")
    return samples_seen // usable, samples_seen % usable


def precondition(preconditioner, z: torch.Tensor) -> torch.Tensor:
    if hasattr(preconditioner, "precondition"):
        return preconditioner.precondition(z)
    return preconditioner(z)


def measure_perf_guard(model, preconditioner, coder, batch, cfg: dict, device: str, weighter=None) -> float:
    n = 100
    imgs, labels = batch
    imgs = imgs.to(device, non_blocking=True)
    labels = labels.to(device, non_blocking=True)
    with torch.no_grad():
        z = coder.encode(imgs)
    y = precondition(preconditioner, z).detach()
    labels_d = apply_label_dropout(labels, float(cfg["train"]["label_dropout"]), device)

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(n):
        with autocast_ctx(cfg, device):
            loss = training_loss(model, y, labels_d, cfg["train"]["t_kind"], weighter=weighter)
        model.zero_grad(set_to_none=True)
        loss.backward()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    pure = time.perf_counter() - t0

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(n):
        with torch.no_grad():
            z = coder.encode(imgs)
        y = precondition(preconditioner, z)
        with autocast_ctx(cfg, device):
            loss = training_loss(model, y, labels_d, cfg["train"]["t_kind"], weighter=weighter)
        model.zero_grad(set_to_none=True)
        loss.backward()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    online = time.perf_counter() - t0
    model.zero_grad(set_to_none=True)
    return online / pure


def save_checkpoint(path: Path, model, ema, opt, step: int, samples_seen: int, cfg: dict,
                    weighter=None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model": model.state_dict(),
        "ema": ema.state_dict(),
        "opt": opt.state_dict(),
        "step": step,
        "samples_seen": samples_seen,
        "rng": rng_state(),
        "config": cfg,
    }
    if weighter is not None:
        # dynamic_priority carries EMA state; static modes save constants only
        payload["weighter"] = weighter.state_dict()
    torch.save(payload, path)


def rotate_last(run_path: Path, model, ema, opt, step: int, samples_seen: int, cfg: dict,
                weighter=None) -> None:
    last = run_path / "last.pt"
    prev = run_path / "last_prev.pt"
    if last.exists():
        last.replace(prev)
    save_checkpoint(last, model, ema, opt, step, samples_seen, cfg, weighter=weighter)


def evaluate(cfg: dict, config_path: str, step: int, loss_ema: float, device: str, run_path: Path) -> dict:
    ckpt = run_path / "last.pt"
    fids = {}
    raw = {}
    for cfg_scale in cfg["eval"]["cfg_scales"]:
        vals = []
        for sample_seed in cfg["eval"]["sample_seeds"]:
            out = run_path / "samples" / f"step_{step:07d}" / f"cfg_{cfg_scale:g}_seed_{sample_seed}"
            generate_samples(
                cfg,
                ckpt,
                out,
                n=int(cfg["eval"]["n_samples"]),
                cfg_scale=float(cfg_scale),
                seed=int(sample_seed),
                device=device,
                use_ema=True,
            )
            fid_value = compute_fid(str(out))
            vals.append(fid_value)
            raw[f"cfg_{cfg_scale:g}_seed_{sample_seed}"] = fid_value
        fids[float(cfg_scale)] = sum(vals) / len(vals)
    record = {
        "step": step,
        "loss_ema": loss_ema,
        "fid_nocfg": fids.get(1.0),
        "fid_cfg15": fids.get(1.5),
        "fid_by_seed": raw,
    }
    append_metrics(cfg["run_id"], record)
    return record


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--resume", default="auto")
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()

    cfg = load_config(args.config)
    if cfg["run_id"] is None:
        raise RuntimeError("config must define run_id")
    seed_everything(int(cfg["seed"]))
    if str(cfg["train"].get("precision", "bf16")) == "fp32":
        torch.set_float32_matmul_precision("high")  # TF32 matmuls (official-recipe fp32 on A100)
    run_path = run_dir(cfg["run_id"])
    (run_path / "config.json").write_text(json.dumps(cfg, indent=2))

    cache_dir = cfg["latent"].get("cache_dir")
    if cache_dir:
        assert cfg["latent"]["kind"] == "sdvae", "latent cache only supported for sdvae"
        ds = CachedSDVAETokens(DATA_ROOT / cache_dir, hflip=True)
        coder = None
        print(f"training from cached latents: {DATA_ROOT / cache_dir}")
    else:
        ds = ImageNet256("train", hflip=True)
        coder = build_coder(cfg["latent"]["kind"], device=args.device,
                            proj_arm=cfg["latent"].get("proj_arm"))
    model, preconditioner = build_model_and_preconditioner(cfg, args.device)
    lw_mode = (cfg.get("loss_weight") or {}).get("mode", "none")
    if lw_mode != "none":
        # moments must match the latent kind: DINOv2 -> moments.pt (768-d),
        # SD-VAE -> moments_sdvae.pt (16-d). Previously hardcoded to the former,
        # which silently mismatched dimensions for any weighted SD-VAE arm.
        kind = cfg["latent"]["kind"]
        mfile = "moments.pt" if kind == "dinov2" else f"moments_{kind}.pt"
        moments = torch.load(
            DATA_ROOT / cfg["whitening"]["stats_dir"] / mfile, weights_only=True
        )
        weighter = build_weighter(cfg, moments, args.device)
        print(f"loss weighting active: mode={lw_mode}")
    else:
        weighter = None
    opt = torch.optim.AdamW(
        model.parameters(),
        lr=float(cfg["train"]["lr"]),
        betas=tuple(cfg["train"]["betas"]),
        weight_decay=float(cfg["train"]["weight_decay"]),
    )
    ema = EMA(model, decay=float(cfg["train"]["ema_decay"]))
    writer = SummaryWriter(log_dir=str(run_path / "tb"))

    step = 0
    samples_seen = 0
    resume_path = run_path / "last.pt" if args.resume == "auto" else Path(args.resume)
    if args.resume and resume_path.exists():
        ckpt = torch.load(resume_path, map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["model"])
        ema.load_state_dict(ckpt["ema"])
        opt.load_state_dict(ckpt["opt"])
        step = int(ckpt["step"])
        samples_seen = int(ckpt.get("samples_seen", step * int(cfg["train"]["batch_size"])))
        if weighter is not None and ckpt.get("weighter") is not None:
            weighter.load_state_dict(ckpt["weighter"])
            print("weighter state restored from checkpoint")
        restore_rng(ckpt["rng"])
        reseed = cfg["train"].get("resume_reseed")
        if reseed is not None:
            seed_everything(int(reseed))
            print(f"resume_reseed active: global RNG reseeded to {reseed}")
        print(f"resumed {resume_path} at step={step}")

    notes = run_path / "NOTES.md"
    if not notes.exists():
        notes.write_text("# Run Notes\n\nNo config deviations recorded.\n")

    epoch, offset = epoch_position(samples_seen, len(ds), int(cfg["train"]["batch_size"]))
    loader = make_epoch_loader(ds, cfg, epoch, offset)
    it = iter(loader)

    if step == 0 and coder is not None:
        batch0 = next(iter(make_epoch_loader(ds, cfg, 0, 0)))
        ratio = measure_perf_guard(model, preconditioner, coder, batch0, cfg, args.device, weighter=weighter)
        with notes.open("a") as f:
            f.write(f"\n- online_encoder_perf_ratio_first100: {ratio:.4f}\n")
        if ratio > 1.5:
            raise RuntimeError(f"online encoder perf ratio {ratio:.3f} exceeds 1.5x guard")

    loss_ema = None
    grad_ema = None
    skipped_steps = 0
    best_fid = float("inf")
    total_steps = int(cfg["train"]["steps"])
    pbar = tqdm(total=total_steps, initial=step, desc=cfg["run_id"])
    while step < total_steps:
        try:
            imgs, labels = next(it)
        except StopIteration:
            epoch += 1
            offset = 0
            loader = make_epoch_loader(ds, cfg, epoch, offset)
            it = iter(loader)
            imgs, labels = next(it)

        imgs = imgs.to(args.device, non_blocking=True)
        labels_d = apply_label_dropout(labels, float(cfg["train"]["label_dropout"]), args.device)
        if coder is None:
            z = imgs  # cached tokens (B, N, D)
        else:
            with torch.no_grad():
                z = coder.encode(imgs)
        y = precondition(preconditioner, z)
        cur_lr = lr_at(cfg, step)
        for pg in opt.param_groups:
            pg["lr"] = cur_lr
        with autocast_ctx(cfg, args.device):
            loss = training_loss(
                model, y, labels_d, cfg["train"]["t_kind"],
                weighter=weighter, progress=step / total_steps,
            )
        opt.zero_grad(set_to_none=True)
        loss.backward()
        grad_norm = float(
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(cfg["train"]["grad_clip"]))
        )
        skip_factor = float(cfg["train"].get("grad_skip_factor", 4.0))
        skip_abs = float(cfg["train"].get("grad_skip_abs", 0.0))
        # grad_skip_warmup: seed the grad-norm EMA from steady-state gradients
        # before enabling the relative (4x) guard. Fixes a deadlock where a
        # too-low first-step seed causes tail-heavy objectives to skip every
        # step forever (the EMA never updates on skipped steps). Default 0 =
        # unchanged behavior; the 4x threshold itself is NOT relaxed.
        skip_warmup = int(cfg["train"].get("grad_skip_warmup", 0))
        spike = (
            skip_factor > 0
            and grad_ema is not None
            and step >= skip_warmup
            and (grad_norm > skip_factor * grad_ema or not math.isfinite(grad_norm))
        ) or (skip_abs > 0 and grad_norm > skip_abs)
        if spike:
            # pathological step (loss-cliff protection, added 2026-07-08 after
            # r004_shift3_diag diverged at ~63.5k): drop it entirely.
            opt.zero_grad(set_to_none=True)
            skipped_steps += 1
            writer.add_scalar("train/grad_skip", 1.0, step)
            tqdm.write(f"step={step + 1} SKIPPED grad_norm={grad_norm:.2f} ema={grad_ema:.3f}")
        else:
            opt.step()
            ema.update(model)
            if math.isfinite(grad_norm):
                grad_ema = grad_norm if grad_ema is None else 0.99 * grad_ema + 0.01 * grad_norm
        writer.add_scalar("train/grad_norm", grad_norm, step)

        step += 1
        samples_seen += int(cfg["train"]["batch_size"])
        value = float(loss.detach().cpu())
        loss_ema = value if loss_ema is None else 0.99 * loss_ema + 0.01 * value
        writer.add_scalar("train/loss", value, step)
        writer.add_scalar("train/loss_ema", loss_ema, step)
        if getattr(weighter, "mode", None) == "dynamic_priority" and step % 500 == 0:
            with torch.no_grad():
                w_cur = weighter.current_weights().float().cpu()
                c_cur = weighter.c_ema.float().cpu()
            dw = w_cur.shape[0]
            head, tail = int(0.75 * dw), int(0.25 * dw)   # basis is eigh-ASCENDING
            writer.add_scalar("dyn/w_head25", float(w_cur[head:].mean()), step)
            writer.add_scalar("dyn/w_tail25", float(w_cur[:tail].mean()), step)
            writer.add_scalar("dyn/c_head25", float(c_cur[head:].mean()), step)
            writer.add_scalar("dyn/c_tail25", float(c_cur[:tail].mean()), step)
            if step % 2000 == 0:
                with (run_path / "dyn_weights.jsonl").open("a") as f:
                    f.write(json.dumps({"step": step, "w": w_cur.tolist(),
                                        "c_ema": c_cur.tolist()}) + "\n")
        pbar.update(1)
        pbar.set_postfix(loss=f"{loss_ema:.4f}")

        if step % int(cfg["train"]["ckpt_every"]) == 0 or step == total_steps:
            rotate_last(run_path, model, ema, opt, step, samples_seen, cfg, weighter=weighter)
        if step % int(cfg["train"]["snapshot_every"]) == 0:
            save_checkpoint(run_path / f"step_{step:07d}.pt", model, ema, opt, step, samples_seen, cfg,
                            weighter=weighter)
        if step % int(cfg["eval"]["every"]) == 0 or step == total_steps:
            rotate_last(run_path, model, ema, opt, step, samples_seen, cfg, weighter=weighter)
            record = evaluate(cfg, args.config, step, float(loss_ema), args.device, run_path)
            writer.add_scalar("eval/fid_nocfg", record["fid_nocfg"], step)
            if record.get("fid_cfg15") is not None:
                writer.add_scalar("eval/fid_cfg15", record["fid_cfg15"], step)
            if record["fid_nocfg"] is not None and record["fid_nocfg"] < best_fid:
                best_fid = record["fid_nocfg"]
                save_checkpoint(run_path / "best.pt", model, ema, opt, step, samples_seen, cfg,
                                weighter=weighter)

    pbar.close()
    writer.close()


if __name__ == "__main__":
    main()
