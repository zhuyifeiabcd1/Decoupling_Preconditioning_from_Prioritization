"""Training primitives shared by the rebuttal runner, E3 and CPU contract tests.

Two production recipes: fp32/TF32 with forced memory-efficient attention (the
paper's 400k recipe; used by every rebuttal arm) and the earlier BF16/Flash one.

Multi-GPU (torchrun) keeps the single-GPU math: every rank draws the stochastic
tensors of the whole global batch and keeps its contiguous slice, loads only its
slice of the same global sample order, and gradients are averaged across ranks
(each rank's loss is the mean over its equal share), so the update is the
global-batch update up to floating-point summation order.
"""
from __future__ import annotations

import copy
from dataclasses import asdict, dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import random
import shutil
import warnings
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader, Subset

from .ema import EMA
from .flow import sample_t

PRECISION_BACKEND = {"fp32": "efficient", "bf16": "flash"}
# Frozen RAE encoders with 256 x 768 tokens; mae/siglip2 are the E5 pipelines.
LATENT_KINDS = {"dinov2", "mae", "siglip2"}
# Keys that change neither the math nor the data stream; excluded from the
# resume signature so a replacement pod may use another worker count, and a run
# may resume on another number of GPUs or microbatch (the stochastic tensors are
# drawn for the whole global batch before any split).
UNSIGNED_TRAIN_KEYS = ("num_workers", "log_every", "microbatch_size", "gradient_accumulation_steps",
                       "val_every", "val_images_per_class", "val_batch", "val_num_workers")
CHECKPOINT_FORMATS = ("rebuttal-train-state-v2", "rebuttal-bf16-flash-v1")
# Periodic EMA validation (train.val_every; 0 disables). Not part of the resume signature.
VAL_EVERY_DEFAULT = 2000
VAL_T = (0.1, 0.3, 0.5, 0.7, 0.9)
VAL_SEED = 20261026


def min_snr_expectation(gamma):
    """E_t[min((1-t)^2, gamma t^2)] for t ~ U(0, 1); crossover t* = 1/(1+sqrt(gamma))."""
    knee = 1.0 / (1.0 + math.sqrt(gamma))
    return (gamma * knee ** 3 + (1.0 - knee) ** 3) / 3.0


def min_snr_weight(t, gamma, normalizer):
    """Min-SNR-gamma for the velocity loss of x_t = (1-t) y + t eps (t=0 data).

    SNR = (1-t)^2 / t^2 and the x0 error is t times the velocity error, so the
    x0-space weight min(SNR, gamma) becomes min((1-t)^2, gamma t^2) on the
    velocity loss. Divided by its fixed uniform-t expectation (mean weight 1),
    never by a minibatch mean.
    """
    t = t.float()
    return torch.minimum((1.0 - t).square(), gamma * t.square()) / normalizer


def build_time_weight(cfg):
    tw = cfg.get("time_weight") or {"mode": "none"}
    if tw["mode"] == "none":
        return None
    gamma, normalizer = float(tw["gamma"]), float(tw["normalizer"])
    return lambda t: min_snr_weight(t, gamma, normalizer)


def validate_config(cfg):
    tr, model = cfg["train"], cfg["model"]
    if PRECISION_BACKEND.get(tr["precision"]) != model.get("attention_backend"):
        raise ValueError("production runner requires fp32+efficient or bf16+flash attention")
    if cfg["latent"]["kind"] not in LATENT_KINDS or cfg["whitening"]["variant"] != "diag":
        raise ValueError("rebuttal runner supports frozen RAE encoders in diag coordinates")
    if (cfg["latent"]["token_dim"], cfg["latent"]["num_tokens"]) != (768, 256):
        raise ValueError("expected 256 x 768 RAE tokens")
    if (model["hidden"], model["depth"], model["heads"]) not in [(1024, 24, 16), (768, 12, 12)]:
        raise ValueError("expected the specified DiT-L or matched DiT-B")
    if model["num_classes"] != 1000:
        raise ValueError("expected the ImageNet 1000-class protocol")
    batch, micro = int(tr["batch_size"]), int(tr["microbatch_size"])
    if micro < 1 or batch % micro or batch != 256:
        raise ValueError("microbatch_size must divide the global batch of 256")
    if tr.get("gradient_accumulation_steps") != batch // micro:
        raise ValueError("gradient_accumulation_steps does not match batch/microbatch")
    if not tr.get("fused_adamw"):
        raise ValueError("this production configuration requires fused AdamW")
    lw = cfg["loss_weight"]
    if lw["mode"] not in {"none", "spectral_pow", "pca_hard"}:
        raise ValueError("only the Equal/CovAlign/PCA-hard objectives are implemented by this runner")
    if lw["mode"] == "spectral_pow" and (lw["gamma_start"], lw["gamma_end"]) != (1.0, 1.0):
        raise ValueError("CovAlign must use fixed gamma=1")
    if lw.get("basis") == "random" or lw.get("spectrum") == "raw":
        raise ValueError("CovAlign must use the covariance basis/spectrum of diag coordinates")
    if lw["mode"] == "pca_hard":
        fraction, weight = float(lw["head_fraction"]), float(lw["head_weight"])
        if not 0 < fraction < 1 or abs(fraction * weight - 1.0) > 1e-12:
            raise ValueError("pca_hard must keep mean weight 1 (head_fraction * head_weight == 1)")
    tw = cfg.get("time_weight") or {"mode": "none"}
    if tw["mode"] not in {"none", "min_snr"}:
        raise ValueError(f"unknown time_weight mode: {tw['mode']}")
    if tw["mode"] == "min_snr":
        gamma = float(tw["gamma"])
        if gamma <= 0 or abs(float(tw["normalizer"]) - min_snr_expectation(gamma)) > 1e-12:
            raise ValueError("min_snr normalizer must be the fixed uniform-t expectation")
    if tr["t_kind"] != "uniform" or tr["steps"] != 100000:
        raise ValueError("use the fixed uniform-time, 100k schedule; stop_after is separate")
    if tr["lr_schedule"] != "cosine" or not 0 <= tr["warmup_steps"] < tr["steps"]:
        raise ValueError("invalid cosine schedule")
    if not 0 <= tr["label_dropout"] <= 1 or tr["grad_clip"] <= 0:
        raise ValueError("invalid dropout or gradient clipping")
    for key in ["log_every", "ckpt_every", "snapshot_every", "encoder_microbatch_size"]:
        if int(tr[key]) < 1:
            raise ValueError(f"{key} must be positive")
    if int(tr.get("logit_probe_every", 1000)) < 1:
        raise ValueError("logit_probe_every must be positive")
    if int(tr.get("val_every", VAL_EVERY_DEFAULT)) < 0 or int(tr.get("val_batch", 50)) < 1:
        raise ValueError("val_every must be >= 0 (0 disables) and val_batch positive")
    for key in ["milestone_steps", "full_state_steps"]:
        if any(not 0 < int(s) <= int(tr["steps"]) for s in tr.get(key) or []):
            raise ValueError(f"{key} must lie inside the fixed schedule")
    if not cfg.get("run_id") or Path(cfg["run_id"]).name != cfg["run_id"]:
        raise ValueError("run_id must be a single directory name")


def config_signature(cfg):
    view = dict(cfg)
    if isinstance(cfg.get("train"), dict):
        view["train"] = {k: v for k, v in cfg["train"].items() if k not in UNSIGNED_TRAIN_KEYS}
    return hashlib.sha256(json.dumps(view, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def milestone_steps(cfg):
    tr = cfg["train"]
    if tr.get("milestone_steps") is not None:
        return {int(s) for s in tr["milestone_steps"]}
    return set(range(int(tr["snapshot_every"]), int(tr["steps"]) + 1, int(tr["snapshot_every"])))


def hash_files(paths, digest=None):
    digest = digest or hashlib.sha256()
    for path in paths:
        path = Path(path)
        digest.update(path.name.encode())
        with path.open("rb") as f:
            for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
                digest.update(block)
    return digest


def data_signature(root, samples, input_files):
    """Data identity: image inventory + class map/statistics/frozen-coder files.

    Paths are hashed, not every image's contents (the dataset is immutable).
    Implementation files are deliberately excluded (see code_signature).
    """
    root = Path(root)
    digest = hashlib.sha256()
    for path, label in samples:
        digest.update(f"{Path(path).relative_to(root)}:{label}\n".encode())
    return hash_files(input_files, digest).hexdigest()


def code_signature(paths):
    """Implementation identity; a resume across a code change is logged, not refused."""
    return hash_files(sorted(Path(p) for p in paths)).hexdigest()


def lr_at(cfg, step):
    tr = cfg["train"]
    warmup = int(tr["warmup_steps"])
    if step < warmup:
        return float(tr["lr"]) * (step + 1) / warmup
    phase = min(max(step - warmup, 0) / max(int(tr["steps"]) - warmup, 1), 1)
    return float(tr["lr_final"]) + 0.5 * (float(tr["lr"]) - float(tr["lr_final"])) * (1 + math.cos(math.pi * phase))


class ReplayImages(Dataset):
    """Base dataset must have hflip=False. Flip is keyed by sample+epoch.

    Worker prefetch and worker assignment cannot change the augmentation on
    resume. The base dataset's sorted image list/class_map remains unchanged.
    """
    def __init__(self, base, seed, epoch):
        self.base, self.seed, self.epoch = base, int(seed), int(epoch)

    def __len__(self):
        return len(self.base)

    def __getitem__(self, idx):
        image, label = self.base[idx]
        key = f"{self.seed}:{self.epoch}:{idx}:hflip".encode()
        if hashlib.blake2b(key, digest_size=1).digest()[0] < 128:
            image = image.flip(-1)
        return image, label


def epoch_indices(n, batch, seed, samples_seen):
    usable = n // batch * batch
    if usable == 0 or samples_seen % batch:
        raise ValueError("dataset/global batch or checkpoint data cursor is invalid")
    epoch, offset = divmod(samples_seen, usable)
    gen = torch.Generator().manual_seed(int(seed) + epoch)
    return epoch, torch.randperm(n, generator=gen)[:usable][offset:].tolist()


def make_loader(base, cfg, samples_seen, rank=0, world=1):
    """Global batches in the single-GPU order; rank r loads only slice r of each one."""
    tr = cfg["train"]
    seed = int(cfg["seed"]) + 104729
    batch = int(tr["batch_size"])
    if batch % world:
        raise ValueError(f"global batch {batch} is not divisible by world size {world}")
    epoch, indices = epoch_indices(len(base), batch, seed, samples_seen)
    share = batch // world
    if world > 1:
        indices = [indices[b + rank * share + j] for b in range(0, len(indices), batch) for j in range(share)]
    ds = Subset(ReplayImages(base, seed, epoch), indices)
    return DataLoader(ds, batch_size=share, shuffle=False, drop_last=True,
                      num_workers=tr["num_workers"], pin_memory=True,
                      persistent_workers=tr["num_workers"] > 0,
                      generator=torch.Generator().manual_seed(seed + epoch))


def draw_flow_batch(y, labels, label_dropout, generator, null_label=1000, global_size=None, part=None):
    """Generate once for the entire effective batch, before any chunking.

    Multi-GPU: y/labels are this rank's slice; t, noise and the dropout mask are
    drawn for the whole global batch (identical generator use on every rank and
    in a single-GPU run), and ``part`` (a slice) keeps this rank's share.
    """
    n = len(y) if global_size is None else int(global_size)
    t = sample_t(n, y.device, "uniform", generator)
    noise = torch.randn((n, *y.shape[1:]), dtype=torch.float32, device=y.device, generator=generator)
    mask = torch.rand((n,), device=y.device, generator=generator) < label_dropout
    if global_size is not None:
        t, noise, mask = t[part], noise[part], mask[part]
        if len(t) != len(y):
            raise ValueError("rank slice does not match the local batch")
    labels = torch.where(mask, torch.full_like(labels, null_label), labels)
    return t, noise, labels


def accumulate_gradients(model, y, t, noise, labels, microbatch, weighter=None,
                         precision="bf16", progress=0.0, time_weight=None):
    """Accumulate a global mean gradient; all loss algebra runs without autocast.

    Caller zeroes gradients and performs exactly one clip/optimizer/EMA step.
    ``precision=fp32`` is the production fp32/TF32 recipe (and CPU reference).
    ``time_weight(t)`` (mean 1 under uniform t) scales each sample's quadratic
    loss; every metric here is a quadratic form averaged over tokens, so it is
    applied as sqrt(w) on that sample's residual.
    """
    total = len(y)
    if not total or microbatch < 1:
        raise ValueError("nonempty batch and positive microbatch required")
    if precision not in {"bf16", "fp32"}:
        raise ValueError(precision)
    accumulated = torch.zeros((), device=y.device, dtype=torch.float32)
    for start in range(0, total, microbatch):
        stop = min(start + microbatch, total)
        tm = t[start:stop].view(-1, 1, 1)
        # Whitened data, path interpolation and targets remain FP32.
        with torch.autocast(device_type=y.device.type, enabled=False):
            ym, em = y[start:stop].float(), noise[start:stop].float()
            xt, target = (1 - tm) * ym + tm * em, em - ym
        with torch.autocast(device_type=y.device.type, dtype=torch.bfloat16, enabled=precision == "bf16"):
            pred = model(xt, t[start:stop], labels[start:stop])
        # Explicitly disable autocast: .float() alone would not protect matmul.
        with torch.autocast(device_type=y.device.type, enabled=False):
            err = pred.float() - target
            if time_weight is not None:
                err = err * time_weight(t[start:stop]).sqrt().view(-1, 1, 1)
            loss = err.square().mean() if weighter is None else weighter.loss(err, progress)
            scaled = loss * ((stop - start) / total)
        scaled.backward()
        accumulated.add_(scaled.detach())
    return accumulated


class ForeachEMA(EMA):
    @torch.no_grad()
    def update(self, model):
        params = dict(model.named_parameters())
        averages, values = [], []
        for name, avg in self.shadow.items():
            p = params[name].detach()
            if p.dtype != torch.float32 or p.device != avg.device:
                raise RuntimeError("EMA expects FP32 master parameters on its own device")
            averages.append(avg); values.append(p)
        torch._foreach_mul_(averages, self.decay)
        torch._foreach_add_(averages, values, alpha=1 - self.decay)

    def load_state_dict(self, sd):
        devices = {name: value.device for name, value in self.shadow.items()}
        super().load_state_dict(sd)
        self.shadow = {name: value.to(devices[name], dtype=torch.float32) for name, value in self.shadow.items()}


@dataclass
class TrainState:
    step: int = 0
    samples_seen: int = 0
    updates: int = 0
    skipped_steps: int = 0
    grad_ema: object = None


def optimizer_step(model, opt, ema, state, tr):
    norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), float(tr["grad_clip"])))
    skip = not math.isfinite(norm)
    if (tr["grad_skip_factor"] > 0 and state.grad_ema is not None
            and state.step >= tr["grad_skip_warmup"]):
        skip = skip or norm > tr["grad_skip_factor"] * state.grad_ema
    if skip:
        opt.zero_grad(set_to_none=True)
        state.skipped_steps += 1
    else:
        opt.step(); ema.update(model)
        state.updates += 1
        state.grad_ema = norm if state.grad_ema is None else 0.99 * state.grad_ema + 0.01 * norm
    state.step += 1
    state.samples_seen += int(tr["batch_size"])
    return norm, skip


def save_checkpoint(path, model, ema, opt, state, cfg, flow_generator, weighter, data_signature,
                    code_signature=None):
    path = Path(path)
    payload = {"format": CHECKPOINT_FORMATS[0], "model": model.state_dict(),
               "ema": ema.state_dict(), "opt": opt.state_dict(), "step": state.step,
               "samples_seen": state.samples_seen, "train_state": asdict(state),
               "config": cfg, "config_signature": config_signature(cfg),
               "data_signature": data_signature, "code_signature": code_signature,
               "flow_rng": flow_generator.get_state(),
               "torch_rng": torch.get_rng_state(), "python_rng": random.getstate(),
               "numpy_rng": np.random.get_state(),
               # Only this process's device: get_rng_state_all() would open a context on every
               # visible GPU of a multi-GPU pod. The flow noise has its own generator (flow_rng).
               "cuda_rng": [torch.cuda.get_rng_state(next(model.parameters()).device)]
               if next(model.parameters()).is_cuda else None,
               "weighter": weighter.state_dict() if weighter is not None else None}
    temporary = path.with_name(path.name + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def restore_checkpoint(path, model, ema, opt, cfg, flow_generator, weighter, data_signature,
                       code_signature=None, return_info=False, payload=None):
    # Only load trusted, locally produced checkpoints (includes optimizer/RNG).
    ckpt = payload if payload is not None else torch.load(path, map_location="cpu", weights_only=False)
    if ckpt.get("format") not in CHECKPOINT_FORMATS:
        raise ValueError("not a complete rebuttal checkpoint; old weights are not exact-resume states")
    # Recomputed from the stored config, so signature rules may evolve (e.g. unsigned microbatch).
    saved_signature = config_signature(ckpt["config"]) if "config" in ckpt else ckpt["config_signature"]
    if saved_signature != config_signature(cfg) or ckpt["data_signature"] != data_signature:
        raise ValueError("resume configuration/data mismatch; no implicit metric or recipe switch")
    if (weighter is None) != (ckpt["weighter"] is None):
        raise ValueError("resume loss metric mismatch")
    model.load_state_dict(ckpt["model"], strict=True)
    ema.load_state_dict(ckpt["ema"])
    opt.load_state_dict(ckpt["opt"])
    if weighter is not None:
        weighter.load_state_dict(ckpt["weighter"], strict=True)
    flow_generator.set_state(ckpt["flow_rng"])
    torch.set_rng_state(ckpt["torch_rng"])
    random.setstate(ckpt["python_rng"]); np.random.set_state(ckpt["numpy_rng"])
    restore_cuda_rng(ckpt["cuda_rng"], next(model.parameters()).device)
    state = TrainState(**ckpt["train_state"])
    if state.samples_seen != state.step * cfg["train"]["batch_size"]:
        raise ValueError("checkpoint step/data cursor mismatch")
    info = {"code_signature_saved": ckpt.get("code_signature"), "code_signature_now": code_signature}
    info["code_changed"] = code_signature is not None and ckpt.get("code_signature") != code_signature
    if info["code_changed"]:
        warnings.warn("resuming across an implementation change; recipe and data signatures match")
    return (state, info) if return_info else state


def restore_cuda_rng(states, device):
    """Default CUDA RNG of this process's device (first saved state); no-op on CPU or if absent."""
    device = torch.device(device)
    if states and device.type == "cuda":
        torch.cuda.set_rng_state(states[0], device)


@dataclass
class DistInfo:
    rank: int = 0
    world: int = 1
    local_rank: int = 0

    @property
    def enabled(self):
        return self.world > 1

    @property
    def main(self):
        return self.rank == 0

    def slice(self, global_size):
        """Contiguous share [r*n/W, (r+1)*n/W) of a global batch."""
        if global_size % self.world:
            raise ValueError(f"global batch {global_size} is not divisible by world size {self.world}")
        share = global_size // self.world
        return slice(self.rank * share, (self.rank + 1) * share)


def init_distributed(device_arg):
    """torchrun env -> (DistInfo, device). Without WORLD_SIZE (or WORLD_SIZE=1) nothing changes.

    CUDA: NCCL on cuda:LOCAL_RANK (--device is ignored); CPU (tests): gloo.
    """
    world = int(os.environ.get("WORLD_SIZE", "1"))
    if world == 1:
        return DistInfo(), torch.device(device_arg)
    import torch.distributed as dist
    rank, local = int(os.environ["RANK"]), int(os.environ.get("LOCAL_RANK", "0"))
    if torch.device(device_arg).type == "cuda":
        device, backend = torch.device("cuda", local), "nccl"
        torch.cuda.set_device(device)
    else:
        device, backend = torch.device("cpu"), "gloo"
    dist.init_process_group(backend, rank=rank, world_size=world)
    return DistInfo(rank, world, local), device


def dist_barrier(info):
    if info.enabled:
        torch.distributed.barrier()


def broadcast_object(info, obj):
    if not info.enabled:
        return obj
    box = [obj]
    torch.distributed.broadcast_object_list(box, src=0)
    return box[0]


def gather_objects(info, obj):
    if not info.enabled:
        return [obj]
    out = [None] * info.world
    torch.distributed.all_gather_object(out, obj)
    return out


@torch.no_grad()
def broadcast_parameters(model, info):
    """Start every rank from rank 0's weights (identical seeds make this a guard, not a fix)."""
    if info.enabled:
        for tensor in list(model.parameters()) + list(model.buffers()):
            torch.distributed.broadcast(tensor, src=0)


@torch.no_grad()
def allreduce_gradients(model, info, bucket_elements=64 * 1024 * 1024):
    """Average gradients over ranks in flat buckets. Each rank's loss is the mean over its equal
    share of the global batch, so the average is the global-batch mean gradient."""
    if not info.enabled:
        return
    params = [p for p in model.parameters() if p.requires_grad]
    for p in params:
        if p.grad is None:  # keep every rank's collective layout identical
            p.grad = torch.zeros_like(p)
    bucket, size = [], 0
    for p in params + [None]:
        if p is not None:
            bucket.append(p.grad); size += p.grad.numel()
        if bucket and (p is None or size >= bucket_elements):
            flat = torch.cat([g.reshape(-1) for g in bucket])
            torch.distributed.all_reduce(flat)
            flat.div_(info.world)
            offset = 0
            for g in bucket:
                g.copy_(flat[offset:offset + g.numel()].view_as(g)); offset += g.numel()
            bucket, size = [], 0


def allreduce_mean(info, value):
    """Mean of a scalar tensor over ranks (logging only)."""
    if not info.enabled:
        return value
    value = value.detach().clone()
    torch.distributed.all_reduce(value)
    return value / info.world


@torch.no_grad()
def check_parameters_in_sync(model, info):
    """Raise if any rank's parameters differ from rank 0's (exact per-tensor fp64 sums)."""
    if not info.enabled:
        return
    sums = torch.stack([p.detach().double().sum() for p in model.parameters()])
    reference = sums.clone()
    torch.distributed.broadcast(reference, src=0)
    bad = torch.nonzero(sums != reference).flatten().tolist()
    flags = gather_objects(info, bad)
    if any(flags):
        raise RuntimeError(f"parameters diverged across ranks: {[(r, f[:5]) for r, f in enumerate(flags) if f]}")


def ema_model_state(model, ema):
    """Full model state_dict (incl. buffers) with the EMA shadow in place of parameters."""
    sd = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}
    for name, avg in ema.shadow.items():
        sd[name] = avg.detach().cpu().clone()
    return sd


def save_ema_weights(path, model, ema, state, cfg, data_signature):
    """Milestone file for sampling: loads with DiT.load_state_dict(payload["model"])."""
    path = Path(path)
    payload = {"format": "rebuttal-ema-weights-v1", "model": ema_model_state(model, ema),
               "ema_decay": ema.decay, "step": state.step, "config": cfg,
               "config_signature": config_signature(cfg), "data_signature": data_signature}
    temporary = path.with_name(path.name + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def copy_atomic(source, destination):
    destination = Path(destination)
    temporary = destination.with_name(destination.name + ".tmp")
    shutil.copyfile(source, temporary)
    temporary.replace(destination)


def make_probe_batch(base, coder, whitener, device, seed, n=16):
    """Fixed real-image probe batch; uses only its own CPU generator (no training RNG)."""
    gen = torch.Generator().manual_seed(int(seed))
    idx = torch.randperm(len(base), generator=gen)[:n].tolist()
    images = torch.stack([base[i][0] for i in idx]).to(device)
    labels = torch.tensor([int(base[i][1]) for i in idx], device=device)
    with torch.no_grad():
        y = whitener(coder.encode(images)).float()
    noise = torch.randn(y.shape, generator=gen, dtype=torch.float32).to(device)
    return {"indices": idx, "y": y, "noise": noise, "labels": labels,
            "t_values": (0.1, 0.3, 0.5, 0.7, 0.9)}


@torch.no_grad()
def attention_logit_probe(model, probe):
    """Per-block max pre-softmax logit and Q/K RMS (protocol of s13_attn_entropy).

    Q/K are recomputed from each block's fused qkv projection with an explicit
    FP32 matmul, so the probe does not depend on the forced SDPA kernel.
    """
    per_t = []

    def hook(module, inputs, output):
        x = inputs[0]
        b, n, c = x.shape
        q, k, _ = module.qkv(x).float().reshape(b, n, 3, module.num_heads, module.head_dim).permute(2, 0, 3, 1, 4).unbind(0)
        logits = (q @ k.transpose(-2, -1)) * module.head_dim ** -0.5
        per_t[-1].append((float(logits.max()), float(q.square().mean().sqrt()), float(k.square().mean().sqrt())))

    handles = [block.attn.register_forward_hook(hook) for block in model.blocks]
    try:
        y, noise, labels = probe["y"], probe["noise"], probe["labels"]
        for t_value in probe["t_values"]:
            per_t.append([])
            t = torch.full((len(y),), float(t_value), device=y.device)
            model((1.0 - t_value) * y + t_value * noise, t, labels)
    finally:
        for handle in handles:
            handle.remove()
    depth = len(per_t[0])
    by_block = [max(row[i][0] for row in per_t) for i in range(depth)]
    return {"t_values": list(probe["t_values"]),
            "max_logit": max(by_block), "worst_block": int(np.argmax(by_block)),
            "max_logit_by_t": [max(r[0] for r in row) for row in per_t],
            "max_logit_by_block": by_block,
            "q_rms_by_block": [max(row[i][1] for row in per_t) for i in range(depth)],
            "k_rms_by_block": [max(row[i][2] for row in per_t) for i in range(depth)]}


def val_selection(samples, per_class, seed=VAL_SEED):
    """Fixed per-class sample of the val split (own RNG; never touches the global RNG)."""
    by_class = {}
    for i, (_, label) in enumerate(samples):
        by_class.setdefault(int(label), []).append(i)
    rng = random.Random(int(seed))
    chosen = []
    for label in sorted(by_class):
        pool = by_class[label]
        chosen.extend(sorted(rng.sample(pool, min(per_class, len(pool)))))
    return chosen


class Validator:
    """EMA validation every train.val_every steps on a fixed val subset (default 2 images per class).

    Images are re-read from disk and re-encoded by the frozen coder at every validation through a
    temporary DataLoader (val_num_workers workers). t in VAL_T with fixed noise from a private
    generator keyed by (t index, global val batch id), so neither the training RNG streams nor the
    training model are touched and the batch split across ranks does not change any value.
    Reports the unweighted velocity MSE, the arm's training-metric loss and the residual energy
    share of the descending-rank Sigma_y bands H/M/T (per t and averaged over t).
    """

    def __init__(self, cfg, model, coder, whitener, weighter, time_weight, moments, device, info):
        from .data import ImageNet256
        from .loss_weight import REBUTTAL_BANDS, band_mask_ascending, training_covariance_eigh
        tr = cfg["train"]
        self.every = int(tr.get("val_every", VAL_EVERY_DEFAULT))
        self.batch = int(tr.get("val_batch", 50))
        self.workers = int(tr.get("val_num_workers", 4))
        self.encoder_batch = int(tr["encoder_microbatch_size"])
        self.precision = tr["precision"]
        self.cfg, self.coder, self.whitener, self.weighter, self.time_weight = cfg, coder, whitener, weighter, time_weight
        self.device, self.info = device, info
        self.ds = ImageNet256("val", hflip=False)
        self.indices = val_selection(self.ds.samples, int(tr.get("val_images_per_class", 2)))
        self.batches = [self.indices[i:i + self.batch] for i in range(0, len(self.indices), self.batch)]
        _, basis = training_covariance_eigh(moments["mu"], moments["sigma"], cfg["whitening"]["variant"])
        self.basis = basis.to(device=device, dtype=torch.float64)
        d = self.basis.shape[0]
        self.bands = {name: band_mask_ascending(d, band).to(device) for name, band in REBUTTAL_BANDS.items()}
        self.model = copy.deepcopy(model).eval().requires_grad_(False)
        for param in self.model.parameters():
            param.grad = None

    def due(self, step):
        return self.every > 0 and step > 0 and step % self.every == 0

    @torch.no_grad()
    def run(self, model, ema, step, progress):
        import time as _time
        tick = _time.monotonic()
        params = dict(self.model.named_parameters())
        for name, avg in ema.shadow.items():
            params[name].copy_(avg)
        for (name, buf), (_, src) in zip(self.model.named_buffers(), model.named_buffers()):
            buf.copy_(src)
        mine = [b for b in range(len(self.batches)) if b % self.info.world == self.info.rank]
        flat = [i for b in mine for i in self.batches[b]]
        nt, d = len(VAL_T), self.basis.shape[0]
        mse = torch.zeros(nt, dtype=torch.float64, device=self.device)
        loss = torch.zeros(nt, dtype=torch.float64, device=self.device)
        energy = torch.zeros(nt, d, dtype=torch.float64, device=self.device)
        counts = torch.zeros(2, dtype=torch.float64, device=self.device)  # images, error elements per t
        if flat:
            loader = DataLoader(Subset(self.ds, flat), batch_size=self.batch, shuffle=False,
                                num_workers=self.workers, pin_memory=self.device.type == "cuda",
                                generator=torch.Generator().manual_seed(VAL_SEED))
            for bid, (images, labels) in zip(mine, loader):
                images = images.to(self.device, non_blocking=True)
                labels = labels.to(self.device, non_blocking=True)
                encoded = [self.coder.encode(x) for x in images.split(self.encoder_batch)]
                y = self.whitener(torch.cat(encoded)).float()
                for j, t_value in enumerate(VAL_T):
                    gen = torch.Generator(device=self.device).manual_seed(VAL_SEED + 1009 * j + bid)
                    noise = torch.randn(y.shape, generator=gen, device=self.device, dtype=torch.float32)
                    t = torch.full((len(y),), float(t_value), device=self.device)
                    with torch.autocast(device_type=self.device.type, enabled=False):
                        xt, target = (1 - t_value) * y + t_value * noise, noise - y
                    with torch.autocast(device_type=self.device.type, dtype=torch.bfloat16,
                                        enabled=self.precision == "bf16"):
                        pred = self.model(xt, t, labels)
                    with torch.autocast(device_type=self.device.type, enabled=False):
                        err = pred.float() - target
                        mse[j] += err.double().square().sum()
                        werr = err if self.time_weight is None else err * self.time_weight(t).sqrt().view(-1, 1, 1)
                        arm = werr.square().mean() if self.weighter is None else self.weighter.loss(werr, progress)
                        loss[j] += float(arm) * len(y)
                        energy[j] += (err.reshape(-1, d).double() @ self.basis).square().sum(0)
                counts[0] += len(y); counts[1] += err.numel()
        packed = torch.cat([mse, loss, energy.flatten(), counts])
        if self.info.enabled:
            torch.distributed.all_reduce(packed)
        mse, loss = packed[:nt], packed[nt:2 * nt]
        energy, counts = packed[2 * nt:2 * nt + nt * d].view(nt, d), packed[-2:]
        images, elements = float(counts[0]), float(counts[1])
        tokens = elements / d
        share = energy / (tokens * d)  # mean squared projection per direction, summed over a band = MSE share
        rec = {"step": int(step), "images": int(images), "t_values": list(VAL_T),
               "mse": float(mse.sum() / (elements * nt)), "mse_by_t": [float(v / elements) for v in mse],
               "loss_train_metric": float(loss.sum() / (images * nt)),
               "loss_train_metric_by_t": [float(v / images) for v in loss],
               "band_energy": {k: float(share[:, m].sum(1).mean()) for k, m in self.bands.items()},
               "band_energy_by_t": {k: [float(v) for v in share[:, m].sum(1)] for k, m in self.bands.items()},
               "weights": "ema", "seconds": _time.monotonic() - tick}
        return rec


def setup_precision(precision, device):
    version = tuple(int(x) for x in torch.__version__.split("+")[0].split(".")[:2])
    if version < (2, 5) or device.type != "cuda":
        raise RuntimeError("production requires PyTorch >=2.5 and a CUDA device")
    torch.cuda.set_device(device)
    # FP32 master weights/state; TF32 matmuls as in the paper's fp32 recipe (s03).
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")
    if precision == "fp32":
        if not torch.backends.cuda.mem_efficient_sdp_enabled():
            raise RuntimeError("memory-efficient SDPA disabled; no fallback permitted")
        return "fp32_tf32_master", "torch_sdpa_efficient_only"
    if not torch.cuda.is_bf16_supported() or not torch.backends.cuda.is_flash_attention_available():
        raise RuntimeError("BF16/FlashAttention unavailable; no fallback permitted")
    return "bf16_autocast_fp32_master", "torch_sdpa_flash_only"


def required_inputs(cfg, root):
    stats = Path(cfg["whitening"]["stats_dir"])
    paths = ["imagenet256/train", "imagenet256/class_map.json",
             str(stats / "moments.pt"), str(stats / "whitener_diag.pt")]
    if cfg["latent"]["kind"] == "dinov2":
        paths += ["decoder/official/config.json", "decoder/official/diffusion_pytorch_model.safetensors"]
    else:
        # E5 RAEs must be installed locally so their weights enter the data signature.
        paths += [f"decoder/{cfg['latent']['kind']}/config.json"]
        if not list((root / "decoder" / cfg["latent"]["kind"]).glob("*.safetensors")):
            raise FileNotFoundError(f"required input missing: {root}/decoder/{cfg['latent']['kind']}/*.safetensors")
    for relative in paths:
        if not (root / relative).exists():
            raise FileNotFoundError(f"required input missing: {root / relative}")


def signature_inputs(cfg, root, coder):
    stats = root / cfg["whitening"]["stats_dir"]
    files = [root / "imagenet256/class_map.json", stats / "moments.pt", stats / "whitener_diag.pt"]
    if cfg["latent"]["kind"] == "dinov2":
        files += [root / "decoder/official/config.json",
                  root / "decoder/official/diffusion_pytorch_model.safetensors"]
    else:
        rae = root / "decoder" / cfg["latent"]["kind"]
        files += [rae / "config.json"] + sorted(rae.glob("*.safetensors"))
    files += [Path(p) for p in getattr(coder, "signature_files", ())]
    return files
