#!/usr/bin/env python
"""DiT-L/B rebuttal training (fp32/TF32 + forced memory-efficient attention, or the
earlier BF16 + Flash recipe); no inline sampling. One GPU, or several in sync:
  torchrun --standalone --nproc_per_node=N scripts/train_rebuttal.py <same arguments>
keeps the single-GPU math (see zca_rae.rebuttal_training); a run may resume on a
different number of GPUs. Rank 0 alone writes files.

Running --validate-config only parses configuration, without touching CUDA,
datasets, checkpoints, or constructing a model. --benchmark-steps N times N
global updates and writes only a benchmark json (no run directory).

Outputs of a run: last.pt (complete state, overwritten every ckpt_every),
val.jsonl (EMA validation every train.val_every steps),
ema_step_XXXXXXX.pt (EMA weights at each milestone, for sampling),
state_step_XXXXXXX.pt (complete state at train.full_state_steps, E3 parents),
train.jsonl, logit_probe.jsonl, runtime/attention json per session.
"""
from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
from pathlib import Path
import random
import statistics
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch

from zca_rae.rebuttal_training import (
    validate_config, make_loader, draw_flow_batch, accumulate_gradients,
    ForeachEMA, TrainState, optimizer_step, lr_at, save_checkpoint, restore_checkpoint,
    build_time_weight, milestone_steps, data_signature, code_signature, save_ema_weights,
    copy_atomic, make_probe_batch, attention_logit_probe, setup_precision, required_inputs,
    signature_inputs, init_distributed, dist_barrier, broadcast_object, gather_objects,
    broadcast_parameters, allreduce_gradients, allreduce_mean, check_parameters_in_sync, Validator,
    VAL_EVERY_DEFAULT,
)

CODE_ROOT = Path(__file__).resolve().parents[1]


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", required=True)
    p.add_argument("--validate-config", action="store_true")
    p.add_argument("--data-root")
    p.add_argument("--output-root")
    p.add_argument("--device", default="cuda:0", help="single GPU; under torchrun cuda:LOCAL_RANK is used")
    p.add_argument("--resume", action="store_true", help="resume this run's last.pt, with strict recipe/state checks")
    p.add_argument("--stop-after-step", type=int, help="absolute checkpoint boundary; never changes the LR horizon")
    p.add_argument("--microbatch", type=int,
                   help="per-rank microbatch M (must divide 256/N); accumulation = (256/N) / M. Allowed on "
                        "--resume: not part of the recipe signature, the stochastic tensors are drawn for the "
                        "whole global batch first, so only the summation order changes")
    p.add_argument("--num-workers", type=int, help="DataLoader workers; not part of the resume signature")
    p.add_argument("--benchmark-steps", type=int, help="time N global updates; writes only the benchmark json")
    p.add_argument("--benchmark-json", help="default: <output-root>/_benchmarks/<run_id>_mb<M>[_w<N>].json")
    p.add_argument("--val-every", type=int, help="EMA validation interval (0 disables); not part of the resume signature")
    return p.parse_args()


def code_files():
    return sorted((CODE_ROOT / "zca_rae").glob("*.py")) + [Path(__file__).resolve()]


def main():
    args = parse_args()
    if args.data_root:
        os.environ["ZCA_RAE_DATA"] = str(Path(args.data_root).resolve())
    # Imported after the explicit DATA_ROOT, including the legacy interfaces.
    from zca_rae.utils import load_config
    cfg = load_config(args.config)
    tr = cfg["train"]
    if args.microbatch is not None:
        tr["microbatch_size"] = args.microbatch
        tr["gradient_accumulation_steps"] = tr["batch_size"] // args.microbatch
    if args.num_workers is not None:
        tr["num_workers"] = args.num_workers
    if args.val_every is not None:
        tr["val_every"] = args.val_every
    validate_config(cfg)
    if args.validate_config:
        print(json.dumps({"status": "CONFIG_ONLY_NO_CUDA", "config": cfg}, indent=2))
        return
    benchmark = args.benchmark_steps is not None
    if benchmark and (args.resume or args.benchmark_steps < 4):
        raise ValueError("benchmark needs a fresh model and at least 4 steps")
    if not args.data_root or not (args.output_root or (benchmark and args.benchmark_json)):
        raise ValueError("--data-root and --output-root are required")
    info, device = init_distributed(args.device)
    share = tr["batch_size"] // info.world
    if tr["batch_size"] % info.world:
        raise ValueError(f"global batch {tr['batch_size']} must be divisible by {info.world} GPUs")
    # Rank-local microbatch: an explicit --microbatch must divide this rank's share; the configured
    # default is capped by it.
    if args.microbatch is not None and args.microbatch > share:
        raise ValueError(f"--microbatch {args.microbatch} exceeds the rank share {share} of the global batch")
    rank_micro = min(int(tr["microbatch_size"]), share)
    if share % rank_micro:
        raise ValueError(f"rank share {share} is not a multiple of microbatch {rank_micro}")
    rank_slice = info.slice(tr["batch_size"])
    precision_name, attention_name = setup_precision(tr["precision"], device)
    root = Path(args.data_root).resolve()
    run = Path(args.output_root).resolve() / cfg["run_id"] if args.output_root else None
    if not benchmark:
        if run.exists() and not args.resume:
            raise FileExistsError(f"refusing to overwrite existing run: {run}; use --resume")
        if args.resume and not (run / "last.pt").is_file():
            raise FileNotFoundError("--resume requires the complete last.pt for this run")
    stop = args.stop_after_step if args.stop_after_step is not None else tr["steps"]
    if not 0 < stop <= tr["steps"]:
        raise ValueError("stop-after-step must be inside the fixed schedule")
    required_inputs(cfg, root)

    from zca_rae.data import ImageNet256
    from zca_rae.encoder import build_coder
    from zca_rae.dit import DiT
    from zca_rae.whitening import Whitener
    from zca_rae.loss_weight import build_weighter

    random.seed(cfg["seed"]); np.random.seed(cfg["seed"])
    torch.manual_seed(cfg["seed"]); torch.cuda.manual_seed_all(cfg["seed"])
    model = DiT(in_dim=int(cfg["latent"]["token_dim"]), hidden=cfg["model"]["hidden"],
                depth=cfg["model"]["depth"], heads=cfg["model"]["heads"], num_classes=1000,
                attention_backend=cfg["model"]["attention_backend"],
                checkpoint_blocks=cfg["model"].get("checkpoint_blocks", False)).to(device).train()
    broadcast_parameters(model, info)
    coder = build_coder(cfg["latent"]["kind"], device=str(device))
    stats = root / cfg["whitening"]["stats_dir"]
    whitener = Whitener.load(str(stats / "whitener_diag.pt")).to(device)
    moments = torch.load(stats / "moments.pt", map_location="cpu", weights_only=True)
    weighter = build_weighter(cfg, moments, str(device))
    time_weight = build_time_weight(cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=tr["lr"], betas=tuple(tr["betas"]),
                            eps=tr["eps"], weight_decay=tr["weight_decay"], fused=True)
    ema = ForeachEMA(model, tr["ema_decay"])
    base = ImageNet256("train", hflip=False)
    data_sig = "benchmark" if benchmark else (
        data_signature(root, base.samples, signature_inputs(cfg, root, coder)) if info.main else None)
    data_sig = broadcast_object(info, data_sig)  # rank 0 hashes the multi-GB inputs once
    code_sig = code_signature(code_files())
    generator = torch.Generator(device=device).manual_seed(int(cfg["seed"]) + 130363)
    state, resume_info = TrainState(), None
    if args.resume:
        state, resume_info = restore_checkpoint(run / "last.pt", model, ema, opt, cfg, generator, weighter,
                                                data_sig, code_signature=code_sig, return_info=True)
    if state.step >= stop:
        if info.main:
            print(json.dumps({"status": "already_at_stop", "step": state.step}))
        finish_distributed(info)
        return
    runtime = {"torch": torch.__version__, "cuda": torch.version.cuda,
               "packages": {name: importlib.metadata.version(name) for name in
                            ["torch", "torchvision", "numpy", "diffusers", "transformers", "einops"]},
               "device": torch.cuda.get_device_name(device), "precision": precision_name,
               "attention": attention_name, "fallback_allowed": False,
               "tf32_matmul": torch.backends.cuda.matmul.allow_tf32,
               "fused_adamw": True, "foreach_ema": True, "torch_compile": False,
               "latent_kind": cfg["latent"]["kind"], "stats_dir": cfg["whitening"]["stats_dir"],
               "microbatch_size": tr["microbatch_size"], "num_workers": tr["num_workers"],
               "world_size": info.world, "rank_batch": share, "rank_microbatch": rank_micro,
               "rank_accumulation_steps": share // rank_micro,
               "val_every": int(tr.get("val_every", VAL_EVERY_DEFAULT)) if not benchmark else 0,
               "parameters": sum(p.numel() for p in model.parameters()),
               "data_signature": data_sig, "code_signature": code_sig, "resume_info": resume_info,
               "resume_from_step": state.step, "schedule_steps": tr["steps"], "requested_stop": stop}
    dist_barrier(info)  # every rank has checked the run directory before rank 0 writes into it
    validator = None
    if not benchmark:
        if info.main:
            run.mkdir(parents=True, exist_ok=args.resume)
            (run / "config.json").write_text(json.dumps(cfg, indent=2))
            (run / f"runtime_from_{state.step:07d}.json").write_text(json.dumps(runtime, indent=2))
            probe = make_probe_batch(base, coder, whitener, device, int(cfg["seed"]) + 7)
        probe_every = int(tr.get("logit_probe_every", 1000))
    val_every = 0 if benchmark else int(tr.get("val_every", VAL_EVERY_DEFAULT))
    milestones, full_states = milestone_steps(cfg), {int(s) for s in tr.get("full_state_steps") or []}
    loader = make_loader(base, cfg, state.samples_seen, info.rank, info.world)
    batches = iter(loader)
    wall_start, start_step = time.monotonic(), state.step
    backend_recorded = False
    step_times, data_waits = [], []
    torch.cuda.reset_peak_memory_stats(device)

    def record_probe():
        rec = {"step": state.step, **attention_logit_probe(model, probe)}
        with (run / "logit_probe.jsonl").open("a") as f:
            f.write(json.dumps(rec) + "\n")

    if not benchmark and info.main:
        record_probe()
    target = state.step + args.benchmark_steps if benchmark else stop
    while state.step < target:
        tick = time.monotonic()
        try:
            images, labels = next(batches)
        except StopIteration:
            loader = make_loader(base, cfg, state.samples_seen, info.rank, info.world); batches = iter(loader)
            images, labels = next(batches)
        data_waits.append(time.monotonic() - tick)
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        with torch.no_grad():
            encoded = [coder.encode(x) for x in images.split(tr["encoder_microbatch_size"])]
            # Never enclose this FP32 coordinate transform in autocast.
            y = whitener(torch.cat(encoded)).float()
        if info.enabled:
            t, noise, labels = draw_flow_batch(y, labels, tr["label_dropout"], generator,
                                               global_size=tr["batch_size"], part=rank_slice)
        else:
            t, noise, labels = draw_flow_batch(y, labels, tr["label_dropout"], generator)
        current_lr = lr_at(cfg, state.step)
        for group in opt.param_groups:
            group["lr"] = current_lr
        opt.zero_grad(set_to_none=True)
        loss = accumulate_gradients(model, y, t, noise, labels, rank_micro, weighter,
                                    precision=tr["precision"], progress=state.step / tr["steps"],
                                    time_weight=time_weight)
        allreduce_gradients(model, info)
        grad_norm, skipped = optimizer_step(model, opt, ema, state, tr)
        if benchmark:
            torch.cuda.synchronize(device)
            step_times.append(time.monotonic() - tick)
        if info.enabled and state.step % 1000 == 0:
            check_parameters_in_sync(model, info)
        if not backend_recorded:
            report = {"step": state.step, "completed_backward": True,
                      "optimizer_update_applied": not skipped, "attention": attention_name,
                      "layers": [block.attn.last_execution for block in model.blocks]}
            if not all(x and x["forced_backend_completed_forward"]
                       and x["requested_backend"] == cfg["model"]["attention_backend"] for x in report["layers"]):
                raise RuntimeError("forced-backend execution was not recorded for every layer")
            if not benchmark and info.main:
                (run / f"attention_backend_from_{start_step:07d}.json").write_text(json.dumps(report, indent=2))
            backend_recorded = True
        if benchmark:
            continue
        if skipped or state.step % tr["log_every"] == 0 or state.step == stop:
            loss = allreduce_mean(info, loss)  # every rank takes this branch (deterministic condition)
        if info.main and (skipped or state.step % tr["log_every"] == 0 or state.step == stop):
            rec = {"step": state.step, "updates": state.updates, "samples_seen": state.samples_seen,
                   "loss": float(loss), "grad_norm": grad_norm, "skipped": skipped,
                   "skipped_total": state.skipped_steps, "lr": current_lr,
                   "elapsed_seconds_this_session": time.monotonic() - wall_start}
            with (run / "train.jsonl").open("a") as f:
                f.write(json.dumps(rec) + "\n")
            print(json.dumps(rec), flush=True)
        if info.main and state.step % probe_every == 0:
            record_probe()
        if val_every and state.step % val_every == 0:
            if validator is None:  # built at the first validation (needs imagenet256/val)
                validator = Validator(cfg, model, coder, whitener, weighter, time_weight, moments, device, info)
            rec = validator.run(model, ema, state.step, state.step / tr["steps"])
            if info.main:
                with (run / "val.jsonl").open("a") as f:
                    f.write(json.dumps(rec) + "\n")
                print(json.dumps({"val_step": rec["step"], "val_mse": rec["mse"],
                                  "val_loss_train_metric": rec["loss_train_metric"],
                                  "val_band_energy": rec["band_energy"], "val_seconds": rec["seconds"]}), flush=True)
        saving = state.step % tr["ckpt_every"] == 0 or state.step == stop or state.step in full_states
        if info.main and saving:
            save_checkpoint(run / "last.pt", model, ema, opt, state, cfg, generator, weighter,
                            data_sig, code_signature=code_sig)
            if state.step in full_states:
                copy_atomic(run / "last.pt", run / f"state_step_{state.step:07d}.pt")
        if info.main and state.step in milestones:
            save_ema_weights(run / f"ema_step_{state.step:07d}.pt", model, ema, state, cfg, data_sig)
        if saving or state.step in milestones:
            dist_barrier(info)
    if benchmark:
        timed = step_times[3:]
        mem = gather_objects(info, {"rank": info.rank,
                                    "allocated_gb": torch.cuda.max_memory_allocated(device) / 2 ** 30,
                                    "reserved_gb": torch.cuda.max_memory_reserved(device) / 2 ** 30,
                                    "data_wait_s_mean": statistics.mean(data_waits[3:])})
        if info.main:
            out = {"run_id": cfg["run_id"], "microbatch_size": tr["microbatch_size"],
                   "gradient_accumulation_steps": tr["gradient_accumulation_steps"],
                   "world_size": info.world, "rank_batch": share, "rank_microbatch": rank_micro,
                   "rank_accumulation_steps": share // rank_micro,
                   "num_workers": tr["num_workers"], "steps": len(step_times), "excluded_warmup_steps": 3,
                   "s_per_step_mean": statistics.mean(timed), "s_per_step_median": statistics.median(timed),
                   "samples_per_s": tr["batch_size"] / statistics.mean(timed),
                   "data_wait_s_mean": max(m["data_wait_s_mean"] for m in mem),
                   "peak_mem_allocated_gb": max(m["allocated_gb"] for m in mem),
                   "peak_mem_reserved_gb": max(m["reserved_gb"] for m in mem),
                   "per_rank": mem, "step_times": step_times, "runtime": runtime,
                   "measured_at": time.strftime("%Y-%m-%d %H:%M:%S %Z")}
            suffix = f"_w{info.world}" if info.enabled else ""
            path = Path(args.benchmark_json) if args.benchmark_json else \
                Path(args.output_root) / "_benchmarks" / f"{cfg['run_id']}_mb{tr['microbatch_size']}{suffix}.json"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(out, indent=2))
            print(json.dumps({k: v for k, v in out.items() if k not in ("step_times", "runtime")}), flush=True)
        finish_distributed(info)
        return
    if info.main:
        print(json.dumps({"status": "TRAINING_STOPPED_AT_REQUESTED_STEP", "step": state.step,
                          "schedule_steps": tr["steps"], "sampling_has_not_run": True,
                          "world_size": info.world}), flush=True)
    finish_distributed(info)


def finish_distributed(info):
    if info.enabled:
        torch.distributed.barrier()
        torch.distributed.destroy_process_group()


if __name__ == "__main__":
    main()
