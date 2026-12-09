#!/usr/bin/env python
"""E3: controlled AdamW continuations from one complete-state parent (rebuttal.md §4 E3).

For every (stream, arm) the parent's model, Adam moments, EMA, RNG and train
state are restored, the arm's loss metric M is installed explicitly (its hash
is recorded), and training continues for --steps updates at the parent's
absolute-step LR. Within a stream every arm sees the identical replay of
images, flips, t, noise and label dropout; streams differ in all of them.

Arms (descending-rank bands H 1-192, M 193-576, T 577-768 of Sigma_y):
  EQ          plain MSE (the parent's own objective)
  H+/H-, M+/M-, T+/T-  w = 1 +/- amplitude * (I_band - f_band)   (trace-preserving)
  COV         CovAlign (spectral_pow, gamma = 1)
At each horizon in --observe the ONLINE model's unweighted residual energy per
Sigma_y eigendirection is measured on a fixed held-out probe (one image per
class, t in {0.1,...,0.9}, fixed noise; identical for all arms and streams).
The online weights at the last horizon are saved for decoded-LPIPS scoring.

--shard i/n runs a deterministic subset of the (stream, arm) branches, so n processes
(one per GPU) cover all of them; e3_response.py checks that every branch exists.

Output: <output-root>/e3_<parent run>_step<k>/<arm>_s<stream>/
  summary.json (band energies per horizon, band-mean metric weights, M hash, lr/skip trace)
  residuals.pt (per-horizon (t, eigendirection) energies, ascending eigh order)
  final_online.pt (online model state_dict at the last horizon)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from zca_rae.rebuttal_training import (
    validate_config, draw_flow_batch, accumulate_gradients, ForeachEMA, TrainState,
    optimizer_step, lr_at, ReplayImages, CHECKPOINT_FORMATS, data_signature, code_signature,
    setup_precision, required_inputs, signature_inputs, build_time_weight, restore_cuda_rng,
)

CODE_ROOT = Path(__file__).resolve().parents[1]
ARMS = ["EQ", "H+", "H-", "M+", "M-", "T+", "T-", "COV"]
T_GRID = (0.1, 0.3, 0.5, 0.7, 0.9)
EVAL_SEED = 20261025


def arm_dir_name(arm):
    return arm.replace("+", "_plus").replace("-", "_minus")


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--parent", required=True, help="complete-state parent, e.g. state_step_0025000.pt")
    p.add_argument("--data-root", required=True)
    p.add_argument("--output-root", required=True)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--arms", default=",".join(ARMS))
    p.add_argument("--streams", default="101,102,103")
    p.add_argument("--steps", type=int, default=1000)
    p.add_argument("--observe", default="0,1,10,100,250,1000")
    p.add_argument("--amplitude", type=float, default=0.5)
    p.add_argument("--eval-images", type=int, default=1000)
    p.add_argument("--eval-split", default="val", choices=["val", "train"])
    p.add_argument("--eval-batch", type=int, default=250)
    p.add_argument("--num-workers", type=int)
    p.add_argument("--shard", default="0/1", help="i/n: run branches k with k %% n == i of the (stream, arm) list")
    return p.parse_args()


def shard_branches(streams, arms, shard):
    """Deterministic split of the stream-major (stream, arm) branch list into n shards."""
    i, n = (int(x) for x in shard.split("/"))
    if not 0 <= i < n:
        raise ValueError(f"invalid --shard {shard}")
    branches = [(stream, arm) for stream in streams for arm in arms]
    return [b for k, b in enumerate(branches) if k % n == i]


def arm_metric(arm, cfg, moments, lam, basis, amplitude, device):
    """(weighter or None, per-direction weights in ascending eigh order, hash)."""
    from zca_rae.loss_weight import SpectralWeighter, REBUTTAL_BANDS, band_weights, build_weighter
    d = basis.shape[0]
    if arm == "EQ":
        w = torch.ones(d, dtype=torch.float64)
        return None, w, "plain_mse"
    if arm == "COV":
        cov_cfg = {**cfg, "loss_weight": {"mode": "spectral_pow", "gamma_start": 1.0,
                                          "gamma_end": 1.0, "anneal_end_frac": 0.0}}
        weighter = build_weighter(cov_cfg, moments, device)
        w = weighter.lam.double().pow(1.0)
        w = (w * (d / w.sum())).cpu()  # on the host like the other arms' w (lam lives on the device)
        digest = hashlib.sha256(weighter.basis.cpu().numpy().tobytes() + w.numpy().tobytes())
        return weighter, w, digest.hexdigest()
    band, sign = arm[0], +1 if arm[1] == "+" else -1
    w = band_weights(d, REBUTTAL_BANDS[band], sign, amplitude)
    weighter = SpectralWeighter("fixed_profile", basis=basis.float(), w=w.float()).to(device)
    digest = hashlib.sha256(basis.float().numpy().tobytes() + w.float().numpy().tobytes())
    return weighter, w, digest.hexdigest()


def band_means(w):
    from zca_rae.loss_weight import REBUTTAL_BANDS, band_mask_ascending
    return {name: float(w[band_mask_ascending(len(w), band)].mean()) for name, band in REBUTTAL_BANDS.items()}


def band_energies(energy):
    """energy: (len(T_GRID), d) mean squared projections -> per-band share of the MSE."""
    from zca_rae.loss_weight import REBUTTAL_BANDS, band_mask_ascending
    d = energy.shape[-1]
    mean_t = energy.mean(0)
    return {name: float(mean_t[band_mask_ascending(d, band)].sum() / d) for name, band in REBUTTAL_BANDS.items()}


def stream_loader(base, cfg, stream, steps, num_workers):
    """Arm-shared replay for one stream: its own permutation and flip key."""
    batch = int(cfg["train"]["batch_size"])
    seed = 7919 * int(stream) + 104729
    gen = torch.Generator().manual_seed(seed)
    indices = torch.randperm(len(base), generator=gen)[: steps * batch].tolist()
    if len(indices) < steps * batch:
        raise ValueError("dataset too small for the requested continuation")
    return DataLoader(Subset(ReplayImages(base, seed, 0), indices), batch_size=batch, shuffle=False,
                      drop_last=True, num_workers=num_workers, pin_memory=True,
                      persistent_workers=False)


def make_eval_probe(split, coder, whitener, device, n_images, encoder_batch):
    from zca_rae.data import ImageNet256
    ds = ImageNet256(split, hflip=False)
    stride = len(ds) // n_images
    if stride < 1:
        raise ValueError("not enough evaluation images")
    idx = [i * stride for i in range(n_images)]  # val: the first image of every class
    ys, labels = [], []
    for start in range(0, n_images, encoder_batch):
        part = idx[start:start + encoder_batch]
        images = torch.stack([ds[i][0] for i in part]).to(device)
        with torch.no_grad():
            ys.append(whitener(coder.encode(images)).float())
        labels.extend(int(ds[i][1]) for i in part)
    return {"indices": idx, "y": torch.cat(ys), "labels": torch.tensor(labels, device=device)}


@torch.no_grad()
def measure(model, probe, basis64, batch):
    """Unweighted per-eigendirection residual energy of the online model, (len(T_GRID), d)."""
    y, labels = probe["y"], probe["labels"]
    d = y.shape[-1]
    energy = torch.zeros(len(T_GRID), d, dtype=torch.float64, device=y.device)
    for j, t_value in enumerate(T_GRID):
        for bi, start in enumerate(range(0, len(y), batch)):
            yb, lb = y[start:start + batch], labels[start:start + batch]
            gen = torch.Generator(device=y.device).manual_seed(EVAL_SEED + 1000 * j + bi)
            noise = torch.randn(yb.shape, generator=gen, device=y.device, dtype=torch.float32)
            t = torch.full((len(yb),), t_value, device=y.device)
            err = model((1.0 - t_value) * yb + t_value * noise, t, lb).float() - (noise - yb)
            proj = err.reshape(-1, d).double() @ basis64
            energy[j] += proj.square().sum(0)
        energy[j] /= len(y) * y.shape[1]
    return energy.cpu()


def main():
    args = parse_args()
    os.environ["ZCA_RAE_DATA"] = str(Path(args.data_root).resolve())
    observe = sorted({int(x) for x in args.observe.split(",")})
    arms, streams = args.arms.split(","), [int(s) for s in args.streams.split(",")]
    if any(a not in ARMS for a in arms) or observe[-1] != args.steps or observe[0] < 0:
        raise ValueError("unknown arm, or --observe must end at --steps")
    payload = torch.load(args.parent, map_location="cpu", weights_only=False)
    if payload.get("format") not in CHECKPOINT_FORMATS or "opt" not in payload:
        raise ValueError("E3 needs a complete rebuttal training state (model, Adam, EMA, RNG)")
    cfg = payload["config"]
    validate_config(cfg)
    time_weight = build_time_weight(cfg)
    if cfg["loss_weight"]["mode"] != "none" or time_weight is not None:
        raise ValueError("E3 parents are Equal-MSE runs (B-EQ)")
    tr = cfg["train"]
    if args.num_workers is not None:
        tr["num_workers"] = args.num_workers
    device = torch.device(args.device)
    precision_name, attention_name = setup_precision(tr["precision"], device)
    root = Path(args.data_root).resolve()
    required_inputs(cfg, root)

    from zca_rae.data import ImageNet256
    from zca_rae.encoder import build_coder
    from zca_rae.dit import DiT
    from zca_rae.whitening import Whitener
    from zca_rae.loss_weight import training_covariance_eigh

    model = DiT(in_dim=int(cfg["latent"]["token_dim"]), hidden=cfg["model"]["hidden"],
                depth=cfg["model"]["depth"], heads=cfg["model"]["heads"], num_classes=1000,
                attention_backend=cfg["model"]["attention_backend"],
                checkpoint_blocks=cfg["model"].get("checkpoint_blocks", False)).to(device).train()
    coder = build_coder(cfg["latent"]["kind"], device=str(device))
    stats = root / cfg["whitening"]["stats_dir"]
    whitener = Whitener.load(str(stats / "whitener_diag.pt")).to(device)
    moments = torch.load(stats / "moments.pt", map_location="cpu", weights_only=True)
    base = ImageNet256("train", hflip=False)
    data_sig = data_signature(root, base.samples, signature_inputs(cfg, root, coder))
    if data_sig != payload["data_signature"]:
        raise ValueError("parent was trained on different data/statistics/frozen coder")
    code_sig = code_signature(sorted((CODE_ROOT / "zca_rae").glob("*.py")) + [Path(__file__).resolve()])
    lam, basis = training_covariance_eigh(moments["mu"], moments["sigma"], "diag")
    basis64 = basis.to(device)
    probe = make_eval_probe(args.eval_split, coder, whitener, device, args.eval_images,
                            int(tr["encoder_microbatch_size"]))
    parent_step = int(payload["step"])
    out_root = Path(args.output_root) / f"e3_{cfg['run_id']}_step{parent_step:07d}"
    out_root.mkdir(parents=True, exist_ok=True)

    for stream, arm in shard_branches(streams, arms, args.shard):
        out = out_root / f"{arm_dir_name(arm)}_s{stream}"
        if (out / "summary.json").is_file():
            print(json.dumps({"skip_done": str(out)}), flush=True)
            continue
        out.mkdir(parents=True, exist_ok=True)
        # Restore the complete parent state for every arm.
        model.load_state_dict(payload["model"], strict=True)
        ema = ForeachEMA(model, tr["ema_decay"]); ema.load_state_dict(payload["ema"])
        opt = torch.optim.AdamW(model.parameters(), lr=tr["lr"], betas=tuple(tr["betas"]),
                                eps=tr["eps"], weight_decay=tr["weight_decay"], fused=device.type == "cuda")
        opt.load_state_dict(payload["opt"])
        state = TrainState(**payload["train_state"])
        torch.set_rng_state(payload["torch_rng"]); random.setstate(payload["python_rng"])
        np.random.set_state(payload["numpy_rng"])
        restore_cuda_rng(payload["cuda_rng"], device)
        # Install the arm's metric explicitly (no weighter state comes from the parent).
        weighter, w, m_hash = arm_metric(arm, cfg, moments, lam, basis, args.amplitude, str(device))
        generator = torch.Generator(device=device).manual_seed(1_000_003 * stream + 130363)
        batches = iter(stream_loader(base, cfg, stream, args.steps, int(tr["num_workers"])))
        energies, trace, wall = {}, [], time.monotonic()
        if 0 in observe:
            energies[0] = measure(model, probe, basis64, args.eval_batch)
        for h in range(1, args.steps + 1):
            images, labels = next(batches)
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            with torch.no_grad():
                encoded = [coder.encode(x) for x in images.split(tr["encoder_microbatch_size"])]
                y = whitener(torch.cat(encoded)).float()
            t, noise, labels = draw_flow_batch(y, labels, tr["label_dropout"], generator)
            current_lr = lr_at(cfg, state.step)
            for group in opt.param_groups:
                group["lr"] = current_lr
            opt.zero_grad(set_to_none=True)
            loss = accumulate_gradients(model, y, t, noise, labels, tr["microbatch_size"], weighter,
                                        precision=tr["precision"], progress=state.step / tr["steps"])
            grad_norm, skipped = optimizer_step(model, opt, ema, state, tr)
            trace.append({"h": h, "step": state.step, "lr": current_lr, "loss": float(loss),
                          "grad_norm": grad_norm, "skipped": skipped})
            if h in observe:
                energies[h] = measure(model, probe, basis64, args.eval_batch)
        torch.save({"observe": observe, "t_grid": T_GRID, "order": "eigh_ascending",
                    "energy": torch.stack([energies[h] for h in observe])}, out / "residuals.pt")
        torch.save({"model": model.state_dict(), "arm": arm, "stream": stream,
                    "parent": str(Path(args.parent).resolve()), "parent_step": parent_step,
                    "step": state.step, "config": cfg}, out / "final_online.pt")
        summary = {"arm": arm, "stream": stream, "parent": str(Path(args.parent).resolve()),
                   "parent_run": cfg["run_id"], "parent_step": parent_step, "steps": args.steps,
                   "amplitude": args.amplitude, "observe": observe, "metric_hash": m_hash,
                   "band_mean_weight": band_means(w),
                   "band_energy": {str(h): band_energies(energies[h]) for h in observe},
                   "mse": {str(h): float(energies[h].mean(0).mean()) for h in observe},
                   "skipped_total": sum(r["skipped"] for r in trace), "trace": trace,
                   "eval": {"split": args.eval_split, "images": args.eval_images, "t_grid": T_GRID,
                            "seed": EVAL_SEED, "model": "online"},
                   "precision": precision_name, "attention": attention_name,
                   "data_signature": data_sig, "code_signature": code_sig,
                   "parent_code_signature": payload.get("code_signature"),
                   "seconds": time.monotonic() - wall}
        temporary = out / "summary.json.tmp"
        temporary.write_text(json.dumps(summary, indent=1))
        temporary.replace(out / "summary.json")
        print(json.dumps({"done": str(out), "mse_by_h": summary["mse"],
                          "skipped": summary["skipped_total"]}), flush=True)


if __name__ == "__main__":
    main()
