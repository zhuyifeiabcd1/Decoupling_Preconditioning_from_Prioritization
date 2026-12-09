#!/usr/bin/env python
"""R003 / GATE-1: latent covariance audit + build all whitener variants."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

from zca_rae.data import ImageNet256
from zca_rae.encoder import build_coder
from zca_rae.utils import DATA_ROOT, seed_everything
from zca_rae.whitening import (
    EPS_FLOOR,
    StreamingMoments,
    build_whitener,
    diag_corr_sigma,
    kappa_stats,
    save_whitener,
)

VARIANTS = (
    "scalar", "diag", "zca", "zca_clip10", "zca_clip100", "pca",
    "zca_pow25", "zca_pow50", "zca_pow75",  # dose-response ladder (B2)
)


def tensorless_stats(stats: dict) -> dict:
    return {k: v for k, v in stats.items() if k != "eigenvalues"}


def residual_kappa(sigma: torch.Tensor, whitener: dict) -> dict:
    w = whitener["W"].double()
    residual = w @ sigma.double() @ w.T
    residual = 0.5 * (residual + residual.T)
    return tensorless_stats(kappa_stats(residual))


def regularized_sigma_for_whitener(sigma: torch.Tensor) -> torch.Tensor:
    """Covariance after the same eigenvalue floor used by build_whitener.

    CODE_PLAN §3.1 defines ZCA diagnostics after applying the numerical floor
    before eigendecomposition. We also report unregularized residuals separately
    because real DINO latents can contain directions below that floor.
    """
    sigma = sigma.to(torch.float64)
    evals, evecs = torch.linalg.eigh(sigma)
    evals = evals.clamp_min(EPS_FLOOR * evals.max())
    reg = evecs @ torch.diag(evals) @ evecs.T
    return 0.5 * (reg + reg.T)


def plot_spectrum(raw: torch.Tensor, corr: torch.Tensor, zca_cov: torch.Tensor, out: Path) -> None:
    plt.figure(figsize=(7, 4))
    for name, sigma in [("raw", raw), ("diag", corr), ("zca", zca_cov)]:
        evals = kappa_stats(sigma)["eigenvalues"].double().cpu()
        plt.plot(torch.arange(len(evals)), evals.log10(), label=name)
    plt.xlabel("eigenvalue index")
    plt.ylabel("log10(lambda)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out, dpi=200)
    plt.close()


def outputs_complete(stats_dir: Path, prefix: str = "whitener", report_name: str = "kappa_report.json") -> bool:
    report = stats_dir / report_name
    whiteners = [stats_dir / f"{prefix}_{v}.pt" for v in VARIANTS]
    return report.exists() and all(p.exists() for p in whiteners)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--kind", choices=["dinov2", "sdvae"], default="dinov2")
    parser.add_argument("--n", type=int, default=200_000)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    seed_everything(args.seed)
    dim = 768 if args.kind == "dinov2" else 16
    prefix = "whitener" if args.kind == "dinov2" else "whitener_sdvae"
    report_name = "kappa_report.json" if args.kind == "dinov2" else "kappa_report_sdvae.json"
    moments_name = "moments.pt" if args.kind == "dinov2" else "moments_sdvae.pt"
    stats_dir = DATA_ROOT / "stats"
    stats_dir.mkdir(parents=True, exist_ok=True)
    if args.n == 200_000 and outputs_complete(stats_dir, prefix, report_name):
        print(f"R003 outputs already exist under {stats_dir}; skipping")
        print((stats_dir / report_name).read_text())
        return

    ds = ImageNet256("train", hflip=False)
    if len(ds) < args.n:
        raise RuntimeError(f"need at least {args.n} training images, found {len(ds)}")
    g = torch.Generator().manual_seed(args.seed)
    indices = torch.randperm(len(ds), generator=g)[: args.n].tolist()
    loader = DataLoader(
        Subset(ds, indices),
        batch_size=args.batch_size,
        shuffle=False,
        drop_last=False,
        num_workers=args.num_workers,
        pin_memory=True,
        persistent_workers=args.num_workers > 0,
    )

    coder = build_coder(args.kind, device=args.device)
    # Keep the fp64 covariance accumulator on the encoder device. This preserves
    # the required fp64 math while avoiding a CPU outer-product bottleneck.
    moments = StreamingMoments(dim, device=args.device)
    boot = [StreamingMoments(dim, device=args.device) for _ in range(4)]
    diag_dir = DATA_ROOT / "diag_cache"
    diag_dir.mkdir(parents=True, exist_ok=True)
    seen = 0
    cached = 0

    for imgs, _labels in tqdm(loader, desc="encode stats"):
        imgs = imgs.to(args.device, non_blocking=True)
        tokens = coder.encode(imgs)
        b = tokens.shape[0]
        moments.update(tokens.reshape(-1, dim))

        start, end = seen, seen + b
        for j in range(4):
            lo, hi = j * 50_000, (j + 1) * 50_000
            ov0, ov1 = max(start, lo), min(end, hi)
            if ov0 < ov1:
                local0, local1 = ov0 - start, ov1 - start
                boot[j].update(tokens[local0:local1].reshape(-1, dim))

        if cached < 10_000:
            take = min(b, 10_000 - cached)
            cache_path = diag_dir / f"{args.kind}_{cached:05d}_{cached + take:05d}.pt"
            if not cache_path.exists():
                torch.save(tokens[:take].detach().cpu().half(), cache_path)
            cached += take
        seen = end

    mu, sigma = moments.finalize()
    mu = mu.cpu()
    sigma = sigma.cpu()
    corr = diag_corr_sigma(sigma)
    raw_stats = kappa_stats(sigma)
    diag_stats = kappa_stats(corr)
    sigma_reg = regularized_sigma_for_whitener(sigma)

    whiteners = {}
    variant_stats = {}
    variant_unregularized_stats = {}
    for variant in VARIANTS:
        whitener = build_whitener(mu, sigma, variant)
        whiteners[variant] = whitener
        save_whitener(whitener, stats_dir / f"{prefix}_{variant}.pt")
        variant_stats[variant] = residual_kappa(sigma_reg, whitener)
        variant_unregularized_stats[variant] = residual_kappa(sigma, whitener)

    zca_w = whiteners["zca"]["W"].double()
    zca_cov = zca_w @ sigma_reg.double() @ zca_w.T
    zca_cov = 0.5 * (zca_cov + zca_cov.T)
    zca_stats = kappa_stats(zca_cov)
    if zca_stats["kappa"] >= 1.01:
        raise RuntimeError(f"ZCA numerical check failed: kappa={zca_stats['kappa']}")

    boot_kappas = []
    for sm in boot:
        _, s = sm.finalize()
        s = s.cpu()
        boot_kappas.append(kappa_stats(diag_corr_sigma(s))["kappa"])

    report = {
        "n_images": args.n,
        "n_tokens": moments.count,
        "raw": tensorless_stats(raw_stats),
        "diag": tensorless_stats(diag_stats),
        "zca": tensorless_stats(zca_stats),
        "variants": variant_stats,
        "variants_unregularized_sigma": variant_unregularized_stats,
        "regularization": {
            "eigenvalue_floor_relative_to_lambda_max": EPS_FLOOR,
            "variants_use_regularized_sigma_for_residual_kappa": True,
        },
        "bootstrap_diag_kappa": {
            "values": boot_kappas,
            "min": min(boot_kappas),
            "max": max(boot_kappas),
        },
    }
    # GATE-1 uses the robust kappa_99 (q99/q01 of the eigenvalues): the raw
    # max/min kappa is inflated to ~1/EPS_FLOOR by near-null tail directions of
    # a near-singular Sigma and does not measure the anisotropy the DiT must
    # actually learn to undo. Raw kappa is still reported alongside.
    kappa_diag = diag_stats["kappa"]
    kappa_diag_99 = diag_stats["kappa_99"]
    if kappa_diag_99 >= 20:
        verdict = "GO"
    elif kappa_diag_99 < 5:
        verdict = "KILL"
    else:
        verdict = "GREY"
    report["gate1"] = {
        "criterion": "kappa_99_of_diag_corr",
        "kappa_diag_99": kappa_diag_99,
        "kappa_diag_raw": kappa_diag,
        "verdict": verdict,
    }
    if args.kind == "sdvae":
        report["gate1"]["note"] = "informational only; GATE-1 is defined on the RAE (dinov2) latent"

    torch.save({"mu": mu, "sigma": sigma, "count": moments.count}, stats_dir / moments_name)
    (stats_dir / report_name).write_text(json.dumps(report, indent=2))
    spectrum_name = "eigenspectrum.png" if args.kind == "dinov2" else "eigenspectrum_sdvae.png"
    plot_spectrum(sigma, corr, zca_cov, stats_dir / spectrum_name)
    print(json.dumps(report["gate1"], indent=2))


if __name__ == "__main__":
    main()
