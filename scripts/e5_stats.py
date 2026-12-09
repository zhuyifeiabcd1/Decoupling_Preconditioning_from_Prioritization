#!/usr/bin/env python
"""Rebuttal E5: latent statistics for a second encoder, paper-appendix protocol:
mu and Sigma_raw in fp64 over all 256 tokens of 200k randomly selected
training images (selection seed 0 via torch.randperm, no flip), pooled over
token positions. Writes, in the formats of stats/moments.pt and
stats/whitener_diag.pt (so configs can point whitening.stats_dir at it):

  DATA_ROOT/<out-subdir>/moments.pt       {mu, sigma, count}
  DATA_ROOT/<out-subdir>/whitener_diag.pt {variant, mu, W, W_inv}
  DATA_ROOT/<out-subdir>/kappa_report.json

  python scripts/e5_stats.py --kind mae        # -> stats_mae/
  python scripts/e5_stats.py --kind siglip2    # -> stats_siglip2/
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from torch.utils.data import DataLoader, Subset

from zca_rae.utils import DATA_ROOT, seed_everything
from zca_rae.whitening import StreamingMoments, build_whitener, diag_corr_sigma, kappa_stats, save_whitener

DIMS = {"dinov2": 768, "mae": 768, "siglip2": 768, "sdvae": 16}


def selection(n_total: int, n: int, seed: int) -> list[int]:
    g = torch.Generator().manual_seed(seed)
    return torch.randperm(n_total, generator=g)[:n].tolist()


def spectrum_report(mu: torch.Tensor, sigma: torch.Tensor, count: int, n_images: int) -> dict:
    corr = diag_corr_sigma(sigma)
    lam = torch.linalg.eigvalsh(corr).flip(0).clamp_min(0)
    frac = lam.cumsum(0) / lam.sum()
    d = lam.shape[0]
    q = {f"q{p}": float(torch.quantile(lam, 1 - p / 100)) for p in (1, 10, 50, 90, 99)}
    tops = sorted({max(1, d // 96), max(1, d // 24), max(1, round(d / 10)), d // 4, d // 2})
    raw = {k: v for k, v in kappa_stats(sigma).items() if k != "eigenvalues"}
    dg = {k: v for k, v in kappa_stats(corr).items() if k != "eigenvalues"}
    return {"n_images": n_images, "n_tokens": count, "dim": d, "raw": raw, "diag": dg,
            "corr_eig_desc_quantiles": q, "trace_fraction_top_k": {str(k): float(frac[k - 1]) for k in tops}}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--kind", choices=sorted(DIMS), required=True)
    p.add_argument("--n", type=int, default=200_000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--num-workers", type=int, default=8)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--out-subdir", default=None, help="default stats_<kind> (never overwrites stats/)")
    a = p.parse_args()
    from zca_rae.data import ImageNet256
    from zca_rae.encoder import build_coder

    seed_everything(a.seed)
    out = DATA_ROOT / (a.out_subdir or f"stats_{a.kind}")
    if out.resolve() == (DATA_ROOT / "stats").resolve():
        raise ValueError("refusing to overwrite the archived stats/ directory")
    out.mkdir(parents=True, exist_ok=True)
    if (out / "moments.pt").exists() and (out / "whitener_diag.pt").exists():
        print(f"{out} already complete; skipping")
        return
    ds = ImageNet256("train", hflip=False)
    idx = selection(len(ds), a.n, a.seed)
    loader = DataLoader(Subset(ds, idx), batch_size=a.batch_size, shuffle=False, drop_last=False,
                        num_workers=a.num_workers, pin_memory=True, persistent_workers=a.num_workers > 0)
    coder = build_coder(a.kind, device=a.device)
    dim = DIMS[a.kind]
    mom = StreamingMoments(dim, device=a.device)
    seen = 0
    for imgs, _ in loader:
        tok = coder.encode(imgs.to(a.device, non_blocking=True))
        assert tok.shape[-1] == dim, tok.shape
        mom.update(tok.reshape(-1, dim))
        seen += tok.shape[0]
        if seen % (a.batch_size * 200) == 0:
            print(f"{a.kind}: {seen}/{len(idx)}", flush=True)
    mu, sigma = mom.finalize()
    mu, sigma = mu.cpu(), sigma.cpu()
    torch.save({"mu": mu, "sigma": sigma, "count": mom.count}, out / "moments.pt")
    save_whitener(build_whitener(mu, sigma, "diag"), out / "whitener_diag.pt")
    rep = spectrum_report(mu, sigma, mom.count, len(idx))
    rep.update({"kind": a.kind, "selection": f"torch.randperm(len(train), seed={a.seed})[:{a.n}], no flip"})
    (out / "kappa_report.json").write_text(json.dumps(rep, indent=2))
    print(json.dumps({k: rep[k] for k in ("kind", "n_tokens", "corr_eig_desc_quantiles")}, indent=1))


if __name__ == "__main__":
    main()
