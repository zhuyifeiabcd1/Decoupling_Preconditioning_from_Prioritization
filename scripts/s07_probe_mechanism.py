#!/usr/bin/env python
"""R014: qualitative mechanism probe on a trained diag-arm checkpoint."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from s04_sample import load_checkpoint_model
from zca_rae.utils import DATA_ROOT, load_config


def jvp_norm(model, x: torch.Tensor, direction: torch.Tensor, label: torch.Tensor) -> float:
    t = torch.full((x.shape[0],), 0.9, device=x.device)

    def fn(inp):
        return model(inp, t, label)

    _, out_jvp = torch.autograd.functional.jvp(fn, x, direction, create_graph=False, strict=False)
    return float(out_jvp.norm(dim=-1).mean().detach().cpu())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--topk", type=int, default=16)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--out-dir", default=str(DATA_ROOT / "probe"))
    args = parser.parse_args()

    cfg = load_config(args.config)
    model, _pre, ema = load_checkpoint_model(cfg, Path(args.ckpt), args.device, use_ema=True)
    if ema is not None:
        with ema.swap(model):
            run_probe(model, args)
    else:
        run_probe(model, args)


def run_probe(model, args) -> None:
    moments = torch.load(DATA_ROOT / "stats" / "moments.pt", map_location="cpu", weights_only=False)
    sigma = moments["sigma"].double()
    evals, evecs = torch.linalg.eigh(sigma)
    order = torch.argsort(evals, descending=True)
    evals = evals[order]
    evecs = evecs[:, order].float().to(args.device)

    model.eval()
    x = torch.randn(2, 256, 768, device=args.device, requires_grad=True)
    label = torch.zeros(2, dtype=torch.long, device=args.device)
    top_vals = []
    rand_vals = []
    gen = torch.Generator(device=args.device).manual_seed(0)
    for i in range(args.topk):
        v = evecs[:, i].view(1, 1, 768).expand_as(x).contiguous()
        top_vals.append(jvp_norm(model, x, v, label))
        r = torch.randn(x.shape, device=args.device, generator=gen)
        r = r / r.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        rand_vals.append(jvp_norm(model, x, r, label))

    inv_sqrt = evals[: args.topk].rsqrt().cpu().tolist()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    report = {
        "ckpt": str(Path(args.ckpt).resolve()),
        "topk": args.topk,
        "top_eig_jvp_norm": top_vals,
        "random_jvp_norm": rand_vals,
        "lambda_inv_sqrt_top": inv_sqrt,
    }
    (out_dir / "probe_report.json").write_text(json.dumps(report, indent=2))
    plt.figure(figsize=(6, 4))
    plt.plot(top_vals, label="top eig directions")
    plt.plot(rand_vals, label="random directions")
    plt.plot(inv_sqrt, label="lambda^-1/2")
    plt.legend()
    plt.tight_layout()
    fig = out_dir / "jvp_spectrum.png"
    plt.savefig(fig, dpi=200)
    print(json.dumps({**report, "figure": str(fig)}, indent=2))


if __name__ == "__main__":
    main()
