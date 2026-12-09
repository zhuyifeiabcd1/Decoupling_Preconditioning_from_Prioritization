#!/usr/bin/env python
"""U-phase 0: per-mode residual spectra of existing checkpoints + floor estimate.

For each trained checkpoint (EMA weights), measure the per-mode flow-matching
residual energy in the arm's TRAINING coordinates, projected onto the
correlation eigenbasis (stored ASCENDING to match torch.linalg.eigh, i.e. the
convention build_weighter uses):

    c_hat_i(t) = E[(u_i^T (v_hat - v_tgt))^2]     over the fixed 10k subset

per t-stratum and aggregated. c_hat contains the irreducible target-variance
floor; the floor is model-independent, so the elementwise MIN across the
longest-trained checkpoints is the per-mode floor estimate used by the
dynamic_priority weighter (relu(c_ema - floor)).

Also reports the aggregate per-mode residual RMS — the generation-relevant
perturbation scale that selects eps* for the s17 gain sweep.

Output: refine-logs/analysis/residual_spectrum.json
        stats/floor_{kind}.pt  {"floor_asc": (D,), "sources": [...]}
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch

from s04_sample import load_checkpoint_model
from s17_decoder_geometry import diag_cache_labels, load_diag_cache
from zca_rae.utils import DATA_ROOT

OUT = Path(__file__).resolve().parents[2] / "refine-logs" / "analysis" / "residual_spectrum.json"

CKPTS = {
    "dinov2": ["d1_dd", "c2_fixg1_conv"],
    "sdvae": ["r010_vae", "p2_vae_g1"],
}
T_STRATA = [0.1, 0.3, 0.5, 0.7, 0.9]
N_IMGS = 1280
BATCH = 64


def eigh_basis_asc(kind: str) -> torch.Tensor:
    mfile = "moments.pt" if kind == "dinov2" else "moments_sdvae.pt"
    m = torch.load(DATA_ROOT / "stats" / mfile, weights_only=True)
    sigma = m["sigma"].double()
    sd = torch.sqrt(torch.diagonal(sigma))
    corr = sigma / sd[:, None] / sd[None, :]
    _, u = torch.linalg.eigh(corr)
    return u                                    # ascending order


@torch.no_grad()
def measure_run(kind: str, run_id: str, device: str) -> dict:
    run_path = DATA_ROOT / "runs" / run_id
    cfg = json.loads((run_path / "config.json").read_text())
    assert cfg["whitening"]["variant"] == "diag", (run_id, "expected diag coords")
    ckpt_path = run_path / "last.pt"
    model, pre, ema = load_checkpoint_model(cfg, ckpt_path, device, use_ema=True)
    step = int(torch.load(ckpt_path, map_location="cpu", weights_only=False)["step"])
    u_asc = eigh_basis_asc(kind).float().to(device)
    d = u_asc.shape[0]
    z_all = load_diag_cache(kind, N_IMGS)
    labels_all = diag_cache_labels(N_IMGS)
    g = torch.Generator(device=device).manual_seed(1234)
    per_t = {}
    agg = torch.zeros(d, dtype=torch.float64, device=device)
    agg_n = 0
    with ema.swap(model):
        model.eval()
        for t_val in T_STRATA:
            acc = torch.zeros(d, dtype=torch.float64, device=device)
            n = 0
            for s in range(0, N_IMGS, BATCH):
                z = z_all[s:s + BATCH].to(device)
                lb = labels_all[s:s + BATCH].to(device)
                y = pre(z)
                eps = torch.randn(y.shape, device=device, generator=g)
                t = torch.full((y.shape[0],), t_val, device=device)
                x_t = (1.0 - t_val) * y + t_val * eps
                v_tgt = eps - y
                v_hat = model(x_t, t, lb)
                err = (v_hat - v_tgt).float().reshape(-1, d)
                proj = err @ u_asc
                acc += proj.double().pow(2).sum(dim=0)
                n += proj.shape[0]
            per_t[str(t_val)] = (acc / n).cpu()
            agg += acc
            agg_n += n
    del model, ema
    torch.cuda.empty_cache()
    c_asc = (agg / agg_n).cpu()
    print(f"{run_id} (step {step}): mean c {float(c_asc.mean()):.4f}, "
          f"rms median {float(c_asc.sqrt().median()):.3f}", flush=True)
    return {"step": step, "c_asc": c_asc, "per_t": per_t}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    results = json.loads(OUT.read_text()) if OUT.exists() else {}
    for kind, run_ids in CKPTS.items():
        floors = []
        for run_id in run_ids:
            key = f"{kind}/{run_id}"
            if key in results:
                floors.append(torch.tensor(results[key]["c_asc"], dtype=torch.float64))
                print(f"[skip] {key}")
                continue
            r = measure_run(kind, run_id, args.device)
            floors.append(r["c_asc"])
            results[key] = {
                "step": r["step"],
                "c_asc": r["c_asc"].tolist(),
                "per_t": {k: v.tolist() for k, v in r["per_t"].items()},
                "rms_stats": {
                    "median": float(r["c_asc"].sqrt().median()),
                    "q10": float(r["c_asc"].sqrt().quantile(0.1)),
                    "q90": float(r["c_asc"].sqrt().quantile(0.9)),
                },
            }
            OUT.write_text(json.dumps(results, indent=2))
        floor = torch.stack(floors).min(dim=0).values
        torch.save({"floor_asc": floor, "sources": run_ids, "coords": "diag"},
                   DATA_ROOT / "stats" / f"floor_{kind}.pt")
        print(f"floor_{kind}.pt saved (mean {float(floor.mean()):.4f})", flush=True)
    print("done ->", OUT)


if __name__ == "__main__":
    main()
