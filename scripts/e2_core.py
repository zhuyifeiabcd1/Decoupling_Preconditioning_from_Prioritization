"""Shared math for the rebuttal diagnostics E2 (real-residual image damage)
and E5 (cross-pipeline band probes). Tensor-in/tensor-out; scripts own I/O.

Coordinates: STANDARDIZED (diag) training coordinates y = (z - mu) / sd, the
coordinates every compared DiT trains in. Directions are eigenvectors of the
channel correlation matrix Sigma_y in DESCENDING eigenvalue order (rank 1 =
largest), the convention of Table 1 / s11b / s15. Bands are index ranges on
that order: H = ranks 1-192, M = 193-576, T = 577-768.

Velocity residual -> data space: with x_t = (1-t) y + t eps and v* = eps - y,
the one-step clean estimate is y0_hat = x_t - t v_hat = y - t e (e = v_hat - v*).
Its decoded image against the decoded clean latent D(y) is the image-space
consequence of the residual at time t. Repairing band b by a fraction rho
gives y0_hat + rho t P_b e. Equal-energy injection adds a Gaussian error
confined to band b, scaled to a multiple of the actual ||t e||^2, to the clean
latent y.
"""

from __future__ import annotations

import random
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch

BANDS_768 = {"H": (0, 192), "M": (192, 576), "T": (576, 768)}


# ---------------------------------------------------------------- basis / bands
def std_basis(moments: dict):
    """(mu, sd, lam_desc, U_desc) of the channel correlation matrix, fp64."""
    mu = moments["mu"].double()
    sigma = moments["sigma"].double()
    sd = torch.sqrt(torch.diagonal(sigma))
    corr = sigma / sd[:, None] / sd[None, :]
    corr = 0.5 * (corr + corr.T)
    lam, u = torch.linalg.eigh(corr)
    return mu, sd, lam.flip(0), u.flip(1)


def equal_bins(d: int, n_bins: int) -> list[tuple[int, int]]:
    if d % n_bins:
        raise ValueError(f"{d} dims do not split into {n_bins} equal bins")
    w = d // n_bins
    return [(i * w, (i + 1) * w) for i in range(n_bins)]


def mode_energy(e: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
    """(B, N, D) residual -> (B, D) per-mode energy, mean over tokens."""
    proj = e.float() @ u.float()
    return proj.pow(2).mean(dim=1)


def band_totals(mode_e: torch.Tensor, bands: dict) -> dict:
    """(..., D) per-mode energies -> {band: (...,) summed over the band's modes}."""
    return {k: mode_e[..., a:b].sum(dim=-1) for k, (a, b) in bands.items()}


def project_band(e: torch.Tensor, u_band: torch.Tensor) -> torch.Tensor:
    """Orthogonal projection of (B, N, D) onto span(u_band) (D, k)."""
    return (e.float() @ u_band) @ u_band.T


def x0_estimate(x_t: torch.Tensor, v: torch.Tensor, t: float) -> torch.Tensor:
    return x_t - t * v


def per_image_energy(x: torch.Tensor) -> torch.Tensor:
    """Total squared norm over tokens and dims, (B, N, D) -> (B,)."""
    return x.float().pow(2).flatten(1).sum(dim=1)


def band_gaussian(shape, u_band: torch.Tensor, generators: list) -> torch.Tensor:
    """Gaussian error confined to span(u_band); one generator per image."""
    b, n, _ = shape
    k = u_band.shape[1]
    g = torch.stack([torch.randn(n, k, generator=gen) for gen in generators])
    return g.to(u_band.device) @ u_band.T


def scale_to_energy(delta: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Rescale each image's delta so its total energy equals target (B,)."""
    cur = per_image_energy(delta).clamp_min(1e-20)
    return delta * (target / cur).sqrt().view(-1, 1, 1)


def bin_directions(u: torch.Tensor, bins: list, per_bin: int, seed: int) -> list:
    """Random unit vectors inside each bin's eigen-subspace: [(bin, dir (D,))]."""
    g = torch.Generator().manual_seed(seed)
    out = []
    for j, (a, b) in enumerate(bins):
        sub = u[:, a:b].double().cpu()
        for _ in range(per_bin):
            c = torch.randn(b - a, generator=g, dtype=torch.float64)
            out.append((j, (sub @ (c / c.norm())).float()))
    return out


def image_seed(base: int, *keys: int) -> int:
    """Deterministic per-(image, t, ...) seed, independent of batching/model."""
    s = int(base)
    for k in keys:
        s = (s * 1_000_003 + int(k) + 1) % (2**61 - 1)
    return s


def generators_for(base: int, idxs, *keys: int) -> list:
    return [torch.Generator().manual_seed(image_seed(base, int(i), *keys)) for i in idxs]


def noise_for(shape_tail, base: int, idxs, *keys: int) -> torch.Tensor:
    return torch.stack([torch.randn(*shape_tail, generator=g) for g in generators_for(base, idxs, *keys)])


# ---------------------------------------------------------------- image metrics
def pixel_mse(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Per-image MSE in [0, 1] pixel units for images in [-1, 1]."""
    return ((a.float() - b.float()) * 0.5).pow(2).flatten(1).mean(dim=1)


class LPIPSMetric:
    """Paired LPIPS(VGG) per image; inputs in [-1, 1]."""

    def __init__(self, device: str, net: str = "vgg"):
        import lpips

        self.fn = lpips.LPIPS(net=net, verbose=False).to(device).eval()
        self.fn.requires_grad_(False)

    @torch.no_grad()
    def __call__(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        return self.fn(a.float(), b.float()).flatten().float()


# ---------------------------------------------------------------- statistics
def bootstrap_index(n: int, reps: int, seed: int) -> np.ndarray:
    return np.random.default_rng(seed).integers(0, n, size=(reps, n))


def summarize(values, idx: np.ndarray) -> dict:
    """Mean and 95% percentile bootstrap CI over images (shared index matrix)."""
    v = np.asarray(values, dtype=np.float64)
    means = v[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {"mean": float(v.mean()), "ci95": [float(lo), float(hi)], "n": int(v.shape[0])}


def rankdata(x) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty(len(x), dtype=np.float64)
    ranks[order] = np.arange(1, len(x) + 1)
    for v in np.unique(x):  # average ties
        m = x == v
        if m.sum() > 1:
            ranks[m] = ranks[m].mean()
    return ranks


def spearman(a, b) -> float:
    ra, rb = rankdata(a), rankdata(b)
    ra, rb = ra - ra.mean(), rb - rb.mean()
    den = np.sqrt((ra**2).sum() * (rb**2).sum())
    return float((ra * rb).sum() / den) if den > 0 else float("nan")


# ---------------------------------------------------------------- data / models
def class_balanced_manifest(samples, per_class: int, seed: int) -> list[int]:
    """Indices into `samples` [(path, label)]: per_class per label, label order."""
    by_class: dict[int, list[int]] = {}
    for i, (_, lab) in enumerate(samples):
        by_class.setdefault(int(lab), []).append(i)
    rng = random.Random(seed)
    out = []
    for lab in sorted(by_class):
        out.extend(sorted(rng.sample(by_class[lab], per_class)))
    return out


def model_dims(cfg: dict) -> dict:
    latent = cfg.get("latent", {})
    m = cfg["model"]
    return {"in_dim": int(latent.get("token_dim", 768)), "hidden": int(m["hidden"]),
            "depth": int(m["depth"]), "heads": int(m["heads"]),
            "num_classes": int(m.get("num_classes", 1000))}


def load_dit(cfg: dict, ckpt_path, device: str, attention_backend: str, weights: str = "ema"):
    """DiT in fp32 from an old (s03) or rebuttal checkpoint; EMA shadow or online."""
    from zca_rae.dit import DiT

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = deepcopy(cfg if cfg is not None else ckpt["config"])
    dims = model_dims(cfg)
    model = DiT(in_dim=dims["in_dim"], hidden=dims["hidden"], depth=dims["depth"],
                heads=dims["heads"], num_classes=dims["num_classes"],
                attention_backend=attention_backend)
    state = dict(ckpt["model"])
    if weights == "ema":
        if "ema" not in ckpt:
            raise KeyError(f"{ckpt_path} has no EMA state")
        state.update(ckpt["ema"]["shadow"])
    elif weights != "online":
        raise ValueError(weights)
    model.load_state_dict(state, strict=True)
    model = model.float().to(device).eval().requires_grad_(False)
    return model, cfg, int(ckpt.get("step", -1))


def load_whitener(cfg: dict, data_root: Path, device: str):
    from zca_rae.whitening import Whitener

    w = cfg.get("whitening", {})
    variant = w.get("variant", "diag")
    if variant != "diag":
        raise ValueError(f"E2 bands are defined in standardized (diag) coordinates, got {variant}")
    path = Path(data_root) / w.get("stats_dir", "stats") / "whitener_diag.pt"
    return Whitener.load(str(path)).to(device)
