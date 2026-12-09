"""Whitening pre-conditioners for frozen RAE latents.

★ FULLY IMPLEMENTED — do not modify the math. See CODE_PLAN.md §3.1.

All statistics are accumulated and eigendecomposed in float64; the saved
whitener buffers are float32. A whitener is a fixed affine map applied per
token: y = W @ (z - mu), inverted as z = W_inv @ y + mu.

Variants: none | scalar | diag | zca | zca_clip{K} | pca
"""

from __future__ import annotations

import torch

EPS_FLOOR = 1e-6  # eigenvalue floor, relative to lambda_max

VARIANTS = (
    "none", "scalar", "diag", "zca", "zca_clip10", "zca_clip100", "pca",
    # matrix-power partial whitening W = Sigma^{-alpha/2}, alpha = pct/100.
    # Residual covariance is exactly Sigma^{1-alpha}, so residual kappa =
    # kappa^{1-alpha} — the clean one-parameter dose-response family. The clip
    # family turned out to degenerate on real RAE spectra (lambda_min sits at
    # the numerical floor, so clipping at K*lambda_min only touches the <q01
    # tail and residual kappa_99 stays ~1, indistinguishable from full ZCA).
    "zca_pow25", "zca_pow50", "zca_pow75",
    # negative alpha = ANTI-whitening (sharpen the spectrum, steepen the
    # implicit curriculum): gate G3 of the anisotropy-is-a-curriculum idea.
    "zca_pow-50",
)


class StreamingMoments:
    """fp64 streaming accumulator for mean and second moment over tokens.

    Feed batches of tokens with shape (N, D); N may vary per call.
    """

    def __init__(self, dim: int, device: str = "cpu"):
        self.dim = dim
        self.count = 0
        self.sum_x = torch.zeros(dim, dtype=torch.float64, device=device)
        self.sum_xxT = torch.zeros(dim, dim, dtype=torch.float64, device=device)

    @torch.no_grad()
    def update(self, tokens: torch.Tensor) -> None:
        assert tokens.dim() == 2 and tokens.shape[1] == self.dim, tokens.shape
        x = tokens.to(self.sum_x.device, torch.float64)
        self.count += x.shape[0]
        self.sum_x += x.sum(dim=0)
        self.sum_xxT += x.T @ x

    def finalize(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Returns (mu [D], Sigma [D, D]) in float64."""
        assert self.count > 1, "need at least 2 samples"
        mu = self.sum_x / self.count
        # unbiased covariance
        sigma = (self.sum_xxT - self.count * torch.outer(mu, mu)) / (self.count - 1)
        sigma = 0.5 * (sigma + sigma.T)  # enforce symmetry
        return mu, sigma

    def state_dict(self) -> dict:
        return {"count": self.count, "sum_x": self.sum_x, "sum_xxT": self.sum_xxT}

    def load_state_dict(self, sd: dict) -> None:
        self.count = sd["count"]
        self.sum_x = sd["sum_x"].to(torch.float64)
        self.sum_xxT = sd["sum_xxT"].to(torch.float64)


def _eig_sym(sigma: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Eigendecomposition of a symmetric PSD matrix with a relative floor.

    Returns (evals [D] ascending, evecs [D, D]) in float64.
    """
    sigma = sigma.to(torch.float64)
    evals, evecs = torch.linalg.eigh(sigma)
    lam_max = evals.max()
    floor = EPS_FLOOR * lam_max
    evals = evals.clamp_min(floor)
    return evals, evecs


def kappa_stats(sigma: torch.Tensor) -> dict:
    """Condition-number diagnostics of a covariance matrix (fp64).

    Returns kappa (max/min eig), kappa_99 (q99/q01), d_eff ((sum l)^2 / sum l^2).
    """
    evals, _ = _eig_sym(sigma)
    q01 = torch.quantile(evals, 0.01)
    q99 = torch.quantile(evals, 0.99)
    d_eff = evals.sum() ** 2 / (evals**2).sum()
    return {
        "kappa": (evals.max() / evals.min()).item(),
        "kappa_99": (q99 / q01).item(),
        "d_eff": d_eff.item(),
        "eigenvalues": evals.cpu(),
    }


def diag_corr_sigma(sigma: torch.Tensor) -> torch.Tensor:
    """Residual covariance AFTER per-channel std (RAE default), i.e. the
    correlation matrix D^{-1/2} Sigma D^{-1/2}. Its kappa is the GATE-1 number."""
    d = torch.sqrt(torch.diagonal(sigma.to(torch.float64)))
    return sigma.to(torch.float64) / torch.outer(d, d)


def build_whitener(mu: torch.Tensor, sigma: torch.Tensor, variant: str) -> dict:
    """Build a whitener dict {variant, mu, W, W_inv} (float32) from fp64 stats.

    y = W (z - mu);  z = W_inv y + mu.
    """
    assert variant in VARIANTS, variant
    mu = mu.to(torch.float64)
    sigma = sigma.to(torch.float64)
    d = mu.shape[0]
    eye = torch.eye(d, dtype=torch.float64)

    if variant == "none":
        w, w_inv = eye.clone(), eye.clone()
        mu = torch.zeros_like(mu)
    elif variant == "scalar":
        s = torch.sqrt(torch.diagonal(sigma).mean())  # sqrt(tr(Sigma)/D)
        w, w_inv = eye / s, eye * s
    elif variant == "diag":
        std = torch.sqrt(torch.diagonal(sigma))
        w, w_inv = torch.diag(1.0 / std), torch.diag(std)
    elif variant.startswith("zca_pow"):
        alpha = int(variant[len("zca_pow"):]) / 100.0
        assert -1.0 <= alpha < 1.0 and alpha != 0.0, variant
        evals, evecs = _eig_sym(sigma)
        w = evecs @ torch.diag(evals.pow(-0.5 * alpha)) @ evecs.T
        w_inv = evecs @ torch.diag(evals.pow(0.5 * alpha)) @ evecs.T
    elif variant in ("zca", "zca_clip10", "zca_clip100", "pca"):
        evals, evecs = _eig_sym(sigma)
        # zca_clipK: floor eigenvalues at K * lambda_min so the RESIDUAL
        # covariance W Sigma W^T has condition number exactly K (directions
        # with lambda <= K*lambda_min are left under-whitened). Requires
        # kappa(Sigma) >= K to be meaningful; otherwise degenerates toward zca.
        if variant == "zca_clip10":
            evals = evals.clamp_min((10.0 * evals.min()).clamp_max(evals.max()))
        elif variant == "zca_clip100":
            evals = evals.clamp_min((100.0 * evals.min()).clamp_max(evals.max()))
        inv_sqrt = evals.rsqrt()
        if variant == "pca":
            w = torch.diag(inv_sqrt) @ evecs.T          # y = L^{-1/2} U^T (z-mu)
            w_inv = evecs @ torch.diag(evals.sqrt())
        else:
            w = evecs @ torch.diag(inv_sqrt) @ evecs.T  # symmetric Sigma^{-1/2}
            w_inv = evecs @ torch.diag(evals.sqrt()) @ evecs.T
    else:  # pragma: no cover
        raise ValueError(variant)

    return {
        "variant": variant,
        "mu": mu.to(torch.float32),
        "W": w.to(torch.float32),
        "W_inv": w_inv.to(torch.float32),
    }


class Whitener(torch.nn.Module):
    """Fixed affine pre-conditioner as frozen buffers. Apply OUTSIDE autocast
    regions is unnecessary — fp32 matmul on bf16-cast-back inputs is fine."""

    def __init__(self, whitener_dict: dict):
        super().__init__()
        self.variant = whitener_dict["variant"]
        self.register_buffer("mu", whitener_dict["mu"].float())
        self.register_buffer("W", whitener_dict["W"].float())
        self.register_buffer("W_inv", whitener_dict["W_inv"].float())

    @torch.no_grad()
    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """z: (..., D) raw latent tokens -> y: (..., D) whitened."""
        return (z.float() - self.mu) @ self.W.T

    @torch.no_grad()
    def inverse(self, y: torch.Tensor) -> torch.Tensor:
        """y: (..., D) whitened -> z: (..., D) raw latent tokens."""
        return y.float() @ self.W_inv.T + self.mu

    @classmethod
    def load(cls, path: str) -> "Whitener":
        return cls(torch.load(path, map_location="cpu", weights_only=True))


def save_whitener(whitener_dict: dict, path: str) -> None:
    torch.save(whitener_dict, path)
