"""Spectral loss weighting for flow matching — the NEW-IDEA module.

Motivation (see refine-logs/ZCA_30K_DIAGNOSIS.md): a fixed linear coordinate
change enters training through (a) the induced spectral weighting of the MSE
and (b) the noising geometry. This module makes (a) explicit so it can be
scheduled, independently of the coordinate system.

Modes
-----
spectral_pow:
    L(e, s) = mean_i  w_i(s) * <e, u_i>^2,   w_i(s) ∝ lambda_{y,i}^{gamma(s)}
    where U Lam_y U^T = Sigma_y is the covariance of the TRAINING coordinates
    (for the diag arm this is the correlation matrix) and gamma anneals
    linearly from gamma_start to gamma_end over the first anneal_end_frac of
    training, then stays at gamma_end. Weights are trace-normalized
    (mean w = 1) each step so the loss scale — and hence the effective lr —
    is gamma-invariant. gamma == 0 recovers plain MSE exactly.

raw_equiv:
    Mimic ANOTHER whitener's implicit raw-space weighting exactly:
    with training coords y = W(z-mu) and reference coords W_ref,
    L(e) = || W_ref W_inv e ||^2 / d  ==  plain MSE the reference arm would
    assign to the same raw-space error. NOT normalized — exactness is the
    point (gate G2: zca coords + raw_equiv(diag) vs plain diag isolates the
    non-loss effect of coordinates, i.e. the noising geometry).

fixed_profile (U-campaign, DecoderAlign-static):
    L(e) = mean_i  w_i * <e, u_i>^2,   w_i ∝ q_i^power
    with q a MEASURED per-mode decoder-utility profile (s17/s19), stored
    ascending-aligned to eigh(Sigma_y). Trace-normalized (mean w = 1).

dynamic_priority (U-campaign, residual-aware allocation):
    w_i(s) = (1 - m_min) * norm([q_i^{q_power} * relu(c_i - floor_i)]^rho)
             + m_min
    where c_i is an EMA (halflife steps) of the batch per-mode residual
    energy <e, u_i>^2 and floor_i is the s18 irreducible-floor estimate.
    norm(.) rescales to mean 1, so overall mean weight is exactly 1 and the
    loss scale stays step-invariant. m_min > 0 prevents mode starvation.
    KNOWN BIAS: c_i contains the flow-matching target-variance floor; the
    floor subtraction removes the bulk, the remainder tempers late-training
    reallocation toward uniform (documented, acceptable).
    The EMA state is checkpointed by s03 (resume-safe); on old checkpoints
    without weighter state it re-seeds from the first post-resume batch.

pca_hard (rebuttal E4, PCA25_HARD):
    fixed_profile with w_i = head_weight on the top head_fraction of Sigma_y's
    eigendirections (descending rank) and 0 elsewhere; head_fraction *
    head_weight = 1 keeps mean weight 1.

band_weights (rebuttal E3): w = 1 +/- amplitude * (I_band - f_band) for
descending-rank bands, a trace-preserving fixed_profile perturbation.

All modes are constant DxD matmuls per step — negligible next to the DiT.
"""

from __future__ import annotations

import torch
from torch import nn

from .utils import DATA_ROOT
from .whitening import EPS_FLOOR, build_whitener


def gamma_schedule(progress: float, gamma_start: float, gamma_end: float,
                   anneal_end_frac: float) -> float:
    """Linear anneal from gamma_start to gamma_end over [0, anneal_end_frac],
    then constant at gamma_end. progress in [0, 1]."""
    if anneal_end_frac <= 0.0 or progress >= anneal_end_frac:
        return float(gamma_end)
    frac = max(0.0, min(1.0, progress / anneal_end_frac))
    return float(gamma_start + (gamma_end - gamma_start) * frac)


class SpectralWeighter(nn.Module):
    """Callable loss: weighter.loss(err, progress) with err = v_hat - v_target
    of shape (..., D) in the TRAINING coordinate system."""

    def __init__(self, mode: str, **kw):
        super().__init__()
        assert mode in ("spectral_pow", "raw_equiv", "fixed_profile",
                        "dynamic_priority"), mode
        self.mode = mode
        if mode == "spectral_pow":
            # kw: basis (D, D) columns = eigvecs of Sigma_y, lam (D,) eigvals,
            #     gamma_start, gamma_end, anneal_end_frac
            self.register_buffer("basis", kw["basis"].float())
            self.register_buffer("lam", kw["lam"].float())
            self.gamma_start = float(kw["gamma_start"])
            self.gamma_end = float(kw["gamma_end"])
            self.anneal_end_frac = float(kw["anneal_end_frac"])
        elif mode == "fixed_profile":
            # kw: basis (D, D) eigh-ascending eigvecs, w (D,) trace-normalized
            self.register_buffer("basis", kw["basis"].float())
            self.register_buffer("w", kw["w"].float())
        elif mode == "dynamic_priority":
            # kw: basis, q (D,) value profile, floor (D,) residual floor,
            #     rho, m_min, ema_halflife, q_power
            self.register_buffer("basis", kw["basis"].float())
            self.register_buffer("q", kw["q"].float())
            self.register_buffer("floor", kw["floor"].float())
            self.register_buffer("c_ema", torch.zeros_like(kw["q"].float()))
            self.register_buffer("seeded", torch.zeros(1))
            self.rho = float(kw.get("rho", 0.5))
            self.m_min = float(kw.get("m_min", 0.1))
            self.ema_halflife = float(kw.get("ema_halflife", 500.0))
            self.q_power = float(kw.get("q_power", 1.0))
        else:
            # kw: M = W_ref @ W_inv, applied as ||M e||^2 / d
            self.register_buffer("M", kw["M"].float())

    def current_gamma(self, progress: float) -> float:
        assert self.mode == "spectral_pow"
        return gamma_schedule(progress, self.gamma_start, self.gamma_end,
                              self.anneal_end_frac)

    def current_weights(self) -> torch.Tensor:
        """dynamic_priority: per-mode weights from live EMA state (mean 1)."""
        assert self.mode == "dynamic_priority"
        excess = (self.c_ema - self.floor).clamp_min(0.0)
        raw = (self.q.clamp_min(0.0).pow(self.q_power) * excess).pow(self.rho)
        total = raw.sum()
        if not torch.isfinite(total) or float(total) <= 0.0:
            return torch.ones_like(raw)
        d = raw.shape[0]
        return (1.0 - self.m_min) * raw * (d / total) + self.m_min

    def loss(self, err: torch.Tensor, progress: float = 0.0) -> torch.Tensor:
        d = err.shape[-1]
        e = err.float().reshape(-1, d)
        if self.mode == "raw_equiv":
            return (e @ self.M.T).pow(2).mean()
        if self.mode == "fixed_profile":
            proj = e @ self.basis
            return (proj.pow(2) * self.w).mean()
        if self.mode == "dynamic_priority":
            proj = e @ self.basis
            with torch.no_grad():
                batch_c = proj.detach().pow(2).mean(dim=0)
                if float(self.seeded) == 0.0:
                    self.c_ema.copy_(batch_c)
                    self.seeded.fill_(1.0)
                else:
                    decay = 0.5 ** (1.0 / self.ema_halflife)
                    self.c_ema.mul_(decay).add_(batch_c, alpha=1.0 - decay)
                w = self.current_weights()
            return (proj.pow(2) * w).mean()
        gamma = self.current_gamma(progress)
        w = self.lam.pow(gamma)
        w = w * (d / w.sum())  # mean weight = 1 -> loss scale gamma-invariant
        proj = e @ self.basis  # rotate into Sigma_y eigenbasis (orthogonal)
        return (proj.pow(2) * w).mean()


# Rebuttal bands by DESCENDING covariance rank (1-based, inclusive) for d=768.
REBUTTAL_BANDS = {"H": (1, 192), "M": (193, 576), "T": (577, 768)}


def training_covariance_eigh(mu: torch.Tensor, sigma: torch.Tensor, variant: str):
    """(lam, basis) of Sigma_y = W Sigma W^T in an arm's coordinates; eigh order
    (ASCENDING eigenvalues, basis columns aligned). fp64 in, fp64 out."""
    w_arm = build_whitener(mu.double(), sigma.double(), variant)["W"].double()
    sigma_y = w_arm @ sigma.double() @ w_arm.T
    sigma_y = 0.5 * (sigma_y + sigma_y.T)
    return torch.linalg.eigh(sigma_y)


def band_mask_ascending(d: int, band: tuple[int, int]) -> torch.Tensor:
    """Boolean mask in eigh (ascending) order for descending ranks [lo, hi]."""
    lo, hi = band
    rank = torch.arange(d, 0, -1)  # ascending index i has descending rank d - i
    return (rank >= lo) & (rank <= hi)


def band_weights(d: int, band: tuple[int, int], sign: int, amplitude: float = 0.5) -> torch.Tensor:
    """E3 trace-preserving perturbation w = 1 + sign * amplitude * (I_band - f_band)."""
    mask = band_mask_ascending(d, band).double()
    w = 1.0 + float(sign) * float(amplitude) * (mask - mask.mean())
    if float(w.min()) <= 0.0:
        raise ValueError("band perturbation must keep every weight positive")
    return w


def build_weighter(cfg: dict, moments: dict, device: str) -> SpectralWeighter | None:
    """Construct from config + stats moments ({mu, sigma} fp-any). fp64 math.

    cfg["loss_weight"]: {mode, ref?, gamma_start?, gamma_end?, anneal_end_frac?}
    cfg["whitening"]["variant"]: the arm's training coordinates.
    """
    lw = cfg.get("loss_weight") or {"mode": "none"}
    mode = lw.get("mode", "none")
    if mode == "none":
        return None
    mu = moments["mu"].double()
    sigma = moments["sigma"].double()
    variant = cfg["whitening"]["variant"]
    assert variant != "learned", "loss weighting + learned affine not supported"
    wd = build_whitener(mu, sigma, variant)  # fp64 path inside, fp32 out
    w_arm = wd["W"].double()

    if mode == "raw_equiv":
        ref = lw.get("ref", "diag")
        w_inv = wd["W_inv"].double()
        if ref == "covalign_diag":
            # EXACT diag-coords CovAlign(gamma=1) objective, re-expressed in the
            # arm's coordinates (u11): raw-space metric M_raw = W_d^T Sigma_corr
            # W_d (Sigma_corr has trace d, so diag-CovAlign's mean weight is 1
            # and no renormalization is needed for exactness). Loss = ||A e||^2
            # with A = (W_inv^T M_raw W_inv)^{1/2} — same population objective
            # as u3, only the coordinates/conditioning differ.
            w_d = build_whitener(mu, sigma, "diag")["W"].double()
            sigma_corr = w_d @ sigma @ w_d.T
            sigma_corr = 0.5 * (sigma_corr + sigma_corr.T)
            m_raw = w_d.T @ sigma_corr @ w_d
            m_y = w_inv.T @ m_raw @ w_inv
            m_y = 0.5 * (m_y + m_y.T)
            evals, evecs = torch.linalg.eigh(m_y)
            a = evecs @ torch.diag(evals.clamp_min(0.0).sqrt()) @ evecs.T
            return SpectralWeighter("raw_equiv", M=a.float()).to(device)
        w_ref = build_whitener(mu, sigma, ref)["W"].double()
        m = w_ref @ w_inv
        return SpectralWeighter("raw_equiv", M=m.float()).to(device)

    if mode == "pca_hard":
        _, basis = training_covariance_eigh(mu, sigma, variant)   # ascending
        d = basis.shape[0]
        fraction, head_weight = float(lw["head_fraction"]), float(lw["head_weight"])
        head = round(d * fraction)
        assert head * head_weight == d, (head, head_weight, d)    # mean weight exactly 1
        w = torch.zeros(d, dtype=torch.float64)
        w[d - head:] = head_weight                                # top-`head` by descending rank
        return SpectralWeighter("fixed_profile", basis=basis.float(), w=w.float()).to(device)

    if mode in ("fixed_profile", "dynamic_priority"):
        if lw.get("basis_from") == "raw":
            # Aligned weighting in WHITENED coordinates (u11): after zca the
            # training covariance is I, so the prior must come from the RAW
            # spectrum. W = Sigma^{-1/2} shares Sigma's eigenvectors, so raw
            # eigendirections are unchanged (and orthonormal) in y-space.
            assert variant == "zca", "basis_from=raw only supported for zca coords"
            _, basis = torch.linalg.eigh(sigma)        # raw basis, ascending lam
        else:
            sigma_y = w_arm @ sigma @ w_arm.T
            sigma_y = 0.5 * (sigma_y + sigma_y.T)
            _, basis = torch.linalg.eigh(sigma_y)      # ascending order
        stats_dir = DATA_ROOT / cfg["whitening"]["stats_dir"]
        prof = torch.load(stats_dir / lw["profile"], weights_only=True)
        field = lw.get("field", "kq_asc")
        if field not in prof:
            field = "q_asc"
        q_asc = prof[field].double()
        assert q_asc.shape[0] == basis.shape[0], (q_asc.shape, basis.shape)
        assert prof.get("coords", "diag") == variant, (prof.get("coords"), variant)
        if mode == "fixed_profile":
            w = q_asc.clamp_min(0.0).pow(float(lw.get("power", 1.0)))
            w = w * (len(w) / w.sum())                 # mean weight = 1
            return SpectralWeighter(
                "fixed_profile", basis=basis.float(), w=w.float()).to(device)
        floor_file = lw.get("floor")
        if floor_file:
            floor = torch.load(stats_dir / floor_file, weights_only=True)["floor_asc"]
        else:
            floor = torch.zeros_like(q_asc)
        return SpectralWeighter(
            "dynamic_priority",
            basis=basis.float(),
            q=q_asc.float(),
            floor=floor.double().float(),
            rho=lw.get("rho", 0.5),
            m_min=lw.get("m_min", 0.1),
            ema_halflife=lw.get("ema_halflife", 500),
            q_power=lw.get("q_power", 1.0),
        ).to(device)

    if mode == "spectral_pow":
        if lw.get("spectrum") == "raw":
            # Weights from the RAW spectrum. Required whenever the arm's
            # whitener leaves Sigma_y isotropic: on a PCA-projected latent the
            # coordinates are already uncorrelated, so the diag whitener gives
            # Sigma_y = I exactly and lam^gamma is a constant -- the weighting
            # silently degenerates to plain MSE. W shares Sigma's eigenvectors
            # for the diag/scalar/zca arms, so the raw eigenbasis is still
            # orthonormal in y-space.
            lam, basis = torch.linalg.eigh(sigma)
        else:
            sigma_y = w_arm @ sigma @ w_arm.T
            sigma_y = 0.5 * (sigma_y + sigma_y.T)
            lam, basis = torch.linalg.eigh(sigma_y)
        lam = lam.clamp_min(EPS_FLOOR * lam.max())
        if lw.get("basis") == "random":
            # control: keep the exact eigenvalue multiset, pair it with a
            # random orthogonal basis instead of Sigma_y's eigenvectors
            g = torch.Generator().manual_seed(int(lw.get("basis_seed", 0)))
            q, _ = torch.linalg.qr(
                torch.randn(len(lam), len(lam), generator=g, dtype=torch.float64))
            basis = q
        return SpectralWeighter(
            "spectral_pow",
            basis=basis.float(),
            lam=lam.float(),
            gamma_start=lw.get("gamma_start", 1.0),
            gamma_end=lw.get("gamma_end", 0.0),
            anneal_end_frac=lw.get("anneal_end_frac", 0.6),
        ).to(device)

    raise ValueError(f"unknown loss_weight mode: {mode}")
