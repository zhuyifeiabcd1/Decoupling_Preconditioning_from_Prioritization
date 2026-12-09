"""Guard-rail tests for zca_rae.loss_weight (the new-idea module)."""
import torch

from zca_rae.loss_weight import SpectralWeighter, build_weighter, gamma_schedule
from zca_rae.whitening import Whitener, build_whitener

torch.manual_seed(0)
D = 32


def make_stats():
    g = torch.Generator().manual_seed(1)
    evals = torch.logspace(0, 3, D)
    q, _ = torch.linalg.qr(torch.randn(D, D, generator=g, dtype=torch.float64))
    sigma = q @ torch.diag(evals.double()) @ q.T
    mu = torch.randn(D, generator=g, dtype=torch.float64)
    return {"mu": mu, "sigma": 0.5 * (sigma + sigma.T)}


MOMENTS = make_stats()


def cfg_for(variant, lw):
    return {"whitening": {"variant": variant, "stats_dir": "stats"}, "loss_weight": lw}


def test_gamma_schedule_endpoints():
    assert gamma_schedule(0.0, 1.0, 0.0, 0.6) == 1.0
    assert abs(gamma_schedule(0.3, 1.0, 0.0, 0.6) - 0.5) < 1e-12
    assert gamma_schedule(0.6, 1.0, 0.0, 0.6) == 0.0
    assert gamma_schedule(0.9, 1.0, 0.0, 0.6) == 0.0
    assert gamma_schedule(0.5, 1.0, 1.0, 0.0) == 1.0  # no anneal


def test_gamma_zero_equals_plain_mse():
    w = build_weighter(
        cfg_for("diag", {"mode": "spectral_pow", "gamma_start": 0.0, "gamma_end": 0.0,
                         "anneal_end_frac": 0.0}),
        MOMENTS, "cpu",
    )
    err = torch.randn(8, 5, D)
    assert torch.allclose(w.loss(err, 0.37), (err**2).mean(), atol=1e-5)


def test_trace_normalization_keeps_scale():
    """For isotropic random error, weighted loss ~= plain MSE for ANY gamma."""
    w = build_weighter(
        cfg_for("diag", {"mode": "spectral_pow", "gamma_start": 1.0, "gamma_end": 0.0,
                         "anneal_end_frac": 0.6}),
        MOMENTS, "cpu",
    )
    err = torch.randn(20000, D)
    plain = (err**2).mean()
    for p in (0.0, 0.3, 1.0):
        assert abs(w.loss(err, p) / plain - 1.0) < 0.05, p


def test_spectral_pow_weights_head_when_gamma_positive():
    """gamma > 0 must upweight errors along the TOP eigendirection of Sigma_y
    relative to the bottom one."""
    mu, sigma = MOMENTS["mu"], MOMENTS["sigma"]
    wd = build_whitener(mu, sigma, "diag")
    w_arm = wd["W"].double()
    sig_y = w_arm @ sigma @ w_arm.T
    lam, basis = torch.linalg.eigh(0.5 * (sig_y + sig_y.T))
    w = build_weighter(
        cfg_for("diag", {"mode": "spectral_pow", "gamma_start": 1.0, "gamma_end": 1.0,
                         "anneal_end_frac": 0.0}),
        MOMENTS, "cpu",
    )
    e_top = basis[:, -1].float().unsqueeze(0)   # top eigval direction
    e_bot = basis[:, 0].float().unsqueeze(0)
    assert w.loss(e_top, 0.0) > 5.0 * w.loss(e_bot, 0.0)


def test_raw_equiv_reproduces_reference_loss_exactly():
    """zca coords + raw_equiv(diag) loss == plain MSE the diag arm assigns to
    the SAME raw-space error. This is the algebra gate G2 rests on."""
    mu, sigma = MOMENTS["mu"], MOMENTS["sigma"]
    w_zca = Whitener(build_whitener(mu, sigma, "zca"))
    w_diag = Whitener(build_whitener(mu, sigma, "diag"))
    weighter = build_weighter(
        cfg_for("zca", {"mode": "raw_equiv", "ref": "diag"}), MOMENTS, "cpu"
    )
    e_raw = torch.randn(64, D)
    e_y_zca = e_raw @ w_zca.W.T          # same raw error, zca coords
    e_y_diag = e_raw @ w_diag.W.T        # ... diag coords
    lhs = weighter.loss(e_y_zca)
    rhs = (e_y_diag**2).mean()
    assert torch.allclose(lhs, rhs, rtol=1e-3), (float(lhs), float(rhs))


def test_training_loss_integration():
    from zca_rae.flow import training_loss

    class Wrap(torch.nn.Module):
        def forward(self, x, t, labels):
            return x

    y = torch.randn(4, 7, D)
    labels = torch.zeros(4, dtype=torch.long)
    w = build_weighter(
        cfg_for("diag", {"mode": "spectral_pow", "gamma_start": 1.0, "gamma_end": 0.0,
                         "anneal_end_frac": 0.6}),
        MOMENTS, "cpu",
    )
    g1 = torch.Generator().manual_seed(3)
    g2 = torch.Generator().manual_seed(3)
    plain = training_loss(Wrap(), y, labels, "uniform", g1)
    weighted = training_loss(Wrap(), y, labels, "uniform", g2, weighter=w, progress=0.1)
    assert torch.isfinite(weighted) and weighted.item() > 0
    # same RNG consumption: re-running plain with fresh seed matches original
    g3 = torch.Generator().manual_seed(3)
    plain2 = training_loss(Wrap(), y, labels, "uniform", g3)
    assert torch.allclose(plain, plain2)


def test_negative_pow_whitener_sharpens():
    """zca_pow-50 must INCREASE anisotropy: residual kappa = kappa^{1.5}."""
    from zca_rae.whitening import kappa_stats

    mu, sigma = MOMENTS["mu"], MOMENTS["sigma"]
    w = Whitener(build_whitener(mu, sigma, "zca_pow-50"))
    g = torch.Generator().manual_seed(2)
    x = torch.randn(20000, D, generator=g, dtype=torch.float64) @ torch.linalg.cholesky(sigma).T + mu
    x = x.float()
    k_raw = kappa_stats(sigma)["kappa"]
    k_res = kappa_stats(torch.cov(w(x).double().T))["kappa"]
    assert abs(k_res / k_raw**1.5 - 1.0) < 0.3, (k_res, k_raw**1.5)
    z = w.inverse(w(x))
    assert torch.allclose(z, x, atol=1e-2)
