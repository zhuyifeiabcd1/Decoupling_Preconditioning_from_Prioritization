"""★ FULLY IMPLEMENTED guard-rail tests for whitening.py. Must all pass.
Run: pytest tests/test_whitening.py -x
"""
import torch
import pytest

from zca_rae.whitening import (
    StreamingMoments, build_whitener, Whitener, kappa_stats, diag_corr_sigma,
)

torch.manual_seed(0)
D = 32


def make_anisotropic(n=20000, d=D, kappa_target=1000.0):
    """Gaussian data with known anisotropic covariance and nonzero mean."""
    g = torch.Generator().manual_seed(1)
    evals = torch.logspace(0, torch.log10(torch.tensor(kappa_target)), d)
    q, _ = torch.linalg.qr(torch.randn(d, d, generator=g, dtype=torch.float64))
    a = q @ torch.diag(evals.double().sqrt())
    mu = torch.randn(d, generator=g, dtype=torch.float64) * 3.0
    x = torch.randn(n, d, generator=g, dtype=torch.float64) @ a.T + mu
    return x.float(), mu, (a @ a.T)


@pytest.fixture(scope="module")
def stats():
    x, mu_true, sigma_true = make_anisotropic()
    sm = StreamingMoments(D)
    for chunk in x.split(1024):
        sm.update(chunk)
    mu, sigma = sm.finalize()
    return x, mu, sigma, mu_true, sigma_true


def test_streaming_matches_direct(stats):
    x, mu, sigma, _, _ = stats
    mu_d = x.double().mean(0)
    sig_d = torch.cov(x.double().T)
    assert torch.allclose(mu, mu_d, atol=1e-8)
    assert torch.allclose(sigma, sig_d, atol=1e-6)


def test_streaming_close_to_truth(stats):
    _, mu, sigma, mu_true, sigma_true = stats
    assert (mu - mu_true).norm() / mu_true.norm() < 0.05
    assert (sigma - sigma_true).norm() / sigma_true.norm() < 0.10


def test_zca_whitens_to_identity(stats):
    x, mu, sigma, _, _ = stats
    w = Whitener(build_whitener(mu, sigma, "zca"))
    y = w(x)
    cov_y = torch.cov(y.double().T)
    assert (cov_y - torch.eye(D, dtype=torch.float64)).abs().max() < 5e-3
    assert kappa_stats(cov_y)["kappa"] < 1.05


def test_pca_whitens_to_identity(stats):
    x, mu, sigma, _, _ = stats
    w = Whitener(build_whitener(mu, sigma, "pca"))
    cov_y = torch.cov(w(x).double().T)
    assert (cov_y - torch.eye(D, dtype=torch.float64)).abs().max() < 5e-3


def test_diag_leaves_offdiagonal(stats):
    """The premise of the whole paper: diag std does NOT kill kappa."""
    x, mu, sigma, _, _ = stats
    w = Whitener(build_whitener(mu, sigma, "diag"))
    cov_y = torch.cov(w(x).double().T)
    assert torch.allclose(torch.diagonal(cov_y), torch.ones(D, dtype=torch.float64), atol=5e-3)
    assert kappa_stats(cov_y)["kappa"] > 5.0  # anisotropy survives


def test_roundtrip_all_variants(stats):
    x, mu, sigma, _, _ = stats
    for variant in ("none", "scalar", "diag", "zca", "zca_clip10", "zca_clip100",
                    "pca", "zca_pow25", "zca_pow50", "zca_pow75"):
        w = Whitener(build_whitener(mu, sigma, variant))
        z = w.inverse(w(x))
        assert torch.allclose(z, x, atol=1e-3), variant


def test_power_family_residual_kappa(stats):
    """Residual covariance of zca_pow{p} is Sigma^{1-p/100}: residual kappa
    must equal kappa^{1-alpha}, giving the exact dose-response ladder."""
    x, mu, sigma, _, _ = stats
    kappa_full = kappa_stats(sigma)["kappa"]
    for pct in (25, 50, 75):
        alpha = pct / 100.0
        w = Whitener(build_whitener(mu, sigma, f"zca_pow{pct}"))
        cov_y = torch.cov(w(x).double().T)
        k = kappa_stats(cov_y)["kappa"]
        expected = kappa_full ** (1.0 - alpha)
        assert abs(k / expected - 1.0) < 0.15, (pct, k, expected)


def test_clip_orders_kappa(stats):
    """Residual kappa must be monotone: zca (~1) < clip10 (<=10) < clip100 (<=100) < diag."""
    x, mu, sigma, _, _ = stats
    kappas = {}
    for variant in ("diag", "zca_clip100", "zca_clip10", "zca"):
        w = Whitener(build_whitener(mu, sigma, variant))
        kappas[variant] = kappa_stats(torch.cov(w(x).double().T))["kappa"]
    assert kappas["zca"] < kappas["zca_clip10"] <= 10 * 1.2
    assert kappas["zca_clip10"] < kappas["zca_clip100"] <= 100 * 1.2
    assert kappas["zca_clip100"] < kappas["diag"]


def test_diag_corr_sigma_is_gate_metric(stats):
    _, mu, sigma, _, _ = stats
    corr = diag_corr_sigma(sigma)
    assert torch.allclose(torch.diagonal(corr), torch.ones(D, dtype=torch.float64), atol=1e-6)
    assert kappa_stats(corr)["kappa"] > 5.0


def test_batched_token_shapes(stats):
    """Whitener must broadcast over (B, N, D)."""
    x, mu, sigma, _, _ = stats
    w = Whitener(build_whitener(mu, sigma, "zca"))
    tok = x[: 4 * 7].reshape(4, 7, D)
    y = w(tok)
    assert y.shape == (4, 7, D)
    assert torch.allclose(y.reshape(-1, D), w(x[: 4 * 7]), atol=1e-6)
