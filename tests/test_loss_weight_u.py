"""U-campaign loss modes: fixed_profile and dynamic_priority."""
import torch

from zca_rae.loss_weight import SpectralWeighter


def _basis(d: int) -> torch.Tensor:
    q, _ = torch.linalg.qr(torch.randn(d, d, generator=torch.Generator().manual_seed(0)))
    return q


def test_fixed_profile_uniform_equals_mse():
    d = 8
    w = torch.ones(d)
    sw = SpectralWeighter("fixed_profile", basis=_basis(d), w=w)
    err = torch.randn(16, 4, d)
    assert torch.allclose(sw.loss(err), err.pow(2).mean(), atol=1e-5)


def test_fixed_profile_matches_manual():
    d = 8
    basis = _basis(d)
    w = torch.rand(d) + 0.1
    w = w * (d / w.sum())
    sw = SpectralWeighter("fixed_profile", basis=basis, w=w)
    err = torch.randn(32, d)
    proj = err @ basis
    assert torch.allclose(sw.loss(err), (proj.pow(2) * w).mean(), atol=1e-5)


def _dyn(d=8, floor=None, m_min=0.1, rho=0.5):
    return SpectralWeighter(
        "dynamic_priority",
        basis=torch.eye(d),
        q=torch.ones(d),
        floor=torch.zeros(d) if floor is None else floor,
        rho=rho, m_min=m_min, ema_halflife=10,
    )


def test_dynamic_seeds_and_weights_mean_one():
    d = 8
    sw = _dyn(d)
    err = torch.randn(64, d) * torch.linspace(0.2, 2.0, d)
    sw.loss(err)
    assert float(sw.seeded) == 1.0
    w = sw.current_weights()
    assert abs(float(w.mean()) - 1.0) < 1e-5
    # high-residual modes get higher weight
    assert float(w[-1]) > float(w[0])


def test_dynamic_floor_sends_converged_mode_to_m_min():
    d = 4
    floor = torch.tensor([10.0, 0.0, 0.0, 0.0])   # mode 0 fully "converged"
    sw = _dyn(d, floor=floor, m_min=0.25)
    err = torch.randn(256, d)                     # all modes ~unit residual
    sw.loss(err)
    w = sw.current_weights()
    assert abs(float(w[0]) - 0.25) < 1e-6
    assert float(w[1]) > 0.25


def test_dynamic_all_converged_falls_back_to_uniform():
    d = 4
    sw = _dyn(d, floor=torch.full((d,), 100.0))
    sw.loss(torch.randn(64, d))
    assert torch.allclose(sw.current_weights(), torch.ones(d))


def test_dynamic_state_roundtrip():
    d = 8
    sw = _dyn(d)
    sw.loss(torch.randn(64, d) * 3.0)
    sd = sw.state_dict()
    sw2 = _dyn(d)
    sw2.load_state_dict(sd)
    assert float(sw2.seeded) == 1.0
    assert torch.allclose(sw2.c_ema, sw.c_ema)
    assert torch.allclose(sw2.current_weights(), sw.current_weights())


def test_dynamic_ema_moves_toward_new_energy():
    d = 4
    sw = _dyn(d)
    sw.loss(torch.ones(64, d))                    # seed c ~= 1
    c0 = sw.c_ema.clone()
    for _ in range(40):
        sw.loss(torch.ones(64, d) * 0.1)          # energy drops to 0.01
    assert float(sw.c_ema.mean()) < float(c0.mean()) * 0.2


def test_dynamic_loss_grad_flows_only_through_err():
    d = 8
    sw = _dyn(d)
    err = torch.randn(32, d, requires_grad=True)
    loss = sw.loss(err)
    loss.backward()
    assert err.grad is not None
    assert torch.isfinite(err.grad).all()


def test_covalign_diag_raw_equiv_matches_spectral_pow():
    """u11's loss in zca coords == u3's loss in diag coords for the SAME raw error."""
    from zca_rae.loss_weight import build_weighter

    torch.manual_seed(3)
    d = 6
    a = torch.randn(d, d, dtype=torch.float64)
    sigma = a @ a.T + 0.5 * torch.eye(d, dtype=torch.float64)
    mu = torch.zeros(d, dtype=torch.float64)
    moments = {"mu": mu, "sigma": sigma}

    cfg_diag = {"whitening": {"variant": "diag", "stats_dir": "stats"},
                "loss_weight": {"mode": "spectral_pow", "gamma_start": 1.0,
                                "gamma_end": 1.0, "anneal_end_frac": 0.0}}
    cfg_zca = {"whitening": {"variant": "zca", "stats_dir": "stats"},
               "loss_weight": {"mode": "raw_equiv", "ref": "covalign_diag"}}
    w_diag = build_weighter(cfg_diag, moments, "cpu")
    w_zca = build_weighter(cfg_zca, moments, "cpu")

    from zca_rae.whitening import build_whitener
    wd = build_whitener(mu, sigma, "diag")["W"].double()
    wz = build_whitener(mu, sigma, "zca")["W"].double()
    e_raw = torch.randn(32, d, dtype=torch.float64)
    l_diag = w_diag.loss((e_raw @ wd.T).float())
    l_zca = w_zca.loss((e_raw @ wz.T).float())
    assert torch.allclose(l_diag, l_zca, rtol=2e-3), (float(l_diag), float(l_zca))
