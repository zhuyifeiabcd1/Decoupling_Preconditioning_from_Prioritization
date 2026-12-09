"""CPU contracts for scripts/e2_core.py (E2 / E5 diagnostic math)."""
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import e2_core as C  # noqa: E402

torch.set_num_threads(2)


def _moments(d=768, seed=0):
    g = torch.Generator().manual_seed(seed)
    a = torch.randn(d, d, generator=g, dtype=torch.float64)
    scale = torch.logspace(1, -2, d, dtype=torch.float64)
    sigma = (a * scale) @ (a * scale).T / d + 1e-3 * torch.eye(d, dtype=torch.float64)
    return {"mu": torch.randn(d, generator=g, dtype=torch.float64), "sigma": sigma}


def test_std_basis_descending_orthonormal():
    mu, sd, lam, u = C.std_basis(_moments(64))
    assert torch.all(lam[:-1] >= lam[1:])
    assert torch.allclose(u.T @ u, torch.eye(64, dtype=torch.float64), atol=1e-10)
    sigma = _moments(64)["sigma"]
    corr = sigma / sd[:, None] / sd[None, :]
    assert torch.allclose(u @ torch.diag(lam) @ u.T, corr, atol=1e-8)


def test_bands_partition_and_projections():
    spans = sorted(C.BANDS_768.values())
    assert spans[0][0] == 0 and spans[-1][1] == 768 and all(a[1] == b[0] for a, b in zip(spans, spans[1:]))
    _, _, _, u = C.std_basis(_moments())
    u = u.float()
    e = torch.randn(2, 256, 768)
    parts = [C.project_band(e, u[:, a:b]) for a, b in C.BANDS_768.values()]
    assert torch.allclose(sum(parts), e, atol=1e-4)
    p = parts[0]
    assert torch.allclose(C.project_band(p, u[:, 0:192]), p, atol=1e-4)
    me = C.mode_energy(e, u)
    tot = C.band_totals(me, C.BANDS_768)
    assert torch.allclose(sum(tot.values()), e.pow(2).sum(-1).mean(1), rtol=1e-4)


def test_repair_removes_exactly_the_band():
    _, _, _, u = C.std_basis(_moments())
    u = u.float()
    y, e, t = torch.randn(1, 256, 768), torch.randn(1, 256, 768), 0.7
    y0 = y - t * e
    rep = y0 + 1.0 * t * C.project_band(e, u[:, 0:192])
    err = rep - y
    assert float(C.project_band(err, u[:, 0:192]).abs().max()) < 1e-4
    assert torch.allclose(C.project_band(err, u[:, 192:768]), C.project_band(-t * e, u[:, 192:768]), atol=1e-4)


def test_injection_energy_band_and_seed_contract():
    _, _, _, u = C.std_basis(_moments())
    ub = u.float()[:, 576:768]
    gens = C.generators_for(7, [3, 9], 2, 1)
    d1 = C.band_gaussian((2, 256, 768), ub, gens)
    assert float(C.project_band(d1, u.float()[:, :576]).abs().max()) < 1e-3   # confined to the band
    target = torch.tensor([5.0, 0.25])
    assert torch.allclose(C.per_image_energy(C.scale_to_energy(d1, target)), target, rtol=1e-5)
    # per-image noise does not depend on batch composition
    a = C.noise_for((4, 3), 1234, [5, 6], 1)
    b = C.noise_for((4, 3), 1234, [6], 1)
    assert torch.equal(a[1], b[0])
    assert not torch.equal(C.noise_for((4, 3), 1234, [6], 2)[0], b[0])


def test_bin_directions_unit_and_inside_bin():
    _, _, _, u = C.std_basis(_moments())
    bins = C.equal_bins(768, 12)
    dirs = C.bin_directions(u, bins, 4, seed=0)
    assert len(dirs) == 48
    for j, v in dirs:
        a, b = bins[j]
        assert abs(float(v.norm()) - 1) < 1e-5
        coef = u.float().T @ v
        assert float(coef[:a].abs().sum()) < 1e-3 and float(coef[b:].abs().sum()) < 1e-3
    assert torch.equal(C.bin_directions(u, bins, 4, seed=0)[5][1], dirs[5][1])
    with pytest.raises(ValueError):
        C.equal_bins(768, 7)


def test_bootstrap_and_spearman():
    idx = C.bootstrap_index(50, 200, 0)
    assert np.array_equal(idx, C.bootstrap_index(50, 200, 0))
    s = C.summarize(np.full(50, 2.0), idx)
    assert s["mean"] == 2.0 and s["ci95"] == [2.0, 2.0] and s["n"] == 50
    s = C.summarize(np.arange(50.0), idx)
    assert s["ci95"][0] < s["mean"] < s["ci95"][1]
    from scipy.stats import spearmanr
    rng = np.random.default_rng(0)
    a, b = rng.normal(size=12), rng.integers(0, 4, size=12).astype(float)   # with ties
    assert abs(C.spearman(a, b) - spearmanr(a, b).correlation) < 1e-12
    assert C.spearman([1, 2, 3], [3, 2, 1]) == pytest.approx(-1.0)


def test_class_balanced_manifest():
    samples = [(f"p{i}", i % 5) for i in range(100)]
    m = C.class_balanced_manifest(samples, 2, 20261025)
    assert m == C.class_balanced_manifest(samples, 2, 20261025)
    assert len(m) == 10
    labels = [samples[i][1] for i in m]
    assert labels == sorted(labels) and all(labels.count(c) == 2 for c in range(5))
    assert m != C.class_balanced_manifest(samples, 2, 1)


def test_load_dit_old_and_rebuttal_formats(tmp_path):
    from zca_rae.dit import DiT
    torch.manual_seed(0)
    m = DiT(in_dim=768, hidden=64, depth=2, heads=4, attention_backend="math")
    shadow = {k: v.detach().clone() + 1.0 for k, v in m.named_parameters()}
    cfg = {"model": {"hidden": 64, "depth": 2, "heads": 4, "num_classes": 1000},
           "latent": {"token_dim": 768}, "whitening": {"variant": "diag"}}
    p = tmp_path / "old.pt"
    torch.save({"model": m.state_dict(), "ema": {"decay": 0.9999, "shadow": shadow}, "step": 400000}, p)
    ema, _, step = C.load_dit(cfg, p, "cpu", "math", "ema")
    online, _, _ = C.load_dit(cfg, p, "cpu", "math", "online")
    assert step == 400000
    k = "blocks.0.attn.qkv.weight"
    assert torch.equal(dict(ema.named_parameters())[k], shadow[k])
    assert torch.equal(dict(online.named_parameters())[k], m.state_dict()[k])
    p2 = tmp_path / "new.pt"
    torch.save({"model": m.state_dict(), "ema": {"decay": 0.9999, "shadow": shadow}, "config": cfg, "step": 7}, p2)
    _, cfg2, step2 = C.load_dit(None, p2, "cpu", "math", "online")     # config carried by the checkpoint
    assert cfg2 == cfg and step2 == 7
    with pytest.raises(ValueError):
        C.load_whitener({"whitening": {"variant": "zca"}}, tmp_path, "cpu")
