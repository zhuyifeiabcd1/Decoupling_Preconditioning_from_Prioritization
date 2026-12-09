"""CPU contracts for the fp32/TF32 + efficient-attention rebuttal recipe (E1/E4/E5)."""
from copy import deepcopy
from pathlib import Path
import math
import warnings
import pytest
import torch
from torch import nn

from zca_rae.attention import Attention
from zca_rae.dit import DiT
from zca_rae.loss_weight import (
    SpectralWeighter, build_weighter, band_weights, band_mask_ascending, REBUTTAL_BANDS,
    training_covariance_eigh,
)
from zca_rae.rebuttal_training import (
    validate_config, config_signature, draw_flow_batch, accumulate_gradients, ForeachEMA,
    TrainState, save_checkpoint, restore_checkpoint, save_ema_weights, min_snr_expectation,
    min_snr_weight, build_time_weight, milestone_steps, attention_logit_probe,
)
from zca_rae.utils import load_config

ROOT = Path(__file__).resolve().parents[1]
torch.set_num_threads(2)


def cfg_of(name):
    return load_config(ROOT / f"configs/{name}.yaml")


def strip(cfg, *keys):
    cfg = deepcopy(cfg)
    for key in keys:
        section, _, field = key.partition(".")
        if field:
            cfg[section].pop(field, None)
        else:
            cfg.pop(section, None)
    return cfg


def test_fp32_production_configs_validate_and_differ_only_in_objective():
    for scale in ["b", "l"]:
        eq, cov = cfg_of(f"rebuttal_{scale}_equal_fp32"), cfg_of(f"rebuttal_{scale}_covalign_fp32")
        validate_config(eq); validate_config(cov)
        assert eq["train"]["precision"] == "fp32" and eq["model"]["attention_backend"] == "efficient"
        assert strip(eq, "run_id", "loss_weight") == strip(cov, "run_id", "loss_weight")
    b_eq, l_eq = cfg_of("rebuttal_b_equal_fp32"), cfg_of("rebuttal_l_equal_fp32")
    assert b_eq["train"]["full_state_steps"] == [25000, 50000]
    assert l_eq["train"]["microbatch_size"] * l_eq["train"]["gradient_accumulation_steps"] == 256
    for name in ["rebuttal_b_pca25_hard_fp32", "rebuttal_b_eq_minsnr5_fp32", "rebuttal_b_cov_minsnr5_fp32"]:
        arm = cfg_of(name); validate_config(arm)
        drop = ("run_id", "loss_weight", "time_weight", "train.full_state_steps")
        assert strip(arm, *drop) == strip(b_eq, *drop)
    for enc in ["mae", "siglip2"]:
        eq, cov = cfg_of(f"rebuttal_e5_{enc}_b_equal_fp32"), cfg_of(f"rebuttal_e5_{enc}_b_covalign_fp32")
        validate_config(eq); validate_config(cov)
        assert eq["latent"]["kind"] == enc and eq["whitening"]["stats_dir"] == f"stats_{enc}"
        assert strip(eq, "run_id", "loss_weight") == strip(cov, "run_id", "loss_weight")


def test_precision_backend_pairs_are_enforced():
    cfg = cfg_of("rebuttal_b_equal_fp32")
    bad = deepcopy(cfg); bad["model"]["attention_backend"] = "flash"
    with pytest.raises(ValueError, match="fp32\\+efficient"):
        validate_config(bad)
    bad = deepcopy(cfg); bad["time_weight"]["mode"] = "min_snr"
    bad["time_weight"].update(gamma=5.0, normalizer=0.16)
    with pytest.raises(ValueError, match="expectation"):
        validate_config(bad)


def test_efficient_mode_never_silently_falls_back_on_CPU():
    m = Attention(16, num_heads=4, backend="efficient")
    with pytest.raises(RuntimeError, match="requires CUDA FP32"):
        m(torch.randn(2, 4, 16))


def test_legacy_checkpoint_keys_load_into_efficient_model():
    old = DiT(in_dim=4, hidden=16, depth=2, heads=4, num_classes=3, attention_backend="auto")
    new = DiT(in_dim=4, hidden=16, depth=2, heads=4, num_classes=3, attention_backend="efficient")
    new.load_state_dict(old.state_dict(), strict=True)


def test_min_snr_normalizer_and_weight():
    assert min_snr_expectation(5.0) == pytest.approx(0.1591525046875438, abs=1e-15)
    t = (torch.arange(2_000_000, dtype=torch.float64) + 0.5) / 2_000_000
    exact = torch.minimum((1 - t) ** 2, 5 * t ** 2).mean()
    assert float(exact) == pytest.approx(min_snr_expectation(5.0), rel=1e-9)
    w = min_snr_weight(torch.tensor([0.1, 0.5, 0.9]), 5.0, 0.1591525046875438)
    ref = torch.tensor([0.05, 0.25, 0.01]) / 0.1591525046875438
    torch.testing.assert_close(w, ref)
    cfg = cfg_of("rebuttal_b_eq_minsnr5_fp32")
    assert float(build_time_weight(cfg)(torch.rand(400_000)).mean()) == pytest.approx(1.0, abs=3e-3)
    assert build_time_weight(cfg_of("rebuttal_b_equal_fp32")) is None


class TinyFlow(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1, self.fc2 = nn.Linear(4, 9), nn.Linear(9, 4)

    def forward(self, x, t, labels):
        return self.fc2(torch.tanh(self.fc1(x))) + t[:, None, None] * 0.1


@pytest.mark.parametrize("weighted", [False, True])
def test_time_weight_equals_explicit_per_sample_weighting(weighted):
    torch.manual_seed(5)
    a = TinyFlow(); b = deepcopy(a)
    y = torch.randn(6, 3, 4)
    t, noise, labels = draw_flow_batch(y, torch.arange(6), 0.1, torch.Generator().manual_seed(9))
    w = SpectralWeighter("fixed_profile", basis=torch.linalg.qr(torch.randn(4, 4))[0],
                         w=torch.tensor([0.2, 0.6, 1.1, 2.1])) if weighted else None
    tw = lambda s: min_snr_weight(s, 5.0, min_snr_expectation(5.0))
    accumulate_gradients(a, y, t, noise, labels, 4, w, precision="fp32", time_weight=tw)
    tm = t.view(-1, 1, 1)
    err = b((1 - tm) * y + tm * noise, t, labels) - (noise - y)
    per_sample = torch.stack([(w.loss(e[None]) if w is not None else e.square().mean()) for e in err])
    (per_sample * tw(t)).mean().backward()
    for p, q in zip(a.parameters(), b.parameters()):
        torch.testing.assert_close(p.grad, q.grad, rtol=2e-5, atol=2e-7)


def random_moments(d, seed=0):
    g = torch.Generator().manual_seed(seed)
    a = torch.randn(d, d, generator=g, dtype=torch.float64)
    sigma = a @ a.T + 0.1 * torch.eye(d, dtype=torch.float64)
    return {"mu": torch.randn(d, generator=g, dtype=torch.float64), "sigma": sigma}


def test_pca_hard_weights_only_the_top_quarter_of_sigma_y():
    moments = random_moments(8)
    cfg = {"loss_weight": {"mode": "pca_hard", "head_fraction": 0.25, "head_weight": 4.0},
           "whitening": {"variant": "diag"}}
    weighter = build_weighter(cfg, moments, "cpu")
    lam, basis = training_covariance_eigh(moments["mu"], moments["sigma"], "diag")
    assert weighter.mode == "fixed_profile" and float(weighter.w.mean()) == pytest.approx(1.0)
    top = torch.argsort(lam, descending=True)[:2]
    assert set(torch.nonzero(weighter.w).flatten().tolist()) == set(top.tolist())
    e = torch.randn(5, 3, 8)
    proj = e.reshape(-1, 8).double() @ basis
    ref = 4.0 * proj[:, top].square().sum(1).mean() / 8
    assert float(weighter.loss(e)) == pytest.approx(float(ref), rel=1e-5)


def test_E3_band_weights_are_trace_preserving_and_rank_ordered():
    d = 768
    head = band_mask_ascending(d, REBUTTAL_BANDS["H"])
    assert head.sum() == 192 and head[576:].all() and not head[:576].any()
    assert band_mask_ascending(d, REBUTTAL_BANDS["T"])[:192].all()
    assert band_mask_ascending(d, REBUTTAL_BANDS["M"]).sum() == 384
    for name, inside, outside in [("H", 1.375, 0.875), ("M", 1.25, 0.75), ("T", 1.375, 0.875)]:
        for sign in (+1, -1):
            w = band_weights(d, REBUTTAL_BANDS[name], sign)
            mask = band_mask_ascending(d, REBUTTAL_BANDS[name])
            assert float(w.mean()) == pytest.approx(1.0, abs=1e-12)
            assert torch.allclose(w[mask], torch.tensor(1 + sign * (inside - 1), dtype=w.dtype))
            assert torch.allclose(w[~mask], torch.tensor(1 + sign * (outside - 1), dtype=w.dtype))


def tiny_dit():
    torch.manual_seed(14)
    m = DiT(in_dim=4, hidden=16, depth=2, heads=4, num_classes=3, attention_backend="math")
    with torch.no_grad():
        for block in m.blocks:
            block.adaLN_modulation[-1].weight.normal_(std=0.05)
    return m


def test_logit_probe_matches_explicit_logits_and_uses_no_global_rng():
    m = tiny_dit()
    g = torch.Generator().manual_seed(1)
    probe = {"y": torch.randn(3, 256, 4, generator=g), "noise": torch.randn(3, 256, 4, generator=g),
             "labels": torch.tensor([0, 1, 2]), "t_values": (0.1, 0.9)}
    before = torch.get_rng_state()
    out = attention_logit_probe(m, probe)
    assert torch.equal(before, torch.get_rng_state())
    seen = []
    hook = lambda mod, inp, o: seen.append(inp[0])
    handles = [b.attn.register_forward_hook(hook) for b in m.blocks]
    with torch.no_grad():
        for tv in probe["t_values"]:
            t = torch.full((3,), tv)
            m((1 - tv) * probe["y"] + tv * probe["noise"], t, probe["labels"])
    for h in handles: h.remove()
    explicit = []
    for x, block in zip(seen, list(m.blocks) * 2):
        q, k, _ = block.attn.qkv(x).reshape(3, 256, 3, 4, 4).permute(2, 0, 3, 1, 4).unbind(0)
        explicit.append(float(((q @ k.transpose(-2, -1)) / 2.0).max()))
    assert out["max_logit"] == pytest.approx(max(explicit), rel=1e-6)
    assert len(out["max_logit_by_block"]) == 2 and len(out["max_logit_by_t"]) == 2


def test_ema_milestone_file_loads_as_a_plain_model(tmp_path):
    m = tiny_dit()
    ema = ForeachEMA(m, 0.9)
    for avg in ema.shadow.values():
        avg.add_(0.25)
    save_ema_weights(tmp_path / "ema_step_0000001.pt", m, ema, TrainState(step=1), {"train": {}}, "data")
    payload = torch.load(tmp_path / "ema_step_0000001.pt", weights_only=False)
    fresh = DiT(in_dim=4, hidden=16, depth=2, heads=4, num_classes=3, attention_backend="efficient")
    fresh.load_state_dict(payload["model"], strict=True)
    for name, p in fresh.named_parameters():
        torch.testing.assert_close(p, ema.shadow[name])
    torch.testing.assert_close(fresh.pos_embed, m.pos_embed)


def test_signature_ignores_worker_count_but_not_recipe():
    cfg = cfg_of("rebuttal_l_equal_fp32")
    other = deepcopy(cfg); other["train"]["num_workers"] = 31; other["train"]["log_every"] = 7
    assert config_signature(cfg) == config_signature(other)
    other["train"]["lr"] = 1e-4
    assert config_signature(cfg) != config_signature(other)
    assert milestone_steps(cfg) == {25000, 50000, 75000, 100000}
    assert milestone_steps(cfg_of("rebuttal_l_equal_bf16")) == {25000, 50000, 75000, 100000}


def test_resume_across_code_change_warns_instead_of_refusing(tmp_path):
    m = TinyFlow()
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3)
    ema, gen = ForeachEMA(m, 0.9), torch.Generator().manual_seed(3)
    cfg = {"train": {"batch_size": 2}}
    save_checkpoint(tmp_path / "last.pt", m, ema, opt, TrainState(), cfg, gen, None, "d", code_signature="a")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _, info = restore_checkpoint(tmp_path / "last.pt", m, ema, opt, cfg, gen, None, "d",
                                     code_signature="a", return_info=True)
    assert not info["code_changed"]
    with pytest.warns(UserWarning, match="implementation change"):
        _, info = restore_checkpoint(tmp_path / "last.pt", m, ema, opt, cfg, gen, None, "d",
                                     code_signature="b", return_info=True)
    assert info["code_changed"]
    with pytest.raises(ValueError, match="mismatch"):
        restore_checkpoint(tmp_path / "last.pt", m, ema, opt, cfg, gen, None, "other-data")
