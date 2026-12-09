"""E2 end-to-end on CPU: identity decoder, MSE in place of LPIPS, tiny DiT.
Checks the repair / injection bookkeeping against closed forms, the summaries,
the paired contrasts, the q panel and the k*q*c priority table."""
import json
import sys
import types
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import e2_core as C  # noqa: E402
import e2_priority_table as PT  # noqa: E402
import e2_residual_damage as E2  # noqa: E402

torch.set_num_threads(2)


class IdentityWhitener(torch.nn.Module):
    def forward(self, z):
        return z.float()

    def inverse(self, y):
        return y.float()


def tiny_dit(seed):
    from zca_rae.dit import DiT
    torch.manual_seed(seed)
    m = DiT(in_dim=768, hidden=32, depth=1, heads=4, attention_backend="math")
    for p in m.parameters():                      # break adaLN-Zero so outputs depend on (x, t, y)
        torch.nn.init.normal_(p, std=0.05)
    return m.eval()


def make_ctx(n=6):
    g = torch.Generator().manual_seed(0)
    a = torch.randn(768, 768, generator=g, dtype=torch.float64) * torch.logspace(1, -2, 768, dtype=torch.float64)
    moments = {"mu": torch.zeros(768, dtype=torch.float64),
               "sigma": a @ a.T / 768 + 1e-3 * torch.eye(768, dtype=torch.float64)}   # correlated: distinct corr eigenvalues
    _, _, lam, u = C.std_basis(moments)
    u = u.float()
    args = types.SimpleNamespace(batch_size=4, t=[0.3, 0.9], rho=[0.5, 1.0], factors=[0.5, 1.0, 2.0],
                                 noise_seed=1234, no_uncond=False, attention_backend="math",
                                 per_class=2, q_images=3, q_bins=12, q_dirs=2, q_amps=[0.5, 1.0], q_seed=0)
    samples = [(f"img{i}", i // 2) for i in range(2 * n)]
    ctx = types.SimpleNamespace(args=args, dev="cpu", manifest=list(range(0, 2 * n, 2)), manifest_full=list(range(2 * n)),
                                ds=types.SimpleNamespace(samples=samples), z=torch.randn(n, 256, 768) * 0.5,
                                decoder=lambda z: z.float(), lpips=C.pixel_mse, u=u, lam=lam, bands=C.BANDS_768,
                                u_band={k: u[:, a:b].contiguous() for k, (a, b) in C.BANDS_768.items()})
    ctx.labels = lambda sl: torch.tensor([samples[i][1] for i in ctx.manifest[sl]])
    ctx.encode = lambda items: torch.randn(len(items), 256, 768, generator=torch.Generator().manual_seed(len(items)))
    return ctx, moments


@pytest.fixture
def patched(monkeypatch, tmp_path):
    models = {"a": tiny_dit(0), "b": tiny_dit(1)}
    monkeypatch.setattr(C, "load_dit", lambda cfg, ckpt, dev, backend, weights: (models[ckpt], cfg, 5))
    monkeypatch.setattr(C, "load_whitener", lambda cfg, root, dev: IdentityWhitener())
    ctx, moments = make_ctx()
    (tmp_path / "stats").mkdir()
    torch.save(moments, tmp_path / "stats" / "moments.pt")
    monkeypatch.setattr(E2, "DATA_ROOT", tmp_path)
    return ctx


def test_run_model_closed_forms(patched):
    ctx = patched
    rec = E2.run_model(ctx, "a", str(ROOT / "configs/c1_diag_conv.yaml"), "a")
    n, d = len(ctx.manifest), 768
    tot = C.band_totals(rec["mode_e_cond"], C.BANDS_768)
    for ti, t in enumerate(ctx.args.t):
        for bi, bn in enumerate(C.BANDS_768):
            ri = ctx.args.rho.index(1.0)
            d_mse = rec["base_mse"][:, ti] - rec["repair_mse"][:, ti, bi, ri]
            assert torch.allclose(d_mse, 0.25 * t**2 * tot[bn][:, ti] / d, rtol=2e-3, atol=1e-7)
            for fi, f in enumerate(ctx.args.factors):
                expect = 0.25 * f * rec["err_energy"][:, ti] / (256 * d)
                assert torch.allclose(rec["inject_mse"][:, ti, bi, fi], expect, rtol=1e-4)
    assert torch.allclose(rec["base_mse"], rec["base_lpips"])           # fake LPIPS == MSE
    assert float(rec["mode_e_guid"].sum()) > 0 and float(rec["mode_e_uncond"].sum()) > 0
    assert rec["meta"]["manifest"] == ctx.manifest and rec["meta"]["step"] == 5


def test_summaries_and_pairs(patched):
    ctx = patched
    cfg = str(ROOT / "configs/c1_diag_conv.yaml")
    ra, rb = E2.run_model(ctx, "a", cfg, "a"), E2.run_model(ctx, "b", cfg, "b")
    idx = C.bootstrap_index(len(ctx.manifest), 100, 0)
    s = json.loads(json.dumps(E2.summarize_model(ra, ctx.lam, idx)))
    assert set(s) >= {"base", "residual_energy", "repair", "inject", "uncond"}
    names = list(C.BANDS_768)
    d_h = (ra["base_lpips"] - ra["repair_lpips"][:, :, names.index("H"), 1]).double().mean(1)
    d_t = (ra["base_lpips"] - ra["repair_lpips"][:, :, names.index("T"), 1]).double().mean(1)
    assert s["repair"]["1.0"]["H_minus_T_d_lpips_all_t"]["mean"] == pytest.approx(float((d_h - d_t).mean()))
    assert len(s["residual_energy"]["bins12"]["per_dim"]) == 12
    assert "guidance_share" in s["uncond"]["0.3"]["H"]
    pair = E2.summarize_pair(ra, rb, idx)
    want = float((rb["base_lpips"] - ra["base_lpips"]).double().mean())
    assert pair["base_lpips_all_t"]["mean"] == pytest.approx(want)
    rb["meta"]["noise_seed"] = 99
    with pytest.raises(AssertionError):
        E2.summarize_pair(ra, rb, idx)


def test_q_panel_identity_decoder(patched):
    ctx = patched
    q = E2.run_q_panel(ctx)
    assert q["mse_gain"].shape == (3, 24, 2)
    # identity decoder: symmetric-difference gain is amplitude independent
    assert torch.allclose(q["mse_gain"][..., 0], q["mse_gain"][..., 1], rtol=1e-4)
    sq = E2.summarize_q(q, C.bootstrap_index(3, 50, 0))
    assert len(sq["amps"]["0.5"]["lpips"]) == 12 and len(sq["lam_bin"]) == 12


def test_priority_table_forms(patched):
    ctx = patched
    rec = E2.run_model(ctx, "a", str(ROOT / "configs/c1_diag_conv.yaml"), "a")
    idx = C.bootstrap_index(len(ctx.manifest), 50, 0)
    e2 = json.loads(json.dumps({"lam_desc": ctx.lam.tolist(), "bands": C.BANDS_768,
                                "models": {"c1": E2.summarize_model(rec, ctx.lam, idx)}}))
    t0 = PT.build_table(e2, "c1", None, None, 1.0)
    assert "k" not in t0["rows"][0] and "| band |" in t0["markdown"]
    e3a = {"diag_response": {"H": 3.0, "M": 2.0, "T": 1.0}}
    e3b = {"parents": {"50000": {"bands": ["H", "M", "T"], "R": [[3, 0, 0], [0, 2, 0], [0, 0, 1]]},
                       "25000": {"diag_response": {"H": 1, "M": 1, "T": 1}, "c_parent": {"H": 1, "M": 2, "T": 3}}}}
    ta = PT.build_table(e2, "c1", e3a, None, 1.0)
    tb = PT.build_table(e2, "c1", e3b, "50000", 1.0)
    assert [r["k"] for r in ta["rows"]] == [r["k"] for r in tb["rows"]] == [3.0, 2.0, 1.0]
    r = ta["rows"][0]
    assert r["p"] == pytest.approx(r["k"] * r["q_inject_lpips"] * r["c"])
    assert ta["spearman_vs_lam"]["k"] == pytest.approx(1.0)
    tc = PT.build_table(e2, "c1", e3b, None, 1.0)            # default = earliest parent, with its c_parent
    assert tc["c_source"].startswith("E3") and [r["c"] for r in tc["rows"]] == [1.0, 2.0, 3.0]
    with pytest.raises(KeyError):
        PT.build_table(e2, "c1", {"foo": 1}, None, 1.0)


def test_priority_table_reads_e3_response(patched, tmp_path):
    ctx = patched
    rec = E2.run_model(ctx, "a", str(ROOT / "configs/c1_diag_conv.yaml"), "a")
    e2 = json.loads(json.dumps({"lam_desc": ctx.lam.tolist(), "bands": C.BANDS_768,
                                "models": {"c1": E2.summarize_model(rec, ctx.lam, C.bootstrap_index(6, 20, 0))}}))
    e3dir = tmp_path / "e3_e4_b_equal_fp32_s0_step0025000"
    for arm in ("EQ", "H+"):
        (e3dir / f"{arm}_s101").mkdir(parents=True)
        (e3dir / f"{arm}_s101" / "summary.json").write_text(json.dumps(
            {"arm": arm, "stream": 101, "band_energy": {"0": {"H": 0.192, "M": 0.0384, "T": 0.0019}}}))
    fit = {b: {"slope": {"mean": s}} for b, s in zip("HMT", (0.6, 0.2, 0.02))}
    resp = {"e3_dir": str(e3dir), "across_streams": {"decay": {"0-1000": {"fit": fit}}}}
    t = PT.build_table(e2, "c1", resp, None, 1.0)
    assert [r["k"] for r in t["rows"]] == pytest.approx([0.3, 0.1, 0.01])
    assert [r["c"] for r in t["rows"]] == pytest.approx([0.192 * 4, 0.0384 * 2, 0.0019 * 4])   # x 768/|band|
