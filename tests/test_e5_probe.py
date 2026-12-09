"""CPU contracts for the E5 probe / stats helpers and the FID reference tooling."""
import random
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import e2_core as C  # noqa: E402
import e5_probe as P  # noqa: E402
import e5_stats as ST  # noqa: E402
import fid_ref_full as FR  # noqa: E402

torch.set_num_threads(2)


def test_probe_bands_768_and_16():
    b = P.probe_bands(768)
    assert b["head_25pct"] == (0, 192) and b["tail_25pct"] == (576, 768)
    assert b["head_50pct"] == (0, 384) and b["tail_50pct"] == (384, 768) and b["full"] == (0, 768)
    s = P.probe_bands(16)
    assert s["head_25pct"] == (0, 4) and s["tail_25pct"] == (12, 16) and s["head_50pct"] == (0, 8)


def test_keep_band_is_eigen_projection():
    sig = torch.diag(torch.logspace(1, -1, 16, dtype=torch.float64))
    _, _, _, u = C.std_basis({"mu": torch.zeros(16, dtype=torch.float64), "sigma": sig})
    u = u.float()
    y = torch.randn(2, 256, 16)
    full = P.keep_band(y, u, P.band_mask(16, (0, 16), "cpu"))
    assert torch.allclose(full, y, atol=1e-5)
    h = P.keep_band(y, u, P.band_mask(16, (0, 8), "cpu"))
    t = P.keep_band(y, u, P.band_mask(16, (8, 16), "cpu"))
    assert torch.allclose(h + t, y, atol=1e-5)
    assert float((h @ u)[..., 8:].abs().max()) < 1e-5


def test_split_indices_matches_s15_selection():
    samples = [(f"p{i}", c) for c in range(3) for i in range(120)]
    fit, ev, rec = P.split_indices(samples)
    assert len(fit) == 240 and len(ev) == 60 and len(rec) == 30
    assert rec[:10] == list(range(100, 110))          # class 0: sorted positions 100..109


def test_suggest_sign_rule():
    mk = lambda ht, tt, hr, tr: {"head_25pct": {"resnet_top1": ht, "rfid_10k": hr},
                                 "tail_25pct": {"resnet_top1": tt, "rfid_10k": tr}}
    assert P.suggest_sign(mk(0.821, 0.008, 7.7, 186.9))["suggested_sign"] == "+"   # paper Table 1
    assert P.suggest_sign(mk(0.05, 0.60, 120.0, 20.0))["suggested_sign"] == "-"
    assert P.suggest_sign(mk(0.40, 0.35, 30.0, 40.0))["suggested_sign"] == "?"


def test_stats_selection_and_report():
    assert ST.selection(1000, 10, 0) == torch.randperm(1000, generator=torch.Generator().manual_seed(0))[:10].tolist()
    a = torch.randn(16, 16, dtype=torch.float64)
    sigma = a @ a.T + torch.eye(16, dtype=torch.float64)
    rep = ST.spectrum_report(torch.zeros(16, dtype=torch.float64), sigma, 1000, 10)
    assert rep["dim"] == 16 and set(rep["corr_eig_desc_quantiles"]) == {"q1", "q10", "q50", "q90", "q99"}
    assert rep["corr_eig_desc_quantiles"]["q1"] >= rep["corr_eig_desc_quantiles"]["q99"]
    rep768 = ST.spectrum_report(torch.zeros(768, dtype=torch.float64), torch.eye(768, dtype=torch.float64), 1, 1)
    assert set(rep768["trace_fraction_top_k"]) == {"8", "32", "77", "192", "384"}   # paper's top-8/32/77


def test_fid_ref_selection_names_and_moments(tmp_path, monkeypatch):
    root = tmp_path / "train"
    for w in ("n02", "n01"):
        (root / w).mkdir(parents=True)
        for i in range(3):
            (root / w / f"{i:08d}.jpg").write_bytes(b"x")
    files = FR.train_files(root)
    assert files == sorted(files) and len(files) == 6 and "/n01/" in files[0]
    assert FR.ref50k_selection(files, 0, n=4) == random.Random(0).sample(files, 4)
    assert FR.stats_filename("in256_trainfull_tf", "legacy_tensorflow") == "in256_trainfull_tf_legacy_tensorflow_custom_na.npz"
    assert FR.stats_filename("in256_trainfull", "clean") == "in256_trainfull_clean_custom_na.npz"
    feats = np.random.default_rng(0).normal(size=(300, 8))
    acc = FR.MomentAccumulator(8, "cpu")
    for s in range(0, 300, 64):
        acc.update(torch.from_numpy(feats[s:s + 64]).float())
    mu, sigma = acc.finalize()
    f32 = feats.astype(np.float32).astype(np.float64)
    assert np.allclose(mu, f32.mean(0)) and np.allclose(sigma, np.cov(f32, rowvar=False))
    monkeypatch.setattr(FR, "stats_folder", lambda: tmp_path / "cleanfid_stats")
    src = tmp_path / "2.npz"
    np.savez(src, mu=mu, sigma=sigma)
    dst = FR.install(src, "in256_train50k_clean_custom_na.npz")
    assert dst.read_bytes() == src.read_bytes()
