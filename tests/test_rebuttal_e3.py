"""E3 contracts: analysis recovers Eq.2 rates from synthetic data; the CPU continuation
run shares one replay per stream across arms and starts every arm from the same state."""
import importlib.util
import json
import math
from pathlib import Path
import sys
import pytest
import torch

import zca_rae.dit as dit_mod
import zca_rae.encoder as encoder_mod
from zca_rae.loss_weight import REBUTTAL_BANDS, band_weights, band_mask_ascending
from tests.test_rebuttal_runner_cpu import TinyDiT, PatchCoder, make_data_root

ROOT = Path(__file__).resolve().parents[1]
torch.set_num_threads(2)


def load_script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def band_mean(w):
    return {b: float(w[band_mask_ascending(768, band)].mean()) for b, band in REBUTTAL_BANDS.items()}


K = {"H": 2e-4, "M": 1e-4, "T": 5e-5}
C0 = {"H": 0.3, "M": 0.5, "T": 0.2}


def write_synthetic_e3(root, parent_step=None, k=K, c0=C0):
    """Summaries that follow Eq.2 exactly: C_b(s) = C_b(0) exp(-2 k_b m_b s)."""
    observe = [0, 1, 10, 100, 250, 1000]
    cov_w = {"H": 2.0, "M": 0.8, "T": 0.4}
    root.mkdir(parents=True, exist_ok=True)
    for stream in (101, 102):
        for arm in ["EQ", "H+", "H-", "M+", "M-", "T+", "T-", "COV"]:
            if arm == "EQ":
                m = {b: 1.0 for b in k}
            elif arm == "COV":
                m = cov_w
            else:
                m = band_mean(band_weights(768, REBUTTAL_BANDS[arm[0]], 1 if arm[1] == "+" else -1))
            scale = 1.0 + 0.01 * (stream - 101)
            energy = {str(s): {b: c0[b] * math.exp(-2 * k[b] * scale * m[b] * s) for b in k} for s in observe}
            d = root / f"{arm}_s{stream}"
            d.mkdir()
            summary = {"arm": arm, "stream": stream, "observe": observe, "band_energy": energy,
                       "band_mean_weight": m}
            if parent_step is not None:
                summary["parent_step"] = parent_step
            (d / "summary.json").write_text(json.dumps(summary))
    return root


def test_analysis_recovers_eq2_rates_ratios_and_slopes(tmp_path):
    resp = load_script("e3_response")
    k = K
    runs = resp.load(write_synthetic_e3(tmp_path / "e3"))
    streams = resp.per_stream(runs, 0.5)
    summary = resp.across_streams(streams)
    for window in ("0-100", "0-1000"):
        for b in k:
            r = summary["decay"][window]["ratio"][b]
            assert r["rate_ratio"]["mean"] == pytest.approx(r["weight_ratio"], rel=1e-9)
            fit = streams["101"]["decay"][window]["fit"][b]
            assert fit["slope"] == pytest.approx(2 * k[b], rel=1e-9) and abs(fit["intercept"]) < 1e-12
            cov = streams["101"]["decay"][window]["cov_check"][b]
            assert cov["dr_observed"] == pytest.approx(cov["dr_predicted_by_band_fit"], rel=1e-9)
        assert summary["decay"][window]["fit"]["pooled"]["positive_in_streams"] == 2
    diag = summary["response"]["100"]
    assert all(diag[b][b]["mean"] > 0 for b in k)
    entry = resp.parent_entry(runs, 0.5, primary_h=10)
    assert entry["primary_h"] == 10
    for b in k:  # residual divided out: the per-step learnability itself (stream 102 runs 1% faster)
        assert entry["diag_response"][b] == pytest.approx(k[b] * 1.005, rel=1e-2)
        assert entry["c_parent"][b] == pytest.approx(C0[b] * 768 / {"H": 192, "M": 384, "T": 192}[b])


def test_e3_json_feeds_the_E2_priority_table(tmp_path):
    import subprocess
    py = sys.executable
    dirs = [str(write_synthetic_e3(tmp_path / f"e3_step{s}", parent_step=s)) for s in (25000, 50000)]
    e3_json = tmp_path / "e3_response.json"
    subprocess.run([py, str(ROOT / "scripts" / "e3_response.py"), "--e3-dirs", *dirs, "--out", str(e3_json)],
                   check=True, capture_output=True, text=True)
    e3 = json.loads(e3_json.read_text())
    assert sorted(e3["parents"]) == ["25000", "50000"]
    bands = {"H": [0, 192], "M": [192, 576], "T": [576, 768]}
    lam = [float(x) for x in torch.linspace(4.0, 0.2, 768)]
    model = {"inject": {"1.0": {b: {"all_t": {"lpips": {"mean": q}}} for b, q in zip(bands, [0.3, 0.1, 0.05])}},
             "residual_energy": {"all_t": {b: {"per_dim": {"mean": c}} for b, c in zip(bands, [2.0, 1.0, 0.5])},
                                 "bins12": {"spearman_vs_lam": 0.9}},
             "repair": {"1.0": {b: {"all_t": {"d_lpips": {"mean": x}}} for b, x in zip(bands, [0.2, 0.05, 0.01])}}}
    e2_json = tmp_path / "e2_summary.json"
    e2_json.write_text(json.dumps({"lam_desc": lam, "bands": bands, "models": {"c1": model}}))
    table_json = tmp_path / "table.json"
    done = subprocess.run([py, str(ROOT / "scripts" / "e2_priority_table.py"), "--e2-summary", str(e2_json),
                           "--e3", str(e3_json), "--e3-parent", "25000", "--out", str(table_json)],
                          check=True, capture_output=True, text=True)
    table = json.loads(table_json.read_text())
    rows = {r["band"]: r for r in table["rows"]}
    for b in bands:
        assert rows[b]["k"] == pytest.approx(e3["parents"]["25000"]["diag_response"][b])
        assert rows[b]["c"] == pytest.approx(e3["parents"]["25000"]["c_parent"][b])
        assert rows[b]["p"] == pytest.approx(rows[b]["k"] * rows[b]["q_inject_lpips"] * rows[b]["c"])
    assert table["c_source"] == "E3 parent step-0 residual" and "| H |" in done.stdout


@pytest.fixture
def e3_env(monkeypatch, tmp_path):
    train = load_script("train_rebuttal")
    e3 = load_script("e3_continuation")
    stub = lambda precision, device: ("fp32_tf32_master", "torch_sdpa_efficient_only")
    monkeypatch.setattr(train, "setup_precision", stub)
    monkeypatch.setattr(e3, "setup_precision", stub)
    monkeypatch.setattr(dit_mod, "DiT", TinyDiT)
    monkeypatch.setattr(encoder_mod, "build_coder", lambda kind, device="cpu", **kw: PatchCoder())
    for name, value in {"get_device_name": lambda d=None: "cpu-test", "reset_peak_memory_stats": lambda d=None: None}.items():
        monkeypatch.setattr(torch.cuda, name, value)
    monkeypatch.setattr(train.importlib.metadata, "version", lambda name: "test")
    data = tmp_path / "data"
    make_data_root(data, per_class=260)
    # DATA_ROOT is bound at import time; other test modules may import it first.
    import zca_rae.utils as utils_mod, zca_rae.data as data_mod
    monkeypatch.setattr(utils_mod, "DATA_ROOT", data)
    monkeypatch.setattr(data_mod, "DATA_ROOT", data)
    config = tmp_path / "cfg.yaml"
    config.write_text(f"""inherit: {ROOT / 'configs' / 'rebuttal_b_equal_fp32.yaml'}
train:
  num_workers: 0
  ckpt_every: 2
  logit_probe_every: 2
  milestone_steps: [2]
  full_state_steps: [2]
""")
    monkeypatch.setattr(sys, "argv", ["train_rebuttal.py", "--config", str(config), "--data-root", str(data),
                                      "--output-root", str(tmp_path / "runs"), "--device", "cpu",
                                      "--stop-after-step", "2"])
    train.main()
    parent = tmp_path / "runs" / "e4_b_equal_fp32_s0" / "state_step_0000002.pt"

    def run(out, arms, streams):
        monkeypatch.setattr(sys, "argv", ["e3_continuation.py", "--parent", str(parent), "--data-root", str(data),
                                          "--output-root", str(out), "--device", "cpu", "--arms", arms,
                                          "--streams", streams, "--steps", "2", "--observe", "0,1,2",
                                          "--eval-split", "train", "--eval-images", "4", "--eval-batch", "2",
                                          "--num-workers", "0"])
        e3.main()
        return out / "e3_e4_b_equal_fp32_s0_step0000002"
    return run


def test_continuation_shares_replay_within_stream_and_isolates_arms(e3_env, tmp_path):
    first = e3_env(tmp_path / "a", "EQ,H+,H-,COV", "101,102")
    again = e3_env(tmp_path / "b", "EQ", "101")
    res = lambda d, name: torch.load(d / name / "residuals.pt", weights_only=False)["energy"]
    summ = lambda d, name: json.loads((d / name / "summary.json").read_text())
    eq = res(first, "EQ_s101")
    torch.testing.assert_close(eq, res(again, "EQ_s101"), atol=0, rtol=0)
    for name in ["H_plus_s101", "H_minus_s101", "COV_s101", "EQ_s102"]:
        torch.testing.assert_close(res(first, name)[0], eq[0], atol=0, rtol=0)  # same parent state
    assert not torch.equal(res(first, "H_plus_s101")[2], res(first, "H_minus_s101")[2])
    assert not torch.equal(res(first, "EQ_s102")[1], eq[1])                    # streams differ
    s = summ(first, "H_plus_s101")
    assert s["parent_step"] == 2 and [r["step"] for r in s["trace"]] == [3, 4]
    assert s["band_mean_weight"]["H"] == pytest.approx(1.375)
    assert s["metric_hash"] != summ(first, "H_minus_s101")["metric_hash"]
    final = torch.load(first / "H_plus_s101" / "final_online.pt", weights_only=False)
    assert final["step"] == 4 and final["arm"] == "H+"
