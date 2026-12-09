"""End-to-end CPU run of scripts/train_rebuttal.py with a tiny DiT and a fake
patch encoder: exercises the real loop, checkpoints, resume, logit probe and
benchmark mode. CUDA-only pieces (precision setup, device queries) are stubbed;
kernel selection itself is covered by the CUDA acceptance tests.
"""
import importlib.util
import json
from pathlib import Path
import sys
import pytest
import torch
from PIL import Image

import zca_rae.attention as attention_mod
import zca_rae.dit as dit_mod
import zca_rae.encoder as encoder_mod
from zca_rae.whitening import build_whitener

ROOT = Path(__file__).resolve().parents[1]
torch.set_num_threads(2)


class RecordedEfficient(attention_mod.Attention):
    """Math attention that records itself as the configured forced backend (CPU stand-in)."""
    def forward(self, x):
        requested, self.backend = self.backend, "math"
        try:
            out = super().forward(x)
        finally:
            self.backend = requested
        self.last_execution.update(requested_backend=requested, forced_backend_completed_forward=True)
        return out


class TinyDiT(dit_mod.DiT):
    def __init__(self, in_dim=768, hidden=768, depth=12, heads=12, num_classes=1000,
                 attention_backend="auto", checkpoint_blocks=False):
        super().__init__(in_dim=in_dim, hidden=16, depth=2, heads=4, num_classes=num_classes,
                         attention_backend="math", checkpoint_blocks=checkpoint_blocks)
        for block in self.blocks:
            fake = RecordedEfficient(16, num_heads=4, qkv_bias=True, backend=attention_backend)
            fake.load_state_dict(block.attn.state_dict())
            block.attn = fake


class PatchCoder(torch.nn.Module):
    """Deterministic stand-in encoder: 16x16-pixel patches -> 256 tokens x 768 dims."""
    def encode(self, img):
        b = img.shape[0]
        return img.float().reshape(b, 3, 16, 16, 16, 16).permute(0, 2, 4, 1, 3, 5).reshape(b, 256, 768)


def make_data_root(root, per_class=160):
    wnids = [f"n{i:08d}" for i in range(1000)]
    (root / "imagenet256" / "train").mkdir(parents=True)
    (root / "imagenet256" / "class_map.json").write_text(json.dumps({w: i for i, w in enumerate(wnids)}))
    g = torch.Generator().manual_seed(0)
    for c in range(2):
        d = root / "imagenet256" / "train" / wnids[c]
        d.mkdir()
        for i in range(per_class):
            arr = (torch.rand(256, 256, 3, generator=g) * 255).byte().numpy()
            Image.fromarray(arr).save(d / f"{c * per_class + i:08d}.jpg", quality=90)
    stats = root / "stats"
    stats.mkdir()
    sigma = torch.diag(torch.linspace(0.5, 2.0, 768, dtype=torch.float64))
    mu = torch.zeros(768, dtype=torch.float64)
    torch.save({"mu": mu, "sigma": sigma}, stats / "moments.pt")
    torch.save(build_whitener(mu, sigma, "diag"), stats / "whitener_diag.pt")
    (root / "decoder" / "official").mkdir(parents=True)
    (root / "decoder" / "official" / "config.json").write_text("{}")
    (root / "decoder" / "official" / "diffusion_pytorch_model.safetensors").write_bytes(b"0" * 64)


def write_config(path, base_name):
    path.write_text(f"""inherit: {ROOT / 'configs' / base_name}
train:
  num_workers: 0
  ckpt_every: 2
  log_every: 1
  logit_probe_every: 2
  milestone_steps: [2]
  full_state_steps: [1]
""")


@pytest.fixture
def runner(monkeypatch, tmp_path):
    spec = importlib.util.spec_from_file_location("train_rebuttal", ROOT / "scripts" / "train_rebuttal.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    monkeypatch.setattr(mod, "setup_precision", lambda precision, device: ("fp32_tf32_master", "torch_sdpa_efficient_only"))
    monkeypatch.setattr(dit_mod, "DiT", TinyDiT)
    monkeypatch.setattr(encoder_mod, "build_coder", lambda kind, device="cpu", **kw: PatchCoder())
    for name, value in {"get_device_name": lambda d=None: "cpu-test", "reset_peak_memory_stats": lambda d=None: None,
                        "synchronize": lambda d=None: None, "max_memory_allocated": lambda d=None: 0,
                        "max_memory_reserved": lambda d=None: 0}.items():
        monkeypatch.setattr(torch.cuda, name, value)
    monkeypatch.setattr(mod.importlib.metadata, "version", lambda name: "test")
    data = tmp_path / "data"
    make_data_root(data)
    # DATA_ROOT is bound at import time; other test modules may import it first.
    import zca_rae.utils as utils_mod, zca_rae.data as data_mod
    monkeypatch.setattr(utils_mod, "DATA_ROOT", data)
    monkeypatch.setattr(data_mod, "DATA_ROOT", data)

    def run(config, out, *extra):
        monkeypatch.setattr(sys, "argv", ["train_rebuttal.py", "--config", str(config), "--data-root", str(data),
                                          "--output-root", str(out), "--device", "cpu", *extra])
        mod.main()
    return run


def test_runner_resume_is_exact_and_writes_milestones(runner, tmp_path):
    config = tmp_path / "cfg.yaml"
    write_config(config, "rebuttal_b_eq_minsnr5_fp32.yaml")
    straight, split = tmp_path / "straight", tmp_path / "split"
    runner(config, straight, "--stop-after-step", "4")
    runner(config, split, "--stop-after-step", "3")
    runner(config, split, "--stop-after-step", "4", "--resume", "--num-workers", "0")
    run_id = "e4_b_eq_minsnr5_fp32_s0"
    a = torch.load(straight / run_id / "last.pt", weights_only=False)
    b = torch.load(split / run_id / "last.pt", weights_only=False)
    assert a["step"] == b["step"] == 4
    for key in a["model"]:
        torch.testing.assert_close(a["model"][key], b["model"][key], atol=0, rtol=0)
    for key in a["ema"]["shadow"]:
        torch.testing.assert_close(a["ema"]["shadow"][key], b["ema"]["shadow"][key], atol=0, rtol=0)
    run = straight / run_id
    assert (run / "ema_step_0000002.pt").is_file() and (run / "state_step_0000001.pt").is_file()
    assert torch.load(run / "state_step_0000001.pt", weights_only=False)["step"] == 1
    probes = [json.loads(l) for l in (run / "logit_probe.jsonl").read_text().splitlines()]
    assert [p["step"] for p in probes] == [0, 2, 4] and len(probes[0]["max_logit_by_block"]) == 2
    backend = json.loads((run / "attention_backend_from_0000000.json").read_text())
    assert all(layer["requested_backend"] == "efficient" for layer in backend["layers"])
    runtime = json.loads((split / run_id / "runtime_from_0000003.json").read_text())
    assert runtime["resume_info"]["code_changed"] is False


def test_benchmark_mode_writes_only_its_json(runner, tmp_path):
    config = tmp_path / "cfg.yaml"
    write_config(config, "rebuttal_l_covalign_fp32.yaml")
    out = tmp_path / "out"
    runner(config, out, "--benchmark-steps", "4", "--microbatch", "128")
    result = json.loads((out / "_benchmarks" / "e1_l_covalign_fp32_s0_mb128.json").read_text())
    assert result["microbatch_size"] == 128 and result["gradient_accumulation_steps"] == 2
    assert result["steps"] == 4 and result["s_per_step_mean"] > 0
    assert not (out / "e1_l_covalign_fp32_s0").exists()
