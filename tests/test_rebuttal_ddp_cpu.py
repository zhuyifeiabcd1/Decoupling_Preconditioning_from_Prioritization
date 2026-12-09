"""Multi-process (torchrun-equivalent env, gloo on CPU) contracts of scripts/train_rebuttal.py.

Each process runs the real training loop with the tiny DiT / patch-encoder stand-ins of
test_rebuttal_runner_cpu. Checks: 2-process training equals single-process training on the
same global batch; a single-process checkpoint resumes on 2 processes as if uninterrupted,
also with a different microbatch;
the benchmark json in 2-process mode; EMA validation leaves the training trajectory bitwise
unchanged and reads the same values on 1 and 2 processes; E3 shards cover every branch.
"""
import importlib.util
import json
import os
from pathlib import Path
import socket
import sys

import pytest
import torch
import torch.multiprocessing as mp
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
TOL = 1e-6


def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _worker(rank, world, port, data, config, out, extra):
    if world > 1:
        os.environ.update(RANK=str(rank), WORLD_SIZE=str(world), LOCAL_RANK=str(rank),
                          MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
    else:
        for key in ("RANK", "WORLD_SIZE", "LOCAL_RANK"):
            os.environ.pop(key, None)
    torch.set_num_threads(1)
    from tests import test_rebuttal_runner_cpu as helpers
    import zca_rae.data as data_mod
    import zca_rae.dit as dit_mod
    import zca_rae.encoder as encoder_mod
    import zca_rae.utils as utils_mod
    spec = importlib.util.spec_from_file_location("train_rebuttal", ROOT / "scripts" / "train_rebuttal.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.setup_precision = lambda precision, device: ("fp32_tf32_master", "torch_sdpa_efficient_only")
    dit_mod.DiT = helpers.TinyDiT
    encoder_mod.build_coder = lambda kind, device="cpu", **kw: helpers.PatchCoder()
    for name, value in {"get_device_name": lambda d=None: "cpu-test", "reset_peak_memory_stats": lambda d=None: None,
                        "synchronize": lambda d=None: None, "max_memory_allocated": lambda d=None: 0,
                        "max_memory_reserved": lambda d=None: 0}.items():
        setattr(torch.cuda, name, value)
    mod.importlib.metadata.version = lambda name: "test"
    utils_mod.DATA_ROOT = Path(data)
    data_mod.DATA_ROOT = Path(data)
    sys.argv = ["train_rebuttal.py", "--config", config, "--data-root", data, "--output-root", out,
                "--device", "cpu", *extra]
    mod.main()


def launch(world, data, config, out, *extra):
    args = (_free_port(), str(data), str(config), str(out), list(extra))
    if world == 1:
        p = mp.get_context("spawn").Process(target=_worker, args=(0, 1, *args))
        p.start(); p.join()
        assert p.exitcode == 0, f"single-process run failed ({p.exitcode})"
    else:
        mp.spawn(_worker, args=(world, *args), nprocs=world, join=True)


def make_val(root, per_class=4):
    g = torch.Generator().manual_seed(1)
    for c in range(2):
        d = root / "imagenet256" / "val" / f"n{c:08d}"
        d.mkdir(parents=True)
        for i in range(per_class):
            arr = (torch.rand(256, 256, 3, generator=g) * 255).byte().numpy()
            Image.fromarray(arr).save(d / f"val_{c}_{i}.jpg", quality=90)


def write_config(path, val_every=0):
    path.write_text(f"""inherit: {ROOT / 'configs' / 'rebuttal_b_equal_fp32.yaml'}
train:
  num_workers: 0
  ckpt_every: 5
  log_every: 5
  logit_probe_every: 5
  milestone_steps: [20]
  full_state_steps: []
  val_every: {val_every}
  val_num_workers: 0
""")
    return path


RUN = "e4_b_equal_fp32_s0"


@pytest.fixture(scope="module")
def env(tmp_path_factory):
    from tests.test_rebuttal_runner_cpu import make_data_root
    base = tmp_path_factory.mktemp("ddp")
    data = base / "data"
    make_data_root(data)
    make_val(data)
    cfg = write_config(base / "cfg.yaml")
    straight = base / "straight_w1"
    launch(1, data, cfg, straight, "--stop-after-step", "20")
    return {"base": base, "data": data, "cfg": cfg, "straight": straight / RUN}


def load(run):
    return torch.load(Path(run) / "last.pt", weights_only=False)


def max_diff(a, b, key):
    return max(float((a[key][k] - b[key][k]).abs().max()) for k in a[key]) if key == "model" else \
        max(float((a[key]["shadow"][k] - b[key]["shadow"][k]).abs().max()) for k in a[key]["shadow"])


def test_two_processes_match_single_process(env):
    out = env["base"] / "ddp_w2"
    launch(2, env["data"], env["cfg"], out, "--stop-after-step", "20")
    a, b = load(env["straight"]), load(out / RUN)
    assert a["step"] == b["step"] == 20 and a["samples_seen"] == b["samples_seen"]
    assert max_diff(a, b, "model") <= TOL and max_diff(a, b, "ema") <= TOL
    assert a["train_state"]["skipped_steps"] == b["train_state"]["skipped_steps"]
    # Same global batches: logged losses agree; rank 1 wrote nothing of its own.
    la = [json.loads(l)["loss"] for l in (env["straight"] / "train.jsonl").read_text().splitlines()]
    lb = [json.loads(l)["loss"] for l in (out / RUN / "train.jsonl").read_text().splitlines()]
    assert len(la) == len(lb) and max(abs(x - y) for x, y in zip(la, lb)) <= 1e-5
    runtime = json.loads((out / RUN / "runtime_from_0000000.json").read_text())
    assert runtime["world_size"] == 2 and runtime["rank_batch"] == 128 and runtime["rank_microbatch"] == 128
    assert (out / RUN / "ema_step_0000020.pt").is_file()


def test_single_process_checkpoint_resumes_on_two(env):
    out = env["base"] / "w1_then_w2"
    launch(1, env["data"], env["cfg"], out, "--stop-after-step", "10")
    launch(2, env["data"], env["cfg"], out, "--stop-after-step", "20", "--resume")
    a, b = load(env["straight"]), load(out / RUN)
    assert b["step"] == 20 and max_diff(a, b, "model") <= TOL and max_diff(a, b, "ema") <= TOL
    runtime = json.loads((out / RUN / "runtime_from_0000010.json").read_text())
    assert runtime["world_size"] == 2 and runtime["resume_from_step"] == 10


def test_resume_on_two_processes_with_new_microbatch(env):
    """Single-process microbatch 4 for 10 steps -> 2 processes --resume --microbatch 2 (accumulation 64)."""
    out = env["base"] / "w1_mb4_then_w2_mb2"
    launch(1, env["data"], env["cfg"], out, "--stop-after-step", "10", "--microbatch", "4")
    launch(2, env["data"], env["cfg"], out, "--stop-after-step", "20", "--resume", "--microbatch", "2")
    a, b = load(env["straight"]), load(out / RUN)
    assert b["step"] == 20 and max_diff(a, b, "model") <= TOL and max_diff(a, b, "ema") <= TOL
    runtime = json.loads((out / RUN / "runtime_from_0000010.json").read_text())
    assert runtime["rank_microbatch"] == 2 and runtime["rank_accumulation_steps"] == 64


def test_benchmark_on_two_processes(env):
    out = env["base"] / "bench"
    launch(2, env["data"], env["cfg"], out, "--benchmark-steps", "4", "--microbatch", "64")
    result = json.loads((out / "_benchmarks" / f"{RUN}_mb64_w2.json").read_text())
    assert result["world_size"] == 2 and result["rank_microbatch"] == 64 and result["rank_accumulation_steps"] == 2
    assert result["steps"] == 4 and len(result["per_rank"]) == 2 and result["s_per_step_mean"] > 0
    assert not (out / RUN).exists()


def test_validation_leaves_training_bitwise_unchanged(env):
    cfg = write_config(env["base"] / "cfg_val.yaml", val_every=5)
    out1, out2 = env["base"] / "val_w1", env["base"] / "val_w2"
    launch(1, env["data"], cfg, out1, "--stop-after-step", "20")
    a, b = load(env["straight"]), load(out1 / RUN)
    for key in a["model"]:
        torch.testing.assert_close(a["model"][key], b["model"][key], atol=0, rtol=0)
    for key in a["ema"]["shadow"]:
        torch.testing.assert_close(a["ema"]["shadow"][key], b["ema"]["shadow"][key], atol=0, rtol=0)
    torch.testing.assert_close(a["flow_rng"], b["flow_rng"], atol=0, rtol=0)
    v1 = [json.loads(l) for l in (out1 / RUN / "val.jsonl").read_text().splitlines()]
    assert [r["step"] for r in v1] == [5, 10, 15, 20] and v1[0]["images"] == 4
    assert set(v1[0]["band_energy"]) == {"H", "M", "T"} and v1[0]["seconds"] >= 0
    assert abs(sum(v1[0]["band_energy"].values()) - v1[0]["mse"]) <= 1e-6 * max(1.0, v1[0]["mse"])
    # Same images and noise on 2 processes (rank 1 holds no val batch here): same readings.
    launch(2, env["data"], cfg, out2, "--stop-after-step", "20")
    v2 = [json.loads(l) for l in (out2 / RUN / "val.jsonl").read_text().splitlines()]
    for r1, r2 in zip(v1, v2):
        assert r1["images"] == r2["images"]
        assert abs(r1["mse"] - r2["mse"]) <= 1e-5 * max(1.0, r1["mse"])
        assert abs(r1["loss_train_metric"] - r2["loss_train_metric"]) <= 1e-5 * max(1.0, r1["loss_train_metric"])


def test_e3_shards_cover_every_branch(tmp_path):
    spec = importlib.util.spec_from_file_location("e3_continuation", ROOT / "scripts" / "e3_continuation.py")
    e3 = importlib.util.module_from_spec(spec); spec.loader.exec_module(e3)
    streams = [101, 102, 103]
    shards = [e3.shard_branches(streams, e3.ARMS, f"{i}/4") for i in range(4)]
    flat = [b for s in shards for b in s]
    assert sorted(flat) == sorted((s, a) for s in streams for a in e3.ARMS) and len(flat) == len(set(flat))
    spec = importlib.util.spec_from_file_location("e3_response", ROOT / "scripts" / "e3_response.py")
    resp = importlib.util.module_from_spec(spec); spec.loader.exec_module(resp)
    for arm in e3.ARMS[:-2]:  # COV and T- missing from stream 101
        d = tmp_path / f"{e3.arm_dir_name(arm)}_s101"
        d.mkdir()
        (d / "summary.json").write_text(json.dumps({"arm": arm, "stream": 101, "parent_step": 25000}))
    with pytest.raises(FileNotFoundError, match="missing E3 branches"):
        resp.load(tmp_path)
