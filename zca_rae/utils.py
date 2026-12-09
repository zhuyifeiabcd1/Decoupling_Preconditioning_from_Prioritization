"""Shared constants, seeding, config loading. Mostly implemented; small TODOs."""

from __future__ import annotations

import json
import os
import random
from pathlib import Path

import numpy as np
import torch
import yaml

DATA_ROOT = Path(os.environ.get("ZCA_RAE_DATA", "./data"))
CODE_ROOT = Path(__file__).resolve().parent.parent

NULL_CLASS_ID = 1000  # CFG null label; class embedding table has 1001 entries


def seed_everything(seed: int = 0) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def deep_merge(base: dict, override: dict) -> dict:
    out = dict(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = v
    return out


def load_config(path: str | Path) -> dict:
    """Load a run yaml; if it has `inherit: base.yaml`, deep-merge onto it."""
    path = Path(path)
    with open(path) as f:
        cfg = yaml.safe_load(f)
    if "inherit" in cfg:
        base = load_config(path.parent / cfg.pop("inherit"))
        cfg = deep_merge(base, cfg)
    return cfg


def run_dir(run_id: str) -> Path:
    d = DATA_ROOT / "runs" / run_id
    d.mkdir(parents=True, exist_ok=True)
    return d


def append_metrics(run_id: str, record: dict) -> None:
    """Append one JSON line to runs/<id>/metrics.jsonl. Keys at least:
    step, and any of loss_ema, fid_nocfg, fid_cfg15, eval_seed."""
    with open(run_dir(run_id) / "metrics.jsonl", "a") as f:
        f.write(json.dumps(record) + "\n")


def read_metrics(run_id: str) -> list[dict]:
    p = run_dir(run_id) / "metrics.jsonl"
    if not p.exists():
        return []
    return [json.loads(line) for line in p.read_text().splitlines() if line.strip()]
