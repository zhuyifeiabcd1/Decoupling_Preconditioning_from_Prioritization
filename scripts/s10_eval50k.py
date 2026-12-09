#!/usr/bin/env python
"""Literature-protocol FID: 50k samples (vs our 50k train reference) for a
given checkpoint, at one or more CFG scales. Closes the 10k-vs-50k sample-count
gap with published gFID-50k rows (remaining caveat: reference statistics are
our fixed 50k train subset rather than the ADM full-train stats).

Usage:
  CUDA_VISIBLE_DEVICES=GPU-<uuid> python scripts/s10_eval50k.py \
      --config configs/g5_ext110k.yaml --ckpt runs/g5_fixedgamma/last.pt \
      --cfg-scales 1.0 1.5 --tag g5_110k
Output: appends to refine-logs/analysis/eval50k.json; samples under
  DATA_ROOT/runs/<run>/samples50k/<tag>_cfg_<s>/
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from s04_sample import generate_samples
from zca_rae.fid import compute_fid
from zca_rae.utils import DATA_ROOT, load_config

OUT = DATA_ROOT / "analysis" / "eval50k.json"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--ckpt", required=True)  # relative to DATA_ROOT or absolute
    parser.add_argument("--cfg-scales", type=float, nargs="+", default=[1.0, 1.5])
    parser.add_argument("--tag", required=True)
    parser.add_argument("--n", type=int, default=50000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()

    cfg = load_config(args.config)
    ckpt = Path(args.ckpt)
    if not ckpt.is_absolute():
        ckpt = DATA_ROOT / ckpt
    results = json.loads(OUT.read_text()) if OUT.exists() else {}
    for s in args.cfg_scales:
        key = f"{args.tag}/cfg_{s:g}"
        if key in results:
            print(f"skip {key} (done: {results[key]})")
            continue
        out = DATA_ROOT / "runs" / cfg["run_id"] / "samples50k" / f"{args.tag}_cfg_{s:g}"
        generate_samples(cfg, ckpt, out, n=args.n, cfg_scale=float(s),
                         seed=args.seed, device=args.device, use_ema=True)
        value = compute_fid(str(out))
        results[key] = {"fid": float(value), "n": args.n, "seed": args.seed,
                        "ckpt": str(ckpt), "ref": "in256_train50k(cleanfid)"}
        OUT.write_text(json.dumps(results, indent=2))
        print(f"{key}: FID-{args.n//1000}k = {value:.3f}", flush=True)
    print("done ->", OUT)


if __name__ == "__main__":
    main()
