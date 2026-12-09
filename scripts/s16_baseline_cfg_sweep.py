#!/usr/bin/env python
"""Baseline CFG sweep (reviewer fairness request: the guidance scale was tuned
only for the gamma=1 arm, so the headline 9.7 was compared against an untuned
baseline).

Mirrors the gamma=1 sweep exactly: same checkpoint horizon (400k), same sampler
(Euler 50, shift 3.0), same 10k class-balanced samples, same fixed 50k-subset
reference, same CFG grid. Output: refine-logs/analysis/baseline_cfg_sweep.json
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from zca_rae.fid import compute_fid
from zca_rae.utils import DATA_ROOT

REPO = Path(__file__).resolve().parents[1]
PY = sys.executable
OUT = DATA_ROOT / "analysis" / "baseline_cfg_sweep.json"

RUN = "c1_diag_conv"
CKPT = DATA_ROOT / "runs" / RUN / "step_0400000.pt"
CONFIG = REPO / "configs" / "c1_diag_conv.yaml"
GRID = [1.0, 1.35, 1.5, 1.75, 2.0, 2.25, 2.5, 3.0, 3.5]  # extended: baseline optimum lay at the old grid edge
N = 10000


def main() -> None:
    results = json.loads(OUT.read_text()) if OUT.exists() else {}
    for cfg in GRID:
        key = f"cfg_{cfg:g}"
        if key in results:
            print(f"skip {key}: FID={results[key]['fid']:.3f}")
            continue
        out_dir = DATA_ROOT / "runs" / RUN / "samples50k" / f"c1sweep10k_{key}"
        if not (out_dir.exists() and len(list(out_dir.glob('*.png'))) >= N):
            print(f"sampling {key} -> {out_dir}", flush=True)
            subprocess.run([
                PY, str(REPO / "scripts" / "s04_sample.py"),
                "--ckpt", str(CKPT), "--config", str(CONFIG),
                "--n", str(N), "--cfg", str(cfg), "--seed", "0",
                "--out", str(out_dir), "--device", "cuda:0",
            ], check=True, cwd=str(REPO))
        fid = compute_fid(str(out_dir))
        results[key] = {"fid": float(fid), "cfg": cfg, "n": N,
                        "run": RUN, "step": 400000}
        OUT.write_text(json.dumps(results, indent=2))
        print(f"{key}: FID-10k = {fid:.3f}", flush=True)

    best = min(results.values(), key=lambda r: r["fid"])
    print(f"\nbaseline sweep optimum: CFG {best['cfg']} -> FID {best['fid']:.3f}")
    print("done ->", OUT)


if __name__ == "__main__":
    main()
