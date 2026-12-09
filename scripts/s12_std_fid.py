#!/usr/bin/env python
"""Standard-protocol FID: full ImageNet-256 training-set reference statistics
(clean mode + legacy_tensorflow mode, the latter matching the ADM/DiT TF
InceptionV3 evaluator closely), then re-score the existing 50k-sample
directories. Closes the fixed-50k-subset-reference protocol caveat.

Output: refine-logs/analysis/std_fid.json (resumable per key).
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from zca_rae.utils import DATA_ROOT

OUT = DATA_ROOT / "analysis" / "std_fid.json"
FLAT = DATA_ROOT / "fid_ref" / "trainfull_flat"
MODES = {"clean": "in256_trainfull", "legacy_tensorflow": "in256_trainfull_tf"}
JOBS = {
    "c2_400k/cfg_1":   DATA_ROOT / "runs/c2_fixg1_conv/samples50k/c2_400k_cfg_1",
    "c2_400k/cfg_1.5": DATA_ROOT / "runs/c2_fixg1_conv/samples50k/c2_400k_cfg_1.5",
    "c1_400k/cfg_1":   DATA_ROOT / "runs/c1_diag_conv/samples50k/c1_400k_cfg_1",
    "c1_400k/cfg_1.5": DATA_ROOT / "runs/c1_diag_conv/samples50k/c1_400k_cfg_1.5",
    "g5_110k/cfg_1":   DATA_ROOT / "runs/g5_fixedgamma/samples50k/g5_110k_cfg_1",
    "g5_110k/cfg_1.5": DATA_ROOT / "runs/g5_fixedgamma/samples50k/g5_110k_cfg_1.5",
}


def build_flat() -> None:
    src = DATA_ROOT / "imagenet256" / "train"
    FLAT.mkdir(parents=True, exist_ok=True)
    existing = sum(1 for _ in FLAT.iterdir())
    paths = sorted(p for cls in sorted(src.iterdir()) if cls.is_dir()
                   for p in cls.iterdir())
    if existing == len(paths):
        print(f"flat dir ready ({existing} links)", flush=True)
        return
    print(f"linking {len(paths)} train images -> {FLAT}", flush=True)
    for i, p in enumerate(paths):
        dst = FLAT / f"{i:07d}{p.suffix.lower()}"
        if not dst.exists():
            os.symlink(p, dst)
    print("flat dir built", flush=True)


def main() -> None:
    from cleanfid import fid

    results = json.loads(OUT.read_text()) if OUT.exists() else {}
    build_flat()

    for mode, name in MODES.items():
        if not fid.test_stats_exists(name, mode=mode):
            print(f"building custom stats: {name} ({mode}) ...", flush=True)
            fid.make_custom_stats(name, str(FLAT), mode=mode,
                                  num_workers=8, batch_size=128)
            print(f"stats {name} done", flush=True)
        for key, gen in JOBS.items():
            rkey = f"{key}@{mode}"
            if rkey in results:
                print(f"skip {rkey}: {results[rkey]['fid']:.3f}")
                continue
            if not gen.exists():
                print(f"MISSING {gen}")
                continue
            v = fid.compute_fid(str(gen), dataset_name=name,
                                dataset_split="custom", mode=mode,
                                num_workers=8, batch_size=128)
            results[rkey] = {"fid": float(v), "ref": "imagenet256 train full (1.28M)",
                             "mode": mode, "n_gen": 50000}
            OUT.write_text(json.dumps(results, indent=2))
            print(f"{rkey}: FID = {v:.3f}", flush=True)
    print("done ->", OUT)


if __name__ == "__main__":
    main()
