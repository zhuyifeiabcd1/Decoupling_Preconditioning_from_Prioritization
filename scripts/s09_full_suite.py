#!/usr/bin/env python
"""Beyond-FID metrics (IS / precision / recall, torch-fidelity) for the two
main arms at the 60k matched budget. Answers the "single-metric" objection.

Runs full_suite() on g5_fixedgamma@60k and r004_shift3_diag@60k sample dirs
(both no-CFG seeds, plus CFG1.5), reusing cached reference features.
Output: refine-logs/analysis/full_suite.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from zca_rae.utils import DATA_ROOT

JOBS = [
    ("g5_fixg1", "g5_fixedgamma"),
    ("diag", "r004_shift3_diag"),
]
VARIANTS = ["cfg_1_seed_0", "cfg_1_seed_1", "cfg_1.5_seed_0", "cfg_1.5_seed_1"]
OUT = DATA_ROOT / "analysis" / "full_suite.json"


def main() -> None:
    import torch_fidelity

    results = {}
    if OUT.exists():
        results = json.loads(OUT.read_text())
    ref = str(DATA_ROOT / "fid_ref" / "ref50k_flat")
    for name, run in JOBS:
        for var in VARIANTS:
            key = f"{name}/{var}"
            if key in results:
                print(f"skip {key} (cached)")
                continue
            gen = DATA_ROOT / "runs" / run / "samples" / "step_0060000" / var
            if not gen.exists():
                print(f"MISSING {gen}")
                continue
            print(f"== {key} ==", flush=True)
            m = torch_fidelity.calculate_metrics(
                input1=str(gen),
                input2=ref,
                cuda=True,
                isc=True,
                fid=True,
                kid=False,
                prc=True,
                verbose=True,
                input2_cache_name="in256_train50k_tf",
            )
            results[key] = {k: float(v) for k, v in m.items()}
            results[key]["tool"] = "torch-fidelity-0.4.0"
            OUT.write_text(json.dumps(results, indent=2))
            print(json.dumps(results[key], indent=2), flush=True)
    print("done ->", OUT)


if __name__ == "__main__":
    main()
