#!/usr/bin/env python
"""FID/metrics for a sample directory."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cleanfid

from zca_rae.fid import REF_NAME, compute_fid, full_suite


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gen-dir", required=True)
    parser.add_argument("--suite", choices=["fid", "full"], default="fid")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    gen_dir = Path(args.gen_dir)
    if not gen_dir.exists():
        raise FileNotFoundError(gen_dir)
    n_images = len(list(gen_dir.glob("*.png")))
    record = {
        "gen_dir": str(gen_dir.resolve()),
        "n_images": n_images,
        "ref": REF_NAME,
        "cleanfid_version": getattr(cleanfid, "__version__", "unknown"),
    }
    if args.suite == "full":
        record.update(full_suite(str(gen_dir)))
    else:
        record["fid"] = compute_fid(str(gen_dir))

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(record, indent=2))
    print(json.dumps(record, indent=2))


if __name__ == "__main__":
    main()
