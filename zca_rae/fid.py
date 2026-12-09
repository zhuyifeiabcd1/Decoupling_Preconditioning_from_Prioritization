"""FID wrapper around clean-fid. SKELETON — CODE_PLAN §3.6.

Contract:
    build_ref_stats(list_file)  # once, from fid_ref/ref50k_list.txt: copies/links
                                # the 50k jpgs into a flat dir then
                                # cleanfid.make_custom_stats("in256_train50k", dir, mode="clean")
    compute_fid(gen_dir) -> float
                                # cleanfid.compute_fid(gen_dir,
                                #   dataset_name="in256_train50k",
                                #   mode="clean", dataset_split="custom")
    full_suite(gen_dir) -> dict # R013 only: adds sFID / IS / precision-recall
                                # via torch-fidelity or the ADM eval suite;
                                # record which tool in the returned dict.

Rules (CODE_PLAN §0.6, §8): never swap FID implementations mid-project; raise
on any failure instead of returning placeholder numbers; stats name is fixed.
"""

from __future__ import annotations

import os
from pathlib import Path

REF_NAME = "in256_train50k"

from .utils import DATA_ROOT


def build_ref_stats(list_file: str) -> None:
    from cleanfid import fid

    list_path = Path(list_file)
    if not list_path.exists():
        raise FileNotFoundError(list_file)
    flat = DATA_ROOT / "fid_ref" / "ref50k_flat"
    flat.mkdir(parents=True, exist_ok=True)
    paths = [Path(line) for line in list_path.read_text().splitlines() if line.strip()]
    if len(paths) != 50000:
        raise RuntimeError(f"expected 50000 reference paths, found {len(paths)} in {list_file}")
    existing = len(list(flat.iterdir()))
    if existing < len(paths):
        for i, src in enumerate(paths):
            if not src.exists():
                raise FileNotFoundError(f"reference image missing: {src}")
            dst = flat / f"{i:06d}{src.suffix.lower()}"
            if dst.exists():
                continue
            os.symlink(src.resolve(), dst)
    fid.make_custom_stats(REF_NAME, str(flat), mode="clean", num_workers=8, batch_size=64)


def compute_fid(gen_dir: str) -> float:
    from cleanfid import fid

    p = Path(gen_dir)
    if not p.exists():
        raise FileNotFoundError(gen_dir)
    value = fid.compute_fid(
        str(p),
        dataset_name=REF_NAME,
        dataset_split="custom",
        mode="clean",
        num_workers=8,
        batch_size=64,
    )
    return float(value)


def full_suite(gen_dir: str) -> dict:
    import torch_fidelity

    p = Path(gen_dir)
    if not p.exists():
        raise FileNotFoundError(gen_dir)
    metrics = torch_fidelity.calculate_metrics(
        input1=str(p),
        input2=str(DATA_ROOT / "fid_ref" / "ref50k_flat"),
        cuda=True,
        isc=True,
        fid=True,
        kid=False,
        prc=True,
        verbose=True,
    )
    out = {k: float(v) for k, v in metrics.items()}
    out["tool"] = "torch-fidelity"
    return out
