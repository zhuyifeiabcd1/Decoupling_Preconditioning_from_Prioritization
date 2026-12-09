#!/usr/bin/env python
"""FID-50k reference statistics on the FULL ImageNet-256 training set
(1,281,167 images) for the rebuttal runs, plus a consistency check of the
re-created dataset against the archived train50k statistics.

Builds the clean-fid custom stats under the names scripts/s12_std_fid.py
reads (clean: in256_trainfull, legacy_tensorflow: in256_trainfull_tf), with
clean-fid's own feature extractors and resize pipeline, accumulating mean and
covariance in fp64 on the GPU (identical to np.cov's ddof=1; no 10 GB feature
dump). Only mu/sigma are written: KID uses the fixed train50k reference.
Each npz goes to clean-fid's stats folder (what compute_fid reads) AND to
--out-dir, because that folder lives in site-packages and dies with the pod.

  # in a fresh pod: install archived refs (WEIGHTS_INDEX 2-5.npz) and cached full refs
  python scripts/fid_ref_full.py --skip-build \
      --install /w/2.npz=in256_train50k_clean_custom_na.npz \
      --install /w/3.npz=in256_train50k_clean_custom_na_kid.npz \
      --install-from-dir $ZCA_RAE_DATA/fid_ref/trainfull
  # build full refs + data check (writes fid_ref/trainfull/*.npz, data_check.json)
  python scripts/fid_ref_full.py --sanity
"""
from __future__ import annotations

import argparse
import json
import os
import random
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from zca_rae.utils import DATA_ROOT

NAMES = {"clean": "in256_trainfull", "legacy_tensorflow": "in256_trainfull_tf"}
EXPECTED_TRAIN = 1_281_167


def stats_folder() -> Path:
    import cleanfid

    return Path(os.path.dirname(cleanfid.__file__)) / "stats"


def stats_filename(name: str, mode: str) -> str:
    return f"{name}_{mode}_custom_na.npz".lower()


def train_files(root: Path) -> list[str]:
    """Same image set and order as s01's all_train_paths()."""
    return sorted(str(p) for p in root.rglob("*.jpg") if p.is_file())


def ref50k_selection(files: list[str], seed: int = 0, n: int = 50_000) -> list[str]:
    """s01 save_ref_list(): random.Random(seed).sample(sorted paths, n)."""
    return random.Random(seed).sample(files, n)


class MomentAccumulator:
    def __init__(self, dim: int, device):
        self.n = 0
        self.s = torch.zeros(dim, dtype=torch.float64, device=device)
        self.ss = torch.zeros(dim, dim, dtype=torch.float64, device=device)

    def update(self, f: torch.Tensor) -> None:
        f = f.to(self.s.device, torch.float64)
        self.n += f.shape[0]
        self.s += f.sum(0)
        self.ss += f.T @ f

    def finalize(self) -> tuple[np.ndarray, np.ndarray]:
        mu = self.s / self.n
        sigma = (self.ss - self.n * torch.outer(mu, mu)) / (self.n - 1)
        return mu.cpu().numpy(), sigma.cpu().numpy()


@torch.no_grad()
def folder_moments(files: list[str], mode: str, device: str, batch_size: int, num_workers: int, desc: str):
    from cleanfid.features import build_feature_extractor
    from cleanfid.utils import ResizeDataset  # the dataset get_files_features wraps

    # clean-fid defaults to DataParallel over every visible GPU; stay on ours.
    model = build_feature_extractor(mode, torch.device(device), use_dataparallel=False)
    loader = torch.utils.data.DataLoader(ResizeDataset(files, mode=mode), batch_size=batch_size,
                                         shuffle=False, drop_last=False, num_workers=num_workers)
    acc = None
    for i, batch in enumerate(loader):
        feat = model(batch.to(device))
        acc = acc or MomentAccumulator(feat.shape[1], device)
        acc.update(feat)
        if i % 500 == 0:
            print(f"{desc}: {acc.n}/{len(files)}", flush=True)
    return acc.finalize()


def install(src: Path, name: str) -> Path:
    dst = stats_folder() / name
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src, dst)
    return dst


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--modes", nargs="+", default=["legacy_tensorflow", "clean"], choices=sorted(NAMES))
    p.add_argument("--out-dir", default=str(DATA_ROOT / "fid_ref" / "trainfull"))
    p.add_argument("--skip-build", action="store_true")
    p.add_argument("--install", action="append", default=[], help="SRC=CLEANFID_FILENAME (repeatable)")
    p.add_argument("--install-from-dir", default=None, help="copy every *_custom_na*.npz found here")
    p.add_argument("--sanity", action="store_true", help="FID of the new data vs archived train50k stats")
    p.add_argument("--sanity-ref", default=None, help="archived in256_train50k clean npz (default: installed)")
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--num-workers", type=int, default=16)
    p.add_argument("--device", default="cuda:0")
    a = p.parse_args()

    for spec in a.install:
        src, name = spec.split("=", 1)
        print("installed", install(Path(src), name))
    if a.install_from_dir:
        for f in sorted(Path(a.install_from_dir).glob("*_custom_na*.npz")):
            print("installed", install(f, f.name))

    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    root = DATA_ROOT / "imagenet256" / "train"
    files = None
    if not a.skip_build:
        files = train_files(root)
        if len(files) != EXPECTED_TRAIN:
            raise RuntimeError(f"expected {EXPECTED_TRAIN} train images under {root}, found {len(files)}")
        for mode in a.modes:
            fname = stats_filename(NAMES[mode], mode)
            if (stats_folder() / fname).exists():
                print(f"[skip] {fname} already installed")
                if not (out / fname).exists():
                    shutil.copyfile(stats_folder() / fname, out / fname)
                continue
            mu, sigma = folder_moments(files, mode, a.device, a.batch_size, a.num_workers, f"trainfull/{mode}")
            np.savez_compressed(out / fname, mu=mu, sigma=sigma)
            install(out / fname, fname)
            print("saved", out / fname, flush=True)

    if a.sanity:
        from cleanfid.fid import frechet_distance

        ref = Path(a.sanity_ref) if a.sanity_ref else stats_folder() / "in256_train50k_clean_custom_na.npz"
        arch = np.load(ref)
        files = files or train_files(root)
        report = {"archived_ref": str(ref), "n_train_files": len(files), "mode": "clean", "checks": {}}
        for label, sel in (("s01_ref50k_selection", ref50k_selection(files, 0)),
                           ("random_seed1", ref50k_selection(files, 1))):
            mu, sigma = folder_moments(sel, "clean", a.device, a.batch_size, a.num_workers, f"sanity/{label}")
            report["checks"][label] = float(frechet_distance(mu, sigma, arch["mu"], arch["sigma"]))
            print(label, report["checks"][label], flush=True)
        report["reading"] = ("s01_ref50k_selection reproduces the archived subset only if file names match the "
                             "old layout; then FID ~ 0 means identical content. random_seed1 is an independent "
                             "50k draw: its value is the sampling-noise scale of a correct re-creation.")
        (out / "data_check.json").write_text(json.dumps(report, indent=2))
        print("done ->", out / "data_check.json")


if __name__ == "__main__":
    main()
