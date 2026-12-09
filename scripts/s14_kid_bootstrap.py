#!/usr/bin/env python
"""KID + bootstrap confidence intervals on the existing 50k sample directories
(reviewer request: FID-10k is noisy, headline numbers need uncertainty and a
second metric that is unbiased at finite sample size).

KID (unbiased MMD^2 with polynomial kernel) is estimated by clean-fid over the
same full-training-set reference. Bootstrap CIs for FID are computed by
resampling the 50k Inception activations with replacement.

Output: refine-logs/analysis/kid_bootstrap.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from zca_rae.utils import DATA_ROOT

OUT = DATA_ROOT / "analysis" / "kid_bootstrap.json"
REF = "in256_trainfull"          # custom stats built by s12 (clean mode)
N_BOOT = 200

JOBS = {
    "c2_400k/cfg_1":   DATA_ROOT / "runs/c2_fixg1_conv/samples50k/c2_400k_cfg_1",
    "c1_400k/cfg_1":   DATA_ROOT / "runs/c1_diag_conv/samples50k/c1_400k_cfg_1",
    "c2_400k/cfg_1.5": DATA_ROOT / "runs/c2_fixg1_conv/samples50k/c2_400k_cfg_1.5",
    "c1_400k/cfg_1.5": DATA_ROOT / "runs/c1_diag_conv/samples50k/c1_400k_cfg_1.5",
    "c2_best/cfg_2":   DATA_ROOT / "runs/c2_fixg1_conv/samples50k/c2best50k_cfg_2",
}


def frechet(mu1, s1, mu2, s2) -> float:
    from scipy import linalg
    diff = mu1 - mu2
    covmean, _ = linalg.sqrtm(s1.dot(s2), disp=False)
    if np.iscomplexobj(covmean):
        covmean = covmean.real
    return float(diff.dot(diff) + np.trace(s1) + np.trace(s2) - 2 * np.trace(covmean))


def ref_sqrt_matrix(s_ref):
    """S_ref^{1/2} via symmetric eigendecomposition (computed once)."""
    w, v = np.linalg.eigh(s_ref)
    return (v * np.sqrt(np.clip(w, 0, None))) @ v.T


def frechet_fast(mu1, s1, mu2, s2, s2_sqrt) -> float:
    """Same Frechet distance, but Tr((S1 S2)^{1/2}) = sum_i sqrt(eig_i(S2^{1/2} S1 S2^{1/2}))
    so each call is one eigvalsh instead of a dense sqrtm (~20x faster)."""
    diff = mu1 - mu2
    m = s2_sqrt @ s1 @ s2_sqrt
    m = 0.5 * (m + m.T)
    tr_cross = float(np.sqrt(np.clip(np.linalg.eigvalsh(m), 0, None)).sum())
    return float(diff.dot(diff) + np.trace(s1) + np.trace(s2) - 2 * tr_cross)


def main() -> None:
    from cleanfid import fid
    from cleanfid.features import build_feature_extractor
    from cleanfid.fid import get_folder_features

    results = json.loads(OUT.read_text()) if OUT.exists() else {}
    feat_model = build_feature_extractor("clean", device="cuda")

    # reference statistics + reference features (for KID)
    ref_mu, ref_sigma = fid.get_reference_statistics(REF, 256, mode="clean",
                                                     seed=0, split="custom")
    print("precomputing reference sqrt (once) ...", flush=True)
    ref_sqrt = ref_sqrt_matrix(ref_sigma)
    ref_feats = None

    for key, path in JOBS.items():
        if key in results:
            print(f"skip {key}: FID={results[key]['fid']:.3f}")
            continue
        if not path.exists():
            print(f"MISSING {path}")
            continue
        print(f"features for {key} ...", flush=True)
        f = get_folder_features(str(path), feat_model, num_workers=8,
                                batch_size=128, device="cuda", mode="clean",
                                description=key, verbose=False)
        mu, sigma = np.mean(f, axis=0), np.cov(f, rowvar=False)
        point = frechet_fast(mu, sigma, ref_mu, ref_sigma, ref_sqrt)

        # bootstrap over generated samples (reference held fixed)
        rng = np.random.default_rng(0)
        boots = []
        n = f.shape[0]
        for _ in range(N_BOOT):
            idx = rng.integers(0, n, n)
            fb = f[idx]
            boots.append(frechet_fast(np.mean(fb, axis=0), np.cov(fb, rowvar=False),
                                      ref_mu, ref_sigma, ref_sqrt))
        lo, hi = np.percentile(boots, [2.5, 97.5])

        # KID against a matched-size reference feature sample
        if ref_feats is None:
            cache = OUT.parent / "ref_feats_50k.npy"
            if cache.exists():
                ref_feats = np.load(cache)
                print(f"reference features loaded from cache {ref_feats.shape}", flush=True)
            else:
                flat = DATA_ROOT / "fid_ref" / "trainfull_flat"
                print("reference features for KID (50k random subsample) ...", flush=True)
                # subsample BEFORE extraction (num+shuffle), not after
                ref_feats = get_folder_features(str(flat), feat_model, num_workers=8,
                                                num=50000, shuffle=True, seed=0,
                                                batch_size=128, device="cuda",
                                                mode="clean", verbose=False)
                np.save(cache, ref_feats)
                print(f"reference features cached {ref_feats.shape}", flush=True)
        kid = float(fid.kernel_distance(ref_feats, f))

        results[key] = {"fid": point, "fid_ci95": [float(lo), float(hi)],
                        "fid_boot_std": float(np.std(boots)),
                        "kid": kid, "n_gen": int(n), "n_boot": N_BOOT}
        OUT.write_text(json.dumps(results, indent=2))
        print(f"{key}: FID={point:.3f} [{lo:.3f},{hi:.3f}] KID={kid*1000:.3f}e-3",
              flush=True)
    print("done ->", OUT)


if __name__ == "__main__":
    main()
