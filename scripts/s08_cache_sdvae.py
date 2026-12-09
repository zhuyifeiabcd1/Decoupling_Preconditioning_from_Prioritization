#!/usr/bin/env python
"""Cache SDVAE latent tokens for the whole train split (R010 unblock).

The r010 arm was stopped by the online-encoder perf guard (3.69x > 1.5x):
SD-VAE encoding dominates step time. Unlike the 768-dim DINOv2 latents
(~500GB, infeasible), SDVAE tokens are (256, 16) fp16 = 8KB/image:
1,281,167 images x 2 orientations ~= 21GB. So we cache once and train from
the cache with no encoder in the loop.

Outputs under DATA_ROOT/sdvae_cache/:
    tokens.f16      memmap (N, 256, 16) fp16 — dataset order (ImageNet256 train)
    tokens_flip.f16 memmap (N, 256, 16) fp16 — horizontally flipped images
    labels.i64      memmap (N,) int64
    meta.json       {n, num_tokens, token_dim, dtype, done}

Resumable via meta.json checkpointing of the write cursor.
Usage:
    CUDA_VISIBLE_DEVICES=GPU-<uuid> python scripts/s08_cache_sdvae.py --device cuda:0
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from zca_rae.data import ImageNet256
from zca_rae.encoder import build_coder
from zca_rae.utils import DATA_ROOT, seed_everything

NUM_TOKENS, TOKEN_DIM = 256, 16


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--num-workers", type=int, default=8)
    args = parser.parse_args()

    seed_everything(0)
    out = DATA_ROOT / "sdvae_cache"
    out.mkdir(parents=True, exist_ok=True)
    meta_path = out / "meta.json"

    ds = ImageNet256("train", hflip=False)  # deterministic order = ds.samples
    n = len(ds)

    meta = {"n": n, "num_tokens": NUM_TOKENS, "token_dim": TOKEN_DIM,
            "dtype": "float16", "cursor": 0, "done": False}
    if meta_path.exists():
        meta = json.loads(meta_path.read_text())
        assert meta["n"] == n, "dataset size changed; delete the cache dir"
        if meta.get("done"):
            print(f"cache already complete under {out}")
            return

    mode = "r+" if (out / "tokens.f16").exists() else "w+"
    tok = np.memmap(out / "tokens.f16", dtype=np.float16, mode=mode,
                    shape=(n, NUM_TOKENS, TOKEN_DIM))
    tok_f = np.memmap(out / "tokens_flip.f16", dtype=np.float16, mode=mode,
                      shape=(n, NUM_TOKENS, TOKEN_DIM))
    lab = np.memmap(out / "labels.i64", dtype=np.int64, mode=mode, shape=(n,))

    coder = build_coder("sdvae", device=args.device)
    start = int(meta["cursor"])
    loader = DataLoader(
        torch.utils.data.Subset(ds, list(range(start, n))),
        batch_size=args.batch_size, shuffle=False, drop_last=False,
        num_workers=args.num_workers, pin_memory=True,
    )
    cursor = start
    with torch.no_grad():
        for imgs, labels in tqdm(loader, desc="cache sdvae", initial=start // args.batch_size,
                                 total=(n - start + args.batch_size - 1) // args.batch_size):
            imgs = imgs.to(args.device, non_blocking=True)
            b = imgs.shape[0]
            t = coder.encode(imgs)
            t_flip = coder.encode(torch.flip(imgs, dims=(3,)))
            tok[cursor:cursor + b] = t.cpu().half().numpy()
            tok_f[cursor:cursor + b] = t_flip.cpu().half().numpy()
            lab[cursor:cursor + b] = labels.numpy()
            cursor += b
            if cursor % (args.batch_size * 200) < args.batch_size:
                meta["cursor"] = cursor
                meta_path.write_text(json.dumps(meta))
    tok.flush(); tok_f.flush(); lab.flush()
    meta["cursor"] = cursor
    meta["done"] = cursor == n
    meta_path.write_text(json.dumps(meta))
    print(f"done: {cursor}/{n} cached under {out}")

    # sanity: re-encode a few images and compare
    idxs = [0, n // 2, n - 1]
    with torch.no_grad():
        for i in idxs:
            img, label = ds[i]
            t = coder.encode(img.unsqueeze(0).to(args.device))[0].cpu()
            cached = torch.from_numpy(np.array(tok[i])).float()
            rel = (t - cached).abs().mean() / t.abs().mean().clamp_min(1e-6)
            # threshold: mean-relative error; bf16-encode noise is ~0.7%
            assert rel < 0.02, (i, float(rel))
            assert int(lab[i]) == label
    print("sanity check passed (3 samples, mean-rel err < 2%)")


if __name__ == "__main__":
    main()
