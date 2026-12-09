#!/usr/bin/env python
"""Rebuttal E2 evaluation entry for E3 branches: decoded image error of the
one-step clean estimate D(y - t e) vs D(y) on 500 held-out validation images
(second image of the first 500 classes in the E2 manifest, disjoint from the
128 q-panel images), same fixed noise for every checkpoint, so checkpoints
are paired image by image (e.g. an E3 branch at step 0 and step 1000).

Per checkpoint: per-image LPIPS(VGG) / MSE per t and the unweighted per-band
residual energy; summary with per-image bootstrap; --pair A:B adds paired
(A - B) differences.

  python scripts/e2_decoded_eval.py --ckpt step0=/runs/e3/.../step_000000.pt \
      --ckpt step1000=/runs/e3/.../step_001000.pt --weights online \
      --pair step1000:step0 --out .../e3_decoded_<arm>.json
(--config is optional when the checkpoint carries its own config.)
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch

import e2_core as C
from zca_rae.utils import DATA_ROOT, load_config


@torch.no_grad()
def evaluate(model, pre, z_all, labels, idxs, u, bands, ts, noise_seed, decoder, lpips, bs, dev) -> dict:
    n = len(idxs)
    lp, ms = torch.zeros(n, len(ts)), torch.zeros(n, len(ts))
    be = {b: torch.zeros(n, len(ts)) for b in bands}
    for s in range(0, n, bs):
        sl = slice(s, min(s + bs, n))
        z = z_all[sl].to(dev)
        y = pre(z)
        ref = decoder(z)
        lab = labels[sl].to(dev)
        for ti, t in enumerate(ts):
            eps = C.noise_for(y.shape[1:], noise_seed, idxs[sl], ti).to(dev)
            x_t = (1.0 - t) * y + t * eps
            e = model(x_t, torch.full((y.shape[0],), t, device=dev), lab) - (eps - y)
            img = decoder(pre.inverse(y - t * e))
            lp[sl, ti] = lpips(img, ref).cpu()
            ms[sl, ti] = C.pixel_mse(img, ref).cpu()
            for b, v in C.band_totals(C.mode_energy(e, u), bands).items():
                be[b][sl, ti] = v.cpu()
    return {"lpips": lp, "mse": ms, "band_energy": be}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", action="append", required=True, help="LABEL=PATH (repeatable)")
    p.add_argument("--config", default=None)
    p.add_argument("--weights", choices=["online", "ema"], default="online")
    p.add_argument("--pair", action="append", default=[], help="A:B -> paired A - B")
    p.add_argument("--n-images", type=int, default=500)
    p.add_argument("--manifest-seed", type=int, default=20261025)
    p.add_argument("--noise-seed", type=int, default=1234)
    p.add_argument("--t", type=float, nargs="+", default=[0.1, 0.3, 0.5, 0.7, 0.9])
    p.add_argument("--bootstrap", type=int, default=2000)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--attention-backend", default="efficient")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = True
    from zca_rae.data import ImageNet256
    from zca_rae.decoder import load_decoder
    from zca_rae.encoder import build_coder
    from PIL import Image
    from torchvision.transforms import functional as TF

    dev = a.device
    ds = ImageNet256("val", hflip=False)
    manifest = C.class_balanced_manifest(ds.samples, 2, a.manifest_seed)
    idxs = manifest[1::2][:a.n_images]
    coder = build_coder("dinov2", device=dev)
    zs = []
    for s in range(0, len(idxs), 64):
        imgs = []
        for i in idxs[s:s + 64]:
            with Image.open(ds.samples[i][0]) as im:
                imgs.append(TF.to_tensor(im.convert("RGB")).mul_(2.0).sub_(1.0))
        zs.append(coder.encode(torch.stack(imgs).to(dev)).cpu())
    z_all = torch.cat(zs)
    labels = torch.tensor([ds.samples[i][1] for i in idxs])
    del coder
    moments = torch.load(DATA_ROOT / "stats" / "moments.pt", map_location="cpu", weights_only=True)
    _, _, lam, u = C.std_basis(moments)
    u = u.float().to(dev)
    decoder = load_decoder(device=dev)
    lpips = C.LPIPSMetric(dev)
    cfg0 = load_config(a.config) if a.config else None
    recs, steps = {}, {}
    for spec in a.ckpt:
        label, path = spec.split("=", 1)
        model, cfg, step = C.load_dit(cfg0, path, dev, a.attention_backend, a.weights)
        pre = C.load_whitener(cfg, DATA_ROOT, dev)
        recs[label] = evaluate(model, pre, z_all, labels, idxs, u, C.BANDS_768, a.t, a.noise_seed,
                               decoder, lpips, a.batch_size, dev)
        steps[label] = step
        del model
    idx = C.bootstrap_index(len(idxs), a.bootstrap, 0)
    S = C.summarize
    out = {"n_images": len(idxs), "t": a.t, "weights": a.weights, "noise_seed": a.noise_seed,
           "images": "E2 manifest[1::2][:n] (val, seed %d)" % a.manifest_seed, "ckpts": {}, "pairs": {}}
    for label, r in recs.items():
        out["ckpts"][label] = {
            "step": steps[label],
            "lpips_all_t": S(r["lpips"].double().mean(1).numpy(), idx),
            "mse_all_t": S(r["mse"].double().mean(1).numpy(), idx),
            "lpips": {str(t): S(r["lpips"][:, ti], idx) for ti, t in enumerate(a.t)},
            "band_energy_per_dim_all_t": {b: S(r["band_energy"][b].double().mean(1).numpy() / (hi - lo), idx)
                                          for b, (lo, hi) in C.BANDS_768.items()}}
    for spec in a.pair:
        x, y = spec.split(":")
        rx, ry = recs[x], recs[y]
        out["pairs"][f"{x}_minus_{y}"] = {
            "lpips_all_t": S((rx["lpips"] - ry["lpips"]).double().mean(1).numpy(), idx),
            "mse_all_t": S((rx["mse"] - ry["mse"]).double().mean(1).numpy(), idx),
            "band_energy_per_dim_all_t": {
                b: S((rx["band_energy"][b] - ry["band_energy"][b]).double().mean(1).numpy() / (hi - lo), idx)
                for b, (lo, hi) in C.BANDS_768.items()}}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=1))
    torch.save({k: v for k, v in recs.items()}, Path(a.out).with_suffix(".records.pt"))
    print("done ->", a.out)


if __name__ == "__main__":
    main()
