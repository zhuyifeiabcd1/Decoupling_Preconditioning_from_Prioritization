#!/usr/bin/env python
"""Rebuttal E2: image-space consequences of the ACTUAL flow residuals.

For each model (EMA weights) and validation image, at fixed t with fixed noise:
  - per-mode residual energy of e = v_hat - v* (standardized coords, Sigma_y
    eigenbasis, descending), cond and unconditional (null label), plus the
    guidance direction v_cond - v_uncond;
  - decoded one-step estimate D(y - t e) against D(y): paired LPIPS(VGG), MSE;
  - band repair: remove rho of the residual inside band H/M/T, re-decode;
  - equal-energy injection: add to the clean y a Gaussian error confined to one
    band with energy factor x ||t e||^2, decode (same energy for every band).
Model-independent q panel: symmetric finite perturbations of y along random
unit directions inside each of 12 eigen-bins at amplitudes 0.5 / 1.0.
Summary: per-image bootstrap (all t / interventions resampled together),
paired contrasts H-T and between models.

Usage (pod):
  ZCA_RAE_DATA=... python scripts/e2_residual_damage.py \
    --model c1=configs/c1_diag_conv.yaml:/path/132.pt \
    --model c2=configs/c2_fixg1_conv.yaml:/path/133.pt --out-dir .../e2
  robustness re-test: add --tag robust --subset-stride 4 --noise-seed 5678 --skip-q
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import torch

import e2_core as C
from zca_rae.utils import DATA_ROOT, NULL_CLASS_ID, load_config

T_DEFAULT = [0.1, 0.3, 0.5, 0.7, 0.9]


def parse_models(specs: list[str]) -> list[tuple[str, str, str]]:
    out = []
    for s in specs:
        tag, rest = s.split("=", 1)
        cfg, ckpt = rest.split(":", 1)
        out.append((tag, cfg, ckpt))
    return out


class Context:
    def __init__(self, args):
        from zca_rae.data import ImageNet256
        from zca_rae.decoder import load_decoder
        from zca_rae.encoder import build_coder

        self.args = args
        self.dev = args.device
        ds = ImageNet256("val", hflip=False)
        manifest = C.class_balanced_manifest(ds.samples, args.per_class, args.manifest_seed)
        self.manifest_full = manifest
        self.manifest = manifest[::args.subset_stride]
        self.ds = ds
        moments = torch.load(DATA_ROOT / "stats" / "moments.pt", map_location="cpu", weights_only=True)
        _, _, lam, u = C.std_basis(moments)
        self.lam = lam
        self.u = u.float().to(self.dev)
        self.bands = C.BANDS_768
        self.u_band = {k: self.u[:, a:b].contiguous() for k, (a, b) in self.bands.items()}
        self.coder = build_coder("dinov2", device=self.dev)
        self.decoder = load_decoder(device=self.dev)
        self.lpips = C.LPIPSMetric(self.dev)
        self.z = self.encode([ds.samples[i] for i in self.manifest])

    @torch.no_grad()
    def encode(self, items) -> torch.Tensor:
        from PIL import Image
        from torchvision.transforms import functional as TF

        out = []
        bs = self.args.batch_size * 4
        for s in range(0, len(items), bs):
            imgs = []
            for path, _ in items[s:s + bs]:
                with Image.open(path) as im:
                    imgs.append(TF.to_tensor(im.convert("RGB")).mul_(2.0).sub_(1.0))
            out.append(self.coder.encode(torch.stack(imgs).to(self.dev)).cpu())
        return torch.cat(out)

    def labels(self, sl) -> torch.Tensor:
        return torch.tensor([self.ds.samples[i][1] for i in self.manifest[sl]], device=self.dev)


@torch.no_grad()
def run_model(ctx: Context, tag: str, cfg_path: str, ckpt: str) -> dict:
    a = ctx.args
    model, cfg, step = C.load_dit(load_config(cfg_path), ckpt, ctx.dev, a.attention_backend, "ema")
    pre = C.load_whitener(cfg, DATA_ROOT, ctx.dev)
    n, nt = len(ctx.manifest), len(a.t)
    nb, d = len(ctx.bands), ctx.u.shape[0]
    rec = {
        "mode_e_cond": torch.zeros(n, nt, d), "mode_e_uncond": torch.zeros(n, nt, d),
        "mode_e_guid": torch.zeros(n, nt, d),
        "base_lpips": torch.zeros(n, nt), "base_mse": torch.zeros(n, nt),
        "uncond_lpips": torch.zeros(n, nt),
        "repair_lpips": torch.zeros(n, nt, nb, len(a.rho)), "repair_mse": torch.zeros(n, nt, nb, len(a.rho)),
        "inject_lpips": torch.zeros(n, nt, nb, len(a.factors)), "inject_mse": torch.zeros(n, nt, nb, len(a.factors)),
        "err_energy": torch.zeros(n, nt),
    }
    band_names = list(ctx.bands)
    t0 = time.time()
    for s in range(0, n, a.batch_size):
        sl = slice(s, min(s + a.batch_size, n))
        idx = ctx.manifest[sl]
        z = ctx.z[sl].to(ctx.dev)
        y = pre(z)
        lab = ctx.labels(sl)
        ref = ctx.decoder(z)                        # decoded clean latent D(y)
        for ti, t in enumerate(a.t):
            eps = C.noise_for(y.shape[1:], a.noise_seed, idx, ti).to(ctx.dev)
            x_t = (1.0 - t) * y + t * eps
            tv = torch.full((y.shape[0],), t, device=ctx.dev)
            v_c = model(x_t, tv, lab)
            e = v_c - (eps - y)
            rec["mode_e_cond"][sl, ti] = C.mode_energy(e, ctx.u).cpu()
            dec = lambda yy: ctx.decoder(pre.inverse(yy))
            y0 = y - t * e
            img = dec(y0)
            rec["base_lpips"][sl, ti] = ctx.lpips(img, ref).cpu()
            rec["base_mse"][sl, ti] = C.pixel_mse(img, ref).cpu()
            for bi, bn in enumerate(band_names):
                pe = C.project_band(e, ctx.u_band[bn])
                for ri, rho in enumerate(a.rho):
                    im_r = dec(y0 + rho * t * pe)
                    rec["repair_lpips"][sl, ti, bi, ri] = ctx.lpips(im_r, ref).cpu()
                    rec["repair_mse"][sl, ti, bi, ri] = C.pixel_mse(im_r, ref).cpu()
            e_ref = C.per_image_energy(t * e)
            rec["err_energy"][sl, ti] = e_ref.cpu()
            for bi, bn in enumerate(band_names):
                gens = C.generators_for(a.noise_seed + 1, idx, ti, bi)
                delta0 = C.band_gaussian(y.shape, ctx.u_band[bn], gens)
                for fi, f in enumerate(a.factors):
                    im_i = dec(y + C.scale_to_energy(delta0, f * e_ref))
                    rec["inject_lpips"][sl, ti, bi, fi] = ctx.lpips(im_i, ref).cpu()
                    rec["inject_mse"][sl, ti, bi, fi] = C.pixel_mse(im_i, ref).cpu()
            if not a.no_uncond:
                v_u = model(x_t, tv, torch.full_like(lab, NULL_CLASS_ID))
                e_u = v_u - (eps - y)
                rec["mode_e_uncond"][sl, ti] = C.mode_energy(e_u, ctx.u).cpu()
                rec["mode_e_guid"][sl, ti] = C.mode_energy(v_c - v_u, ctx.u).cpu()
                rec["uncond_lpips"][sl, ti] = ctx.lpips(dec(y - t * e_u), ref).cpu()
        print(f"[{tag}] {sl.stop}/{n} images  {time.time() - t0:.0f}s", flush=True)
    del model
    torch.cuda.empty_cache() if torch.cuda.is_available() else None
    rec["meta"] = {"tag": tag, "config": cfg_path, "ckpt": str(ckpt), "step": step,
                   "t": list(a.t), "bands": ctx.bands, "rho": list(a.rho), "factors": list(a.factors),
                   "noise_seed": a.noise_seed, "manifest": ctx.manifest}
    return rec


@torch.no_grad()
def run_q_panel(ctx: Context) -> dict:
    a = ctx.args
    pick = ctx.manifest_full[::a.per_class][:a.q_images]      # first image of the first q_images classes
    z_all = ctx.encode([ctx.ds.samples[i] for i in pick])
    moments = torch.load(DATA_ROOT / "stats" / "moments.pt", map_location="cpu", weights_only=True)
    mu, sd, _, _ = C.std_basis(moments)
    mu = mu.float().to(ctx.dev).view(1, 1, -1)
    sd = sd.float().to(ctx.dev).view(1, 1, -1)
    bins = C.equal_bins(ctx.u.shape[0], a.q_bins)
    dirs = C.bin_directions(ctx.u, bins, a.q_dirs, seed=a.q_seed)
    nq = len(pick)
    gain = torch.zeros(nq, len(dirs), len(a.q_amps))
    lp = torch.zeros(nq, len(dirs), len(a.q_amps))
    bs = a.batch_size
    for s in range(0, nq, bs):
        z = z_all[s:s + bs].to(ctx.dev)
        y = (z - mu) / sd
        ref = ctx.decoder(z)
        for di, (_, u) in enumerate(dirs):
            u = u.to(ctx.dev).view(1, 1, -1)
            for ai, amp in enumerate(a.q_amps):
                ip = ctx.decoder(mu + (y + amp * u) * sd)
                im = ctx.decoder(mu + (y - amp * u) * sd)
                gain[s:s + bs, di, ai] = (C.pixel_mse(ip, im) / (2 * amp) ** 2).cpu()
                lp[s:s + bs, di, ai] = (0.5 * (ctx.lpips(ip, ref) + ctx.lpips(im, ref))).cpu()
    return {"mse_gain": gain, "lpips": lp, "dir_bin": torch.tensor([j for j, _ in dirs]),
            "meta": {"bins": bins, "amps": list(a.q_amps), "per_bin": a.q_dirs, "seed": a.q_seed,
                     "images": pick, "lam_desc": ctx.lam.tolist()}}


# ---------------------------------------------------------------- summaries
def _all_t(x: torch.Tensor) -> np.ndarray:
    return x.double().mean(dim=1).numpy()


def summarize_model(rec: dict, lam: torch.Tensor, idx: np.ndarray) -> dict:
    meta = rec["meta"]
    bands, ts = meta["bands"], meta["t"]
    S = C.summarize
    out = {"step": meta["step"], "base": {}, "residual_energy": {}, "repair": {}, "inject": {},
           "uncond": {}, "contrasts": {}}
    for ti, t in enumerate(ts):
        out["base"][str(t)] = {"lpips": S(rec["base_lpips"][:, ti], idx), "mse": S(rec["base_mse"][:, ti], idx)}
    out["base"]["all_t"] = {"lpips": S(_all_t(rec["base_lpips"]), idx), "mse": S(_all_t(rec["base_mse"]), idx)}

    tot = C.band_totals(rec["mode_e_cond"], bands)                      # {band: (N, T)}
    for key in [str(t) for t in ts] + ["all_t"]:
        out["residual_energy"][key] = {}
    for bn, (a, b) in bands.items():
        for ti, t in enumerate(ts):
            out["residual_energy"][str(t)][bn] = {
                "total": S(tot[bn][:, ti], idx), "per_dim": S(tot[bn][:, ti] / (b - a), idx)}
        out["residual_energy"]["all_t"][bn] = {
            "total": S(_all_t(tot[bn]), idx), "per_dim": S(_all_t(tot[bn]) / (b - a), idx)}
    bins12 = C.equal_bins(rec["mode_e_cond"].shape[-1], 12)
    per_bin = [float(rec["mode_e_cond"][..., a:b].mean()) for a, b in bins12]
    lam_bin = [float(lam[a:b].mean()) for a, b in bins12]
    out["residual_energy"]["bins12"] = {"per_dim": per_bin, "lam": lam_bin,
                                        "spearman_vs_lam": C.spearman(per_bin, lam_bin)}

    names = list(bands)
    for ri, rho in enumerate(meta["rho"]):
        blk = {}
        for bi, bn in enumerate(names):
            d_lp = rec["base_lpips"] - rec["repair_lpips"][:, :, bi, ri]
            d_ms = rec["base_mse"] - rec["repair_mse"][:, :, bi, ri]
            blk[bn] = {str(t): {"d_lpips": S(d_lp[:, ti], idx), "d_mse": S(d_ms[:, ti], idx)}
                       for ti, t in enumerate(ts)}
            blk[bn]["all_t"] = {"d_lpips": S(_all_t(d_lp), idx), "d_mse": S(_all_t(d_ms), idx)}
        hi, ti_ = names.index("H"), names.index("T")
        diff = rec["repair_lpips"][:, :, ti_, ri] - rec["repair_lpips"][:, :, hi, ri]
        blk["H_minus_T_d_lpips_all_t"] = S(_all_t(diff), idx)
        out["repair"][str(rho)] = blk
    for fi, f in enumerate(meta["factors"]):
        blk = {}
        for bi, bn in enumerate(names):
            blk[bn] = {str(t): {"lpips": S(rec["inject_lpips"][:, ti, bi, fi], idx),
                                "mse": S(rec["inject_mse"][:, ti, bi, fi], idx)} for ti, t in enumerate(ts)}
            blk[bn]["all_t"] = {"lpips": S(_all_t(rec["inject_lpips"][:, :, bi, fi]), idx),
                                "mse": S(_all_t(rec["inject_mse"][:, :, bi, fi]), idx)}
        hi, ti_ = names.index("H"), names.index("T")
        diff = rec["inject_lpips"][:, :, hi, fi] - rec["inject_lpips"][:, :, ti_, fi]
        blk["H_minus_T_lpips_all_t"] = S(_all_t(diff), idx)
        out["inject"][str(f)] = blk
    if float(rec["mode_e_uncond"].abs().sum()) > 0:
        tc = C.band_totals(rec["mode_e_cond"], bands)
        tu = C.band_totals(rec["mode_e_uncond"], bands)
        tg = C.band_totals(rec["mode_e_guid"], bands)
        g_all = rec["mode_e_guid"].sum(dim=-1).clamp_min(1e-20)
        for ti, t in enumerate(ts):
            out["uncond"][str(t)] = {bn: {"cond_per_dim": S(tc[bn][:, ti] / (b - a), idx),
                                          "uncond_per_dim": S(tu[bn][:, ti] / (b - a), idx),
                                          "guidance_per_dim": S(tg[bn][:, ti] / (b - a), idx),
                                          "guidance_share": S(tg[bn][:, ti] / g_all[:, ti], idx)}
                                     for bn, (a, b) in bands.items()}
            out["uncond"][str(t)]["x0_lpips_cond"] = S(rec["base_lpips"][:, ti], idx)
            out["uncond"][str(t)]["x0_lpips_uncond"] = S(rec["uncond_lpips"][:, ti], idx)
    return out


def summarize_pair(ra: dict, rb: dict, idx: np.ndarray) -> dict:
    """Paired (b - a) differences; requires identical manifest and noise."""
    assert ra["meta"]["manifest"] == rb["meta"]["manifest"] and ra["meta"]["noise_seed"] == rb["meta"]["noise_seed"]
    bands, names = ra["meta"]["bands"], list(ra["meta"]["bands"])
    S = C.summarize
    out = {"base_lpips_all_t": S(_all_t(rb["base_lpips"] - ra["base_lpips"]), idx),
           "base_lpips": {str(t): S(rb["base_lpips"][:, ti] - ra["base_lpips"][:, ti], idx)
                          for ti, t in enumerate(ra["meta"]["t"])}, "residual_per_dim_all_t": {}}
    ta, tb = C.band_totals(ra["mode_e_cond"], bands), C.band_totals(rb["mode_e_cond"], bands)
    for bn, (a, b) in bands.items():
        out["residual_per_dim_all_t"][bn] = S(_all_t(tb[bn] - ta[bn]) / (b - a), idx)
    if 1.0 in ra["meta"]["rho"]:
        ri = ra["meta"]["rho"].index(1.0)
        out["repair_rho1_d_lpips_all_t"] = {
            bn: S(_all_t((rb["base_lpips"] - rb["repair_lpips"][:, :, bi, ri])
                         - (ra["base_lpips"] - ra["repair_lpips"][:, :, bi, ri])), idx)
            for bi, bn in enumerate(names)}
    return out


def summarize_q(q: dict, idx_q: np.ndarray) -> dict:
    meta = q["meta"]
    lam = torch.tensor(meta["lam_desc"])
    lam_bin = [float(lam[a:b].mean()) for a, b in meta["bins"]]
    out = {"lam_bin": lam_bin, "bins": meta["bins"], "amps": {}}
    for ai, amp in enumerate(meta["amps"]):
        blk = {"mse_gain": [], "lpips": []}
        for j in range(len(meta["bins"])):
            m = q["dir_bin"] == j
            blk["mse_gain"].append(C.summarize(q["mse_gain"][:, m, ai].double().mean(dim=1).numpy(), idx_q))
            blk["lpips"].append(C.summarize(q["lpips"][:, m, ai].double().mean(dim=1).numpy(), idx_q))
        for key in ("mse_gain", "lpips"):
            blk[f"spearman_{key}_vs_lam"] = C.spearman([x["mean"] for x in blk[key]], lam_bin)
        out["amps"][str(amp)] = blk
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", action="append", default=[], help="TAG=CONFIG:CKPT (repeatable)")
    p.add_argument("--out-dir", default=str(DATA_ROOT / "e2"))
    p.add_argument("--tag", default="main")
    p.add_argument("--per-class", type=int, default=2)
    p.add_argument("--manifest-seed", type=int, default=20261025)
    p.add_argument("--subset-stride", type=int, default=1)
    p.add_argument("--noise-seed", type=int, default=1234)
    p.add_argument("--t", type=float, nargs="+", default=T_DEFAULT)
    p.add_argument("--rho", type=float, nargs="+", default=[0.5, 1.0])
    p.add_argument("--factors", type=float, nargs="+", default=[0.5, 1.0, 2.0])
    p.add_argument("--no-uncond", action="store_true")
    p.add_argument("--skip-q", action="store_true")
    p.add_argument("--q-images", type=int, default=128)
    p.add_argument("--q-bins", type=int, default=12)
    p.add_argument("--q-dirs", type=int, default=4)
    p.add_argument("--q-amps", type=float, nargs="+", default=[0.5, 1.0])
    p.add_argument("--q-seed", type=int, default=0)
    p.add_argument("--bootstrap", type=int, default=2000)
    p.add_argument("--boot-seed", type=int, default=0)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--attention-backend", default="efficient")
    args = p.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    ctx = Context(args)
    (out / f"manifest_{args.tag}.json").write_text(json.dumps(
        {"seed": args.manifest_seed, "per_class": args.per_class, "stride": args.subset_stride,
         "items": [[str(ctx.ds.samples[i][0].relative_to(DATA_ROOT)), int(ctx.ds.samples[i][1])]
                   for i in ctx.manifest]}))
    records = {}
    for tag, cfg, ckpt in parse_models(args.model):
        f = out / f"records_{args.tag}_{tag}.pt"
        if f.exists():
            records[tag] = torch.load(f, map_location="cpu", weights_only=False)
            print(f"[skip] {f}", flush=True)
            continue
        records[tag] = run_model(ctx, tag, cfg, ckpt)
        torch.save(records[tag], f.with_name(f.name + ".partial"))
        f.with_name(f.name + ".partial").replace(f)
    idx = C.bootstrap_index(len(ctx.manifest), args.bootstrap, args.boot_seed)
    summary = {"tag": args.tag, "n_images": len(ctx.manifest), "t": args.t, "bands": C.BANDS_768,
               "lam_desc": ctx.lam.tolist(), "bootstrap": {"reps": args.bootstrap, "seed": args.boot_seed,
                                                           "unit": "image"},
               "models": {k: summarize_model(r, ctx.lam, idx) for k, r in records.items()}, "pairs": {}}
    tags = list(records)
    for i in range(len(tags)):
        for j in range(i + 1, len(tags)):
            summary["pairs"][f"{tags[j]}_minus_{tags[i]}"] = summarize_pair(records[tags[i]], records[tags[j]], idx)
    if not args.skip_q:
        fq = out / f"records_{args.tag}_qpanel.pt"
        q = torch.load(fq, map_location="cpu", weights_only=False) if fq.exists() else run_q_panel(ctx)
        torch.save(q, fq)
        summary["q_panel"] = summarize_q(q, C.bootstrap_index(q["mse_gain"].shape[0], args.bootstrap, args.boot_seed))
    (out / f"summary_{args.tag}.json").write_text(json.dumps(summary, indent=1))
    print("done ->", out / f"summary_{args.tag}.json")


if __name__ == "__main__":
    main()
