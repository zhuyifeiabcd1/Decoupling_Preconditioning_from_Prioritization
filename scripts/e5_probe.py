#!/usr/bin/env python
"""Rebuttal E5: decoder-band probe of a latent pipeline BEFORE any diffusion
training, same protocol as paper Table 1 (scripts/s15_band_fine.py):

(A) linear probes on band coefficients of image-mean standardized tokens
    (per class: first 80 sorted train images fit, next 20 held out);
(B) band-masked reconstruction of 10 train images per class (the next 10)
    through the pipeline's frozen decoder: keep one band of the correlation
    eigenbasis (descending), zero the rest in standardized coordinates, decode;
    score rFID (clean-fid vs the fixed 50k train reference in256_train50k) and
    ResNet-50 (IMAGENET1K_V2) top-1;
(C) q panel: symmetric finite perturbations of y along random unit directions
    inside equal eigen-bins (12 for 768-d, 4 for SD-VAE's 16-d), amplitudes
    0.5 / 1.0, scored by pixel-MSE gain and LPIPS, Spearman vs mean lambda.

Bands: head/tail 25% and 50% of the spectrum plus full (16-d: groups of 4).
Kinds: dinov2 (control, reproduces Table 1), mae, siglip2 (stats from
scripts/e5_stats.py), sdvae (stats/moments_sdvae.pt).

  python scripts/e5_probe.py --kind mae   # -> DATA_ROOT/e5_probe/mae.json
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch
import torch.nn.functional as F

import e2_core as C
from zca_rae.utils import DATA_ROOT

N_FIT, N_EVAL, N_REC = 80, 20, 10
STATS = {"dinov2": ["stats/moments.pt"], "mae": ["stats_mae/moments.pt"],
         "siglip2": ["stats_siglip2/moments.pt"],
         "sdvae": ["stats/moments_sdvae.pt", "stats_sdvae/moments.pt"]}


def probe_bands(d: int) -> dict:
    q, h = d // 4, d // 2
    return {"head_25pct": (0, q), "tail_25pct": (d - q, d), "head_50pct": (0, h),
            "tail_50pct": (h, d), "full": (0, d)}


def band_mask(d: int, band: tuple[int, int], device) -> torch.Tensor:
    m = torch.zeros(d, device=device)
    m[band[0]:band[1]] = 1.0
    return m


def keep_band(y: torch.Tensor, u: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Keep only the masked eigen-coefficients of standardized tokens y."""
    return ((y @ u) * mask) @ u.T


def split_indices(samples) -> tuple[list[int], list[int], list[int]]:
    """s15 selection: per class the first N_FIT / next N_EVAL / next N_REC samples."""
    by_class: dict[int, list[int]] = {}
    for i, (_, lab) in enumerate(samples):
        lst = by_class.setdefault(int(lab), [])
        if len(lst) < N_FIT + N_EVAL + N_REC:
            lst.append(i)
    fit = [i for lst in by_class.values() for i in lst[:N_FIT]]
    ev = [i for lst in by_class.values() for i in lst[N_FIT:N_FIT + N_EVAL]]
    rec = [i for lst in by_class.values() for i in lst[N_FIT + N_EVAL:]]
    return fit, ev, rec


def suggest_sign(recon: dict) -> dict:
    """Head-dominant decoded value -> covariance weighting predicted to help.
    Rule (pre-declared): '+' if head-25% beats tail-25% by >= 10 top-1 points
    AND its rFID is at most half the tail's; '-' if the reverse holds; '?' else."""
    h, t = recon["head_25pct"], recon["tail_25pct"]
    d_top1 = h["resnet_top1"] - t["resnet_top1"]
    ratio = t["rfid_10k"] / max(h["rfid_10k"], 1e-9)
    if d_top1 >= 0.10 and ratio >= 2.0:
        sign = "+"
    elif d_top1 <= -0.10 and ratio <= 0.5:
        sign = "-"
    else:
        sign = "?"
    return {"head_minus_tail_top1": d_top1, "tail_over_head_rfid": ratio, "suggested_sign": sign,
            "rule": "+ if top1(head25)-top1(tail25) >= 0.10 and rFID(tail25)/rFID(head25) >= 2; "
                    "- if <= -0.10 and <= 0.5; else ?"}


def fit_probe(x_tr, y_tr, x_te, y_te, dev, epochs=25):
    head = torch.nn.Linear(x_tr.shape[1], 1000).to(dev)
    opt = torch.optim.AdamW(head.parameters(), lr=1e-2, weight_decay=1e-4)
    x_tr, y_tr = x_tr.to(dev), y_tr.to(dev)
    mu_, sd_ = x_tr.mean(0, keepdim=True), x_tr.std(0, keepdim=True).clamp_min(1e-6)
    x_tr = (x_tr - mu_) / sd_
    for _ in range(epochs):
        perm = torch.randperm(len(x_tr), device=dev)
        for s in range(0, len(perm), 4096):
            b = perm[s:s + 4096]
            loss = F.cross_entropy(head(x_tr[b]), y_tr[b])
            opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        pred = head(((x_te.to(dev) - mu_) / sd_)).argmax(1).cpu()
    return float((pred == y_te).float().mean())


def load_moments(kind: str, override: str | None) -> tuple[dict, str]:
    cands = [override] if override else STATS[kind]
    for rel in cands:
        p = Path(rel) if Path(rel).is_absolute() else DATA_ROOT / rel
        if p.exists():
            return torch.load(p, map_location="cpu", weights_only=True), str(p)
    raise FileNotFoundError(f"no moments for {kind}: tried {cands} (run scripts/e5_stats.py --kind {kind})")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--kind", choices=sorted(STATS), required=True)
    p.add_argument("--stats", default=None, help="moments.pt override (absolute or DATA_ROOT-relative)")
    p.add_argument("--sections", nargs="+", default=["probe", "recon", "q"])
    p.add_argument("--q-images", type=int, default=128)
    p.add_argument("--q-dirs", type=int, default=4)
    p.add_argument("--q-amps", type=float, nargs="+", default=[0.5, 1.0])
    p.add_argument("--q-seed", type=int, default=0)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--keep-png", action="store_true")
    p.add_argument("--out", default=None)
    a = p.parse_args()
    torch.manual_seed(0)
    dev = a.device
    import torchvision
    from torchvision.models import ResNet50_Weights

    from zca_rae.data import ImageNet256
    from zca_rae.decoder import load_rae_decoder
    from zca_rae.encoder import build_coder
    from zca_rae.fid import compute_fid

    out_path = Path(a.out) if a.out else DATA_ROOT / "e5_probe" / f"{a.kind}.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    results = json.loads(out_path.read_text()) if out_path.exists() else {}
    moments, stats_path = load_moments(a.kind, a.stats)
    mu, sd, lam, u = C.std_basis(moments)
    d = u.shape[0]
    bands = probe_bands(d)
    u_f, mu_f = u.float().to(dev), mu.float().to(dev).view(1, 1, -1)
    sd_f = sd.float().to(dev).view(1, 1, -1)
    results["meta"] = {"kind": a.kind, "stats": stats_path, "dim": d, "bands": bands,
                       "lam_desc_quantiles": {str(q): float(torch.quantile(lam, 1 - q)) for q in (0.01, 0.1, 0.5, 0.9, 0.99)}}

    coder = build_coder(a.kind, device=dev)
    decode = coder.decode if a.kind == "sdvae" else load_rae_decoder(a.kind, device=dev)
    tr = ImageNet256("train", hflip=False)
    fit_idx, ev_idx, rec_idx = split_indices(tr.samples)

    def encode(idxs):
        with torch.no_grad():
            return coder.encode(torch.stack([tr[i][0] for i in idxs]).to(dev))

    def save():
        out_path.write_text(json.dumps(results, indent=2))

    if "probe" in a.sections and "probe" not in results:
        feats = {}
        for name, idxs in (("fit", fit_idx), ("eval", ev_idx)):
            xs = []
            for s in range(0, len(idxs), a.batch_size * 4):
                y = (encode(idxs[s:s + a.batch_size * 4]) - mu_f) / sd_f
                xs.append(y.mean(dim=1).float().cpu())
            feats[name] = (torch.cat(xs), torch.tensor([tr.samples[i][1] for i in idxs]))
        u_cpu = u.float()
        results["probe"] = {}
        for name, (lo, hi) in bands.items():
            top1 = fit_probe(feats["fit"][0] @ u_cpu[:, lo:hi], feats["fit"][1],
                             feats["eval"][0] @ u_cpu[:, lo:hi], feats["eval"][1], dev)
            results["probe"][name] = {"dim": hi - lo, "top1": top1}
            print(f"[{a.kind}] probe {name}: top1={top1:.4f}", flush=True)
        save()

    if "recon" in a.sections:
        rn = torchvision.models.resnet50(weights=ResNet50_Weights.IMAGENET1K_V2).to(dev).eval()
        rn_mean = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1)
        rn_std = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)
        recon = results.setdefault("recon", {})
        for name, band in bands.items():
            if name in recon:
                continue
            png = DATA_ROOT / "e5_probe" / "png" / a.kind / name
            if png.exists():
                shutil.rmtree(png)
            png.mkdir(parents=True)
            mask = band_mask(d, band, dev)
            correct, saved = 0, 0
            with torch.no_grad():
                for s in range(0, len(rec_idx), a.batch_size):
                    bidx = rec_idx[s:s + a.batch_size]
                    y = (encode(bidx) - mu_f) / sd_f
                    x_rec = decode(mu_f + keep_band(y, u_f, mask) * sd_f).clamp(-1, 1)
                    labels = torch.tensor([tr.samples[i][1] for i in bidx], device=dev)
                    logits = rn(F.interpolate((x_rec + 1) / 2, size=224, mode="bilinear",
                                              antialias=True).sub_(rn_mean).div_(rn_std))
                    correct += int((logits.argmax(1) == labels).sum())
                    x8 = ((x_rec + 1) * 127.5).round().clamp(0, 255).byte().cpu()
                    for j in range(len(bidx)):
                        torchvision.io.write_png(x8[j], str(png / f"{saved:06d}.png"))
                        saved += 1
            rfid = compute_fid(str(png))
            recon[name] = {"dim": band[1] - band[0], "rfid_10k": float(rfid), "resnet_top1": correct / saved}
            if not a.keep_png:
                shutil.rmtree(png)
            print(f"[{a.kind}] recon {name}: rFID={rfid:.2f} top1={correct / saved:.4f}", flush=True)
            save()
        results["reading"] = suggest_sign(recon)
        save()

    if "q" in a.sections and "q_panel" not in results:
        lpips = C.LPIPSMetric(dev)
        n_bins = 12 if d == 768 else d // 4
        bins = C.equal_bins(d, n_bins)
        dirs = C.bin_directions(u, bins, a.q_dirs, seed=a.q_seed)
        by_class: dict[int, list[int]] = {}
        for i in rec_idx:
            by_class.setdefault(int(tr.samples[i][1]), []).append(i)
        pick = [lst[0] for _, lst in sorted(by_class.items())][:a.q_images]
        gain = torch.zeros(len(pick), len(dirs), len(a.q_amps))
        lp = torch.zeros_like(gain)
        with torch.no_grad():
            for s in range(0, len(pick), a.batch_size):
                z = encode(pick[s:s + a.batch_size])
                y = (z - mu_f) / sd_f
                ref = decode(z)
                for di, (_, uu) in enumerate(dirs):
                    uu = uu.to(dev).view(1, 1, -1)
                    for ai, amp in enumerate(a.q_amps):
                        ip = decode(mu_f + (y + amp * uu) * sd_f)
                        im = decode(mu_f + (y - amp * uu) * sd_f)
                        gain[s:s + len(z), di, ai] = (C.pixel_mse(ip, im) / (2 * amp) ** 2).cpu()
                        lp[s:s + len(z), di, ai] = (0.5 * (lpips(ip, ref) + lpips(im, ref))).cpu()
        lam_bin = [float(lam[lo:hi].mean()) for lo, hi in bins]
        dir_bin = torch.tensor([j for j, _ in dirs])
        q = {"bins": bins, "lam_bin": lam_bin, "n_images": len(pick), "amps": {}}
        for ai, amp in enumerate(a.q_amps):
            g = [float(gain[:, dir_bin == j, ai].mean()) for j in range(len(bins))]
            l_ = [float(lp[:, dir_bin == j, ai].mean()) for j in range(len(bins))]
            q["amps"][str(amp)] = {"mse_gain": g, "lpips": l_,
                                   "spearman_mse_gain_vs_lam": C.spearman(g, lam_bin),
                                   "spearman_lpips_vs_lam": C.spearman(l_, lam_bin)}
        results["q_panel"] = q
        save()
    print("done ->", out_path)


if __name__ == "__main__":
    main()
