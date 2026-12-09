#!/usr/bin/env python
"""U-phase 0: decoder geometry across perturbation scales (both pipelines).

Three measurements on the frozen decoders, all in STANDARDIZED (diag) training
coordinates, directions = eigenvectors of the channel correlation matrix
(descending eigenvalue order):

(a) gain-sweep: symmetric directional decoded gain
        g_i(eps) = E || D(y + eps u_i) - D(y - eps u_i) ||^2 / (2 eps)^2
    for eps from local (0.05, the F.1 regime) to generation scale (4.0),
    scored by image-L2^2 and LPIPS. Tests whether local isotropy breaks at
    finite scale — the decision between local- and global-utility metrics.

(b) local-G: full channel-pooled local pullback metric
        G_y = E_z mean_tokens [ (dD/dy)^T r r^T (dD/dy) ],  r ~ N(0, I) image
    via VJP (unclamped decode). Reports its diagonal in the correlation
    eigenbasis, off-diagonal mass, and eig(S_local) = eig(Lam^{1/2} U^T G_y U
    Lam^{1/2}) — the invariant spectrum under linear shaping.

(c) band-probe [sdvae only; dinov2 equivalent already exists in
    refine-logs/analysis/band_semantics_v2.json]: band-masked reconstruction
    of the fixed 10k diagnostic subset through the SD-VAE decoder, scored by
    rFID (fixed 50k train reference) and ResNet-50 top-1.

Output: refine-logs/analysis/decoder_geometry.json (resume-safe, per-section),
        stats/localG_{kind}.pt (fp64 G_y matrices).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from einops import rearrange

from zca_rae.data import ImageNet256
from zca_rae.decoder import load_decoder
from zca_rae.encoder import SDVAECoder
from zca_rae.fid import compute_fid
from zca_rae.utils import DATA_ROOT

OUT = Path(__file__).resolve().parents[2] / "refine-logs" / "analysis" / "decoder_geometry.json"
EPS_LIST = [0.05, 0.2, 0.5, 1.0, 2.0, 4.0]
RANKS_768 = [0, 1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192,
             256, 320, 384, 448, 512, 576, 640, 704, 736, 752, 767]
SDVAE_BANDS = {"head2": (0, 2), "head4": (0, 4), "head8": (0, 8),
               "tail8": (8, 16), "tail4": (12, 16), "full": (0, 16)}
N_IMGS = 64          # images for (a) and (b)
VJP_PROBES = 8
VJP_BATCH = 16


def load_diag_cache(kind: str, n: int) -> torch.Tensor:
    """First n cached raw tokens of the fixed 10k diagnostic subset (fp32)."""
    chunks = sorted((DATA_ROOT / "diag_cache").glob(f"{kind}_*.pt"))
    out, got = [], 0
    for c in chunks:
        t = torch.load(c, map_location="cpu", weights_only=True).float()
        out.append(t)
        got += t.shape[0]
        if got >= n:
            break
    return torch.cat(out)[:n]


def diag_cache_labels(n: int) -> torch.Tensor:
    """Recover labels of the diag_cache subset (s02: randperm seed 0, first n)."""
    ds = ImageNet256("train", hflip=False)
    g = torch.Generator().manual_seed(0)
    idx = torch.randperm(len(ds), generator=g)[:200_000][:n]
    return torch.tensor([ds.samples[int(i)][1] for i in idx], dtype=torch.long)


def std_basis(kind: str):
    """(mu, sd, lam_desc, U_desc) of the channel correlation matrix, fp64."""
    mfile = "moments.pt" if kind == "dinov2" else "moments_sdvae.pt"
    m = torch.load(DATA_ROOT / "stats" / mfile, weights_only=True)
    mu = m["mu"].double()
    sigma = m["sigma"].double()
    sd = torch.sqrt(torch.diagonal(sigma))
    corr = sigma / sd[:, None] / sd[None, :]
    lam, u = torch.linalg.eigh(corr)
    return mu, sd, lam.flip(0), u.flip(1)


class GradDecoder:
    """Grad-enabled raw-token -> image decode (no final clamp), per pipeline."""

    def __init__(self, kind: str, device: str):
        self.kind = kind
        self.device = device
        if kind == "dinov2":
            self.wrapper = load_decoder(device=device)     # OfficialRAEDecoder
            self.nograd = self.wrapper                     # callable, clamped
        else:
            self.coder = SDVAECoder(device=device)
            self.nograd = self.coder.decode                # clamped

    def decode_nograd(self, tokens: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            return self.nograd(tokens)

    def decode_grad(self, tokens: torch.Tensor) -> torch.Tensor:
        if self.kind == "dinov2":
            rae = self.wrapper.rae
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                logits = rae.decoder(tokens, return_dict=True).logits
                img01 = rae.decoder.unpatchify(logits)
                img01 = rae._denormalize_image(img01)
            return img01.float() * 2.0 - 1.0
        lat = rearrange(tokens, "b (h w) (p q c) -> b c (h p) (w q)",
                        h=16, w=16, p=2, q=2, c=4) / SDVAECoder.scale
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            img = self.coder.vae.decode(lat).sample
        return img.float()


def gain_sweep(kind: str, dec: GradDecoder, device: str, results: dict) -> None:
    key = f"{kind}_gain"
    if key in results:
        print(f"[skip] {key}")
        return
    mu, sd, lam, u = std_basis(kind)
    d = mu.shape[0]
    ranks = RANKS_768 if d == 768 else list(range(d))
    z = load_diag_cache(kind, N_IMGS).to(device)
    mu_f = mu.float().to(device).view(1, 1, -1)
    sd_f = sd.float().to(device).view(1, 1, -1)
    y = (z - mu_f) / sd_f
    import lpips as lpips_mod
    lp = lpips_mod.LPIPS(net="alex").to(device).eval()
    out = {"eps": EPS_LIST, "ranks": ranks, "lam_desc": lam[ranks].tolist(),
           "l2": {}, "lpips": {}}
    bs = 32
    for ri, rank in enumerate(ranks):
        dir_f = u[:, rank].float().to(device).view(1, 1, -1)
        l2_row, lp_row = [], []
        for eps in EPS_LIST:
            acc_l2, acc_lp, n_seen = 0.0, 0.0, 0
            for s in range(0, N_IMGS, bs):
                yb = y[s:s + bs]
                zp = mu_f + (yb + eps * dir_f) * sd_f
                zm = mu_f + (yb - eps * dir_f) * sd_f
                xp = dec.decode_nograd(zp)
                xm = dec.decode_nograd(zm)
                diff2 = (xp - xm).pow(2).sum(dim=(1, 2, 3))
                acc_l2 += float(diff2.sum())
                with torch.no_grad():
                    acc_lp += float(lp(xp, xm).sum())
                n_seen += yb.shape[0]
            l2_row.append(acc_l2 / n_seen / (2 * eps) ** 2)
            lp_row.append(acc_lp / n_seen / (2 * eps) ** 2)
        out["l2"][str(rank)] = l2_row
        out["lpips"][str(rank)] = lp_row
        print(f"{kind} gain rank {rank} (lam={lam[rank]:.3g}): "
              f"l2 {['%.3g' % v for v in l2_row]} lpips {['%.3g' % v for v in lp_row]}",
              flush=True)
    results[key] = out
    OUT.write_text(json.dumps(results, indent=2))
    del lp
    torch.cuda.empty_cache()


def local_G(kind: str, dec: GradDecoder, device: str, results: dict) -> None:
    key = f"{kind}_localG"
    if key in results:
        print(f"[skip] {key}")
        return
    mu, sd, lam, u = std_basis(kind)
    d = mu.shape[0]
    z_all = load_diag_cache(kind, N_IMGS).to(device)
    sd_f = sd.float().to(device).view(1, 1, -1)
    G = torch.zeros(d, d, dtype=torch.float64, device=device)
    count = 0
    for s in range(0, N_IMGS, VJP_BATCH):
        z = z_all[s:s + VJP_BATCH].clone().requires_grad_(True)
        img = dec.decode_grad(z)
        for k in range(VJP_PROBES):
            r = torch.randn_like(img)
            (g,) = torch.autograd.grad(img, z, grad_outputs=r,
                                       retain_graph=(k < VJP_PROBES - 1))
            v = (g * sd_f).reshape(-1, d).double()
            G += v.T @ v
            count += v.shape[0]
        del img
        torch.cuda.empty_cache()
        print(f"{kind} localG batch {s // VJP_BATCH + 1}", flush=True)
    G /= count
    G = 0.5 * (G + G.T)
    torch.save({"G_y": G.cpu(), "count": count},
               DATA_ROOT / "stats" / f"localG_{kind}.pt")
    u_dev = u.to(device)
    Gd = u_dev.T @ G @ u_dev                       # in corr eigenbasis (desc)
    diag = torch.diagonal(Gd)
    off = Gd - torch.diag(diag)
    s_local = torch.diag(lam.to(device).sqrt()) @ Gd @ torch.diag(lam.to(device).sqrt())
    eig_s = torch.linalg.eigvalsh(0.5 * (s_local + s_local.T)).flip(0)
    ranks = RANKS_768 if d == 768 else list(range(d))
    results[key] = {
        "diag_desc_at_ranks": {str(r): float(diag[r]) for r in ranks},
        "diag_maxmin": float(diag.max() / diag.clamp_min(1e-12).min()),
        "offdiag_frobenius_share": float(off.norm() / Gd.norm()),
        "eigS_maxmin": float(eig_s.max() / eig_s.clamp_min(1e-12).min()),
        "eigS_top8": eig_s[:8].tolist(),
        "eigS_bottom8": eig_s[-8:].tolist(),
        "trace": float(torch.diagonal(G).sum()),
    }
    OUT.write_text(json.dumps(results, indent=2))
    print(f"{kind} localG: diag max/min {results[key]['diag_maxmin']:.3g}, "
          f"offdiag share {results[key]['offdiag_frobenius_share']:.3f}, "
          f"eigS max/min {results[key]['eigS_maxmin']:.3g}", flush=True)


def sdvae_band_probe(dec: GradDecoder, device: str, results: dict) -> None:
    key = "sdvae_bands"
    done = results.get(key, {})
    if all(b in done for b in SDVAE_BANDS):
        print(f"[skip] {key}")
        return
    import torchvision
    import torch.nn.functional as F
    from torchvision.models import ResNet50_Weights
    rn = torchvision.models.resnet50(weights=ResNet50_Weights.IMAGENET1K_V2).to(device).eval()
    rn_mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    rn_std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
    mu, sd, lam, u = std_basis("sdvae")
    z_all = load_diag_cache("sdvae", 10_000)
    labels = diag_cache_labels(10_000)
    mu_f = mu.float().to(device).view(1, 1, -1)
    sd_f = sd.float().to(device).view(1, 1, -1)
    u_f = u.float().to(device)
    for name, (a, b) in SDVAE_BANDS.items():
        if name in done:
            continue
        out_dir = DATA_ROOT / "band_recon_sdvae" / name
        out_dir.mkdir(parents=True, exist_ok=True)
        mask = torch.zeros(16, device=device)
        mask[a:b] = 1.0                            # desc-order band
        correct, total, saved = 0, 0, 0
        with torch.no_grad():
            for s in range(0, 10_000, 100):
                zb = z_all[s:s + 100].to(device)
                lb = labels[s:s + 100].to(device)
                yb = (zb - mu_f) / sd_f
                # u columns are desc-ordered eigenvectors
                y_m = ((yb @ u_f) * mask) @ u_f.T
                z_m = mu_f + y_m * sd_f
                x = dec.decode_nograd(z_m)
                logits = rn(F.interpolate((x + 1) / 2, size=224, mode="bilinear",
                                          antialias=True).sub_(rn_mean).div_(rn_std))
                correct += int((logits.argmax(1) == lb).sum())
                total += len(lb)
                x8 = ((x + 1) * 127.5).round().clamp(0, 255).byte().cpu()
                for j in range(x8.shape[0]):
                    torchvision.io.write_png(x8[j], str(out_dir / f"{saved:06d}.png"))
                    saved += 1
        rfid = compute_fid(str(out_dir))
        done[name] = {"dim": b - a, "rfid_10k": float(rfid),
                      "resnet_top1": correct / total,
                      "lam_desc_band": lam[a:b].tolist()}
        results[key] = done
        OUT.write_text(json.dumps(results, indent=2))
        print(f"sdvae band {name}: rFID={rfid:.2f} top1={correct / total:.4f}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--kind", choices=["both", "dinov2", "sdvae"], default="both")
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    torch.manual_seed(0)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    results = json.loads(OUT.read_text()) if OUT.exists() else {}
    kinds = ["sdvae", "dinov2"] if args.kind == "both" else [args.kind]
    for kind in kinds:
        dec = GradDecoder(kind, args.device)
        gain_sweep(kind, dec, args.device, results)
        local_G(kind, dec, args.device, results)
        if kind == "sdvae":
            sdvae_band_probe(dec, args.device, results)
        del dec
        torch.cuda.empty_cache()
    print("done ->", OUT)


if __name__ == "__main__":
    main()
