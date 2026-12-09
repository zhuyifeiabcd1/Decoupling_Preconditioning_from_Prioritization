#!/usr/bin/env python
"""Direct evidence for 'where does class information live in the spectrum':
(A) linear probes on eigenband coefficients of image-mean tokens;
(B) band-masked reconstruction through the frozen decoder, scored by rFID
    (vs our fixed 50k train reference) and a pretrained ResNet-50 top-1.

Bands are defined on the eigenbasis of the training-coordinate covariance
Sigma_y (descending eigenvalues). Output: refine-logs/analysis/band_semantics.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
import torch.nn.functional as F

from zca_rae.data import ImageNet256
from zca_rae.decoder import load_decoder
from zca_rae.encoder import build_coder
from zca_rae.fid import compute_fid
from zca_rae.utils import DATA_ROOT

DEV = "cuda:0"
OUT = DATA_ROOT / "analysis" / "band_semantics.json"
BANDS = {"head8": (0, 8), "head32": (0, 32), "head77": (0, 77),
         "head384": (0, 384), "tail384": (384, 768), "full": (0, 768)}
N_TRAIN_PER_CLASS = 100
N_RECON = 10000
BATCH = 256


def encode_split(coder, ds, idxs, w_diag, mu):
    """Return per-image mean token in standardized coords y, plus labels."""
    feats, labels = [], []
    with torch.no_grad():
        for start in range(0, len(idxs), BATCH):
            batch_idx = idxs[start:start + BATCH]
            imgs = torch.stack([ds[i][0] for i in batch_idx]).to(DEV)
            z = coder.encode(imgs)                       # (B, 256, 768) raw
            y = (z - mu) * w_diag                        # standardized
            feats.append(y.mean(dim=1).float().cpu())    # (B, 768)
            labels += [ds[i][1] for i in batch_idx]
    return torch.cat(feats), torch.tensor(labels)


def fit_probe(x_tr, y_tr, x_te, y_te, epochs=25):
    d = x_tr.shape[1]
    head = torch.nn.Linear(d, 1000).to(DEV)
    opt = torch.optim.AdamW(head.parameters(), lr=1e-2, weight_decay=1e-4)
    x_tr, y_tr = x_tr.to(DEV), y_tr.to(DEV)
    mu_, sd_ = x_tr.mean(0, keepdim=True), x_tr.std(0, keepdim=True).clamp_min(1e-6)
    x_tr = (x_tr - mu_) / sd_
    for _ in range(epochs):
        perm = torch.randperm(len(x_tr), device=DEV)
        for s in range(0, len(perm), 4096):
            b = perm[s:s + 4096]
            loss = F.cross_entropy(head(x_tr[b]), y_tr[b])
            opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        pred = head(((x_te.to(DEV) - mu_) / sd_)).argmax(1).cpu()
    return float((pred == y_te).float().mean())


def main() -> None:
    torch.manual_seed(0)
    results = json.loads(OUT.read_text()) if OUT.exists() else {}

    m = torch.load(DATA_ROOT / "stats" / "moments.pt", weights_only=True)
    mu = m["mu"].double()
    sigma = m["sigma"].double()
    sd = torch.sqrt(torch.diag(sigma))
    corr = sigma / sd[:, None] / sd[None, :]
    lam, u = torch.linalg.eigh(corr)
    lam, u = lam.flip(0), u.flip(1)                      # descending
    u_f = u.float().to(DEV)
    mu_f = mu.float().to(DEV).view(1, 1, -1)
    sd_f = sd.float().to(DEV).view(1, 1, -1)
    w_diag_f = (1.0 / sd.float()).to(DEV).view(1, 1, -1)

    coder = build_coder("dinov2", device=DEV)

    # ---------- A. linear probes ----------
    if "probe" not in results:
        tr = ImageNet256("train", hflip=False)
        by_class: dict[int, list[int]] = {}
        for i, (_, lab) in enumerate(tr.samples):
            lst = by_class.setdefault(int(lab), [])
            if len(lst) < N_TRAIN_PER_CLASS:
                lst.append(i)
        tr_idx = [i for lst in by_class.values() for i in lst]
        va = ImageNet256("val", hflip=False)
        va_idx = list(range(len(va)))
        print(f"probe: encoding {len(tr_idx)} train / {len(va_idx)} val", flush=True)
        x_tr, y_tr = encode_split(coder, tr, tr_idx, w_diag_f, mu_f)
        x_va, y_va = encode_split(coder, va, va_idx, w_diag_f, mu_f)
        probe = {}
        u_cpu = u.float()
        for name, (a, b) in BANDS.items():
            c_tr = x_tr @ u_cpu[:, a:b]
            c_va = x_va @ u_cpu[:, a:b]
            probe[name] = {"dim": b - a, "top1": fit_probe(c_tr, y_tr, c_va, y_va)}
            print(f"probe {name}: top1={probe[name]['top1']:.4f}", flush=True)
        results["probe"] = probe
        OUT.write_text(json.dumps(results, indent=2))

    # ---------- B. band-masked reconstruction ----------
    dec = load_decoder(device=DEV)
    import torchvision
    from torchvision.models import ResNet50_Weights
    rn = torchvision.models.resnet50(weights=ResNet50_Weights.IMAGENET1K_V2).to(DEV).eval()
    rn_mean = torch.tensor([0.485, 0.456, 0.406], device=DEV).view(1, 3, 1, 1)
    rn_std = torch.tensor([0.229, 0.224, 0.225], device=DEV).view(1, 3, 1, 1)

    va = ImageNet256("val", hflip=False)
    per_class: dict[int, list[int]] = {}
    for i, (_, lab) in enumerate(va.samples):
        lst = per_class.setdefault(int(lab), [])
        if len(lst) < N_RECON // 1000:
            lst.append(i)
    rec_idx = [i for lst in per_class.values() for i in lst]

    recon = results.get("recon", {})
    for name, (a, b) in BANDS.items():
        if name in recon:
            continue
        out_dir = DATA_ROOT / "band_recon" / name
        out_dir.mkdir(parents=True, exist_ok=True)
        mask = torch.zeros(768, device=DEV)
        mask[a:b] = 1.0
        correct, total, saved = 0, 0, 0
        with torch.no_grad():
            for start in range(0, len(rec_idx), 64):
                bidx = rec_idx[start:start + 64]
                imgs = torch.stack([va[i][0] for i in bidx]).to(DEV)
                labels = torch.tensor([va[i][1] for i in bidx], device=DEV)
                z = coder.encode(imgs)
                y = (z - mu_f) * w_diag_f
                y_m = ((y @ u_f) * mask) @ u_f.T
                z_m = mu_f + y_m * sd_f
                x_rec = dec(z_m).clamp(-1, 1)
                logits = rn(F.interpolate((x_rec + 1) / 2, size=224, mode="bilinear",
                                          antialias=True).sub_(rn_mean).div_(rn_std))
                correct += int((logits.argmax(1) == labels).sum())
                total += len(bidx)
                x8 = ((x_rec + 1) * 127.5).round().clamp(0, 255).byte().cpu()
                for j in range(len(bidx)):
                    torchvision.io.write_png(x8[j], str(out_dir / f"{saved:06d}.png"))
                    saved += 1
        rfid = compute_fid(str(out_dir))
        recon[name] = {"dim": b - a, "rfid_10k": float(rfid), "resnet_top1": correct / total}
        results["recon"] = recon
        OUT.write_text(json.dumps(results, indent=2))
        print(f"recon {name}: rFID={rfid:.2f} top1={correct/total:.4f}", flush=True)

    print("done ->", OUT)


if __name__ == "__main__":
    main()
