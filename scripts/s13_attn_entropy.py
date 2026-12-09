#!/usr/bin/env python
"""Direct attention-entropy / Q-K-norm probe (reviewer request: the paper tracks
max pre-softmax logits, a proxy, not entropy itself).

Hooks every DiTBlock's timm Attention, recomputes Q,K from the fused qkv
projection, and records per-block:
  - H = -sum_j a_j log a_j    (mean over queries/heads/batch), plus H/log(N)
  - min/mean attention entropy over heads (collapse shows as low-H heads)
  - max pre-softmax logit (reproduces the existing logit_growth protocol)
  - ||Q||, ||K|| RMS per token (does norm growth precede entropy drop?)

Fixed probe batch, identical across checkpoints (same protocol as
logit_growth.json). Output: refine-logs/analysis/attn_entropy.json
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from zca_rae.dit import DiT
from zca_rae.utils import DATA_ROOT

OUT = DATA_ROOT / "analysis" / "attn_entropy.json"

# (run_id, [steps]) — same arms/checkpoints the logit probe used, plus the
# fp32 convergence arms which never collapsed.
JOBS = [
    ("r004_shift3_diag", "equal-weight baseline (bf16, collapses ~63.5k)"),
    ("g5_fixedgamma", "gamma=1 (bf16, stable)"),
    ("r004_shift3_zca", "ZCA coords (collapses by 25k)"),
    ("g2_unify", "ZCA coords + diag-equivalent weights (stable)"),
    ("c1_diag_conv", "equal weight (fp32 cosine, stable)"),
    ("c2_fixg1_conv", "gamma=1 (fp32 cosine, stable)"),
]


_REAL_CACHE: dict = {}


def make_probe_batch(cfg: dict, device: str, t_val: float, seed: int = 0):
    """Probe batch from REAL encoded latents, mapped into this arm's training
    coordinates and noised to x_t = (1-t)y + t*eps -- exactly what the model
    sees during training. Cached per (variant, latent kind) so all checkpoints
    of all arms see an identical batch at each t.
    """
    from zca_rae.data import ImageNet256
    from zca_rae.encoder import build_coder
    from s04_sample import build_model_and_preconditioner  # reuse precondition path

    variant = cfg["whitening"]["variant"]
    key = (variant, cfg["latent"]["kind"])
    b = 16
    if key not in _REAL_CACHE:
        g = torch.Generator(device="cpu").manual_seed(seed)
        ds = ImageNet256("train", hflip=False)
        idx = torch.randperm(len(ds), generator=g)[:b].tolist()
        imgs = torch.stack([ds[i][0] for i in idx]).to(device)
        labels = torch.tensor([ds[i][1] for i in idx], device=device)
        coder = build_coder(cfg["latent"]["kind"], device=device)
        _, pre = build_model_and_preconditioner(cfg, device)
        with torch.no_grad():
            z = coder.encode(imgs)
            y = pre.precondition(z) if hasattr(pre, "precondition") else pre(z)
        eps = torch.randn(y.shape, generator=g).to(device)
        _REAL_CACHE[key] = (y.float(), eps, labels)
    y, eps, labels = _REAL_CACHE[key]
    x_t = (1.0 - t_val) * y + t_val * eps
    t = torch.full((y.shape[0],), t_val, device=device)
    return x_t, t, labels


def probe_checkpoint(ckpt_path: Path, device: str) -> dict:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = ckpt.get("config") or ckpt.get("cfg")
    m = cfg["model"]
    model = DiT(
        in_dim=int(cfg["latent"]["token_dim"]),
        hidden=int(m["hidden"]), depth=int(m["depth"]), heads=int(m["heads"]),
        num_classes=int(m["num_classes"]),
    ).to(device).eval()
    # prefer EMA weights (stored as {'decay':..., 'shadow': {param: tensor}})
    ema = ckpt.get("ema")
    sd = ema["shadow"] if isinstance(ema, dict) and "shadow" in ema else (ema or ckpt["model"])
    if any(k.startswith("model.") for k in sd):  # LearnedAffineWrapper
        sd = {k[len("model."):]: v for k, v in sd.items() if k.startswith("model.")}
    missing, unexpected = model.load_state_dict(sd, strict=False)
    if len(missing) > 4:
        raise RuntimeError(f"state_dict mismatch: {len(missing)} missing, e.g. {missing[:3]}")

    stats: list[dict] = []

    def hook(mod, inp, out):
        x = inp[0]                                  # (B, N, C)
        B, N, C = x.shape
        h = mod.num_heads
        qkv = mod.qkv(x).reshape(B, N, 3, h, C // h).permute(2, 0, 3, 1, 4)
        q, k = qkv[0], qkv[1]                       # (B, h, N, hd)
        if getattr(mod, "q_norm", None) is not None and not isinstance(mod.q_norm, torch.nn.Identity):
            q, k = mod.q_norm(q), mod.k_norm(k)
        scale = getattr(mod, "scale", (C // h) ** -0.5)
        logits = (q.float() @ k.float().transpose(-2, -1)) * scale   # (B,h,N,N)
        p = logits.softmax(dim=-1)
        ent = -(p * (p + 1e-12).log()).sum(-1)                       # (B,h,N)
        per_head = ent.mean(dim=(0, 2))                              # (h,)
        stats.append({
            "max_logit": float(logits.max()),
            "entropy_mean": float(ent.mean()),
            "entropy_norm": float(ent.mean() / math.log(N)),
            "entropy_min_head": float(per_head.min()),
            "entropy_min_head_norm": float(per_head.min() / math.log(N)),
            "q_rms": float(q.float().pow(2).mean().sqrt()),
            "k_rms": float(k.float().pow(2).mean().sqrt()),
        })

    handles = [blk.attn.register_forward_hook(hook) for blk in model.blocks]
    out: dict = {"by_t": {}}
    for t_val in (0.1, 0.3, 0.5, 0.7, 0.9):
        stats.clear()
        x, t, lab = make_probe_batch(cfg, device, t_val)
        with torch.no_grad():
            model(x, t, lab)
        worst = min(stats, key=lambda s: s["entropy_min_head_norm"])
        out["by_t"][str(t_val)] = {
            "max_logit": max(s["max_logit"] for s in stats),
            "entropy_norm_mean": sum(s["entropy_norm"] for s in stats) / len(stats),
            "entropy_min_head_norm": worst["entropy_min_head_norm"],
            "worst_block": stats.index(worst),
            "q_rms_max": max(s["q_rms"] for s in stats),
            "k_rms_max": max(s["k_rms"] for s in stats),
        }
    for hd in handles:
        hd.remove()

    # headline = worst case over the t grid (most collapse-prone operating point)
    vals = list(out["by_t"].values())
    out["max_logit"] = max(v["max_logit"] for v in vals)
    out["entropy_norm_mean"] = sum(v["entropy_norm_mean"] for v in vals) / len(vals)
    out["entropy_min_head_norm"] = min(v["entropy_min_head_norm"] for v in vals)
    out["q_rms_max"] = max(v["q_rms_max"] for v in vals)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()

    results = json.loads(OUT.read_text()) if OUT.exists() else {}
    for run_id, desc in JOBS:
        run_dir = DATA_ROOT / "runs" / run_id
        if not run_dir.exists():
            print(f"skip {run_id}: no run dir")
            continue
        ckpts = sorted(run_dir.glob("step_*.pt"))
        last = run_dir / "last.pt"
        if last.exists():
            ckpts.append(last)
        results.setdefault(run_id, {"desc": desc, "points": {}})
        for c in ckpts:
            key = c.stem
            if key in results[run_id]["points"]:
                print(f"  skip {run_id}/{key} (cached)")
                continue
            try:
                r = probe_checkpoint(c, args.device)
            except Exception as e:      # noqa: BLE001
                print(f"  FAIL {run_id}/{key}: {e}")
                continue
            results[run_id]["points"][key] = r
            OUT.write_text(json.dumps(results, indent=2))
            print(f"  {run_id}/{key}: H/logN={r['entropy_norm_mean']:.4f} "
                  f"minhead={r['entropy_min_head_norm']:.4f} "
                  f"maxlogit={r['max_logit']:.1f} qRMS={r['q_rms_max']:.2f}",
                  flush=True)
    print("done ->", OUT)


if __name__ == "__main__":
    main()
