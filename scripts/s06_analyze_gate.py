#!/usr/bin/env python
"""Gate verdicts + paper analyses from runs/<id>/metrics.jsonl."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import spearmanr

from zca_rae.utils import CODE_ROOT, DATA_ROOT, read_metrics


def fid_nocfg(record: dict) -> float | None:
    if "fid_nocfg" in record:
        return float(record["fid_nocfg"])
    if record.get("cfg_scale") == 1.0 and "fid" in record:
        return float(record["fid"])
    return None


def curve(run_id: str, max_step: int | None = None) -> list[tuple[int, float]]:
    pts = []
    for r in read_metrics(run_id):
        if "step" not in r:
            continue
        step = int(r["step"])
        if max_step is not None and step > max_step:
            continue
        fid = fid_nocfg(r)
        if fid is not None:
            pts.append((step, fid))
    if not pts:
        raise RuntimeError(f"no no-CFG FID records for {run_id}")
    by_step = {}
    for step, fid in pts:
        by_step.setdefault(step, []).append(fid)
    return sorted((s, sum(v) / len(v)) for s, v in by_step.items())


def interpolate_step_to_fid(points: list[tuple[int, float]], target: float) -> float:
    points = sorted(points)
    best = min((fid for _step, fid in points))
    if best > target:
        raise RuntimeError(f"curve never reaches target FID {target}; best={best}")
    for (s0, f0), (s1, f1) in zip(points, points[1:]):
        if f0 <= target:
            return float(s0)
        if (f0 - target) * (f1 - target) <= 0:
            if f1 == f0:
                return float(s1)
            alpha = (target - f0) / (f1 - f0)
            return float(s0 + alpha * (s1 - s0))
    return float(points[-1][0])


def run_gate2(diag_id: str, zca_id: str) -> dict:
    diag = curve(diag_id, max_step=100_000)
    zca = curve(zca_id, max_step=100_000)
    f_star = min(fid for _step, fid in diag)
    step_match = interpolate_step_to_fid(zca, f_star)
    speedup = 100_000.0 / step_match
    if speedup >= 1.5:
        verdict = "GO"
    elif speedup < 1.2:
        verdict = "KILL"
    else:
        verdict = "GREY"
    out = {"diag_run": diag_id, "zca_run": zca_id, "F_star": f_star, "step_match": step_match, "speedup": speedup, "verdict": verdict}
    print(json.dumps(out, indent=2))
    return out


def matched_fid(run_id: str, step: int = 100_000) -> float:
    pts = curve(run_id)
    exact = [fid for s, fid in pts if s == step]
    if exact:
        return sum(exact) / len(exact)
    before = [(s, f) for s, f in pts if s <= step]
    if not before:
        raise RuntimeError(f"{run_id}: no FID at or before step {step}")
    return before[-1][1]


def run_dose_response(run_ids: list[str]) -> dict:
    variant_for = {
        "scalar": "scalar",
        "diag": "diag",
        "pow25": "zca_pow25",
        "pow50": "zca_pow50",
        "pow75": "zca_pow75",
        "clip100": "zca_clip100",  # deprecated rungs, kept for old run ids
        "clip10": "zca_clip10",
        "pca": "pca",
        "zca": "zca",
    }
    report = json.loads((DATA_ROOT / "stats" / "kappa_report.json").read_text())
    rows = []
    for rid in run_ids:
        key = next((k for k in variant_for if k in rid), None)
        if key is None:
            raise RuntimeError(f"cannot infer whitening variant from run id {rid}")
        variant = variant_for[key]
        vstats = report["variants"][variant]
        rows.append({
            "run_id": rid,
            "variant": variant,
            "fid": matched_fid(rid),
            # robust residual anisotropy; raw max/min kappa is floor-inflated
            # by near-null directions (same rationale as GATE-1 in s02)
            "kappa": vstats.get("kappa_99", vstats["kappa"]),
        })
    rho, p = spearmanr([r["kappa"] for r in rows], [r["fid"] for r in rows])
    out_dir = CODE_ROOT.parent / "analysis"
    out_dir.mkdir(exist_ok=True)
    plt.figure(figsize=(5, 4))
    plt.scatter([r["kappa"] for r in rows], [r["fid"] for r in rows])
    for r in rows:
        plt.annotate(r["variant"], (r["kappa"], r["fid"]))
    plt.xscale("log")
    plt.xlabel("residual kappa")
    plt.ylabel("no-CFG FID @100k")
    plt.tight_layout()
    fig = out_dir / "fid_vs_kappa.png"
    plt.savefig(fig, dpi=200)
    result = {"rows": rows, "spearman_rho": float(rho), "spearman_p": float(p), "figure": str(fig)}
    (out_dir / "dose_response.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))
    return result


def run_attribution(vae_id: str, diag_id: str, zca_id: str) -> dict:
    f_vae, f_diag, f_zca = matched_fid(vae_id), matched_fid(diag_id), matched_fid(zca_id)
    denom = f_vae - f_zca
    if denom <= 0:
        raise RuntimeError(f"invalid attribution ordering: vae={f_vae}, diag={f_diag}, zca={f_zca}")
    aniso = (f_diag - f_zca) / denom
    semantic = 1.0 - aniso
    out_dir = CODE_ROOT.parent / "analysis"
    out_dir.mkdir(exist_ok=True)
    plt.figure(figsize=(4, 4))
    plt.bar(["anisotropy", "semantic"], [aniso, semantic])
    plt.ylim(0, 1)
    plt.tight_layout()
    fig = out_dir / "attribution.png"
    plt.savefig(fig, dpi=200)
    result = {
        "fid_vae": f_vae,
        "fid_diag": f_diag,
        "fid_zca": f_zca,
        "aniso_share": aniso,
        "semantic_share": semantic,
        "figure": str(fig),
    }
    (out_dir / "attribution.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gate2", nargs=2, metavar=("DIAG", "ZCA"))
    parser.add_argument("--dose-response", nargs="+")
    parser.add_argument("--attribution", nargs=3, metavar=("VAE", "DIAG", "ZCA"))
    args = parser.parse_args()
    if args.gate2:
        run_gate2(*args.gate2)
    elif args.dose_response:
        run_dose_response(args.dose_response)
    elif args.attribution:
        run_attribution(*args.attribution)
    else:
        parser.error("choose --gate2, --dose-response, or --attribution")


if __name__ == "__main__":
    main()
