#!/usr/bin/env python
"""Rebuttal E2 x E3: per-band feature-priority table p_b = k_b * q_b * c_b
against the covariance spectrum lambda_b (JYwU W1 / 2k5y Q1).

  k_b  learnability: E3 diagonal response of band b's residual to its own
       loss weight under real AdamW (from the E3 analysis JSON);
  q_b  decoded value per unit error: E2 equal-energy injection damage
       (LPIPS at --q-factor x ||t e||^2, all t), identical energy for every band;
  c_b  remaining error: per-dim residual energy of the Equal model (E2 summary,
       all t), or the E3 parent's step-0 residual if the E3 JSON provides it.
Also reports the realized repair gain (E2, rho = 1), which measures q*c directly,
and 12-bin Spearman correlations of q and c with lambda.

E3 JSON accepted forms:
  scripts/e3_response.py output (preferred): k_b = (Eq.2 slope of dr_b on dm_b,
      across-stream mean, --e3-window) / 2, since c_b(s) = c_b(0) exp(-2 k_b m_b s);
      c_parent = the parent's step-0 residual from <e3_dir>/*_s*/summary.json,
      converted from A's band_energy (band sum / 768) to a per-dim mean;
  or (optionally nested under "parents": {"<step>": ...}):
  {"diag_response": {"H": .., "M": .., "T": ..}, "c_parent": {...}?}
  {"bands": ["H","M","T"], "R": [[..],[..],[..]]}   (rows = measured band a,
                                                     cols = perturbed band b)
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import e2_core as C

BAND_ORDER = ["H", "M", "T"]


def parent_residual(e3_dir: Path) -> dict | None:
    runs = sorted(Path(e3_dir).glob("*_s*/summary.json"))
    if not runs:
        return None
    be = json.loads(runs[0].read_text())["band_energy"]["0"]    # identical for every arm at step 0
    d = C.BANDS_768["T"][1]
    return {b: float(be[b]) * d / (C.BANDS_768[b][1] - C.BANDS_768[b][0]) for b in BAND_ORDER}


def e3_terms(e3: dict, parent: str | None, window: str = "0-1000",
             e3_dir: str | None = None) -> tuple[dict, dict | None]:
    if "across_streams" in e3:
        fit = e3["across_streams"]["decay"][window]["fit"]
        k = {b: float(fit[b]["slope"]["mean"]) / 2.0 for b in BAND_ORDER}
        src = e3_dir or e3.get("e3_dir")
        return k, (parent_residual(Path(src)) if src and Path(src).is_dir() else None)
    if "parents" in e3:
        if parent is None:
            parent = sorted(e3["parents"], key=float)[0]
        e3 = e3["parents"][str(parent)]
    if "diag_response" in e3:
        k = {b: float(e3["diag_response"][b]) for b in BAND_ORDER}
    elif "R" in e3:
        names = e3.get("bands", BAND_ORDER)
        k = {b: float(e3["R"][names.index(b)][names.index(b)]) for b in BAND_ORDER}
    else:
        raise KeyError("E3 JSON needs 'diag_response' or 'R' (see module doc)")
    c_parent = e3.get("c_parent")
    return k, ({b: float(c_parent[b]) for b in BAND_ORDER} if c_parent else None)


def build_table(e2: dict, model: str, e3: dict | None, parent: str | None, q_factor: float,
                window: str = "0-1000", e3_dir: str | None = None) -> dict:
    m = e2["models"][model]
    lam = e2["lam_desc"]
    bands = e2["bands"]
    lam_b = {b: sum(lam[bands[b][0]:bands[b][1]]) / (bands[b][1] - bands[b][0]) for b in BAND_ORDER}
    q = {b: m["inject"][str(q_factor)][b]["all_t"]["lpips"]["mean"] for b in BAND_ORDER}
    c = {b: m["residual_energy"]["all_t"][b]["per_dim"]["mean"] for b in BAND_ORDER}
    c_src = f"E2 {model} residual per dim, all t"
    k = None
    if e3 is not None:
        k, c_parent = e3_terms(e3, parent, window, e3_dir)
        if c_parent is not None:
            c, c_src = c_parent, "E3 parent step-0 residual"
    rows = []
    for b in BAND_ORDER:
        row = {"band": b, "lam_mean": lam_b[b], "q_inject_lpips": q[b], "c": c[b],
               "repair_rho1_d_lpips": m["repair"]["1.0"][b]["all_t"]["d_lpips"]["mean"]
               if "1.0" in m["repair"] else None}
        if k is not None:
            row["k"] = k[b]
            row["p"] = k[b] * q[b] * c[b]
        rows.append(row)
    lam_list = [r["lam_mean"] for r in rows]
    out = {"model": model, "c_source": c_src, "q_factor": q_factor, "rows": rows,
           "spearman_vs_lam": {"q": C.spearman([r["q_inject_lpips"] for r in rows], lam_list),
                               "c": C.spearman([r["c"] for r in rows], lam_list)}}
    if k is not None:
        out["spearman_vs_lam"]["k"] = C.spearman([r["k"] for r in rows], lam_list)
        out["spearman_vs_lam"]["p"] = C.spearman([r["p"] for r in rows], lam_list)
    out["bins12"] = {"c_spearman_vs_lam": m["residual_energy"]["bins12"]["spearman_vs_lam"]}
    if "q_panel" in e2:
        out["bins12"]["q_panel"] = {amp: {k_: v for k_, v in blk.items() if k_.startswith("spearman")}
                                    for amp, blk in e2["q_panel"]["amps"].items()}
    out["markdown"] = to_markdown(out)
    return out


def to_markdown(t: dict) -> str:
    has_k = "k" in t["rows"][0]
    head = "| band | mean λ | q (LPIPS @ equal energy) | c | " + ("k | p = k·q·c | " if has_k else "") + "repair ρ=1 ΔLPIPS |"
    sep = "|" + "---|" * (head.count("|") - 1)
    lines = [head, sep]
    for r in t["rows"]:
        cells = [r["band"], f"{r['lam_mean']:.3g}", f"{r['q_inject_lpips']:.4g}", f"{r['c']:.4g}"]
        if has_k:
            cells += [f"{r['k']:.4g}", f"{r['p']:.4g}"]
        cells.append("—" if r["repair_rho1_d_lpips"] is None else f"{r['repair_rho1_d_lpips']:.4g}")
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--e2-summary", required=True)
    p.add_argument("--model", default="c1", help="E2 model tag holding the Equal-MSE residuals")
    p.add_argument("--e3", default=None, help="E3 analysis JSON (diagonal response)")
    p.add_argument("--e3-parent", default=None, help="parent step key when the E3 JSON has several")
    p.add_argument("--e3-window", default="0-1000", help="e3_response.py decay window for k")
    p.add_argument("--e3-dir", default=None, help="E3 parent dir for the step-0 residual (default: from the JSON)")
    p.add_argument("--q-factor", type=float, default=1.0)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    e2 = json.loads(Path(a.e2_summary).read_text())
    e3 = json.loads(Path(a.e3).read_text()) if a.e3 else None
    table = build_table(e2, a.model, e3, a.e3_parent, a.q_factor, a.e3_window, a.e3_dir)
    Path(a.out).write_text(json.dumps(table, indent=1))
    print(table["markdown"])


if __name__ == "__main__":
    main()
