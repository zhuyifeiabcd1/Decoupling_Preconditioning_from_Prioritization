#!/usr/bin/env python
"""E3 analysis: cross-band responses and Eq.2 decay-rate tests (analysis only).

Input: one or more parent directories written by e3_continuation.py (all arms x
streams each). C_a(arm, s) is the online model's unweighted residual energy in
band a after s continuation steps (share of the MSE: sum over the band's
eigendirections / d); every arm of a stream starts from the identical C_a(0).

Output JSON (read by scripts/e2_priority_table.py):
  {"parents": {"<parent step>": {"bands": ["H","M","T"], "R": 3x3 (rows = measured
   band a, cols = perturbed band b, at primary_h, mean over streams),
   "diag_response": {b: k_hat_b}, "c_parent": {b: per-dim residual at s=0}, ...}}}
  diag_response is the learnability with the residual divided out, so that
  p = k q c does not count c twice: under Eq.2, R_bb = 2 (1 - f_b) k_b C_b(0), hence
  k_hat_b = R_bb / (2 (1 - f_b) C_b(0)). c_parent uses E2's per_dim convention
  (band total / band size, all t). Extra fields keep the full per-horizon and
  per-stream results and the decay-rate tests below.

1. Response matrix  R_ab(h) = [C_a(b-) - C_a(b+)] / (2 * amplitude * h).
2. Eq.2, c_i(s) = c_i(0) exp(-2 k_i m_i s): per arm, band and stream, the decay
   rate r_b = -slope of a least-squares fit of log C_b(s) over the observed s
   in each window (0-100 and 0-1000 steps). Reported:
   (a) r_b(b+) / r_b(b-) next to the weight ratio m_b(b+) / m_b(b-);
   (b) relative to EQ, the fitted slope (with intercept) of dr_b = r_b(arm) - r_b(EQ)
       on dm_b = m_b(arm) - 1 over the six band arms, per band (Eq.2: slope 2 k_b > 0)
       and pooled over bands; COV is reported as a held-out point against the fit.
Every quantity is computed per stream, then summarized as mean and [min, max] over streams.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

BANDS = ("H", "M", "T")
BAND_SIZE = {"H": 192, "M": 384, "T": 192}
D = 768
BAND_ARMS = ("H+", "H-", "M+", "M-", "T+", "T-")
WINDOWS = {"0-100": 100, "0-1000": 1000}


def load(e3_dir):
    runs = {}
    for path in sorted(Path(e3_dir).glob("*_s*/summary.json")):
        s = json.loads(path.read_text())
        runs[(s["arm"], int(s["stream"]))] = s
    if not runs:
        raise FileNotFoundError(f"no summary.json under {e3_dir}")
    steps = {int(s.get("parent_step", -1)) for s in runs.values()}
    if len(steps) != 1:
        raise ValueError(f"{e3_dir} mixes parents {sorted(steps)}")
    # Branches may come from several --shard processes: require every arm in every stream.
    arms = {a for a, _ in runs} | {"EQ", *BAND_ARMS}
    streams = sorted({s for _, s in runs})
    missing = [(a, s) for s in streams for a in sorted(arms) if (a, s) not in runs]
    if missing:
        raise FileNotFoundError(f"{e3_dir}: missing E3 branches {missing}")
    return runs


def energy(run, band, h):
    return float(run["band_energy"][str(h)][band])


def decay_rate(run, band, max_step):
    steps = [h for h in run["observe"] if h <= max_step]
    if len(steps) < 2:
        return float("nan")
    x = np.array(steps, dtype=np.float64)
    y = np.log([energy(run, band, h) for h in steps])
    slope = np.polyfit(x, y, 1)[0]
    return float(-slope)


def linear_fit(x, y):
    x, y = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
    if len(x) < 2 or np.ptp(x) == 0:
        return {"slope": float("nan"), "intercept": float("nan"), "r": float("nan")}
    slope, intercept = np.polyfit(x, y, 1)
    r = float(np.corrcoef(x, y)[0, 1]) if np.std(y) > 0 else float("nan")
    return {"slope": float(slope), "intercept": float(intercept), "r": r}


def summarize(values):
    v = np.asarray([x for x in values if np.isfinite(x)], dtype=np.float64)
    if not len(v):
        return {"mean": float("nan"), "min": float("nan"), "max": float("nan"), "n": 0}
    return {"mean": float(v.mean()), "min": float(v.min()), "max": float(v.max()), "n": int(len(v))}


def per_stream(runs, amplitude):
    streams = sorted({s for _, s in runs})
    out = {}
    for stream in streams:
        run = {arm: runs[(arm, stream)] for arm, s in runs if s == stream}
        observe = sorted(next(iter(run.values()))["observe"])
        res = {"response": {}, "decay": {}}
        if all(a in run for a in BAND_ARMS):
            for h in [h for h in observe if h > 0]:
                res["response"][str(h)] = {
                    a: {b: (energy(run[b + "-"], a, h) - energy(run[b + "+"], a, h)) / (2 * amplitude * h)
                        for b in BANDS} for a in BANDS}
        for window, max_step in WINDOWS.items():
            rates = {arm: {b: decay_rate(r, b, max_step) for b in BANDS} for arm, r in run.items()}
            weights = {arm: r["band_mean_weight"] for arm, r in run.items()}
            item = {"rates": rates, "ratio": {}, "fit": {}}
            for b in BANDS:
                if b + "+" in run and b + "-" in run:
                    item["ratio"][b] = {"rate_ratio": rates[b + "+"][b] / rates[b + "-"][b],
                                        "weight_ratio": weights[b + "+"][b] / weights[b + "-"][b]}
            if "EQ" in run:
                arms = [a for a in BAND_ARMS if a in run]
                pooled_x, pooled_y = [], []
                for b in BANDS:
                    dm = [weights[a][b] - 1.0 for a in arms]
                    dr = [rates[a][b] - rates["EQ"][b] for a in arms]
                    item["fit"][b] = linear_fit(dm, dr)
                    pooled_x += dm; pooled_y += dr
                item["fit"]["pooled"] = linear_fit(pooled_x, pooled_y)
                if "COV" in run:
                    item["cov_check"] = {b: {"dm": weights["COV"][b] - 1.0,
                                             "dr_observed": rates["COV"][b] - rates["EQ"][b],
                                             "dr_predicted_by_band_fit":
                                                 item["fit"][b]["slope"] * (weights["COV"][b] - 1.0)
                                                 + item["fit"][b]["intercept"]} for b in BANDS}
            res["decay"][window] = item
        out[str(stream)] = res
    return out


def across_streams(streams):
    first = next(iter(streams.values()))
    summary = {"response": {}, "decay": {}}
    for h, matrix in first["response"].items():
        summary["response"][h] = {a: {b: summarize([s["response"][h][a][b] for s in streams.values()])
                                      for b in BANDS} for a in BANDS}
    for window in WINDOWS:
        item = first["decay"][window]
        out = {"ratio": {}, "fit": {}}
        for b in item["ratio"]:
            out["ratio"][b] = {"rate_ratio": summarize([s["decay"][window]["ratio"][b]["rate_ratio"]
                                                        for s in streams.values()]),
                               "weight_ratio": item["ratio"][b]["weight_ratio"]}
        for key in item["fit"]:
            slopes = [s["decay"][window]["fit"][key]["slope"] for s in streams.values()]
            out["fit"][key] = {"slope": summarize(slopes),
                               "positive_in_streams": int(sum(1 for x in slopes if x > 0)),
                               "streams": len(slopes)}
        summary["decay"][window] = out
    return summary


def parent_entry(runs, amplitude, primary_h):
    streams = per_stream(runs, amplitude)
    summary = across_streams(streams)
    any_run = next(iter(runs.values()))
    observe = sorted(any_run["observe"])
    horizons = [h for h in observe if 0 < h <= primary_h]
    if not horizons:
        raise ValueError("no observed horizon inside the primary window")
    h = horizons[-1]
    c0 = {b: summarize([energy(r, b, 0) for r in runs.values()])["mean"] for b in BANDS}
    if not all(s["response"] for s in streams.values()):
        raise ValueError("the diagonal response needs all six band arms in every stream")
    # C_b(0) is identical for every arm of a stream (same parent, same probe).
    k_hat = {b: summarize([s["response"][str(h)][b][b]
                           / (2 * (1 - BAND_SIZE[b] / D) * energy(runs[("H+", int(st))], b, 0))
                           for st, s in streams.items()]) for b in BANDS}
    entry = {"bands": list(BANDS), "primary_h": h,
             "R": [[summary["response"][str(h)][a][b]["mean"] for b in BANDS] for a in BANDS],
             "diag_response": {b: k_hat[b]["mean"] for b in BANDS},
             "diag_response_range": k_hat,
             "diag_response_definition": "k_hat_b = R_bb / (2 (1 - f_b) C_b(0)): per-step learnability, "
                                         "residual divided out (Eq.2)",
             "c_parent": {b: c0[b] * D / BAND_SIZE[b] for b in BANDS},
             "c_parent_unit": "per-dim unweighted residual energy at s=0, all t (E2 per_dim convention)",
             "c_parent_band_share": c0,
             "R_by_h": summary["response"],
             "decay": summary["decay"],
             "k_from_dr_dm_fit": {w: {b: summary["decay"][w]["fit"][b]["slope"]["mean"] / 2 for b in BANDS}
                                  for w in WINDOWS},
             "arms": sorted({a for a, _ in runs}), "streams": sorted({s for _, s in runs}),
             "per_stream": streams}
    return entry


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--e3-dirs", nargs="+", required=True, help="e3_<parent run>_step<k> directories")
    p.add_argument("--amplitude", type=float, default=0.5)
    p.add_argument("--primary-h", type=int, default=100, help="largest observed horizon <= this gives R and k_hat")
    p.add_argument("--out", required=True)
    args = p.parse_args()
    result = {"format": "e3-response-v1", "amplitude": args.amplitude, "parents": {}}
    for e3_dir in args.e3_dirs:
        runs = load(e3_dir)
        step = str(int(next(iter(runs.values())).get("parent_step", -1)))
        result["parents"][step] = {"e3_dir": str(Path(e3_dir).resolve()),
                                   **parent_entry(runs, args.amplitude, args.primary_h)}
    out = Path(args.out)
    out.write_text(json.dumps(result, indent=1))
    for step, entry in result["parents"].items():
        print(f"parent {step}: k_hat (h={entry['primary_h']}) " +
              ", ".join(f"{b} {entry['diag_response'][b]:.4g}" for b in BANDS))
        for window, item in entry["decay"].items():
            for b, r in item["ratio"].items():
                print(f"  [{window}] band {b}: rate(+)/rate(-) mean {r['rate_ratio']['mean']:.3f} "
                      f"[{r['rate_ratio']['min']:.3f}, {r['rate_ratio']['max']:.3f}]  "
                      f"weight(+)/weight(-) {r['weight_ratio']:.3f}")
            for key, f in item["fit"].items():
                s = f["slope"]
                print(f"  [{window}] dr~dm slope {key}: mean {s['mean']:.4g} [{s['min']:.4g}, {s['max']:.4g}], "
                      f"positive in {f['positive_in_streams']}/{f['streams']} streams")
    print("->", out)


if __name__ == "__main__":
    main()
