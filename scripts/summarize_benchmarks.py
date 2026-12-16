"""Collect per-organ benchmark results into benchmarks/manifest.json and a plain-text table.

Run after the RSI runners have written results/benchmark_result.json for each organ.
"""
from __future__ import annotations

import glob
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    rows = []
    for d in sorted(glob.glob(os.path.join(ROOT, "[0-3][0-9]_*"))):
        idx = int(os.path.basename(d)[:2])
        bm_p = os.path.join(d, "results", "benchmark_result.json")
        meta_p = os.path.join(d, "data", "benchmark_meta.json")
        if not os.path.exists(bm_p):
            print(f"missing benchmark result: {os.path.basename(d)}")
            continue
        bm = json.load(open(bm_p))
        meta = json.load(open(meta_p)) if os.path.exists(meta_p) else {}
        tw = bm["twin"]; h = bm["headline"]
        rows.append({
            "index": idx, "slug": bm["slug"], "title": meta.get("slug", bm["slug"]),
            "n_benchmark": bm["n_benchmark"], "n_regimes": bm["n_regimes"],
            "B": h["B"], "r2_iid": tw["r2_iid"], "r2_mean_non_iid": tw["r2_mean_non_iid"],
            "r2_extrap": tw["r2_extrap"], "r2_tail_high": tw["r2_tail_high"], "r2_tail_low": tw["r2_tail_low"],
            "r2_virtual_patient": tw["r2_virtual_patient"], "r2_worst": tw["r2_worst"], "worst_regime": tw["worst_regime"],
            "drop_delta_r2": tw["drop_delta_r2"], "aux_best_spearman": tw["aux_best_spearman"],
            "raw_spearman_mean": tw["raw_spearman_mean"],
            "prior": {"B": h["prior_B"], "r2_iid": h["prior_r2_iid"], "r2_extrap": h["prior_r2_extrap"]},
            "baselines": {k: {"B": h["baselines_B"][k], "r2_iid": h["baselines_r2_iid"][k], "r2_extrap": h["baselines_r2_extrap"][k]}
                          for k in h.get("baselines_B", {})},
            "tier": bm.get("tier"), "library_tier": bm.get("library_tier") or (bm.get("library_iid") or {}).get("library_tier"),
            "tier_criteria": bm.get("tier_criteria"),
            "gate": bm.get("gate"), "probes": bm.get("probes"),
            "regimes": {n: {"r2": s["r2"], "r2_bulk": s.get("r2_bulk"), "saturated": s.get("saturated", False),
                            "spearman": s["spearman"], "coverage90": s.get("coverage90"), "n": s["n"]}
                        for n, s in tw["regimes"].items()},
            "prior_regimes_r2": {n: s["r2"] for n, s in bm["prior"]["regimes"].items()},
            "baseline_regimes_r2": {k: {n: s["r2"] for n, s in v["regimes"].items()} for k, v in bm.get("baselines", {}).items()},
            "auxiliary": {k: {"spearman_all": v.get("spearman_all"), "spearman_noniid": v.get("spearman_noniid"), "r2_iso_all": v.get("r2_iso_all")}
                          for k, v in tw.get("auxiliary", {}).items()},
            "decisions": tw.get("decisions", {}),
            "protocols": ({k: v for k, v in tw["protocols"].items() if k not in ("predicted", "simulated")} if tw.get("protocols") else None),
            "regime_descriptions": bm.get("regime_desc", {}),
            "suite_files": sorted(os.path.basename(p) for p in glob.glob(os.path.join(d, "data", "benchmark_*"))),
        })
    out = {"protocol": "research/benchmark_protocols/README.md", "organs": rows,
           "n_organs": len(rows)}
    bdir = os.path.join(ROOT, "benchmarks")
    os.makedirs(bdir, exist_ok=True)
    with open(os.path.join(bdir, "manifest.json"), "w") as f:
        json.dump(out, f, indent=1, default=str)
    # plain-text table
    lines = ["idx slug                 B      iid   noniid extrap worst aux   | prior_B  ridge_B gbdt_B mlp_B | tier  lib   sat"]
    for r in rows:
        b = r["baselines"]
        sat = sum(1 for v in r["regimes"].values() if v.get("saturated"))
        lines.append(f"{r['index']:3d} {r['slug'][:20]:20s} {r['B']:.3f}  {r['r2_iid']:.3f} {r['r2_mean_non_iid']:.3f}  "
                     f"{r['r2_extrap']:.3f}  {r['r2_worst']:.3f}  {('%.2f' % r['aux_best_spearman']) if r['aux_best_spearman'] is not None else '  - '}  | "
                     f"{r['prior']['B']:.3f}    {b.get('ridge_linear',{}).get('B',float('nan')):.3f}  {b.get('hist_gb',{}).get('B',float('nan')):.3f}  "
                     f"{b.get('mlp',{}).get('B',float('nan')):.3f}  | {r['tier']:4s}  {str(r.get('library_tier') or '-'):4s}  {sat}")
    txt = "\n".join(lines)
    with open(os.path.join(bdir, "summary.txt"), "w") as f:
        f.write(txt + "\n")
    print(txt)


if __name__ == "__main__":
    main()
