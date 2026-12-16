"""Re-apply the benchmark-gated tier rule to stored benchmark results (no re-scoring).

Reads the stored results/benchmark_result.json (twin summary, gate, probes) and recomputes the
tier with core.benchmark.assign_tier, so a change of the tier rule is reflected everywhere
(compact and dynamic organs alike) without re-running predictions or baselines.

Usage: python scripts/retier_benchmarks.py [--only 04,07]
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from core import benchmark as B
from core.metrics import save_json


def retier(folder):
    p = os.path.join(folder, "results", "benchmark_result.json")
    bm = json.load(open(p))
    ev = bm["twin"]; gate = bm.get("gate") or {}; probes = bm.get("probes") or {}
    task = bm.get("task", "regression")
    improved = bool(gate.get("significant") and gate.get("delta_mean", 0.0) > 0.01)
    probes_ok = bool((probes.get("permutation_pass_rate", 1.0) <= 0.10) and (not probes.get("leakage_flag", True)))
    tier, crit = B.assign_tier(ev, task, improved, probes_ok, gate=gate)
    bm["tier"] = tier; bm["tier_criteria"] = crit
    rp = os.path.join(folder, "results", "rsi_result.json")
    res = json.load(open(rp)) if os.path.exists(rp) else {}
    if res:
        res["library_tier"] = res.get("library_tier") or res.get("tier")
        res["tier"] = tier
        res["benchmark"] = {"B": bm["headline"]["B"], "tier": tier}
        bm["library_tier"] = res["library_tier"]
    save_json(bm, p)
    sw = B.summarise_for_web(bm)
    save_json(sw, os.path.join(folder, "results", "benchmark_summary.json"))
    if res:
        save_json(res, rp)
        sp = os.path.join(folder, "results", "summary.json")
        if os.path.exists(sp):
            summ = json.load(open(sp)); summ["tier"] = tier
            save_json(summ, sp)
    wp = os.path.join(folder, "results", "web_payload.json")
    if os.path.exists(wp):
        w = json.load(open(wp))
        w.setdefault("headline_metrics", {})
        w["headline_metrics"]["benchmark"] = sw
        w["headline_metrics"]["tier"] = tier
        save_json(w, wp)
    return tier, crit


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="")
    a = ap.parse_args()
    only = {x.strip().zfill(2) for x in a.only.split(",") if x.strip()}
    for d in sorted(glob.glob(os.path.join(ROOT, "[0-3][0-9]_*"))):
        tag = os.path.basename(d)[:2]
        if only and tag not in only:
            continue
        if not os.path.exists(os.path.join(d, "results", "benchmark_result.json")):
            continue
        tier, crit = retier(d)
        print(f"[retier {tag}] tier={tier} improved={crit['improved']} probes_ok={crit['probes_ok']} B={crit['headline_B']:.3f} "
              f"b_ok={crit['b_ok']} worst_ok={crit['worst_ok']} extrap_ok={crit['extrap_ok']} aux_ok={crit['aux_ok']}")


if __name__ == "__main__":
    main()
