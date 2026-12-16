"""Re-score already-finished organs on their frozen benchmark suite (no evolution re-run).

Rebuilds the twin exactly as the runner did (same calibration split, same extended spec,
theta/genes from results/rsi_result.json) and re-runs core.benchmark.evaluate.  Used after
a scoring-rule change (e.g. saturated regimes excluded from R² aggregates) so the stored
results/benchmark_result.json, benchmark_summary.json and the tier stay consistent.

Usage: python scripts/rescore_benchmarks.py [--only 09,10] [--quiet]
"""
from __future__ import annotations

import argparse
import glob
import importlib
import importlib.util
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from core import benchmark as B
from core import compact as C
from core.twin import StructuredTwin


def rescore_compact(folder, idx):
    mp = glob.glob(os.path.join(folder, "*_model.py"))[0]
    spec_m = importlib.util.spec_from_file_location("rs_model_" + os.path.basename(folder), mp)
    M = importlib.util.module_from_spec(spec_m); spec_m.loader.exec_module(M)
    X = np.load(os.path.join(folder, "data", "library.npy"), allow_pickle=True).item()["X"]
    y = np.asarray(M.simulate(X)["target"], float)
    idx_tr, idx_dev, idx_te = C._split(X)
    res = json.load(open(os.path.join(folder, "results", "rsi_result.json")))
    spec = B.extend_spec(C.build_spec(M), X[idx_tr])
    twin = StructuredTwin(spec, X[idx_tr])
    genes = np.asarray(res["architecture"]["genes"], float)
    theta = np.asarray(res["architecture"]["theta"], float)
    genes0 = np.zeros(twin.q)
    th0 = twin.fit_closed_form(genes0, X[idx_tr], y[idx_tr], ridge=1e-2)
    cal = np.concatenate([idx_tr, idx_dev])
    out_cal = M.simulate(X[cal])
    aux_cal = {k: np.asarray(v, float) for k, v in (out_cal.get("extra") or {}).items() if np.ndim(v) == 1}
    rft = getattr(M, "raw_from_target", None) or B.raw_from_target(M.SLUG)
    seed = getattr(res.get("config", {}), "get", lambda k, d=None: d)("seed", 0) or 0
    rng = np.random.default_rng(seed + 5)
    th_leak = twin.fit_closed_form(genes, X[idx_tr], rng.permutation(y[idx_tr]), ridge=1e-2)
    kw = {}
    if getattr(M, "PROTOCOLS", None) is not None:
        pr = B.load_protocols(folder)
        if pr is not None:
            sp = importlib.util.spec_from_file_location("pfx_" + M.SLUG, os.path.join(folder, "jellyfish_model.py"))
            JM = importlib.util.module_from_spec(sp); sp.loader.exec_module(JM)
            G = []
            for p in pr["protocols"]:
                try:
                    G.append(float(JM.replay(p, dt=0.25)["G_end"]))
                except Exception:
                    G.append(float("nan"))
            pr = dict(pr); pr["G_end"] = G
            kw["protocols"] = pr
    fast = bool(os.environ.get("RESCORE_FAST"))
    bm = B.evaluate(folder, twin, theta, genes, th0, genes0, X[cal], y[cal], aux_cal=aux_cal,
                    q_hat=(res.get("conformal") or {}).get("q_hat"), th_boot=None, leak_theta=th_leak,
                    seed=seed, rft=rft, with_baselines=not fast, **kw)
    # keep the library-split summary from the original evaluation (unchanged by re-scoring)
    op = os.path.join(folder, "results", "benchmark_result.json")
    if os.path.exists(op):
        old = json.load(open(op))
        bm["library_iid"] = old.get("library_iid")
        if fast and old.get("baselines"):
            # fast mode only re-tiers; baselines are unchanged by the scoring-rule edit, so keep them
            bm["baselines"] = old["baselines"]
            h = bm["headline"]
            h["baselines_B"] = {k: v["headline_B"] for k, v in old["baselines"].items()}
            h["baselines_r2_extrap"] = {k: v["r2_extrap"] for k, v in old["baselines"].items()}
            h["baselines_r2_iid"] = {k: v["r2_iid"] for k, v in old["baselines"].items()}
    from core.metrics import save_json
    res["library_tier"] = res.get("library_tier") or res.get("tier")
    bm["library_tier"] = res["library_tier"]
    save_json(bm, op)
    save_json(B.summarise_for_web(bm), os.path.join(folder, "results", "benchmark_summary.json"))
    res["tier"] = bm.get("tier") or res.get("tier")
    res["benchmark"] = {"B": bm["headline"]["B"], "tier": bm.get("tier")}
    save_json(res, os.path.join(folder, "results", "rsi_result.json"))
    sp = os.path.join(folder, "results", "summary.json")
    if os.path.exists(sp):
        summ = json.load(open(sp)); summ["tier"] = res["tier"]
        save_json(summ, sp)
    wp = os.path.join(folder, "results", "web_payload.json")
    if os.path.exists(wp):
        w = json.load(open(wp))
        w.setdefault("headline_metrics", {})
        w["headline_metrics"]["benchmark"] = B.summarise_for_web(bm)
        w["headline_metrics"]["tier"] = res["tier"]
        save_json(w, wp)
    tw = bm["twin"]
    print(f"[rescore {idx:02d}] B={bm['headline']['B']:.4f} iid={tw['r2_iid']:.3f} noniid={tw['r2_mean_non_iid']:.3f} "
          f"extrap={tw['r2_extrap']:.3f} worst={tw['r2_worst']:.3f} ({tw['worst_regime']}) sat={tw['n_saturated']} "
          f"priorB={bm['headline']['prior_B']:.4f} tier={bm.get('tier')} lib_tier={res['library_tier']}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="")
    a = ap.parse_args()
    only = {int(x) for x in a.only.split(",") if x.strip()}
    for d in sorted(glob.glob(os.path.join(ROOT, "[0-3][0-9]_*"))):
        idx = int(os.path.basename(d)[:2])
        if only and idx not in only:
            continue
        if idx <= 8:
            continue  # dynamic organs are scored by their runner (fresh runs use the current rules)
        if not os.path.exists(os.path.join(d, "results", "benchmark_result.json")):
            print(f"[rescore {idx:02d}] no benchmark_result.json yet; skipped")
            continue
        try:
            rescore_compact(d, idx)
        except Exception as exc:
            import traceback; traceback.print_exc()
            print(f"[rescore {idx:02d}] FAILED: {exc}")


if __name__ == "__main__":
    main()
