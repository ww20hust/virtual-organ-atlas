"""Recompute the library-split falsification probes (permuted-refit form) without re-evolving.

The label-permutation probe inside the RSI loop was redefined after the upgrade: instead of
shuffling the held-out labels and keeping the fitted weights (which fired on the best organs),
it now refits the evolved structure on permuted training labels and asks whether the gate against
the prior still fires on the real held-out labels.  This script applies that probe to every organ's
stored architecture and rewrites `probes`, `library_tier` in results/rsi_result.json, summary.json
and web_payload.json.  The benchmark-decided `tier` is left untouched (re-tier with
scripts/rescore_benchmarks.py / the runners).

Usage: python scripts/reprobe_library.py [--only 01,07]
"""
from __future__ import annotations

import argparse
import glob
import importlib.util
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from core import benchmark as B
from core import compact as C
from core.rsi import library_split_probes
from core.twin import StructuredTwin


def _tier(task, improved, probes_ok, r2, auroc):
    if improved and probes_ok and task == "regression" and r2 >= 0.60:
        return "A"
    if improved and probes_ok and task == "classification" and auroc >= 0.80:
        return "A"
    if improved and probes_ok:
        return "B"
    return "D"


def reprobe_compact(folder, idx, n_perm=120):
    mp = glob.glob(os.path.join(folder, "*_model.py"))[0]
    sp = importlib.util.spec_from_file_location("rp_model_" + os.path.basename(folder), mp)
    M = importlib.util.module_from_spec(sp); sp.loader.exec_module(M)
    X = np.load(os.path.join(folder, "data", "library.npy"), allow_pickle=True).item()["X"]
    y = np.asarray(M.simulate(X)["target"], float)
    idx_tr, idx_dev, idx_te = C._split(X)
    res = json.load(open(os.path.join(folder, "results", "rsi_result.json")))
    twin = StructuredTwin(B.extend_spec(C.build_spec(M), X[idx_tr]), X[idx_tr])
    genes0 = np.zeros(twin.q)
    th0 = twin.fit_closed_form(genes0, X[idx_tr], y[idx_tr], ridge=1e-2)
    genes = np.asarray(res["architecture"]["genes"], float)
    # the benchmark-side refit is identical to evolve()'s final refit (plain training rows, no corners)
    return twin, th0, genes0, genes, X[idx_tr], y[idx_tr], X[idx_te], y[idx_te], res


def reprobe_dynamic(folder, idx, rr, tasks, results, X, y, idx_tr, idx_dev, idx_te, n_perm=120):
    res = json.load(open(os.path.join(folder, "results", "rsi_result.json")))
    spec = B.extend_spec(rr.twin_spec(), X[idx_tr])
    twin = StructuredTwin(spec, X[idx_tr])
    genes0 = np.zeros(twin.q)
    th0 = twin.fit_closed_form(genes0, X[idx_tr], y[idx_tr], ridge=1e-2)
    genes = np.asarray(res["architecture"]["genes"], float)
    return twin, th0, genes0, genes, X[idx_tr], y[idx_tr], X[idx_te], y[idx_te], res


def _apply(folder, res, probes, twin, theta0, genes0, X_te, y_te, genes):
    from core.metrics import save_json
    r2 = float(res["evolved"].get("r2", res["evolved"].get("score", 0.0)))
    auc = float(res["evolved"].get("auroc", 0.0) or 0.0)
    probes_ok = (probes["permutation_pass_rate"] <= 0.10) and (not probes["leakage_flag"])
    lib_tier = _tier(res.get("task", "regression"), bool(res.get("improved", False)), probes_ok, r2, auc)
    res["probes"] = probes
    res["library_tier"] = lib_tier
    if not res.get("tier"):
        res["tier"] = lib_tier
    save_json(res, os.path.join(folder, "results", "rsi_result.json"))
    sp = os.path.join(folder, "results", "summary.json")
    if os.path.exists(sp):
        s = json.load(open(sp)); s["probes"] = probes; save_json(s, sp)
    wp = os.path.join(folder, "results", "web_payload.json")
    if os.path.exists(wp):
        w = json.load(open(wp))
        w["probes"] = probes
        w.setdefault("result", {})["probes"] = probes
        if "tier" in w.get("result", {}):
            w["result"]["library_tier"] = lib_tier
        save_json(w, wp)
    return lib_tier


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="")
    ap.add_argument("--n-perm", type=int, default=120)
    a = ap.parse_args()
    only = {x.strip().zfill(2) for x in a.only.split(",") if x.strip()}
    for d in sorted(glob.glob(os.path.join(ROOT, "[0-3][0-9]_*"))):
        base = os.path.basename(d)
        idx = int(base[:2]); tag = base[:2]
        if only and tag not in only:
            continue
        if not os.path.exists(os.path.join(d, "results", "rsi_result.json")):
            continue
        try:
            if idx <= 8:
                mod = os.path.join(d, "run_rsi.py")
                if mod not in sys.path:
                    sys.path.insert(0, d)
                sp = importlib.util.spec_from_file_location("rp_rr_" + tag, mod)
                rr = importlib.util.module_from_spec(sp); sp.loader.exec_module(rr)
                cache = glob.glob(os.path.join(d, "data", "*_library.npy"))
                blob = np.load(cache[0], allow_pickle=True).item()
                tasks, results = blob["tasks"], blob["results"]
                if tag == "01":
                    X, y, _ = rr.build_features(tasks, results)
                else:
                    X, y = rr.build_features(tasks, results)
                rng = np.random.default_rng(7)
                perm = rng.permutation(len(X))
                n_tr, n_dev = int(0.55 * len(X)), int(0.15 * len(X))
                idx_tr, idx_dev, idx_te = perm[:n_tr], perm[n_tr:n_tr + n_dev], perm[n_tr + n_dev:]
                twin, th0, genes0, genes, Xtr, ytr, Xte, yte, res = reprobe_dynamic(d, idx, rr, tasks, results, X, y, idx_tr, idx_dev, idx_te)
            else:
                twin, th0, genes0, genes, Xtr, ytr, Xte, yte, res = reprobe_compact(d, idx)
            if a.only and tag not in only:
                continue
            cfg = res.get("config", {}) or {}
            seed = int(res.get("seed", cfg.get("seed", 0)) or 0)
            rng = np.random.default_rng(seed + 4242)
            probes = library_split_probes(twin, th0, genes0, genes, Xtr, ytr, Xte, yte, ridge=float(cfg.get("ridge", 1e-2)),
                                          n_perm=a.n_perm, rng=rng)
            lib_tier = _apply(d, res, probes, twin, th0, genes0, Xte, yte, genes)
            print(f"[reprobe {tag}] perm_rate={probes['permutation_pass_rate']:.3f} leak_delta={probes['leakage_delta']:.3f} "
                  f"library_tier={lib_tier} tier={res.get('tier')}")
        except Exception as exc:
            import traceback; traceback.print_exc()
            print(f"[reprobe {tag}] FAILED: {exc}")


if __name__ == "__main__":
    main()
