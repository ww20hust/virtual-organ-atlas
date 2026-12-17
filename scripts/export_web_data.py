"""Export compact, web-ready data for the Virtual Life Atlas site.

Reads each organ's results/*.json and writes docs/data.json (plus copies of the
static figures into docs/assets/figures/).
"""
from __future__ import annotations

import glob
import json
import os
import shutil
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DOCS = os.path.join(ROOT, "docs")
os.makedirs(os.path.join(DOCS, "assets", "figures"), exist_ok=True)

ORGANS = sorted(d for d in glob.glob(os.path.join(ROOT, "[0-9][0-9]_*")) if os.path.isdir(d))

# ---- first-principles derivations (how each virtual organ is built from physics / chemistry) ----
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
try:
    from first_principles import FIRST_PRINCIPLES
except Exception:
    FIRST_PRINCIPLES = {}


def rsi_op_stats(res, hist=None):
    """Summarise which exploration operators the run(s) actually used."""
    hist = res["history"] if hist is None else hist
    from collections import Counter
    moves = Counter()
    for h in hist:
        if h.get("accepted", 0) > 0:
            o = str(h.get("origin", ""))
            mv = o.split(":", 1)[1] if ":" in o else o
            for key in ("verifier_sweep", "prune", "residual_scan", "crossover", "refit+swap_gene", "refit+add_gene",
                        "refit+drop_gene", "refit_structure", "toggle_gene", "jitter_interaction", "jitter_main",
                        "jitter_all", "jitter_bias", "closed_form_refit"):
                if mv.startswith(key):
                    moves[key] += 1
                    break
            else:
                moves[mv or "other"] += 1
    cfg = res["config"]
    return {
        "generations": cfg["generations"], "candidates_per_gen": cfg["candidates_per_gen"],
        "candidates_tried": int(sum(h.get("tried", 0) for h in hist)),
        "accepted": int(sum(h.get("accepted", 0) for h in hist)),
        "operators": dict(moves),
        "reheat_every": cfg.get("reheat_every", 0), "residual_scan_prob": cfg.get("residual_scan_prob", 0),
        "crossover_prob": cfg.get("crossover_prob", 0), "swap_prob": cfg.get("swap_prob", 0),
        "milestone_gain": cfg.get("milestone_gain", 0.01),
        "n_candidates": len(res["architecture"]["genes"]),
        "cv_folds": cfg.get("cv_folds", 0), "cv_repeats": cfg.get("cv_repeats", 1), "beam_width": cfg.get("beam_width", 1),
        "verify_scan_every": cfg.get("verify_scan_every", 0),
        "verifier": res.get("verifier", {}).get("type", "dev_split"),
        "baseline_cv_score": (res.get("baseline_dev") or {}).get("score"),
        "dedupe_named": (res.get("dedupe") or {}).get("n_named", len(res["architecture"]["genes"])),
        "dedupe_unique": (res.get("dedupe") or {}).get("n_unique", len(res["architecture"]["genes"])),
        "dedupe_duplicates": (res.get("dedupe") or {}).get("duplicates", []),
        "resumed": bool(res.get("resumed", False)),
        "resume_dev_score": (res.get("resume_block") or {}).get("dev_score"),
        "sign_audit_released": (res.get("sign_audit") or {}).get("released", []),
    }


out = {"generated": "2026-12-16", "organs": []}
for d in ORGANS:
    slug_dir = os.path.basename(d)
    res = json.load(open(os.path.join(d, "results", "rsi_result.json")))
    payload = json.load(open(os.path.join(d, "results", "web_payload.json")))
    summary = json.load(open(os.path.join(d, "results", "summary.json")))
    traces = json.load(open(os.path.join(d, "results", "traces.json")))
    # ---- successive passes form ONE continuous RSI record: stitch the history recorded by
    # the earlier pass (results/history_pass1.json) before the current pass's history and
    # renumber generations 1..N.  Milestones are recomputed on the stitched curve with the
    # same rule the engine uses (best CV R^2 rises >= +0.01 over the previous milestone).
    p1_path = os.path.join(d, "results", "history_pass1.json")
    pass1 = json.load(open(p1_path)) if os.path.exists(p1_path) else None
    if pass1 is not None:
        hist1 = pass1["history"]
        hist2 = res["history"]
        n1 = len(hist1)
        stitched = []
        for i, h in enumerate(hist1 + hist2):
            hh = dict(h)
            hh["gen"] = i + 1
            hh["pass"] = 1 if i < n1 else 2
            stitched.append(hh)
        # gen-0 reference = the prior as it stands after the sign audit (identical to the first pass's
        # prior for organs with no released axis; slightly higher for the three organs where an
        # audited prior direction was released)
        prior_cv = float((res.get("baseline_dev") or {}).get("score", pass1.get("prior_cv")))
        cum_tried = 0
        stitched_ms = [{"gen": 0, "gen_label": "prior", "pass": 0, "dev_score": prior_cv, "delta": 0.0,
                        "n_genes": 0, "active_interactions": [], "origin": "sign-constrained linear prior",
                        "candidates_tried": 0}]
        for hh in stitched:
            cum_tried += int(hh.get("tried", 0))
            if float(hh["best_dev_score"]) - float(stitched_ms[-1]["dev_score"]) >= 0.01:
                stitched_ms.append({"gen": hh["gen"], "gen_label": f"gen {hh['gen']}", "pass": hh["pass"],
                                    "dev_score": float(hh["best_dev_score"]),
                                    "delta": float(hh["best_dev_score"] - stitched_ms[-1]["dev_score"]),
                                    "n_genes": int(hh["n_genes"]),
                                    "active_interactions": list(hh.get("active_interactions", [])),
                                    "origin": str(hh.get("origin", "")), "candidates_tried": int(cum_tried)})
        res_for_ops = dict(res)
        res_for_ops["history"] = stitched
        res_for_ops["config"] = dict(res["config"], generations=len(stitched))
        ops = rsi_op_stats(res_for_ops)
        ops["passes"] = [
            {"generations": n1, "candidates_tried": int(sum(h.get("tried", 0) for h in hist1)),
             "accepted": int(sum(h.get("accepted", 0) for h in hist1)),
             "milestones": int(sum(1 for m in stitched_ms if m.get("pass") == 1))},
            {"generations": len(hist2), "candidates_tried": int(sum(h.get("tried", 0) for h in hist2)),
             "accepted": int(sum(h.get("accepted", 0) for h in hist2)),
             "milestones": int(sum(1 for m in stitched_ms if m.get("pass") == 2)),
             "resumed": bool(res.get("resumed", False))},
        ]
        ops["pass1_prior_cv"] = prior_cv
        ops["current_prior_cv"] = (res.get("baseline_dev") or {}).get("score")
    else:
        stitched, stitched_ms, ops = None, None, rsi_op_stats(res)
    # copy figures
    figs = []
    for f in sorted(glob.glob(os.path.join(d, "results", "figures", "*.png"))):
        dst = os.path.join(DOCS, "assets", "figures", f"{payload['slug']}_{os.path.basename(f)}")
        shutil.copyfile(f, dst)
        figs.append(os.path.basename(dst))
    spec = res["architecture"]
    names = None
    # recover feature names from model source by import (cheap, static)
    import importlib.util, sys
    spec_mod = importlib.util.spec_from_file_location("run_rsi_" + payload["slug"], os.path.join(d, "run_rsi.py"))
    mod = importlib.util.module_from_spec(spec_mod)
    sys.path.insert(0, ROOT)
    sys.path.insert(0, d)
    spec_mod.loader.exec_module(mod)
    names = list(mod.twin_spec().base_names)
    inter_names = list(mod.twin_spec().inter_names)
    theta = spec["theta"]
    n_main = len(names)
    main_weights = [{"name": n, "weight": float(w)} for n, w in zip(names, theta[1:1 + n_main])]
    inter_weights = [{"name": n, "weight": float(w), "active": bool(g)}
                     for n, w, g in zip(inter_names, theta[1 + n_main:], spec["genes"])]
    # normalise metric names: every organ exposes baseline_r2 / evolved_r2 (cardiomyocyte stores them under *_auroc)
    hm = dict(payload["headline_metrics"])
    if "baseline_r2" not in hm:
        hm["baseline_r2"] = res["baseline"]["r2"]
        hm["evolved_r2"] = res["evolved"]["r2"]
    if "baseline_auroc" in hm and "baseline_auroc_cls" in hm:
        hm["auroc_cls"] = hm.pop("evolved_auroc_cls")
        hm.pop("baseline_auroc_cls", None)
        hm.pop("baseline_auroc", None)
        hm.pop("evolved_auroc", None)
    entry = {
        "index": payload["index"], "slug": payload["slug"], "title": payload["title"], "headline": payload["headline"],
        "summary": payload["summary"], "mechanism": payload["mechanism"], "data": payload["data"],
        "headline_metrics": hm,
        "task": res["task"],
        "baseline": res["baseline"], "evolved": res["evolved"], "gate": res["gate"], "tier": res["tier"],
        "probes": res["probes"], "calibration": res.get("calibration", {}), "conformal": res.get("conformal", {}),
        "active_interactions": spec["active_interactions"],
        "sign_audit": res.get("sign_audit", {}),
        "dedupe": res.get("dedupe", {}),
        "resumed": bool(res.get("resumed", False)),
        "resume_block": res.get("resume_block"),
        "main_weights": main_weights, "inter_weights": [x for x in inter_weights if x["active"]],
        "n_inter_candidates": len(inter_names),
        "history": [{"gen": h["gen"], "best_dev_score": h["best_dev_score"], "n_genes": h["n_genes"],
                     "accepted": h["accepted"], "tried": h["tried"], "sigma": h.get("sigma"),
                     "origin": h.get("origin", ""), "active": h.get("active_interactions", []),
                     **({"pass": h["pass"]} if "pass" in h else {})}
                    for h in (stitched if stitched is not None else res["history"])],
        "history_base_dev": None,
        # ---- continuous RSI record: milestones (major improvements >= +0.01 CV R^2), operators, first principles ----
        "milestones": (stitched_ms if stitched_ms is not None else res.get("milestones", [])),
        "rsi_ops": ops,
        "passes": (ops.get("passes") if isinstance(ops, dict) else None),
        "first_principles": FIRST_PRINCIPLES.get(payload["slug"], {}),
        "figures": figs,
        "curves": traces.get("curves", payload.get("curves", {})),
        "extras": {k: v for k, v in payload.items() if k in ("traces", "top_list", "breakpoints", "niche_top", "screen",
                                                              "decline", "baseline_composition", "niche_grid", "curves")},
    }
    # ---- closed-loop protocol replay (organ 31): the mechanistic cell-state model replayed under
    # named stimuli, exported as thinned traces + stage first-passage times so the site can
    # show the life-cycle reversal without shipping a JS copy of every constant.
    Mmod = getattr(mod, "M", None)
    if Mmod is not None and hasattr(Mmod, "PROTOCOLS") and hasattr(Mmod, "replay"):
        protos = {}
        all_names = list(Mmod.PROTOCOLS) + list(getattr(Mmod, "PRR_PROTOCOLS", {}) or {})
        for pname in all_names:
            rr = Mmod.replay(pname, dt=0.25)
            tr = rr["trace"]
            sl = slice(None, None, 7)   # ~1.75 h plotted sampling; full trace is 0.25 h
            def rnd(arr, k=3):
                return [round(float(x), k) for x in arr[sl]]
            protos[pname] = {
                "times": rr["times"], "rejuvenated": rr["rejuvenated"], "G_end": rr["G_end"], "C_end": rr["C_end"],
                "u_max": rr["u_max"], "N_end": rr.get("N_end"), "tissue": rr.get("tissue", "medusa"),
                "row": {k: round(float(v), 4) for k, v in rr["row"].items()},
                "t": [round(float(x), 1) for x in rr["t"][sl]],
                # headline tissue pools for the line chart
                "u": rnd(tr["u"]), "M": rnd(tr["M"]), "C": rnd(tr["C"]), "S": rnd(tr["S"]), "G": rnd(tr["G"]), "R": rnd(tr["R"]),
                # cell-type composition for the stacked chart
                "ct": {k: rnd(tr[k]) for k in ("mus", "epi", "gas", "cni", "neu", "gla", "ic", "k1a", "k1b", "k0", "k3", "k4", "k8", "sto", "poly") if k in tr},
            }
        entry["protocols"] = protos
        entry["model_params"] = dict(getattr(Mmod, "P0", {}))
        entry["model_axes"] = list(getattr(Mmod, "DIM", []))
        entry["model_ctrl"] = dict(getattr(Mmod, "CTRL", {}))
        entry["model_medusa"] = dict(getattr(Mmod, "MEDUSA", {}))
        entry["model_prr_init"] = dict(getattr(Mmod, "PRR_INIT", {}))
    # ---- held-out multi-regime benchmark (frozen suite; results/benchmark_result.json) ----
    bm_path = os.path.join(d, "results", "benchmark_summary.json")
    bm_full = os.path.join(d, "results", "benchmark_result.json")
    if os.path.exists(bm_path):
        try:
            bm = json.load(open(bm_path))
            if os.path.exists(bm_full):
                full = json.load(open(bm_full))
                bm["regime_full"] = full.get("regime_desc", {})
                bm["library_iid"] = full.get("library_iid")
                tw = full.get("twin", {})
                bm["auxiliary_detail"] = tw.get("auxiliary", {})
                bm["decisions"] = tw.get("decisions", {})
            entry["benchmark"] = bm
            entry["tier"] = bm.get("tier") or entry["tier"]
            entry["library_tier"] = res.get("library_tier", res.get("tier"))
            # keep the headline metrics in sync with the benchmark-decided tier
            if "headline_metrics" in entry and isinstance(entry["headline_metrics"], dict):
                entry["headline_metrics"]["tier"] = entry["tier"]
                entry["headline_metrics"]["benchmark_B"] = (bm.get("headline") or {}).get("B")
        except Exception as exc:
            print("benchmark export failed for", slug_dir, exc)
    # compute baseline dev score for history plot
    try:
        base_dev = None
        hb = res.get("baseline", {})
        # use the first history point's parent (baseline) score = not stored; approximate with test baseline
        bd = res.get("baseline_dev") or {}
        entry["history_base_dev"] = bd.get("score", hb.get("score"))
    except Exception:
        pass
    # milestones: thin active interaction lists to keep the payload light
    for ms in entry["milestones"]:
        ms["n_active"] = len(ms.get("active_interactions", []))
        if "score" not in ms:
            ms["score"] = ms.get("dev_score")
    # keep curves small: thin long point lists
    def thin(obj, max_len=140):
        if isinstance(obj, list) and len(obj) > max_len and all(isinstance(x, (int, float)) for x in obj):
            step = max(1, len(obj) // max_len)
            return obj[::step]
        if isinstance(obj, list):
            return [thin(x, max_len) for x in obj]
        if isinstance(obj, dict):
            return {k: thin(v, max_len) for k, v in obj.items()}
        return obj
    entry["curves"] = thin(entry["curves"])
    entry["extras"] = thin(entry["extras"])
    out["organs"].append(entry)

out["organs"].sort(key=lambda o: o["index"])


def sanitize(obj):
    """Replace non-finite floats (NaN/Inf) with None so the output is strict JSON."""
    import math
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {k: sanitize(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize(v) for v in obj]
    return obj


out = sanitize(out)
with open(os.path.join(DOCS, "data.json"), "w", encoding="utf-8") as f:
    json.dump(out, f, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
print("wrote docs/data.json:", os.path.getsize(os.path.join(DOCS, "data.json")) // 1024, "KB;", len(out["organs"]), "organs")
for o in out["organs"]:
    hm = o["headline_metrics"]
    print(f"  {o['index']:2d} {o['title']:36s} tier={o['tier']} r2 {hm['baseline_r2']:.3f} -> {hm['evolved_r2']:.3f}  figs={len(o['figures'])} active={o['active_interactions']}")
