"""Regenerate the README tables and the numbers quoted around them from the final results.

Source of truth: docs/data.json (written by scripts/export_web_data.py from every organ's
results/rsi_result.json, web_payload.json and benchmark_result.json).

Blocks rewritten in README.md (delimited by HTML comment markers so re-running is idempotent):
  ORG_TABLES_BEGIN/END  - the two organ tables (01-08, 09-31): library-split numbers + tier + extra readouts
  LIBSPLIT_PARA_BEGIN/END - the paragraph describing the library-split read-out and its tiers
  BENCH_TABLE_BEGIN/END - the benchmark results table for all 31 organs
  BENCH_STATS_BEGIN/END - the benchmark summary sentence (tiers, beats prior, beats baselines)

The organ name/description cell of the tables is preserved from the existing README rows.
Usage:  python scripts/update_readme_tables.py [--dry]
"""
from __future__ import annotations

import json
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
README = os.path.join(ROOT, "README.md")

B = {k: "<!-- %s_BEGIN -->" % k for k in ("ORG_TABLES", "LIBSPLIT_PARA", "BENCH_TABLE", "BENCH_STATS")}
E = {k: "<!-- %s_END -->" % k for k in B}


def replace_or_insert(txt, key, block, anchor_regex=None, before_anchor=True):
    if B[key] in txt and E[key] in txt:
        a = txt.index(B[key]); b = txt.index(E[key]) + len(E[key])
        return txt[:a] + block + txt[b:]
    if anchor_regex is not None:
        m = re.search(anchor_regex, txt, flags=re.S)
        if m:
            pos = m.start() if before_anchor else m.end()
            return txt[:pos] + block + "\n\n" + txt[pos:]
    raise SystemExit("anchor for %s not found" % key)


def extra_readouts(o):
    """Extra-readout cell: only the numbers this organ's runner computes beyond the target R2."""
    hm = o["headline_metrics"]; r = o; idx = o["index"]
    parts = []
    rel = (r.get("sign_audit") or {}).get("released") or []
    if rel:
        names = ", ".join(x["axis"] for x in rel)
        if idx == 31:
            names = names.replace("hdac", "HDACi")
        if len(rel) == 1:
            parts.append("1 sign prior released (%s)" % names)
        else:
            parts.append("%d sign priors released (%s)" % (len(rel), names))
    if "evolved_auroc_cls" in hm:
        parts.append("arrhythmogenic AUROC %.3f (prior %.3f)" % (hm["evolved_auroc_cls"], hm["baseline_auroc_cls"]))
    elif "niche_spearman" in hm:
        parts.append("niche ranking ρ %.3f" % hm["niche_spearman"])
    elif "self_sustaining_auroc" in hm:
        parts.append("self-sustaining AUROC %.3f" % hm["self_sustaining_auroc"])
    elif "responder_auroc" in hm:
        parts.append("responder AUROC %.3f" % hm["responder_auroc"])
    elif "brier" in hm:
        parts.append("Brier %.4f, ECE %.3f" % (hm["brier"], hm["ece"]))
    elif "spearman_test" in hm and "spearman_raw_test" in hm:
        slug = o["slug"]
        label = {
            "kidney_nephron": "raw Na rank ρ", "bone_remodeling": "raw balance ρ", "epidermal_barrier": "raw TEWL rank ρ",
            "platelet_hemostasis": "raw occlusion-time ρ", "erythrocyte_oxygen": "raw VO₂ rank ρ",
            "skeletal_muscle": "raw force ρ", "white_adipocyte": "raw FFA-flux ρ", "melanocyte": "raw melanin ρ",
            "photoreceptor": "raw dark-current ρ", "hair_follicle": "raw growth rank ρ", "neutrophil": "raw clearance ρ",
            "vascular_endothelium": "raw albumin-permeability ρ", "thyroid_follicle": "raw T4+T3 ρ",
            "dopaminergic_neuron": "raw release ρ", "sperm_motility": "raw motility ρ", "cochlear_hair_cell": "raw gain ρ",
            "parietal_cell": "raw acid rank ρ", "chondrocyte_cartilage": "raw matrix-balance ρ",
            "enteric_neuron": "raw force ρ", "mast_cell": "raw mediator ρ", "pancreatic_acinar": "raw enzyme ρ",
            "olfactory_neuron": "raw current ρ", "jellyfish_reversal": "raw polyp tissue ρ",
        }.get(slug, "raw ρ")
        parts.append("%s %.3f" % (label, hm["spearman_raw_test"]))
    elif slug_has := (o["slug"] == "gut_epithelium"):
        parts.append("risk-ranking ρ %.3f (test %.3f)" % (hm["spearman_all"], hm["spearman_test"]))
    cov = (r.get("conformal") or {}).get("coverage_test")
    if cov is not None:
        parts.append(("90 %% interval coverage %.2f" % cov) if idx <= 8 else ("coverage %.2f" % cov))
    ms = sum(1 for m in o["milestones"] if m.get("pass", 0) != 0)
    parts.append("%d ★" % ms)
    if idx == 31:
        npro = len(o.get("protocols") or {}) or 36
        parts.append("closed-loop replay (%d protocols, 7 days)" % npro)
    return " · ".join(parts)


def build_tables(d, desc):
    rows_a, rows_b = [], []
    for o in d["organs"]:
        idx = o["index"]; r = o; hm = o["headline_metrics"]
        g = r["gate"]
        dmean = g["delta_mean"]
        delta = "%s%.3f [%.3f, %.3f]" % ("+" if dmean >= 0 else "−", abs(dmean), g["ci_low"], g["ci_high"])
        lib_tier = o.get("library_tier") or r.get("library_tier") or r.get("tier")
        tcell = ("**%s**" % lib_tier) if lib_tier == "A" else lib_tier
        ncand = o.get("n_inter_candidates") or len(r.get("architecture", {}).get("genes", []))
        row = "| %d | %s | %s | %.3f | %.3f | %s | %d / %s | %s | %s |" % (
            idx, desc.get(idx, "**%s**" % o["title"]), format(int(o["data"]["n_scenarios"]), ","),
            r["baseline"]["r2"], r["evolved"]["r2"], delta, r["evolved"]["n_genes"], ncand, tcell, extra_readouts(o))
        (rows_a if idx <= 8 else rows_b).append(row)
    hdr = ("| # | Organ | Perturbation library | Prior R² | Evolved R² | Δ R² [95% CI] | Genes kept | Tier | Extra readouts |\n"
           "|---|-------|---------------------:|---------:|-----------:|--------------:|-----------:|:----:|----------------|")
    sub = "\n#### Organs 09–31 — added under the same protocol (prior → evolved, held-out library-split test split)\n"
    block = "\n".join([B["ORG_TABLES"], hdr] + rows_a + [sub, hdr] + rows_b + [E["ORG_TABLES"]])
    return block


def stats(d):
    org = d["organs"]
    def RES(o):
        return o["result"] if "result" in o else o
    bm_org = [o for o in org if o.get("benchmark")]
    h = [o["benchmark"]["headline"] for o in bm_org]
    s = {}
    s["n"] = len(bm_org)
    s["tiers"] = {k: sum(1 for o in bm_org if o["tier"] == k) for k in "ABCD"}
    s["lib_tiers"] = {k: sum(1 for o in org if (o.get("library_tier") or RES(o).get("tier")) == k) for k in "ABCD"}
    s["beat_prior"] = sum(1 for o in bm_org if o["benchmark"]["headline"]["B"] > o["benchmark"]["headline"]["prior_B"])
    s["n_bl"] = sum(1 for o in bm_org if o["benchmark"]["headline"].get("baselines_B"))
    s["beat_bl"] = 0
    for o in bm_org:
        bb = o["benchmark"]["headline"].get("baselines_B") or {}
        vs = [v for v in bb.values() if v is not None]
        if vs and o["benchmark"]["headline"]["B"] > max(vs):
            s["beat_bl"] += 1
    s["beat_ext"] = 0
    for o in bm_org:
        be = (o["benchmark"]["headline"].get("baselines_r2_extrap") or {}).get("hist_gb")
        tw = o["benchmark"].get("headline", {})
        if be is not None and tw.get("r2_extrap") is not None and tw["r2_extrap"] > be:
            s["beat_ext"] += 1
    # twin beats ridge on extrap
    s["beat_ext_ridge"] = sum(1 for o in bm_org if ((o["benchmark"]["headline"].get("baselines_r2_extrap") or {}).get("ridge_linear") is not None and o["benchmark"]["headline"]["r2_extrap"] > o["benchmark"]["headline"]["baselines_r2_extrap"]["ridge_linear"]))
    Bs = [x["B"] for x in h]
    s["B_min"], s["B_max"] = min(Bs), max(Bs)
    ex = [x["r2_extrap"] for x in h if x.get("r2_extrap") is not None]
    s["ext_min"], s["ext_max"] = min(ex), max(ex)
    wo = [x["r2_worst"] for x in h if x.get("r2_worst") is not None]
    s["worst_min"], s["worst_max"] = min(wo), max(wo)
    au = [x["aux_best_spearman"] for x in h if x.get("aux_best_spearman") is not None]
    s["aux_min"], s["aux_max"] = min(au), max(au)
    s["iid_min"] = min(x["r2_iid"] for x in h); s["iid_max"] = max(x["r2_iid"] for x in h)
    s["non_min"] = min(x["r2_mean_non_iid"] for x in h); s["non_max"] = max(x["r2_mean_non_iid"] for x in h)
    s["n_scen"] = sum(o["benchmark"].get("n_benchmark", 0) for o in bm_org)
    s["n_reg"] = sum(o["benchmark"].get("n_regimes", 0) for o in bm_org)
    s["n_sat"] = sum(sum(1 for v in o["benchmark"]["regimes"].values() if v.get("saturated")) for o in bm_org)
    s["n_sat_org"] = sum(1 for o in bm_org if any(v.get("saturated") for v in o["benchmark"]["regimes"].values()))
    s["gate_sig"] = sum(1 for o in bm_org if (o["benchmark"].get("gate") or {}).get("significant"))
    s["probe_max"] = max((o["benchmark"].get("probes") or {}).get("permutation_pass_rate", 0) for o in bm_org)
    s["probe_ok"] = sum(1 for o in bm_org if (o["benchmark"].get("probes") or {}).get("permutation_pass_rate", 0) <= 0.10 and not (o["benchmark"].get("probes") or {}).get("leakage_flag"))
    s["cov"] = sorted((RES(o).get("conformal") or {}).get("coverage_test") for o in org if (RES(o).get("conformal") or {}).get("coverage_test") is not None)
    s["perm"] = max(RES(o)["probes"]["permutation_pass_rate"] for o in org)
    leaks = [RES(o)["probes"]["leakage_delta"] for o in org]
    s["leak_min"], s["leak_max"] = min(leaks), max(leaks)
    ev = [RES(o)["evolved"]["r2"] for o in org]
    pr = [RES(o)["baseline"]["r2"] for o in org]
    s["ev_min"], s["ev_max"] = min(ev), max(ev)
    s["pr_min"], s["pr_max"] = min(pr), max(pr)
    dmean = [RES(o)["gate"]["delta_mean"] for o in org]
    s["d_min"], s["d_max"] = min(dmean), max(dmean)
    s["ci_low_min"] = min(RES(o)["gate"]["ci_low"] for o in org)
    s["sig"] = sum(1 for o in org if RES(o)["gate"].get("significant"))
    s["n_milestones"] = sum(1 for o in org for m in o["milestones"] if m.get("pass", 0) != 0)
    s["n_lib_iid_r2_min"] = min((o["benchmark"].get("library_iid") or {}).get("r2", 9) for o in bm_org)
    return s


def build_libsplit_para(d, s):
    p = ("All R² values in the two tables above are on the untouched library-split test set (30 %% of each organ's library; 55 %% train, 15 %% dev; train + dev is the calibration pool). "
         "This is the original read-out, kept for continuity as the **library-split tier** (`library_tier`); the tier the site shows is the benchmark-gated one. "
         "The verifier inside RSI is no longer repeated random 5-fold CV — it is 12 block-grouped folds (10 principal-component quantile blocks in two orientations and 2 synthetic corner folds), a worst-fold objective (mean of block folds, corner folds and CVaR₂₀ over all 12) and weights refit on train plus the synthetic corners (see the benchmark section below). "
         "On the library split the gate is significant on %d of 31 organs, the label-permutation probe (refit on 120 draws of permuted calibration labels) fires at most %.1f %% of the time, the leakage probe is clear on all 31 (leakage Δ %.2f to %.2f), and the 90 %% cross-conformal interval covers %.2f–%.2f of held-out scenarios (median %.2f; q̂ pooled from out-of-fold residuals of the corner-augmented block folds). "
         "Library-split tiers: %d A, %d B, %d C, %d D. "
         "On the frozen multi-regime benchmark the tier counts are %d A, %d B, %d C, %d D — that is the tier used on the site and in the benchmark table below."
         % (s["sig"], 100 * s["perm"], s["leak_min"], s["leak_max"], s["cov"][0], s["cov"][-1], s["cov"][len(s["cov"]) // 2],
            s["lib_tiers"]["A"], s["lib_tiers"]["B"], s["lib_tiers"]["C"], s["lib_tiers"]["D"],
            s["tiers"]["A"], s["tiers"]["B"], s["tiers"]["C"], s["tiers"]["D"]))
    return "\n".join([B["LIBSPLIT_PARA"], p, E["LIBSPLIT_PARA"]])


def f3(v):
    if v is None:
        return "–"
    try:
        v = float(v)
    except Exception:
        return "–"
    if v != v:
        return "n/a"
    return "%.3f" % v


SHORT = {
    "cardiomyocyte": "Cardiomyocyte", "hepatocyte": "Hepatocyte", "tumor_immune": "Tumour–immune co-culture",
    "gut_epithelium": "Intestinal epithelium", "alveolus": "Alveolar niche", "beta_cell": "Pancreatic β-cell",
    "oocyte": "Oocyte spindle", "neural_stem_cell": "Neural stem cell", "kidney_nephron": "Renal nephron",
    "bone_remodeling": "Bone remodelling unit", "epidermal_barrier": "Epidermal barrier",
    "platelet_hemostasis": "Platelet plug", "erythrocyte_oxygen": "Erythrocyte O₂ transport",
    "skeletal_muscle": "Skeletal muscle fibre", "white_adipocyte": "White adipocyte", "melanocyte": "Melanocyte",
    "photoreceptor": "Rod photoreceptor", "hair_follicle": "Hair follicle", "neutrophil": "Neutrophil",
    "vascular_endothelium": "Vascular endothelium", "thyroid_follicle": "Thyroid follicular cell",
    "dopaminergic_neuron": "Dopaminergic neuron", "sperm_motility": "Spermatozoon",
    "cochlear_hair_cell": "Cochlear hair cell", "parietal_cell": "Gastric parietal cell",
    "chondrocyte_cartilage": "Articular chondrocyte", "enteric_neuron": "Enteric neuron circuit",
    "mast_cell": "Mast cell", "pancreatic_acinar": "Pancreatic acinar cell",
    "olfactory_neuron": "Olfactory sensory neuron", "jellyfish_reversal": "Turritopsis jellyfish",
}


def build_bench_table(d):
    rows = []
    for o in d["organs"]:
        bm = o.get("benchmark")
        if not bm:
            continue
        h = bm["headline"]; rg = bm["regimes"]
        bl = h.get("baselines_B") or {}
        best_bl = max([v for v in bl.values() if v is not None], default=None)
        tw = o["benchmark"].get("headline", {})
        crit = bm.get("tier_criteria") or {}
        wr = h.get("worst_regime")
        w = rg.get(wr, {}) if wr else {}
        if wr is None or h.get("r2_worst") is None:
            worst_s = "–"
        elif w.get("saturated"):
            worst_s = "sat†"
        else:
            worst_s = "%.2f" % h["r2_worst"]
        aux = h.get("aux_best_spearman")
        rows.append("| %d | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s / %s |" % (
            o["index"], SHORT.get(o["slug"], o["slug"]), f3(h["B"]), f3(h["r2_iid"]), f3(h["r2_mean_non_iid"]),
            f3(h["r2_extrap"]), worst_s, ("%.2f" % aux) if aux is not None else "–",
            f3(h.get("prior_B")), f3(best_bl), f3(bl.get("hist_gb")),
            bm.get("tier", "–"), o.get("library_tier") or o.get("tier")))
    hdr = ("| # | Organ | B | R² iid | mean R² other regimes | R² extrap | worst regime R² | aux ρ | prior B | best baseline B | GBDT B | Tier (benchmark / library) |\n"
           "|---|-------|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|")
    note = ("† The lowest-mean-R² regime is saturated and is excluded from the R² averages (see the pre-registration). "
            "Tier: benchmark-gated tier / library-split tier.")
    return "\n".join([B["BENCH_TABLE"], hdr] + rows + [note, E["BENCH_TABLE"]])


def build_bench_stats(d, s):
    p = ("**Summary across the %d organs.** Headline B ranges %.3f to %.3f (iid R² %.2f–%.2f, mean R² over the other regimes %.2f–%.2f, extrapolation R² %.2f–%.2f, worst scored regime R² %.2f–%.2f, best auxiliary read-out ρ %.2f–%.2f). "
         "The evolved twin beats its sign-constrained prior on B in %d of %d organs. It beats the strongest black-box baseline (gradient-boosted trees, MLP or ridge, whichever is higher) on B in %d of %d organs, and beats the gradient-boosted trees on the extrapolation regime alone in %d of %d. "
         "The paired-bootstrap gate on pooled benchmark losses is significant on %d of %d organs and both probes are clear on %d of %d (permutation pass rate at most %.2f). "
         "%d regimes in %d organs are saturated (their spread is below 10 %% of the iid spread) and are excluded from the R² averages. "
         "Benchmark-gated tiers: **%d A, %d B, %d C, %d D**; under the library-split rule the same twins were %d A, %d B, %d C, %d D."
         % (s["n"], s["B_min"], s["B_max"], s["iid_min"], s["iid_max"], s["non_min"], s["non_max"], s["ext_min"], s["ext_max"],
            s["worst_min"], s["worst_max"], s["aux_min"], s["aux_max"], s["beat_prior"], s["n"], s["beat_bl"], s["n_bl"],
            s["beat_ext"], s["n_bl"], s["gate_sig"], s["n"], s["probe_ok"], s["n"], s["probe_max"], s["n_sat"], s["n_sat_org"],
            s["tiers"]["A"], s["tiers"]["B"], s["tiers"]["C"], s["tiers"]["D"],
            s["lib_tiers"]["A"], s["lib_tiers"]["B"], s["lib_tiers"]["C"], s["lib_tiers"]["D"]))
    return "\n".join([B["BENCH_STATS"], p, E["BENCH_STATS"]])



def build_organ_summaries(txt, d):
    """Rewrite the tail of each numbered organ summary (after the bold 'prior → evolved, Tier' marker)
    from docs/data.json so the quoted numbers, kept terms and released signs match the final run."""
    head_marker = "### Organ summaries (after 240 generations in one continuous record)"
    i = txt.index(head_marker)
    j = txt.index("**Closed-loop protocol replay (organ 31).**", i)
    sec = txt[i:j]
    lines = sec.split("\n")
    out_lines = []
    by_idx = {o["index"]: o for o in d["organs"]}
    for ln in lines:
        m = re.match(r"^(\d+)\. ", ln)
        if not m:
            out_lines.append(ln)
            continue
        idx = int(m.group(1)); o = by_idx[idx]; r = o; hm = o["headline_metrics"]
        mm = re.search(r"\*\*\d\.\d{3} → \d\.\d{3}", ln)
        if not mm:
            out_lines.append(ln); continue
        head = ln[:mm.start()]
        g = r["gate"]; n = r["evolved"]["n_genes"]
        terms = r.get("active_interactions") or []
        kept = ", ".join("`%s`" % x for x in terms)
        tier = r.get("tier"); lib = o.get("library_tier") or r.get("tier")
        parts = ["**%.3f → %.3f, benchmark Tier %s** (library-split tier %s); library-split gate Δ %+.3f [%+.3f, %+.3f]; kept %d term%s: %s." % (
            r["baseline"]["r2"], r["evolved"]["r2"], tier, lib, g["delta_mean"], g["ci_low"], g["ci_high"], n, "" if n == 1 else "s", kept)]
        rel = (r.get("sign_audit") or {}).get("released") or []
        if rel:
            parts.append("Sign audit released %d prior direction%s: %s." % (len(rel), "" if len(rel) == 1 else "s",
                         "; ".join("%s (prior %s→%s, %.3f SD)" % (x["axis"], "+" if x["prior_sign"] > 0 else "−", "+" if x["learned_sign"] > 0 else "−", x["standardised_effect"]) for x in rel)))
        else:
            kept_n = (r.get("sign_audit") or {}).get("kept")
            parts.append("Sign audit confirmed all %s non-zero prior directions." % kept_n if kept_n else "Sign audit confirmed every non-zero prior direction.")
        ex = []
        if "evolved_auroc_cls" in hm: ex.append("arrhythmogenic AUROC %.3f (prior %.3f)" % (hm["evolved_auroc_cls"], hm["baseline_auroc_cls"]))
        if "niche_spearman" in hm: ex.append("27-niche re-test ρ = %.3f" % hm["niche_spearman"])
        if "spearman_all" in hm and "spearman_test" in hm and idx == 4: ex.append("screening rank ρ = %.3f (test %.3f)" % (hm["spearman_all"], hm["spearman_test"]))
        if "self_sustaining_auroc" in hm: ex.append("self-sustaining fibrosis AUROC %.3f" % hm["self_sustaining_auroc"])
        if "responder_auroc" in hm: ex.append("responder AUROC %.3f" % hm["responder_auroc"])
        if "brier" in hm: ex.append("probability-space Brier %.4f, ECE %.3f" % (hm["brier"], hm["ece"]))
        if "spearman_raw_test" in hm:
            sraw, stest = hm.get("spearman_raw"), hm["spearman_raw_test"]
            ex.append("raw-scale rank ρ %.3f (test %.3f)" % (sraw, stest) if abs(sraw - stest) > 0.0005 else "raw-scale rank ρ %.3f on held-out" % stest)
        cov = (r.get("conformal") or {}).get("coverage_test"); qh = (r.get("conformal") or {}).get("q_hat")
        if cov is not None: ex.append("90 %% conformal coverage %.2f (q̂ %.3f)" % (cov, qh))
        if ex:
            ex[0] = ex[0][0].upper() + ex[0][1:]
            parts.append("; ".join(ex) + ".")
        bm = o.get("benchmark")
        if bm:
            h = bm["headline"]
            parts.append("Benchmark headline B %+.3f (prior %+.3f); R² iid %.3f, extrapolation %.3f, worst scored regime %.3f." % (
                h["B"], h["prior_B"], h["r2_iid"], h["r2_extrap"] if h["r2_extrap"] is not None else float("nan"), h["r2_worst"] if h["r2_worst"] is not None else float("nan")))
        ms = sum(1 for x in o["milestones"] if x.get("gen", 0) > 0)
        parts.append(("One ★ milestone." if ms == 1 else "%d ★ milestones." % ms) if ms not in (2, 3) else ("Two ★ milestones." if ms == 2 else "Three ★ milestones."))
        if idx == 8:
            parts.append("Held-out R² is the logit-scale number; the target is nearly bimodal in the simulator, so probability-space calibration is reported alongside.")
        out_lines.append(head + " ".join(parts))
    new_sec = "\n".join(out_lines)
    return txt[:i] + new_sec + txt[j:]


def build_milestone_para(txt, d):
    """Rewrite the 'Every organ's exported history ...' paragraph from docs/data.json."""
    import collections
    org = d["organs"]
    start = txt.index("Every organ's exported `history` (240 generations")
    end = txt.index("\n", start)
    acc = 0; ms = 0; ops = collections.Counter(); genacc = 0
    per_ms = []; per_acc = []
    for o in org:
        a = o["rsi_ops"]["accepted"]; m = sum(1 for x in o.get("milestones", []) if x.get("gen", 0) > 0)
        acc += a; ms += m; per_acc.append(a); per_ms.append(m)
        for h in o["history"]:
            if h.get("accepted", 0) > 0:
                genacc += 1
                ori = h.get("origin", "")
                k = ori.split(":", 2)[1] if ":" in ori else ori
                ops[k] += 1
    opname = {"verifier_sweep": "verifier-guided sweep", "residual_scan": "beam residual scan", "refit+swap_gene": "gene swap",
              "prune": "prune", "refit+add_gene": "refit-add", "crossover": "crossover", "refit+drop_gene": "refit-drop",
              "weight_jitter": "weight jitter", "toggle_gene": "gene toggle"}
    ops_s = ", ".join("%s %d" % (opname.get(k, k), v) for k, v in ops.most_common())
    p = ("Every organ's exported `history` (240 generations: the first pass's recorded history from `results/history_pass1.json` stitched before the latest pass's `results/rsi_result.json` history, renumbered 1–240) and `milestones` list: the audited prior (gen 0) plus each generation where best **cross-validated** R² rose by ≥ +0.01 over the previous milestone. "
         "Each entry records the generation, CV R², gain, gene count, active interactions, the move that produced it and the cumulative candidates tried. "
         "There are **%d milestones** across the 31 continuous records, excluding the gen-0 priors: %d in the first eight organs (%s) and %d in the 23 added organs (%s for organs 09–31 in order), out of **%d accepted moves** (%d in the first eight: %s; %d in organs 09–31: %s). "
         "By operator (generations with at least one move accepted, attributed to the move that produced the new best structure: %d such generations across the %d accepted moves, because some generations accepted more than one move): %s. "
         "The website renders them three ways: ★ markers in the organ-results evolution chart (with a vertical rule where pass 2 resumes), a milestone log on each organ page, and a milestone board on the home page; the live console replays all 240 generations in lockstep and logs `★ gen … +Δ CV …` as it reaches each one. Re-running `scripts/run_all.sh` regenerates `docs/data.json`, so new milestones appear on the site when the data is committed and pushed."
         % (ms, sum(per_ms[:8]), ", ".join(str(x) for x in per_ms[:8]), sum(per_ms[8:]), ", ".join(str(x) for x in per_ms[8:]),
            acc, sum(per_acc[:8]), ", ".join(str(x) for x in per_acc[:8]), sum(per_acc[8:]), ", ".join(str(x) for x in per_acc[8:]), genacc, acc, ops_s))
    return txt[:start] + p + txt[end:]

def main():
    dry = "--dry" in sys.argv
    d = json.load(open(os.path.join(ROOT, "docs", "data.json")))
    s = stats(d)
    if "--stats" in sys.argv:
        print(json.dumps(s, indent=1, default=str))
    txt = open(README).read()
    desc = {}
    for line in txt.splitlines():
        m = re.match(r"^\|\s*(\d+)\s*\|\s*(.*?)\s*\|\s*[\d,]+\s*\|", line)
        if m and int(m.group(1)) not in desc:
            desc[int(m.group(1))] = m.group(2)
    missing = [o["index"] for o in d["organs"] if o["index"] not in desc]
    if missing:
        raise SystemExit("no description for organs %s" % missing)
    t = replace_or_insert(txt, "ORG_TABLES", build_tables(d, desc),
                          anchor_regex=r"\| # \| Organ \| Perturbation library.*?Genes kept \| Tier \| Extra readouts \|\n")
    # drop the now-duplicated old headers/tables by rebuilding from the old section: handled in anchor path only once
    t = replace_or_insert(t, "LIBSPLIT_PARA", build_libsplit_para(d, s), anchor_regex=r"All R² values are on the untouched held-out test split.*?\n")
    t = replace_or_insert(t, "BENCH_STATS", build_bench_stats(d, s),
                          anchor_regex=r"### Results, all 31 organs \(after the re-run with the fixed verifier\)\n\n[^\n]*\n\n")
    t = replace_or_insert(t, "BENCH_TABLE", build_bench_table(d), anchor_regex=r"<!--BENCH_TABLE-->|" + re.escape(B["BENCH_STATS"]))
    if "--no-summaries" not in sys.argv:
        t = build_organ_summaries(t, d)
        t = build_milestone_para(t, d)
    # the table placeholder replacement anchor: insert after the "The table is also in" line if placeholder gone
    print(json.dumps(s, default=str))
    if dry:
        print("DRY: no write")
        return
    open(README, "w").write(t)
    print("README updated")


if __name__ == "__main__":
    main()
