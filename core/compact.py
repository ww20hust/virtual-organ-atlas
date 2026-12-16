"""Shared two-pass RSI runner for the compact virtual organs (09-31).

Every organ folder contains:

* ``<organ>_model.py`` -- a vectorised mechanistic simulator of one tissue.
  Module attributes: ``DIM`` (perturbation axes), ``LABEL`` (display names),
  ``SHORT`` (short names for products), ``SIGN`` (physiological prior sign and
  magnitude of each main-effect axis), ``SAMPLE`` (ranges), ``PAIR_DIMS`` (axes
  whose pairwise products are candidate genes), ``TERMS`` (dict name -> array:
  the first-principles candidate terms derived from the governing law),
  ``TERMS_ORDER``, ``simulate(X)`` (ground truth; dict with ``target`` (the
  smooth modelling target), ``raw`` (the reported phenotype), optional
  ``extra``), ``N_SCENARIOS``, ``PROFILE`` and ``TARGET_LABEL``.
* ``run_rsi.py`` -- builds the twin spec and calls ``run_compact``.

Two stacked passes: pass 1 is a fresh verifier-gated search (no audit, no
de-duplication), recorded to ``results/history_pass1.json`` and its kept
architecture to ``results/prev_architecture.json``; pass 2 audits the prior
signs on the calibration folds, masks exact-duplicate candidates and resumes
from the kept architecture.  The web exporter stitches the two histories.
"""
from __future__ import annotations

import json
import os
import sys

try:  # line-buffered logs when stdout is redirected to a file
    sys.stdout.reconfigure(line_buffering=True)
except Exception:
    pass
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from core.metrics import ensure_dir, save_json, spearman
from core.rsi import RSIConfig, evolve
from core.twin import StructuredTwin, TwinSpec


# ----------------------------------------------------------------------------- sampling
def sample_X(model, n, seed):
    rng = np.random.default_rng(seed)
    cols = []
    for d in model.DIM:
        lo, hi, mode = model.SAMPLE[d]
        if mode == "log":
            v = np.exp(rng.uniform(np.log(lo), np.log(hi), size=n))
        else:
            v = rng.uniform(lo, hi, size=n)
        cols.append(v)
    return np.stack(cols, axis=1)


# ----------------------------------------------------------------------------- twin spec
def build_spec(model, notes="", max_active_genes=8, task="regression"):
    DIM = model.DIM
    labels = [model.LABEL[d] for d in DIM]
    mags = np.array([float(model.SIGN[d]) for d in DIM])
    sign = np.sign(mags)
    prior_w = mags.copy()
    ix = {d: i for i, d in enumerate(DIM)}
    pairs, pnames = [], []
    pd = list(model.PAIR_DIMS)
    for a in range(len(pd)):
        for b in range(a + 1, len(pd)):
            da, db = pd[a], pd[b]
            pairs.append((ix[da], ix[db]))
            pnames.append(f"{model.SHORT[da]} x {model.SHORT[db]}")
    inter_names = pnames + [nm for nm in model.TERMS_ORDER]

    def base_fn(X):
        return X

    def _inter_raw(X):
        cols = [X[:, i] * X[:, j] for i, j in pairs]
        t = model.TERMS_FN(X)
        cols += [np.asarray(t[nm], float) for nm in model.TERMS_ORDER]
        M_ = np.stack(cols, axis=1)
        # a candidate term can leave its domain at synthetic corners (log of a non-positive
        # intermediate, a negative base raised to a fractional power).  Such entries are
        # non-physical values of that hypothesis, never evidence: replace them by 0 on the
        # normalised scale (the term carries no information there) instead of poisoning a fit.
        if not np.all(np.isfinite(M_)):
            M_ = np.nan_to_num(M_, nan=0.0, posinf=0.0, neginf=0.0)
        return M_

    # the engine calls inter_fn on the same matrices (calibration pool, folds, splits)
    # thousands of times inside the CV sweeps; memoise exact array contents.
    import hashlib
    _memo = {"key": None, "val": None}

    def inter_fn(X):
        key = (X.shape, hashlib.blake2b(np.ascontiguousarray(X, dtype=np.float64).tobytes(), digest_size=16).digest())
        if _memo["key"] == key:
            return _memo["val"]
        val = _inter_raw(X)
        _memo["key"], _memo["val"] = key, val
        return val

    return TwinSpec(
        slug=model.SLUG, title=model.TITLE, slug_zh=model.SLUG_ZH,
        base_fn=base_fn, base_names=labels, inter_fn=inter_fn, inter_names=inter_names,
        base_sign=sign, task=task, prior_w=prior_w, prior_b=0.0,
        max_active_genes=max_active_genes, raw_feature_names=DIM, notes=notes,
    )


def _config(seed, init_genome=None, init_genes=None, sign_audit=False, dedupe=False,
            complexity_penalty=0.003, quick=False):
    return RSIConfig(
        generations=12 if quick else 120, candidates_per_gen=28,
        bootstrap_ensemble=40, permutation_probe=24 if quick else 120,
        seed=seed, verbose=True, init_genome=init_genome, complexity_penalty=complexity_penalty,
        reheat_every=40, residual_scan_prob=0.35, crossover_prob=0.06, swap_prob=0.06,
        milestone_gain=0.01, cv_folds=5, cv_repeats=2, beam_width=3,
        ridge_grid=(1e-3, 1e-2, 1e-1, 1.0), verify_scan_every=1, conformal_level=0.90,
        sign_audit=sign_audit, dedupe_candidates=dedupe, init_genes=init_genes,
        # benchmark-regime verifier: PC-block grouped folds + synthetic corner folds + CVaR objective
        group_cv=True, cvar_weight=0.5, cvar_alpha=0.2, aug_weight=1.0, aug_fold_weight=0.25,
    )


def _split(X):
    rng = np.random.default_rng(7)
    perm = rng.permutation(len(X))
    n_tr, n_dev = int(0.55 * len(X)), int(0.15 * len(X))
    idx_tr, idx_dev, idx_te = perm[:n_tr], perm[n_tr:n_tr + n_dev], perm[n_tr + n_dev:]
    return idx_tr, idx_dev, idx_te


def _profile_curves(model):
    """Sweep the organ's primary response axis at three settings of a modifier axis."""
    if getattr(model, "PROFILE", None) is None:
        return {}
    ax, mod, levels = model.PROFILE
    ix_a, ix_m = model.DIM.index(ax), model.DIM.index(mod)
    lo, hi, mode = model.SAMPLE[ax]
    grid = np.exp(np.linspace(np.log(lo), np.log(hi), 32)) if mode == "log" else np.linspace(lo, hi, 32)
    # reference values: geometric / arithmetic mid-point of every axis
    ref = np.array([np.sqrt(model.SAMPLE[d][0] * model.SAMPLE[d][1]) if model.SAMPLE[d][2] == "log"
                    else 0.5 * (model.SAMPLE[d][0] + model.SAMPLE[d][1]) for d in model.DIM])
    curves = {}
    for lv in levels:
        Xc = np.tile(ref, (len(grid), 1))
        Xc[:, ix_a] = grid
        Xc[:, ix_m] = lv
        out = model.simulate(Xc)
        curves[f"{model.SHORT[mod]} = {lv:g}"] = {"x": np.round(grid, 4).tolist(),
                                                   "y": np.round(np.asarray(out["target"], float), 4).tolist()}
    return curves


def run_compact(HERE, model, index, seed, headline, summary, mechanism, data_source,
                notes="", extra_metrics=None, complexity_penalty=0.003, quick=False,
                verbose=True):
    out_dir = os.path.join(HERE, "results")
    data_dir = ensure_dir(os.path.join(HERE, "data"))
    ensure_dir(out_dir)
    fig_dir = ensure_dir(os.path.join(out_dir, "figures"))

    n = 500 if quick else int(getattr(model, "N_SCENARIOS", 2400))
    cache = os.path.join(data_dir, "library.npy")
    if os.path.exists(cache) and not quick:
        blob = np.load(cache, allow_pickle=True).item()
        X = blob["X"]
        print(f"loaded cached library: {len(X)} scenarios")
    else:
        t0 = time.time()
        X = sample_X(model, n, seed + 1000)
        np.save(cache, {"X": X}, allow_pickle=True)
        print(f"sampled {n} scenarios in {time.time() - t0:.2f}s")
    t0 = time.time()
    out = model.simulate(X)
    y = np.asarray(out["target"], float)
    raw = np.asarray(out.get("raw", y), float)
    print(f"simulated {n} scenarios in {time.time() - t0:.2f}s | target mean={y.mean():.3f} sd={y.std():.3f} "
          f"range=[{y.min():.3f}, {y.max():.3f}]")

    idx_tr, idx_dev, idx_te = _split(X)
    data = {"X_train": X[idx_tr], "y_train": y[idx_tr], "X_dev": X[idx_dev], "y_dev": y[idx_dev],
            "X_test": X[idx_te], "y_test": y[idx_te]}

    # ---------------- verifier-only synthetic corners (never part of the frozen benchmark) ----------------
    from core import benchmark as _bench
    n_aug = 12 if quick else int(AUG_CORNERS)
    X_aug, y_aug = _bench.compact_aug_dataset(model, n=n_aug, seed=seed + 7717)
    data["X_aug"] = X_aug; data["y_aug"] = y_aug
    print(f"verifier corners: {len(X_aug)} synthetic scenarios beyond the library range (seed {seed + 7717})")

    # ---------------- pass 1: fresh verifier-gated search (no audit, no de-duplication) ----------------
    spec1 = _bench.extend_spec(build_spec(model, notes=notes), X[idx_tr])
    twin1 = StructuredTwin(spec1, X[idx_tr])
    genes0 = np.zeros(twin1.q)
    th0 = twin1.fit_closed_form(genes0, X[idx_tr], y[idx_tr], ridge=1e-2)
    print("baseline sign-constrained linear (train-fit) dev:", {k: round(v, 4) for k, v in twin1.score(th0, genes0, X[idx_dev], y[idx_dev]).items()})
    cfg1 = _config(seed, init_genome=(th0, genes0), sign_audit=False, dedupe=False,
                   complexity_penalty=complexity_penalty, quick=quick)
    res1, best1, _, _ = evolve(twin1, data, cfg1, out_dir=None)
    print(f"[pass 1] tier={res1['tier']} R2 {res1['baseline']['r2']:.4f} -> {res1['evolved']['r2']:.4f} active={res1['architecture']['active_interactions']}")
    save_json({"note": "Recorded history of the first pass (fresh search, no prior-sign audit, no de-duplication) of this organ. "
                       "The exporter stitches it before results/rsi_result.json history to form one continuous RSI record; "
                       "generations are renumbered 1..N.",
               "n_gens": len(res1["history"]), "prior_cv": float(res1["baseline_dev"]["score"]),
               "history": res1["history"]}, os.path.join(out_dir, "history_pass1.json"))
    save_json({"note": "Architecture kept by the first pass. The next pass resumes from these genes "
                       "(weights refitted on train; only the verifier decides whether it beats the prior).",
               "n_genes_named": len(res1["architecture"]["genes"]),
               "active_interactions": res1["architecture"]["active_interactions"],
               "genes": res1["architecture"]["genes"],
               "test_r2": float(res1["evolved"]["r2"]), "tier": res1["tier"]},
              os.path.join(out_dir, "prev_architecture.json"))
    prev_genes = res1["architecture"]["genes"]

    # ---------------- pass 2: prior-sign audit, candidate de-duplication, resume ----------------
    spec2 = _bench.extend_spec(build_spec(model, notes=notes), X[idx_tr])
    twin2 = StructuredTwin(spec2, X[idx_tr])
    cfg2 = _config(seed + 500, init_genome=(th0, genes0), init_genes=prev_genes,
                   sign_audit=True, dedupe=True, complexity_penalty=complexity_penalty, quick=quick)
    res, best, (th0b, g0b), th_boot = evolve(twin2, data, cfg2, out_dir=out_dir)
    print(f"\n== {model.TITLE} RSI ==")
    print("tier:", res["tier"], "| baseline R2:", round(res["baseline"]["r2"], 4), "-> evolved R2:", round(res["evolved"]["r2"], 4),
          "| gate delta:", round(res["gate"]["delta_mean"], 4), "| perm pass rate:", res["probes"]["permutation_pass_rate"])
    print("active interactions:", res["architecture"]["active_interactions"])

    # ---------------- whole-library ranking + figures ----------------
    pred_all = np.asarray(twin2.predict(best["theta"], best["genes"], X), float)
    rho_all = float(spearman(y, pred_all))
    rho_test = float(spearman(y[idx_te], pred_all[idx_te]))
    pred_test = np.asarray(twin2.predict(best["theta"], best["genes"], X[idx_te]), float)
    curves = _profile_curves(model)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    hist1, hist2 = res1["history"], res["history"]
    stitched = [h["best_dev_score"] for h in hist1 + hist2]
    n1 = len(hist1)
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6), dpi=140)
    axes[0].plot(range(1, len(stitched) + 1), stitched, color="#1a73e8", lw=1.8)
    axes[0].axvline(n1 + 0.5, color="#94a3b8", ls=":", lw=1)
    axes[0].axhline(res["baseline_dev"]["score"], color="#94a3b8", ls="--", lw=1)
    axes[0].set(xlabel="RSI generation (two stacked passes)", ylabel="Cross-validated R²", title="Verifier-gated evolution")
    axes[0].spines[["top", "right"]].set_visible(False)
    axes[1].plot([0, 1], [res["baseline"]["r2"], res["evolved"]["r2"]], "o-", color="#0f766e", lw=2)
    axes[1].set_xticks([0, 1]); axes[1].set_xticklabels(["Sign-constrained linear", "Evolved twin"])
    axes[1].set(ylabel="Held-out R²", title=f"{model.TITLE}: held-out prediction")
    axes[1].spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(os.path.join(fig_dir, "rsi_summary.png")); plt.close(fig)

    fig, ax = plt.subplots(figsize=(5.4, 4.6), dpi=140)
    ax.scatter(y[idx_te], pred_test, s=10, alpha=0.6)
    ax.set(xlabel=f"Simulator: {getattr(model, 'TARGET_LABEL', 'target')}", ylabel="Twin prediction",
           title=f"Held-out scenarios (ρ = {rho_test:.2f})")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(os.path.join(fig_dir, "pred_vs_true.png")); plt.close(fig)

    if curves:
        fig, ax = plt.subplots(figsize=(6.2, 4.0), dpi=140)
        for nm, c in curves.items():
            ax.plot(c["x"], c["y"], lw=1.8, label=nm)
        ax.set(xlabel=model.LABEL.get(getattr(model, "PROFILE", ("", "", []))[0], ""),
               ylabel=getattr(model, "TARGET_LABEL", "target"), title=f"{model.TITLE}: response profile")
        ax.legend(fontsize=8, frameon=False)
        ax.spines[["top", "right"]].set_visible(False)
        fig.tight_layout(); fig.savefig(os.path.join(fig_dir, "response_profile.png")); plt.close(fig)

    hm = {"baseline_r2": res["baseline"]["r2"], "evolved_r2": res["evolved"]["r2"],
          "delta": res["gate"]["delta_mean"], "ci": [res["gate"]["ci_low"], res["gate"]["ci_high"]],
          "tier": res["tier"], "n_genes": res["evolved"]["n_genes"], "n_scenarios": len(X),
          "spearman_all": rho_all, "spearman_test": rho_test}
    rft = getattr(model, "raw_from_target", None)
    if rft is not None:
        try:
            rp = np.asarray(rft(pred_all), float)
            rho_raw = float(spearman(raw, rp))
            rho_raw_test = float(spearman(raw[idx_te], rp[idx_te]))
            hm["spearman_raw"] = rho_raw
            hm["spearman_raw_test"] = rho_raw_test
        except Exception:
            pass
    if extra_metrics is not None:
        hm.update(extra_metrics(res, X, y, raw, out, idx_te, pred_all))

    # ---------------- frozen held-out benchmark (multi-regime, multi-output, baselines) ----------------
    bm = _evaluate_benchmark(HERE, model, twin2, best, th0b, g0b, th_boot, X, y, idx_tr, idx_dev, out_dir, res, seed)
    if bm is not None:
        from core.benchmark import summarise_for_web
        hm["benchmark"] = summarise_for_web(bm)
        # the frozen benchmark decides the shipped tier; evolve() may have read a previous run's
        # benchmark_result.json before it was overwritten, so sync the in-memory result here.
        res["library_tier"] = res.get("library_tier", res.get("tier"))
        res["tier"] = bm.get("tier") or res.get("tier")
        res["benchmark"] = {"B": bm["headline"]["B"], "tier": bm.get("tier")}
        hm["tier"] = res["tier"]

    res_public = {k: v for k, v in res.items() if not k.startswith("_")}
    payload = {
        "slug": model.SLUG, "title": model.TITLE, "index": index,
        "headline": headline, "summary": summary, "mechanism": mechanism,
        "data": {"source": data_source, "n_scenarios": len(X)},
        "headline_metrics": hm, "curves": curves,
    }
    save_json({**payload, "result": res_public}, os.path.join(out_dir, "web_payload.json"))
    save_json({"curves": curves, "history": res["history"]}, os.path.join(out_dir, "traces.json"))
    save_json({"baseline": res["baseline"], "evolved": res["evolved"], "gate": res["gate"], "tier": res["tier"],
               "probes": res["probes"], "active_interactions": res["architecture"]["active_interactions"],
               "spearman_all": rho_all, "spearman_test": rho_test,
               "training": {"train": len(idx_tr), "dev": len(idx_dev), "test": len(idx_te)}},
              os.path.join(out_dir, "summary.json"))
    return res


AUG_CORNERS = 240   # synthetic corner scenarios for the verifier (fixed count, independent seed)


def _evaluate_benchmark(HERE, model, twin, best, th0, g0, th_boot, X, y, idx_tr, idx_dev, out, res, seed):
    """Score the evolved twin, the prior and black-box baselines on the frozen benchmark suite."""
    import numpy as np
    path = os.path.join(HERE, "data", "benchmark_suite.npz")
    if not os.path.exists(path):
        print("benchmark suite not found (run scripts/build_benchmarks.py); skipping benchmark evaluation")
        return None
    from core import benchmark as B
    try:
        cal = np.concatenate([idx_tr, idx_dev])
        out_cal = model.simulate(X[cal])
        aux_cal = {k: np.asarray(v, float) for k, v in (out_cal.get("extra") or {}).items() if np.ndim(v) == 1}
        rft = getattr(model, "raw_from_target", None)
        if rft is None:
            rft = B.raw_from_target(model.SLUG)
        q_hat = (res.get("conformal") or {}).get("q_hat")
        rng = np.random.default_rng(seed + 5)
        y_perm = rng.permutation(y[idx_tr])
        try:
            th_leak = twin.fit_closed_form(best["genes"], X[idx_tr], y_perm, ridge=1e-2)
        except Exception:
            th_leak = None
        kw = {}
        if getattr(model, "PROTOCOLS", None) is not None:
            from core.benchmark import load_protocols
            _pr = load_protocols(HERE)
            if _pr is not None:
                import importlib.util
                _sp = importlib.util.spec_from_file_location("pfx_" + model.SLUG, os.path.join(HERE, "jellyfish_model.py"))
                _JM = importlib.util.module_from_spec(_sp); _sp.loader.exec_module(_JM)
                _G = []
                for _p in _pr["protocols"]:
                    try:
                        _G.append(float(_JM.replay(_p, dt=0.25)["G_end"]))
                    except Exception:
                        _G.append(float("nan"))
                _pr = dict(_pr); _pr["G_end"] = _G
                kw["protocols"] = _pr
        bm = B.evaluate(HERE, twin, best["theta"], best["genes"], th0, g0, X[cal], y[cal], aux_cal=aux_cal,
                        q_hat=q_hat, th_boot=th_boot, leak_theta=th_leak, seed=seed, rft=rft, **kw)
        bm["library_iid"] = {"baseline_r2": float(res["baseline"]["r2"]), "evolved_r2": float(res["evolved"]["r2"]),
                             "gate_delta": float(res["gate"]["delta_mean"])}
        from core.metrics import save_json
        save_json(bm, os.path.join(out, "benchmark_result.json"))
        save_json(B.summarise_for_web(bm), os.path.join(out, "benchmark_summary.json"))
        # the frozen benchmark decides the shipped tier; keep the library-split tier beside it
        _rp = os.path.join(out, "rsi_result.json")
        if os.path.exists(_rp):
            _r = json.load(open(_rp))
            _r["library_tier"] = _r.get("library_tier", _r.get("tier"))
            _r["tier"] = bm.get("tier") or _r.get("tier")
            _r["benchmark"] = {"B": bm["headline"]["B"], "tier": bm.get("tier")}
            save_json(_r, _rp)
        tw = bm["twin"]
        print(f"[benchmark] B={bm['headline']['B']:.4f}  R2 iid={tw['r2_iid']:.3f}  non-iid mean={tw['r2_mean_non_iid']:.3f}  "
              f"extrap={tw['r2_extrap']:.3f}  worst={tw['r2_worst']:.3f} ({tw['worst_regime']})  aux best={tw['aux_best_spearman']}  "
              f"prior B={bm['headline']['prior_B']:.4f}  baselines B={ {k: round(v,3) for k,v in bm['headline']['baselines_B'].items()} }  "
              f"benchmark tier={bm.get('tier')}")
        bm["_twin"] = twin
        return bm
    except Exception as exc:  # keep the RSI result even if the benchmark step fails
        import traceback
        traceback.print_exc()
        print("benchmark evaluation failed:", exc)
        return None
