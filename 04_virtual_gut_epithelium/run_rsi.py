"""Virtual intestinal epithelium RSI: environmental-chemical barrier disruption.

Ground truth: the tight-junction turnover / TEER model in ``gut_model.py``.
Each scenario is a chemical exposure defined by its *mode-of-action profile*
(ROS potency, MLCK-activating potency, claudin-2 pore induction, cytotoxicity,
exposure concentration, TJ turnover rate) — a virtual library of 2,400 chemicals
spanning PFAS-, bisphenol-, phthalate-, cadmium- and microplastic-like mechanisms.

Targets predicted by the RSI-evolved twin:
  * TEER nadir (% of baseline over 24 h exposure)  -- primary
  * 24-h TEER AUC (%·h)                              -- integrated barrier insult
  * time to nadir (h)                                -- kinetics

The evolved twin is used to produce a *non-invasive priority screening list* of
chemicals with the highest predicted barrier-disruption risk.
"""
from __future__ import annotations

import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

from core.metrics import ensure_dir, save_json, auroc, r2_score, spearman
from core.rsi import RSIConfig, evolve
from core.twin import StructuredTwin, TwinSpec

DIM = ["log_conc", "ros_potency", "mlck_potency", "pore_induction", "cytotoxicity",
       "k_int_occ", "k_int_zo1", "k_int_cldn", "claudin2_alpha", "rbase", "cldn2_kd", "ros_clearance"]
DIM_LABEL = {
    "log_conc": "exposure (log10 conc.)", "ros_potency": "oxidative potency (ROS)",
    "mlck_potency": "MLCK-activating potency", "pore_induction": "claudin-2 pore induction",
    "cytotoxicity": "cytotoxic potency", "k_int_occ": "occludin internalisation rate",
    "k_int_zo1": "ZO-1 dissociation rate", "k_int_cldn": "claudin internalisation rate",
    "claudin2_alpha": "claudin-2 pore weight", "rbase": "baseline TEER (Ω·cm²)",
    "cldn2_kd": "claudin-2 turnover", "ros_clearance": "antioxidant clearance",
}
# prior: sign of effect on TEER nadir (more disruption -> lower nadir => higher risk)
RISK_SIGN = {"log_conc": +0.6, "ros_potency": +0.45, "mlck_potency": +0.45, "pore_induction": +0.25,
             "cytotoxicity": +0.35, "k_int_occ": +0.25, "k_int_zo1": +0.2, "k_int_cldn": +0.15,
             "claudin2_alpha": +0.15, "rbase": -0.2, "cldn2_kd": -0.1, "ros_clearance": -0.3}
INTERACTION_DIMS = ["log_conc", "ros_potency", "mlck_potency", "pore_induction", "cytotoxicity",
                    "ros_clearance", "rbase", "claudin2_alpha"]


def _simulate_one(task):
    idx, vec, seed = task
    import gut_model as G
    p = G.default_params()
    p[G.P_EXPOSURE] = 10.0 ** (vec[0] - 0.7)          # log_conc in [-1, 0.3] -> exposure ~0.2-2.0
    p[G.P_ROS_POT] = vec[1]; p[G.P_MLCK_POT] = vec[2]; p[G.P_POROGEN] = vec[3]; p[G.P_CYTOTOX] = vec[4]
    p[G.P_K_INT_OCC] = vec[5]; p[G.P_K_INT_ZO1] = vec[6]; p[G.P_K_INT_CLDN] = vec[7]
    p[G.P_CLDN2_ALPHA] = vec[8]; p[G.P_RBASE] = 2000.0; p[G.P_CLDN2_KD] = vec[10]; p[G.P_ROS_CLR] = vec[11]
    t, teer, cldn, occ, zo1, c2, ros, via = G.simulate(p, hours=24.0, dt=0.05, warm_hours=24.0, recovery_hours=0.0)
    base = float(teer[0])
    pct = 100.0 * teer / base
    nadir = float(pct.min())
    t_nadir = float(t[np.argmin(pct)])
    auc = float(np.trapezoid(pct, t) / 24.0)       # time-averaged TEER (%) over the 24-h exposure
    # recovery: re-simulate with 24 h washout
    t2, teer2, *_ = G.simulate(p, hours=24.0, dt=0.05, warm_hours=24.0, recovery_hours=24.0)
    rec = float(100.0 * teer2[-1] / base)
    return {"idx": idx, "nadir_pct": nadir, "auc_pct": auc, "t_nadir_h": t_nadir, "recovery_pct": rec,
            "via_24h": float(via[-1]), "ros_24h": float(ros[-1]), "cldn2_kd": float(c2[-1]),
            "base_teer": base}


def generate_dataset(n=2400, seed=20261218):
    rng = np.random.default_rng(seed)
    tasks = []
    for i in range(n):
        log_conc = float(rng.uniform(-1.0, 0.3))
        ros_pot = float(np.exp(rng.normal(0.0, 0.55)))
        mlck_pot = float(np.exp(rng.normal(0.0, 0.55)))
        pore_ind = float(rng.uniform(0.0, 2.5))
        cytotox = float(np.exp(rng.normal(-0.6, 0.8)))
        k_occ = float(rng.uniform(0.6, 2.2)); k_zo1 = float(rng.uniform(0.4, 1.8)); k_cldn = float(rng.uniform(0.3, 1.2))
        c2a = float(rng.uniform(0.8, 3.2)); rbase = 2000.0; c2kd = float(rng.uniform(0.5, 1.6)); ros_clr = float(rng.uniform(0.4, 1.4))
        vec = [log_conc, ros_pot, mlck_pot, pore_ind, cytotox, k_occ, k_zo1, k_cldn, c2a, rbase, c2kd, ros_clr]
        tasks.append((i, vec, seed + i))
    t0 = time.time()
    res = [_simulate_one(t) for t in tasks]
    res.sort(key=lambda d: d["idx"])
    nad = np.array([r["nadir_pct"] for r in res])
    print(f"simulated {n} chemical scenarios in {time.time()-t0:.1f}s | TEER nadir (% baseline) mean={nad.mean():.1f} sd={nad.std():.1f} "
          f"| nadir<70% frac={np.mean(nad<70):.3f} | <50% frac={np.mean(nad<50):.3f}")
    return tasks, res


def build_features(tasks, results):
    X = np.asarray([t[1] for t in tasks], float)
    # target: barrier risk = -log(nadir%)  (higher = more disruption), smooth & unbounded
    y = -np.log(np.clip(np.array([r["nadir_pct"] for r in results]), 0.5, 100.0))
    return X, y


def twin_spec():
    names = [DIM_LABEL[d] for d in DIM]
    sign = np.array([RISK_SIGN[d] for d in DIM])
    idx_map = {d: i for i, d in enumerate(DIM)}
    inter_names, pairs = [], []
    for a in range(len(INTERACTION_DIMS)):
        for b in range(a + 1, len(INTERACTION_DIMS)):
            da, db = INTERACTION_DIMS[a], INTERACTION_DIMS[b]
            inter_names.append(f"{da} x {db}")
            pairs.append((idx_map[da], idx_map[db]))
    inter_names += ["log_conc^2", "ros_potency^2", "cystotoxicity_hinge", "conc x ros x mlck"]
    # ---- first-principles candidates (appended; indices 32..55) ----
    # TEER is read out from the paracellular gate:  R ~ Via * Cldn*Occ*sqrt(ZO1) / (1 + alpha*Cldn2).
    # The ODE steady states give, for each stress axis, a dimensionless "insult load":
    #   ROS   load  ~ exposure x ROS potency / ROS clearance       (antioxidant capacity)
    #   MLCK  load  ~ exposure x MLCK potency                      (contractile TJ opening)
    #   pore  load  ~ exposure x pore induction x Cldn2 / kd        (claudin-2 pore pathway)
    #   death load  ~ exposure^2 x cytotoxicity / (1+0.15 E^2) x Via  (viability loss)
    # The barrier fails when the SUM of these loads exceeds the junctional reserve; hence the
    # co-stress sums, ratios and "dominant-axis" terms below.
    inter_names += [
        "ROS load (E x ROS potency / clearance)",
        "MLCK load (E x MLCK potency)",
        "pore load (E x pore induction)",
        "cytotoxic load (E^2 x cytotoxicity)",
        "mitigated exposure E / (1 + 0.15 E^2)",
        "ROS load x MLCK load (oxidative + contractile co-stress)",
        "ROS load x cytotoxic load",
        "MLCK load x pore load",
        "ROS load : clearance ratio (ROS potency / clearance)",
        "ROS load hinge[load > 2]",
        "cytotoxicity hinge[cytotox > 1.5] (lethal regime)",
        "exposure hinge[E > 1.2]",
        "triple: ROS x MLCK x cytotoxicity",
        "ROS clearance hinge[clearance < 0.6] (antioxidant failure)",
        "pore induction x claudin-2 / kd",
        "square[E] x ROS potency",
        "high-concentration x low clearance",
        "MLCK potency hinge[mlck > 1.5]",
        "ROS potency x pore induction",
        "claudin-2 induction by stress (E x (ROS+MLCK) x alpha)",
        "total insult load sum",
        "ROS load x square[E]",
        "pore-induction hinge[pore > 1.5]",
        "ROS load x ROS clearance",
        # --- literature pass (literature: MLCK -> occludin internalisation, ROS -> ZO-1 dissociation,
        # claudin-2 pore pathway) ---
        # Residual diagnosis on the calibration pool: exposure x junctional internalisation rates
        # (k_int_occ, k_int_zo1) and log-exposure x MLCK potency dominate the remaining error.
        "exposure x occludin internalisation rate (E x k_int_occ)",
        "exposure x ZO-1 dissociation rate (E x k_int_zo1)",
        "exposure x claudin internalisation rate (E x k_int_cldn)",
        "MLCK load x occludin internalisation (l_mlck x k_int_occ)",
        "ROS load x ZO-1 dissociation (l_ros x k_int_zo1)",
        "ROS load x claudin internalisation (l_ros x k_int_cldn)",
        "log-exposure x MLCK potency (log_conc x mlck_potency)",
        "occludin gate loss (l_mlck x k_int_occ + l_ros x k_int_zo1)",
        "square[exposure] x occludin internalisation (E^2 x k_int_occ)",
        "junction disassembly rate (k_int_occ + k_int_zo1 + k_int_cldn)",
        "occludin loss x ZO-1 loss (l_mlck x k_int_occ x l_ros x k_int_zo1)",
        "pore load x claudin-2 conductance (l_pore x (1 + alpha c2/kd))",
        "cumulative stress exposure (l_ros + l_mlck) x disassembly rate",
        "ZO-1 scaffold loss hinge[l_ros x k_int_zo1 > 0.5]",

        # ---- pass: PubMed/iCite literature candidates ----
        "ROS load x ROS potency (l_ros x ros_potency)",
        "ROS sensitivity x exposure (ros_potency x log_conc)",
        "ferroptotic death load (ROS load x cytotoxic load)",
        "MLCK sensitivity x cytotoxic load (mlck_potency x cytotoxicity)",
    ]

    def base_fn(X):
        return X

    def inter_fn(X):
        cols = [X[:, i] * X[:, j] for i, j in pairs]
        cols += [X[:, 0] ** 2, X[:, 1] ** 2,
                 np.maximum(0.0, X[:, 4] - 1.2) ** 2,
                 X[:, 0] * X[:, 1] * X[:, 2]]
        E = np.exp(X[:, 0] - 0.7)                                  # exposure recovered from log10 conc
        ros_p = X[:, 1]; mlck_p = X[:, 2]; pore = X[:, 3]; tox = X[:, 4]
        clr = X[:, idx_map["ros_clearance"]]; c2a = X[:, idx_map["claudin2_alpha"]]; c2kd = X[:, idx_map["cldn2_kd"]]
        l_ros = E * ros_p / clr
        l_mlck = E * mlck_p
        l_pore = E * pore
        l_death = E ** 2 * tox / (1.0 + 0.15 * E ** 2)
        e_mit = E / (1.0 + 0.15 * E ** 2)
        k_occ = X[:, idx_map["k_int_occ"]]; k_zo1 = X[:, idx_map["k_int_zo1"]]; k_cldn = X[:, idx_map["k_int_cldn"]]
        cols += [
            l_ros, l_mlck, l_pore, l_death, e_mit,
            l_ros * l_mlck, l_ros * l_death, l_mlck * l_pore,
            ros_p / clr,
            np.maximum(0.0, l_ros - 2.0),
            np.maximum(0.0, tox - 1.5),
            np.maximum(0.0, E - 1.2),
            ros_p * mlck_p * tox,
            np.maximum(0.0, 0.6 - clr),
            pore * c2a / c2kd,
            E ** 2 * ros_p,
            (E > 1.2).astype(float) * np.maximum(0.0, 0.8 - clr),
            np.maximum(0.0, mlck_p - 1.5),
            ros_p * pore,
            E * (ros_p + mlck_p) * c2a,
            l_ros + l_mlck + l_pore + l_death,
            l_ros * E,
            np.maximum(0.0, pore - 1.5),
            l_ros * clr,
        ]
        # ---- later-pass candidates ----
        cols += [
            E * k_occ,
            E * k_zo1,
            E * k_cldn,
            l_mlck * k_occ,
            l_ros * k_zo1,
            l_ros * k_cldn,
            X[:, 0] * mlck_p,
            l_mlck * k_occ + l_ros * k_zo1,
            E ** 2 * k_occ,
            k_occ + k_zo1 + k_cldn,
            l_mlck * k_occ * l_ros * k_zo1,
            l_pore * (1.0 + c2a * 0.35 / c2kd),
            (l_ros + l_mlck) * (k_occ + k_zo1 + k_cldn),
            np.maximum(0.0, l_ros * k_zo1 - 0.5),
        ]

        # ---- pass: literature (ferroptosis: ROS load in IEC death; oxidative-stress sensitivity of tight junctions)
        cols += [
            l_ros * ros_p,
            ros_p * X[:, 0],
            l_ros * l_death,
            mlck_p * tox,
        ]
        return np.stack(cols, axis=1)

    return TwinSpec(
        slug="gut_epithelium", title="Virtual Intestinal Epithelium", slug_zh="虚拟肠上皮屏障",
        base_fn=base_fn, base_names=names, inter_fn=inter_fn, inter_names=inter_names,
        base_sign=sign, task="regression", prior_w=sign, prior_b=0.0, max_active_genes=8,
        raw_feature_names=DIM,
        notes="Hypothesis space adds insult-load fluxes, junctional-internalisation coupling and ferroptosis/ROS-sensitivity terms.",
    )

def main(quick=False):
    out_dir = os.path.join(HERE, "results")
    data_dir = ensure_dir(os.path.join(HERE, "data"))
    n = 500 if quick else 2400
    cache = os.path.join(data_dir, "chemical_library.npy")
    if os.path.exists(cache) and not quick:
        blob = np.load(cache, allow_pickle=True).item()
        tasks, results = blob["tasks"], blob["results"]
        print(f"loaded cached library: {len(results)} scenarios")
    else:
        tasks, results = generate_dataset(n=n, seed=20261218)
        np.save(cache, {"tasks": tasks, "results": results}, allow_pickle=True)
    X, y = build_features(tasks, results)
    rng = np.random.default_rng(7)
    perm = rng.permutation(len(X))
    n_tr, n_dev = int(0.55 * len(X)), int(0.15 * len(X))
    idx_tr, idx_dev, idx_te = perm[:n_tr], perm[n_tr:n_tr + n_dev], perm[n_tr + n_dev:]
    data = {"X_train": X[idx_tr], "y_train": y[idx_tr], "X_dev": X[idx_dev], "y_dev": y[idx_dev],
            "X_test": X[idx_te], "y_test": y[idx_te],
            "test_groups": np.array([["low" if X[i, 0] < -0.67 else ("mid" if X[i, 0] < -0.3 else "high")][0] for i in idx_te])}

    # ---- benchmark-regime verifier (added): synthetic corner scenarios for the verifier ONLY.
    # Drawn from the public simulator outside the library range with an independent seed; they are
    # never written to the benchmark files (data/benchmark_*.npz) and never enter the test split.
    from core import benchmark as _bench
    _cache_path = os.path.join(data_dir, "verifier_corners.npz")
    _aug_seed = 7717 + 4
    try:
        if os.path.exists(_cache_path):
            _z = np.load(_cache_path); X_aug, y_aug = _z["X"], _z["y"]
        else:
            X_aug, y_aug = _bench.dynamic_aug_dataset(HERE, "04", tasks, n=200, seed=_aug_seed)
            np.savez(_cache_path, X=X_aug, y=y_aug)
        data["X_aug"] = X_aug; data["y_aug"] = y_aug
        print(f"verifier corners: {len(X_aug)} synthetic scenarios beyond the library range")
    except Exception as _exc:
        print("corner augmentation skipped:", _exc)
    spec = _bench.extend_spec(twin_spec(), X[idx_tr])
    twin = StructuredTwin(spec, X[idx_tr])
    genes0 = np.zeros(twin.q)
    th0 = twin.fit_closed_form(genes0, X[idx_tr], y[idx_tr], ridge=1e-2)
    print("baseline sign-constrained linear (train-fit) dev:", {k: round(v, 3) for k, v in twin.score(th0, genes0, X[idx_dev], y[idx_dev]).items()})
    # ---- successive pass: resume from the architecture kept by the previous pass ----
    import json as _json
    _prev_path = os.path.join(out_dir, "prev_architecture.json")
    prev_genes = None
    if os.path.exists(_prev_path):
        try:
            prev_genes = _json.load(open(_prev_path)).get("genes")
        except Exception:
            prev_genes = None
    cfg = RSIConfig(generations=120, candidates_per_gen=28, bootstrap_ensemble=40, permutation_probe=120,
                    seed=20261218, verbose=True, init_genome=(th0, genes0), complexity_penalty=0.003,
                    reheat_every=40, residual_scan_prob=0.35, crossover_prob=0.06, swap_prob=0.06,
                    milestone_gain=0.01, cv_folds=5, cv_repeats=2, beam_width=3,
                    ridge_grid=(1e-3, 1e-2, 1e-1, 1.0), verify_scan_every=1, conformal_level=0.90,
                    sign_audit=True, dedupe_candidates=True,
                    init_genes=prev_genes,
                    group_cv=True, cvar_weight=0.5, cvar_alpha=0.2, aug_weight=1.0, aug_fold_weight=0.25)
    res, best, (th0, g0), th_boot = evolve(twin, data, cfg, out_dir=out_dir)
    # ---- frozen held-out benchmark (multi-regime, multi-output, black-box baselines) ----
    _bm = None
    if os.path.exists(os.path.join(data_dir, "benchmark_suite.npz")):
        try:
            _bm = _bench.evaluate_dynamic(HERE, "04", None, tasks, results, X, y, idx_tr, idx_dev,
                                          twin, best, th0, g0, th_boot, res, seed=20261215 + 4)
            from core.metrics import save_json as _sj
            _sj(_bm, os.path.join(out_dir, "benchmark_result.json"))
            _sj(_bench.summarise_for_web(_bm), os.path.join(out_dir, "benchmark_summary.json"))
            _rp = os.path.join(out_dir, "rsi_result.json")
            if os.path.exists(_rp):
                _r = _json.load(open(_rp)) if "_json" in dir() else __import__("json").load(open(_rp))
                _r["library_tier"] = _r.get("library_tier", _r.get("tier"))
                _r["tier"] = _bm.get("tier") or _r.get("tier")
                _r["benchmark"] = {"B": _bm["headline"]["B"], "tier": _bm.get("tier")}
                _sj(_r, _rp)
                res["tier"] = _r["tier"]; res["library_tier"] = _r["library_tier"]
            print(f"[benchmark] B={_bm['headline']['B']:.4f}  R2 iid={_bm['twin']['r2_iid']:.3f}  non-iid mean={_bm['twin']['r2_mean_non_iid']:.3f}  extrap={_bm['twin']['r2_extrap']:.3f}  worst={_bm['twin']['r2_worst']:.3f} ({_bm['twin']['worst_regime']})  aux best={_bm['twin']['aux_best_spearman']}  prior B={_bm['headline']['prior_B']:.4f}  baselines B={ {k: round(v,3) for k,v in _bm['headline']['baselines_B'].items()} }  benchmark tier={_bm.get('tier')}")
        except Exception as _exc:
            import traceback; traceback.print_exc()
            _bm = None
    print("\n== Gut epithelium RSI ==")
    print("tier:", res["tier"], "| baseline R2:", round(res["baseline"]["r2"], 4), "-> evolved R2:", round(res["evolved"]["r2"], 4),
          "| gate delta:", round(res["gate"]["delta_mean"], 4), "| perm pass rate:", res["probes"]["permutation_pass_rate"])
    print("active interactions:", res["architecture"]["active_interactions"])

    # ------------- priority screening list (non-invasive pre-screen ranking) -------------
    pred_all, sd_all = twin.predict_interval(th_boot, best["genes"], X)
    nadir_true = np.array([r["nadir_pct"] for r in results])
    nadir_pred = np.exp(-pred_all)   # y = -ln(nadir_pct) with nadir_pct in percent of baseline
    order = np.argsort(-pred_all)
    # rank correlation over the whole library and over the held-out test set
    rho_all = float(spearman(-nadir_true, pred_all))
    rho_test = float(spearman(-nadir_true[idx_te], pred_all[idx_te]))
    topk = 100
    hits = sum(1 for i in order[:topk] if nadir_true[i] < 50.0) / max(1, np.sum(nadir_true < 50.0))
    top_list = []
    for rank, i in enumerate(order[:30], start=1):
        top_list.append({"rank": rank, "scenario": int(i), "pred_nadir_pct": float(nadir_pred[i]),
                         "pred_sd": float(sd_all[i]), "true_nadir_pct": float(nadir_true[i]),
                         "log_conc": float(X[i, 0]), "ros_potency": float(X[i, 1]), "mlck_potency": float(X[i, 2]),
                         "cytotoxicity": float(X[i, 4])})
    print(f"screening list: Spearman(all)={rho_all:.3f} (test {rho_test:.3f}); recall of severe (nadir<50%) in top-100: {hits:.2f}")

    # ---------------- figures ----------------
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import gut_model as G
    fig_dir = ensure_dir(os.path.join(out_dir, "figures"))

    # 1) TEER time-courses for archetypal chemical classes
    classes = [
        ("Vehicle", dict()),
        ("PFAS-like (mild ROS, pore)", dict(EXPOSURE=0.28, ROS_POT=0.9, MLCK_POT=0.5, POROGEN=1.8, CYTOTOX=0.2)),
        ("Bisphenol-like (MLCK, ER stress)", dict(EXPOSURE=0.45, ROS_POT=0.8, MLCK_POT=1.6, POROGEN=1.2, CYTOTOX=0.4)),
        ("Cadmium-like (strong ROS, cytotoxic)", dict(EXPOSURE=0.6, ROS_POT=2.2, MLCK_POT=0.8, POROGEN=0.8, CYTOTOX=1.6)),
        ("Microplastic-like (pore + ROS)", dict(EXPOSURE=0.75, ROS_POT=1.4, MLCK_POT=1.0, POROGEN=2.4, CYTOTOX=0.8)),
    ]
    colors = ["#0f172a", "#2563eb", "#d97706", "#dc2626", "#7c3aed"]
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 3.8), dpi=140)
    curves = {}
    for (nm, kw), c in zip(classes, colors):
        p = G.default_params()
        for k, v in kw.items():
            p[getattr(G, "P_" + k)] = v
        t, teer, cldn, occ, zo1, c2, ros, via = G.simulate(p, hours=24.0, dt=0.05, warm_hours=24.0, recovery_hours=24.0)
        pct = 100.0 * teer / teer[0]
        axes[0].plot(t, pct, color=c, lw=1.7, label=nm)
        axes[1].plot(t, via, color=c, lw=1.7, label=nm)
        curves[nm] = {"t": t[::8].tolist(), "teer_pct": np.round(pct[::8], 2).tolist(), "via": np.round(via[::8], 3).tolist()}
    axes[0].axvline(24.0, color="#94a3b8", ls=":", lw=1)
    axes[0].set(xlabel="Time (h; 0–24 exposure, 24–48 washout)", ylabel="TEER (% baseline)", title="TEER under virtual chemical exposures")
    axes[0].legend(fontsize=7, frameon=False, loc="lower left")
    axes[1].axvline(24.0, color="#94a3b8", ls=":", lw=1)
    axes[1].set(xlabel="Time (h)", ylabel="Epithelial viability", title="Viability / recovery")
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(os.path.join(fig_dir, "teer_curves.png")); plt.close(fig)

    # 2) RSI summary
    hist = res["history"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6), dpi=140)
    axes[0].plot([0] + [h["gen"] for h in hist],
                 [twin.score(th0, g0, data["X_dev"], data["y_dev"])["score"]] + [h["best_dev_score"] for h in hist], color="#b45309", lw=2)
    axes[0].set(xlabel="RSI generation", ylabel="Dev R²", title="Verifier-gated evolution (dev split only)")
    axes[0].spines[["top", "right"]].set_visible(False)
    axes[1].plot([0, 1], [res["baseline"]["r2"], res["evolved"]["r2"]], "o-", color="#0f766e", lw=2)
    axes[1].set_xticks([0, 1]); axes[1].set_xticklabels(["Sign-constrained linear", "Evolved twin"])
    axes[1].set(ylabel="Held-out R²", title="Held-out prediction of TEER disruption")
    axes[1].spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(os.path.join(fig_dir, "rsi_summary.png")); plt.close(fig)

    # 3) predicted vs true TEER nadir (test set)
    fig, ax = plt.subplots(figsize=(5.4, 4.6), dpi=140)
    yt = nadir_true[idx_te]; pe = nadir_pred[idx_te]
    sc = ax.scatter(yt, pe, c=X[idx_te, 1], cmap="magma", s=14, alpha=0.8, edgecolors="none")
    ax.plot([10, 100], [10, 100], "k--", lw=0.8)
    ax.set(xscale="log", yscale="log", xlabel="ABM TEER nadir (% baseline)", ylabel="Twin-predicted TEER nadir (%)",
           title=f"Held-out chemicals (ρ={rho_test:.2f})")
    fig.colorbar(sc, ax=ax, label="oxidative potency")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(os.path.join(fig_dir, "pred_vs_true.png")); plt.close(fig)

    res_public = {k: v for k, v in res.items() if not k.startswith("_")}
    if _bm is not None:
        _bench_summary = _bench.summarise_for_web(_bm)
    payload = {
        "slug": "gut_epithelium", "title": "Virtual Intestinal Epithelium", "index": 4,
        "headline": "Tight-junction turnover translates chemical exposure into TEER loss",
        "summary": "An ODE model of enterocyte tight-junction protein turnover (sealing claudins, occludin, ZO-1 scaffold, pore-forming claudin-2, MLCK activation, ROS and viability) with a derived TEER readout, simulated across 2,400 virtual chemical mode-of-action profiles with a 24-h exposure plus 24-h washout.",
        "mechanism": ["7-pool ODE: claudins, occludin, ZO-1, claudin-2, active MLCK, ROS, viability",
                      "Chemical mode-of-action profile: oxidative potency, MLCK activation, pore induction, cytotoxicity",
                      "TEER derived from paracellular gate = claudins × occludin × √ZO-1 / (1 + α·claudin-2) × viability",
                      "24-h exposure + 24-h washout reveals reversible vs irreversible barrier disruption"],
        "data": {"source": "Rule-based TJ-turnover/TEER model (gut_model.py); 2,400 virtual chemicals", "n_scenarios": len(results),
                 "severe_fraction": float(np.mean(nadir_true < 50))},
        "headline_metrics": {"baseline_r2": res["baseline"]["r2"], "evolved_r2": res["evolved"]["r2"],
                             "delta": res["gate"]["delta_mean"], "ci": [res["gate"]["ci_low"], res["gate"]["ci_high"]],
                             "tier": res["tier"], "n_genes": res["evolved"]["n_genes"], "n_scenarios": len(results),
                             "spearman_all": rho_all, "spearman_test": rho_test, "top100_recall": float(hits)},
        "curves": curves, "top_list": top_list,
    }
    if _bm is not None:
        payload["headline_metrics"]["benchmark"] = _bench_summary
    save_json({**payload, "result": res_public}, os.path.join(out_dir, "web_payload.json"))
    save_json({"curves": curves, "history": hist, "top_list": top_list}, os.path.join(out_dir, "traces.json"))
    save_json({"baseline": res["baseline"], "evolved": res["evolved"], "gate": res["gate"], "tier": res["tier"],
               "probes": res["probes"], "active_interactions": res["architecture"]["active_interactions"],
               "spearman_all": rho_all, "spearman_test": rho_test, "top100_recall": float(hits),
               "training": {"train": len(idx_tr), "dev": len(idx_dev), "test": len(idx_te)}},
              os.path.join(out_dir, "summary.json"))
    return res


if __name__ == "__main__":
    main(quick="--quick" in sys.argv)
