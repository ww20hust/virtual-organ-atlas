"""Virtual oocyte RSI: mechanochemical spindle/kinetochore parameters → aneuploidy
probability.

Ground truth: the spindle mechanics + kinetochore attachment state machine in
``oocyte_model.py`` (200 virtual oocytes per condition; 12 chromosome pairs each).
Each scenario is a virtual oocyte condition defined by oxidative stress level,
microtubule nucleation/catastrophe, kinesin-5 (Eg5) and dynein activities, Aurora B
error-correction activity, SAC strength, cohesion protection, attachment/error rates
and tension sensitivity.

Target: logit of the aneuploidy probability (fraction of oocytes with ≥1
mis-segregated chromosome).  Secondary readouts: spindle microtubule mass, length,
kinetochore tension, merotelic attachment fraction at anaphase.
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

DIM = ["ros", "nuc", "cata", "eg5", "dynein", "aurora", "sac", "cohesin", "k_att", "k_bi",
       "k_syn", "k_mero", "k_corr", "k_err", "tau_sac", "p_lag", "tension_gain", "spindle_l0", "mt0"]
DIM_LABEL = {
    "ros": "oxidative stress", "nuc": "microtubule nucleation (Ran-GTP)", "cata": "microtubule catastrophe",
    "eg5": "kinesin-5 (Eg5) outward force", "dynein": "dynein inward force", "aurora": "Aurora B error correction",
    "sac": "spindle assembly checkpoint strength", "cohesin": "cohesin protection",
    "k_att": "kinetochore attachment rate", "k_bi": "biorientation rate", "k_syn": "syntelic error rate",
    "k_mero": "merotelic error rate", "k_corr": "error correction rate", "k_err": "tension-sensitive detachment rate",
    "tau_sac": "SAC tension threshold", "p_lag": "merotelic lag / mis-segregation probability",
    "tension_gain": "kinetochore tension gain", "spindle_l0": "spindle length set-point", "mt0": "baseline microtubule mass",
}
# sign prior for aneuploidy risk
PRIOR_SIGN = {"ros": +0.6, "nuc": -0.25, "cata": +0.4, "eg5": -0.1, "dynein": -0.1, "aurora": -0.45, "sac": -0.4,
              "cohesin": -0.45, "k_att": -0.25, "k_bi": -0.3, "k_syn": +0.35, "k_mero": +0.35, "k_corr": -0.4,
              "k_err": +0.2, "tau_sac": -0.1, "p_lag": +0.35, "tension_gain": -0.2, "spindle_l0": +0.1, "mt0": -0.15}
INTERACTION_DIMS = ["ros", "nuc", "cata", "eg5", "aurora", "sac", "cohesin", "k_corr", "k_mero", "k_syn",
                    "p_lag", "tension_gain"]
LOG_DIMS = ["nuc", "cata", "eg5", "dynein", "aurora", "sac", "cohesin", "k_att", "k_bi", "k_syn", "k_mero",
            "k_corr", "k_err", "p_lag", "spindle_l0", "mt0"]


def _simulate_one(task):
    idx, vec, seed = task
    import oocyte_model as O
    p = O.default_params()
    (p[O.P_ROS], p[O.P_NUC], p[O.P_CATA], p[O.P_EG5], p[O.P_DYNEIN], p[O.P_AURORA], p[O.P_SAC], p[O.P_COHESIN],
     p[O.P_K_ATT], p[O.P_K_BI], p[O.P_K_SYN], p[O.P_K_MERO], p[O.P_K_CORR], p[O.P_K_ERR], p[O.P_TAU_SAC],
     p[O.P_P_LAG], p[O.P_TENSION_GAIN], p[O.P_SPINDLE_L0], p[O.P_MT0]) = vec
    p[O.P_SEED] = seed
    aneu, mis, mero, syn, unatt, bit, ms, ls, taus = O.simulate(p, 220)
    prob = float(aneu.mean())
    prob_c = float(np.clip(prob, 0.01, 0.99))
    return {"idx": idx, "aneuploidy": prob, "logit_aneu": float(np.log(prob_c / (1.0 - prob_c))),
            "mean_mis": float(mis.mean()), "mero_at_anaphase": float(mero.mean()), "syn_at_anaphase": float(syn.mean()),
            "unatt_at_anaphase": float(unatt.mean()), "bi_time": float(np.median(bit)),
            "mt_mass": float(ms.mean()), "spindle_len": float(ls.mean()), "tension": float(taus.mean())}


def generate_dataset(n=2400, seed=20261221):
    rng = np.random.default_rng(seed)
    tasks = []
    for i in range(n):
        ros = float(rng.uniform(0.0, 1.9))
        nuc = float(np.exp(rng.normal(0.0, 0.42)))
        cata = float(np.exp(rng.normal(0.0, 0.42)))
        eg5 = float(np.exp(rng.normal(0.0, 0.35)))
        dynein = float(np.exp(rng.normal(0.0, 0.35)))
        aurora = float(np.exp(rng.normal(0.0, 0.42)))
        sac = float(np.exp(rng.normal(0.0, 0.45)))
        cohesin = float(np.clip(rng.normal(1.0, 0.15), 0.5, 1.3))
        k_att = float(np.exp(rng.normal(np.log(0.55), 0.3)))
        k_bi = float(np.exp(rng.normal(np.log(0.30), 0.3)))
        k_syn = float(np.exp(rng.normal(np.log(0.045), 0.4)))
        k_mero = float(np.exp(rng.normal(np.log(0.012), 0.5)))
        k_corr = float(np.exp(rng.normal(np.log(0.22), 0.35)))
        k_err = float(np.exp(rng.normal(np.log(0.03), 0.4)))
        tau_sac = float(rng.uniform(0.35, 0.75))
        p_lag = float(rng.uniform(0.25, 0.8))
        tension_gain = float(rng.uniform(0.0, 0.6))
        l0 = float(np.exp(rng.normal(0.0, 0.25)))
        mt0 = float(np.exp(rng.normal(0.0, 0.3)))
        vec = [ros, nuc, cata, eg5, dynein, aurora, sac, cohesin, k_att, k_bi, k_syn, k_mero, k_corr,
               k_err, tau_sac, p_lag, tension_gain, l0, mt0]
        tasks.append((i, vec, seed + i))
    t0 = time.time()
    res = [_simulate_one(t) for t in tasks]
    res.sort(key=lambda d: d["idx"])
    pr = np.array([r["aneuploidy"] for r in res])
    print(f"simulated {n} oocyte conditions in {time.time()-t0:.1f}s | aneuploidy mean={pr.mean():.3f} "
          f"| q10={np.quantile(pr,0.1):.3f} median={np.median(pr):.3f} q90={np.quantile(pr,0.9):.3f}")
    return tasks, res


def build_features(tasks, results):
    X = np.asarray([t[1] for t in tasks], float)
    Xl = X.copy()
    for j, name in enumerate(DIM):
        if name in LOG_DIMS:
            Xl[:, j] = np.log(X[:, j])
    y = np.asarray([r["logit_aneu"] for r in results], float)
    return Xl, y


def twin_spec():
    names = [DIM_LABEL[d] for d in DIM]
    sign = np.array([PRIOR_SIGN[d] for d in DIM])
    idx_map = {d: i for i, d in enumerate(DIM)}
    inter_names, pairs = [], []
    for a in range(len(INTERACTION_DIMS)):
        for b in range(a + 1, len(INTERACTION_DIMS)):
            da, db = INTERACTION_DIMS[a], INTERACTION_DIMS[b]
            inter_names.append(f"{da} x {db}")
            pairs.append((idx_map[da], idx_map[db]))
    inter_names += ["ros^2", "ros x cohesin", "ros x sac", "ros x aurora", "ros x cata", "ros x nuc",
                    "hinge[ros > 0.8]", "eg5 x dynein"]
    # ---- first-principles candidates (appended; indices 74..98) ----
    # Mechanochemical model (readable from oocyte_model.py):
    #   MT mass  M = mt0 * nuc / (1 + cata*(0.35+0.75 ros) + 0.25 ros^2)
    #   spindle  L = l0 * (0.55 + 0.45 eg5 / (eg5 + 0.35 dynein))
    #   tension  tau = (M/(M+0.45)) * (L/(L+0.4)) * cohesin * (1 - 0.22 ros) * (1 + tension_gain)
    #   error correction rate  k_corr * aurora * (1 - 0.18 ros);  error generation k_mero * (0.5 + L) * (0.5 + 0.9 ros)
    # Aneuploidy risk ~ (error load) / (correction x SAC).  The appended genes are these
    # latent physical quantities and the ratios between them (ROS appears as its raw physical level
    # ros in [0, 1.9]; all log parameters are in log units).
    inter_names += [
        "ROS-free MT mass index (nuc / cata)",
        "MT destabilisation by ROS (catastrophe load)",
        "spindle bipolarity (eg5 / (eg5 + 0.35·dynein))",
        "motor balance log(eg5/dynein)",
        "tension index (cohesin x (1 - 0.22·ros))",
        "ROS dose hinge[ros > 1.2]",
        "cohesin loss hinge[cohesin < -0.25 log2]",
        "error-correction capacity (aurora x k_corr)",
        "error-correction collapse under ROS (aurora x k_corr x (1 - 0.18·ros))",
        "merotelic error load (k_mero x (0.5 + L-factor) x (0.5 + 0.9·ros))",
        "error load : correction ratio",
        "SAC x cohesin (surveillance x protection)",
        "SAC failure hinge[sac < -0.5 log units]",
        "syntelic error rate x ROS",
        "tension gain x cohesin",
        "ROS x cohesin x sac (triple surveillance hit)",
        "attachment rate hinge[k_att < -0.4 log units]",
        "biorientation rate x nuc (attachment flux)",
        "ROS x tension_gain",
        "cohesin x aurora",
        "cata x nuc (turnover balance)",
        "ROS x p_lag x k_mero (lagging-chromosome risk)",
        "square[ros] x (1 - cohesin)",
        "k_err x ROS (bioriented detachment under stress)",
        "ROS x eg5 (motor oxidative damage)",
        # --- literature pass (literature: cohesion protection loss with age, Aurora B / SAC integrity under
        # oxidative stress, mitochondrial ROS, KIF15/motor acetylation) ---
        # Residual diagnosis on the calibration pool: tau_sac (SAC slippage time) curvature,
        # ROS x mt0, ROS x k_bi, ROS x tau_sac, ROS x sac dominate the remaining error.
        "SAC slippage time curvature square[tau_sac]",
        "SAC slippage clock: exp(-tau_sac) (fast slippage hazard)",
        "ROS x MT reserve (ROS x mt0)",
        "ROS x biorientation rate (ROS x k_bi)",
        "ROS x SAC slippage (ROS x tau_sac)",
        "ROS x SAC strength (ROS x sac)",
        "ROS x error correction rate (ROS x k_corr)",
        "cohesion fatigue: square[ROS] x loss of cohesin",
        "mitochondrial ROS load x SAC (ros x sac x tau_sac)",
        "ROS x Aurora B surveillance (ros x aurora x sac)",
        "age-like cohesion : SAC ratio ((1 - coh_norm) / sac)",
        "error load : (correction x SAC) ratio",
        "ROS detaches bioriented pairs (ros x k_bi x k_err)",
        "MT turnover under ROS (ros x cata / nuc)",
        "spindle length x ROS (L x ros)",
        "sac x tau_sac (checkpoint patience)",

        # ---- pass: PubMed/iCite literature candidates ----
        "ROS x spindle length set-point (ros x spindle_l0)",
        "ROS x k_err x tau_sac (detachment x slippage)",
        "MT mass x ROS quadratic (ros^2 x mt0)",
        "cohesin x tension gain (coh x tension_gain)",
    ]

    def base_fn(X):
        return X

    def inter_fn(X):
        cols = [X[:, i] * X[:, j] for i, j in pairs]
        cols += [X[:, idx_map["ros"]] ** 2,
                 X[:, idx_map["ros"]] * X[:, idx_map["cohesin"]],
                 X[:, idx_map["ros"]] * X[:, idx_map["sac"]],
                 X[:, idx_map["ros"]] * X[:, idx_map["aurora"]],
                 X[:, idx_map["ros"]] * X[:, idx_map["cata"]],
                 X[:, idx_map["ros"]] * X[:, idx_map["nuc"]],
                 np.maximum(0.0, X[:, idx_map["ros"]] - 0.8) ** 2,
                 X[:, idx_map["eg5"]] * X[:, idx_map["dynein"]]]
        ros = X[:, idx_map["ros"]]                     # physical ROS level [0, 1.9]
        nuc = np.exp(X[:, idx_map["nuc"]]); cata = np.exp(X[:, idx_map["cata"]])
        eg5 = np.exp(X[:, idx_map["eg5"]]); dyn = np.exp(X[:, idx_map["dynein"]])
        aur = np.exp(X[:, idx_map["aurora"]]); sac = np.exp(X[:, idx_map["sac"]])
        coh = np.exp(X[:, idx_map["cohesin"]]); kcorr = np.exp(X[:, idx_map["k_corr"]])
        kmero = np.exp(X[:, idx_map["k_mero"]]); ksyn = np.exp(X[:, idx_map["k_syn"]])
        katt = np.exp(X[:, idx_map["k_att"]]); kbi = np.exp(X[:, idx_map["k_bi"]])
        kerr = np.exp(X[:, idx_map["k_err"]]); plag = X[:, idx_map["p_lag"]]
        tg = X[:, idx_map["tension_gain"]]
        M = 1.0 * nuc / (1.0 + cata * (0.35 + 0.75 * ros) + 0.25 * ros * ros)
        L = 0.55 + 0.45 * eg5 / (eg5 + 0.35 * dyn + 1e-3)
        lfac = 0.5 + L
        err_load = kmero * lfac * (0.5 + 0.9 * ros) * 0.35 + ksyn * (0.6 + 0.5 * ros)
        corr = aur * kcorr * (1.0 - 0.18 * ros)
        cols += [
            nuc / cata,
            cata * (0.35 + 0.75 * ros) + 0.25 * ros * ros,
            eg5 / (eg5 + 0.35 * dyn + 1e-3),
            X[:, idx_map["eg5"]] - X[:, idx_map["dynein"]],
            coh * (1.0 - 0.22 * ros),
            np.maximum(0.0, ros - 1.2),
            np.maximum(0.0, -0.25 - X[:, idx_map["cohesin"]]),
            aur * kcorr,
            corr,
            kmero * lfac * (0.5 + 0.9 * ros),
            np.log(err_load / corr + 1e-9),
            sac * coh,
            np.maximum(0.0, -0.5 - X[:, idx_map["sac"]]),
            ksyn * ros,
            tg * coh,
            ros * coh * sac,
            np.maximum(0.0, -0.4 - X[:, idx_map["k_att"]]),
            kbi * nuc,
            ros * tg,
            coh * aur,
            cata * nuc,
            ros * plag * kmero,
            ros ** 2 * (1.0 - coh),
            kerr * ros,
            ros * eg5,
        ]
        # ---- later-pass candidates ----
        tau_s = X[:, idx_map["tau_sac"]]; mt0 = np.exp(X[:, idx_map["mt0"]])
        cols += [
            tau_s ** 2,
            np.exp(-tau_s),
            ros * mt0,
            ros * kbi,
            ros * tau_s,
            ros * sac,
            ros * kcorr,
            ros ** 2 * (1.0 - coh),
            ros * sac * tau_s,
            ros * aur * sac,
            (1.0 - coh) / (sac + 1e-6),
            np.log(err_load / (corr * sac + 1e-9) + 1e-9),
            ros * kbi * kerr,
            ros * cata / nuc,
            L * ros,
            sac * tau_s,
        ]

        # ---- pass: literature (mitochondrial ROS and spindle/kinetochore stress; spindle-length scaling)
        cols += [
            ros * X[:, idx_map["spindle_l0"]],
            ros * kerr * tau_s,
            ros ** 2 * mt0,
            coh * tg,
        ]
        return np.stack(cols, axis=1)

    return TwinSpec(
        slug="oocyte", title="Virtual Oocyte Spindle", slug_zh="虚拟卵母细胞纺锤体",
        base_fn=base_fn, base_names=names, inter_fn=inter_fn, inter_names=inter_names,
        base_sign=sign, task="regression", prior_w=sign, prior_b=0.0, max_active_genes=8,
        raw_feature_names=DIM,
        notes="Hypothesis space adds latent spindle quantities, SAC-slippage/cohesion-fatigue and ROS-spindle terms.",
    )

def main(quick=False):
    out_dir = os.path.join(HERE, "results")
    data_dir = ensure_dir(os.path.join(HERE, "data"))
    n = 400 if quick else 2400
    cache = os.path.join(data_dir, "oocyte_library.npy")
    if os.path.exists(cache) and not quick:
        blob = np.load(cache, allow_pickle=True).item()
        tasks, results = blob["tasks"], blob["results"]
        print(f"loaded cached library: {len(results)} conditions")
    else:
        tasks, results = generate_dataset(n=n, seed=20261221)
        np.save(cache, {"tasks": tasks, "results": results}, allow_pickle=True)
    X, y = build_features(tasks, results)
    rng = np.random.default_rng(7)
    perm = rng.permutation(len(X))
    n_tr, n_dev = int(0.55 * len(X)), int(0.15 * len(X))
    idx_tr, idx_dev, idx_te = perm[:n_tr], perm[n_tr:n_tr + n_dev], perm[n_tr + n_dev:]
    data = {"X_train": X[idx_tr], "y_train": y[idx_tr], "X_dev": X[idx_dev], "y_dev": y[idx_dev],
            "X_test": X[idx_te], "y_test": y[idx_te]}

    # ---- benchmark-regime verifier (added): synthetic corner scenarios for the verifier ONLY.
    # Drawn from the public simulator outside the library range with an independent seed; they are
    # never written to the benchmark files (data/benchmark_*.npz) and never enter the test split.
    from core import benchmark as _bench
    _cache_path = os.path.join(data_dir, "verifier_corners.npz")
    _aug_seed = 7717 + 7
    try:
        if os.path.exists(_cache_path):
            _z = np.load(_cache_path); X_aug, y_aug = _z["X"], _z["y"]
        else:
            X_aug, y_aug = _bench.dynamic_aug_dataset(HERE, "07", tasks, n=200, seed=_aug_seed)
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
                    seed=20261221, verbose=True, init_genome=(th0, genes0), complexity_penalty=0.001,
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
            _bm = _bench.evaluate_dynamic(HERE, "07", None, tasks, results, X, y, idx_tr, idx_dev,
                                          twin, best, th0, g0, th_boot, res, seed=20261215 + 7)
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
    print("\n== Oocyte RSI ==")
    print("tier:", res["tier"], "| baseline R2:", round(res["baseline"]["r2"], 4), "-> evolved R2:", round(res["evolved"]["r2"], 4),
          "| gate delta:", round(res["gate"]["delta_mean"], 4), "| perm pass rate:", res["probes"]["permutation_pass_rate"])
    print("active interactions:", res["architecture"]["active_interactions"])
    # calibration check in probability space on held-out set
    from core.metrics import brier, calibration_error
    yt_prob = np.array([results[i]["aneuploidy"] for i in idx_te]); pred_logit = np.asarray(res["_pred"]["pred_evolved"])
    pred_prob = 1.0 / (1.0 + np.exp(-pred_logit))
    brier_v = float(brier(yt_prob, pred_prob)); ece_v = float(calibration_error(yt_prob, pred_prob))
    base_prob = 1.0 / (1.0 + np.exp(-np.asarray(res["_pred"]["pred_baseline"])))
    print(f"prob-space: Brier {brier(yt_prob, base_prob):.4f} -> {brier_v:.4f} | ECE {calibration_error(yt_prob, base_prob):.4f} -> {ece_v:.4f}")

    # ---------- ROS dose-response curves (ABM) across genetic backgrounds ----------
    import oocyte_model as O
    pb = O.default_params()
    ros_grid = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0, 1.2, 1.5, 1.8]
    backgrounds = [
        ("Wild-type oocyte", {}),
        ("Aurora B hypomorph (0.5×)", {O.P_AURORA: 0.5}),
        ("Cohesin loss (0.7×)", {O.P_COHESIN: 0.7}),
        ("SAC weakness (0.4×)", {O.P_SAC: 0.4}),
        ("Microtubule destabilisation (catastrophe 1.6×)", {O.P_CATA: 1.6}),
    ]
    curves = {}
    for name, kw in backgrounds:
        ys = []
        for ros in ros_grid:
            q = pb.copy(); q[O.P_ROS] = ros; q[O.P_SEED] = 777
            for k, v in kw.items(): q[k] = v
            r = O.simulate(q, 260)
            ys.append(float(r[0].mean()))
        curves[name] = [round(v, 3) for v in ys]
        print(f"  {name:30s} aneuploidy vs ROS: {curves[name]}")

    # ------------- figures -------------
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig_dir = ensure_dir(os.path.join(out_dir, "figures"))
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 3.8), dpi=140)
    cols = ["#0f766e", "#dc2626", "#d97706", "#7c3aed", "#2563eb"]
    for (name, _), c in zip(backgrounds, cols):
        axes[0].plot(ros_grid, curves[name], "o-", color=c, lw=1.8, ms=4, label=name)
    axes[0].set(xlabel="Oxidative stress level", ylabel="Aneuploidy probability", title="ROS → chromosome segregation error risk")
    axes[0].legend(fontsize=6.5, frameon=False, loc="upper left"); axes[0].spines[["top", "right"]].set_visible(False)
    # spindle morphology vs ROS
    morph = {"ros": ros_grid, "mt_mass": [], "spindle_len": [], "tension": []}
    for ros in ros_grid:
        q = pb.copy(); q[O.P_ROS] = ros; q[O.P_SEED] = 777
        r = O.simulate(q, 80)
        morph["mt_mass"].append(float(r[6].mean())); morph["spindle_len"].append(float(r[7].mean())); morph["tension"].append(float(r[8].mean()))
    axes[1].plot(ros_grid, morph["mt_mass"], "o-", color="#2563eb", lw=1.8, label="microtubule mass")
    axes[1].plot(ros_grid, morph["tension"], "s-", color="#dc2626", lw=1.8, label="kinetochore tension")
    axes[1].plot(ros_grid, morph["spindle_len"], "^-", color="#0f766e", lw=1.8, label="spindle length")
    axes[1].set(xlabel="Oxidative stress level", ylabel="Normalised value", title="Spindle mechanochemical phenotype")
    axes[1].legend(fontsize=7, frameon=False); axes[1].spines[["top", "right"]].set_visible(False)
    # calibration
    axes[2].scatter(yt_prob, pred_prob, s=10, alpha=0.6, color="#7c3aed", edgecolors="none")
    axes[2].plot([0, 1], [0, 1], "k--", lw=0.8)
    axes[2].set(xlabel="Simulated aneuploidy probability", ylabel="Twin-predicted probability", title=f"Held-out calibration (Brier {brier_v:.3f})")
    axes[2].spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(os.path.join(fig_dir, "oocyte_dynamics.png")); plt.close(fig)

    hist = res["history"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6), dpi=140)
    axes[0].plot([0] + [h["gen"] for h in hist],
                 [twin.score(th0, g0, data["X_dev"], data["y_dev"])["score"]] + [h["best_dev_score"] for h in hist], color="#7c3aed", lw=2)
    axes[0].set(xlabel="RSI generation", ylabel="Dev R² (logit aneuploidy)", title="Verifier-gated evolution (dev split only)")
    axes[0].spines[["top", "right"]].set_visible(False)
    axes[1].plot([0, 1], [res["baseline"]["r2"], res["evolved"]["r2"]], "o-", color="#0f766e", lw=2)
    axes[1].set_xticks([0, 1]); axes[1].set_xticklabels(["Sign-constrained linear", "Evolved twin"])
    axes[1].set(ylabel="Held-out R²", title="Held-out prediction of aneuploidy risk")
    axes[1].spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(os.path.join(fig_dir, "rsi_summary.png")); plt.close(fig)

    res_public = {k: v for k, v in res.items() if not k.startswith("_")}
    if _bm is not None:
        _bench_summary = _bench.summarise_for_web(_bm)
    payload = {
        "slug": "oocyte", "title": "Virtual Oocyte Spindle", "index": 7,
        "headline": "Oxidative stress tilts the spindle toward chromosome mis-segregation",
        "summary": "A mechanochemical oocyte spindle model (microtubule mass set by nucleation–catastrophe balance, spindle length by Eg5/dynein force balance, kinetochore tension from microtubule mass and cohesion) coupled to a stochastic kinetochore attachment state machine (unattached → monotelic → syntelic / merotelic → amphitelic) with Aurora B error correction and a tension-sensitive SAC. 2,400 virtual oocyte conditions × 220 virtual oocytes each.",
        "mechanism": ["Microtubule mass M = nucleation / (catastrophe × oxidative stress); length from kinesin-5 vs dynein balance",
                      "Kinetochore tension = f(M) × f(L) × cohesion × (1 − oxidative damage)",
                      "Attachment state machine with merotelic and syntelic errors; correction rate ∝ Aurora B × (1 − τ/τ_SAC)",
                      "SAC slippage and tension-sensitive detachment permit precocious anaphase → aneuploidy"],
        "data": {"source": "Mechanochemical spindle + kinetochore state machine (oocyte_model.py); 220 virtual oocytes averaged per condition",
                 "n_scenarios": len(results), "mean_aneuploidy": float(np.mean([r["aneuploidy"] for r in results]))},
        "headline_metrics": {"baseline_r2": res["baseline"]["r2"], "evolved_r2": res["evolved"]["r2"],
                             "delta": res["gate"]["delta_mean"], "ci": [res["gate"]["ci_low"], res["gate"]["ci_high"]],
                             "tier": res["tier"], "n_genes": res["evolved"]["n_genes"], "n_scenarios": len(results),
                             "brier": brier_v, "ece": ece_v},
        "curves": {"ros_grid": ros_grid, "backgrounds": curves, "morph": morph},
    }
    if _bm is not None:
        payload["headline_metrics"]["benchmark"] = _bench_summary
    save_json({**payload, "result": res_public}, os.path.join(out_dir, "web_payload.json"))
    save_json({"curves": payload["curves"], "history": hist}, os.path.join(out_dir, "traces.json"))
    save_json({"baseline": res["baseline"], "evolved": res["evolved"], "gate": res["gate"], "tier": res["tier"],
               "probes": res["probes"], "active_interactions": res["architecture"]["active_interactions"],
               "brier": brier_v, "ece": ece_v,
               "training": {"train": len(idx_tr), "dev": len(idx_dev), "test": len(idx_te)}},
              os.path.join(out_dir, "summary.json"))
    return res


if __name__ == "__main__":
    main(quick="--quick" in sys.argv)
