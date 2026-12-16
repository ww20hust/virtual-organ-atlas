"""Virtual hepatocyte RSI: diet rhythm -> net 24-h lipid accumulation.

Ground truth: the mechanistic hepatocyte metabolic network in ``hep_model.py``.
Each scenario is a diet / metabolic phenotype (number & timing of meals, meal
glucose load, circulating FFA load, insulin sensitivity, lipogenic enzyme capacity).
The target is the net change of the cytosolic triglyceride pool over the third
simulated day (ΔTG, 24-h net lipid accumulation) — a direct readout of where the
dynamic balance between lipid deposition and clearance sits.

RSI task: evolve a structured twin that predicts ΔTG from the diet rhythm alone,
discovering the interaction terms (e.g. meal-load x insulin resistance,
FFA load x CPT1 capacity) that govern the disequilibrium window.
"""
from __future__ import annotations

import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

from core.metrics import ensure_dir, save_json, auroc, r2_score
from core.rsi import RSIConfig, evolve
from core.twin import StructuredTwin, TwinSpec

# diet / metabolic parameters that vary across the virtual population
DIM = ["n_meals", "meal_size", "meal_window", "meal_phase", "ffa_base", "ffa_pulse",
       "insulin_gain", "ins_sens", "srebp_gain", "chrebp_gain", "acc_max", "fas_max",
       "cpt1_max", "atgl_max", "vldl_max", "pfk", "gng"]
DIM_LABEL = {
    "n_meals": "meals / day", "meal_size": "meal glucose load", "meal_window": "eating window",
    "meal_phase": "eating phase (late = evening)", "ffa_base": "basal plasma FFA", "ffa_pulse": "postprandial FFA surge",
    "insulin_gain": "insulin secretion gain", "ins_sens": "hepatic insulin sensitivity",
    "srebp_gain": "SREBP-1c tone (DNL)", "chrebp_gain": "ChREBP tone (DNL)", "acc_max": "ACC capacity",
    "fas_max": "FAS capacity", "cpt1_max": "CPT1 / β-oxidation capacity", "atgl_max": "ATGL lipolysis capacity",
    "vldl_max": "VLDL export capacity", "pfk": "glycolytic flux (PFK)", "gng": "gluconeogenesis tone",
}
# literature-informed sign prior for the net lipogenic effect of each diet axis
PRIOR_SIGN = {"n_meals": +0.25, "meal_size": +0.55, "meal_window": -0.1, "meal_phase": +0.2,
              "ffa_base": +0.55, "ffa_pulse": +0.2, "insulin_gain": +0.1, "ins_sens": -0.35,
              "srebp_gain": +0.35, "chrebp_gain": +0.3, "acc_max": +0.25, "fas_max": +0.35,
              "cpt1_max": -0.35, "atgl_max": -0.15, "vldl_max": -0.2, "pfk": -0.2, "gng": 0.0}
INTERACTION_DIMS = ["n_meals", "meal_size", "meal_window", "meal_phase", "ffa_base", "ins_sens",
                    "srebp_gain", "chrebp_gain", "cpt1_max", "vldl_max"]


def default_params():
    import hep_model as H
    p = np.zeros(H.N_PARAMS)
    p[H.P_N_MEALS] = 3; p[H.P_MEAL_SIZE] = 7.0; p[H.P_FFA_BASE] = 0.2; p[H.P_FFA_PULSE] = 0.2
    p[H.P_INSULIN_GAIN] = 2.0; p[H.P_INS_SENS] = 1.0; p[H.P_SREBP_GAIN] = 1.0; p[H.P_CHREBP_GAIN] = 1.0
    p[H.P_ACC_MAX] = 0.9; p[H.P_FAS_MAX] = 1.2; p[H.P_CPT1_MAX] = 0.9; p[H.P_ATGL_MAX] = 0.4; p[H.P_VLDL_MAX] = 0.24
    p[H.P_K_FFA_OX] = 1.0; p[H.P_ROS_COUPLING] = 0.15; p[H.P_PFK] = 3.0; p[H.P_GNG] = 0.8
    p[H.P_STEATOSIS_THR] = 6.0; p[H.P_PERIOD] = 1440.0; p[H.P_MEAL_WINDOW] = 0.6; p[H.P_MEAL_PHASE] = 0.15
    return p


PARAM_KEYS = {"n_meals": "P_N_MEALS", "meal_size": "P_MEAL_SIZE", "ffa_base": "P_FFA_BASE", "ffa_pulse": "P_FFA_PULSE",
              "insulin_gain": "P_INSULIN_GAIN", "ins_sens": "P_INS_SENS", "srebp_gain": "P_SREBP_GAIN",
              "chrebp_gain": "P_CHREBP_GAIN", "acc_max": "P_ACC_MAX", "fas_max": "P_FAS_MAX", "cpt1_max": "P_CPT1_MAX",
              "atgl_max": "P_ATGL_MAX", "vldl_max": "P_VLDL_MAX", "pfk": "P_PFK", "gng": "P_GNG",
              "meal_window": "P_MEAL_WINDOW", "meal_phase": "P_MEAL_PHASE"}


def _simulate_one(task):
    idx, vec, seed = task
    import hep_model as H
    p = default_params()
    for k, v in zip(DIM, vec):
        key = PARAM_KEYS.get(k)
        if key is not None:
            p[getattr(H, key)] = float(v)
    # 24-h pre-equilibration + 3 simulated days (4320 min); read day 3-4 (t >= 2880)
    t, tg, ros, g, ffa, ins = H.simulate(p, duration_min=4320.0, dt=0.25)
    late = t >= 2880.0
    tg3 = tg[late]; ros3 = ros[late]; t3 = t[late]
    balance = float(tg3.mean())                      # dynamic balance point (time-averaged TG)
    thr = 100.0                                       # steatosis threshold (relative units)
    above = tg3 > thr
    # time of first upward crossing of the threshold within the day (hour) and fraction of day above it
    frac_above = float(above.mean())
    if above.any():
        first_hr = float(t3[np.argmax(above)] - 2880.0) / 60.0
        peak_hr = float(t3[np.argmax(tg3)] - 2880.0) / 60.0
    else:
        first_hr = -1.0
        peak_hr = float(t3[np.argmax(tg3)] - 2880.0) / 60.0
    # daily net change across day 3-4 (formation minus clearance over the day)
    day_start = int(np.argmin(np.abs(t3 - 2880.0))); day_end = int(np.argmin(np.abs(t3 - 4320.0)))
    delta = float(tg3[min(day_end, len(tg3) - 1)] - tg3[day_start])
    return {
        "idx": idx, "balance_tg": balance, "log_balance": float(np.log(balance + 1.0)),
        "delta_tg": delta, "mean_tg": balance, "max_tg": float(tg3.max()),
        "min_tg": float(tg3.min()), "peak_to_trough": float(tg3.max() - tg3.min()),
        "ros_max": float(ros3.max()), "tg_end": float(tg3[-1]),
        "frac_above": frac_above, "first_crossing_hr": first_hr, "peak_hr": peak_hr,
        "tg_curve": np.round(tg3[::15], 3).tolist(),       # every 15 min -> 96 points
        "ros_curve": np.round(ros3[::15], 3).tolist(),
        "g_curve": np.round(g[late][::15], 2).tolist(),
        "ins_curve": np.round(ins[late][::15], 2).tolist(),
    }


def generate_dataset(n=1200, seed=20261216, n_workers=10):
    rng = np.random.default_rng(seed)
    tasks = []
    for i in range(n):
        n_meals = float(rng.integers(1, 7))
        meal_size = float(rng.uniform(3.0, 18.0))
        meal_window = float(rng.uniform(0.12, 0.9))
        meal_phase = float(rng.uniform(0.0, 0.8))
        ffa_base = float(rng.uniform(0.1, 1.0))
        ffa_pulse = float(rng.uniform(0.0, 0.45))
        insulin_gain = float(rng.uniform(0.8, 3.0))
        ins_sens = float(rng.uniform(0.4, 1.2))
        srebp = float(rng.uniform(0.5, 1.6))
        chrebp = float(rng.uniform(0.5, 1.6))
        acc = float(rng.uniform(0.5, 1.4))
        fas = float(rng.uniform(0.6, 1.6))
        cpt1 = float(rng.uniform(0.4, 1.5))
        atgl = float(rng.uniform(0.1, 0.45))
        vldl = float(rng.uniform(0.1, 0.4))
        pfk = float(rng.uniform(1.8, 4.5))
        gng = float(rng.uniform(0.3, 1.4))
        vec = [n_meals, meal_size, meal_window, meal_phase, ffa_base, ffa_pulse, insulin_gain, ins_sens,
               srebp, chrebp, acc, fas, cpt1, atgl, vldl, pfk, gng]
        tasks.append((i, vec, seed + i))
    t0 = time.time()
    res = []
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        for r in ex.map(_simulate_one, tasks, chunksize=4):
            res.append(r)
    res.sort(key=lambda d: d["idx"])
    dt = np.array([r["log_balance"] for r in res])
    bal = np.array([r["balance_tg"] for r in res])
    print(f"simulated {n} diet scenarios in {time.time()-t0:.1f}s | log-balance mean={dt.mean():.2f} sd={dt.std():.2f} "
          f"| TG balance point median={np.median(bal):.1f} p10={np.quantile(bal,0.1):.1f} p90={np.quantile(bal,0.9):.1f} "
          f"| steatotic (balance>100) frac={np.mean(bal > 100):.3f}")
    return tasks, res


def build_features(tasks, results):
    X = np.asarray([t[1] for t in tasks], float)
    y = np.asarray([r["log_balance"] for r in results], float)
    return X, y


def twin_spec():
    names = [DIM_LABEL[d] for d in DIM]
    sign = np.array([PRIOR_SIGN[d] for d in DIM])
    prior = np.array([PRIOR_SIGN[d] for d in DIM]) * 1.0
    idx_map = {d: i for i, d in enumerate(DIM)}
    inter_names, pairs = [], []
    for a in range(len(INTERACTION_DIMS)):
        for b in range(a + 1, len(INTERACTION_DIMS)):
            da, db = INTERACTION_DIMS[a], INTERACTION_DIMS[b]
            inter_names.append(f"{da} x {db}")
            pairs.append((idx_map[da], idx_map[db]))
    # ---- first-principles candidates (appended; indices 45..67) ----
    # Mass-balance view of hepatic lipid handling:
    #   TG accumulation = (DNL capacity + FFA uptake + lipolysis) - (beta-oxidation + VLDL export)
    # Every candidate term is a dimensionless flux, ratio, threshold hinge or load integral built
    # from that balance and from the diurnal nutrient rhythm (chrononutrition).
    inter_names += [
        "DNL capacity (SREBP x ChREBP x ACC x FAS)",
        "DNL : FAO ratio (lipogenic–oxidative balance)",
        "carb load / insulin sensitivity (meals x load / ins_sens)",
        "HFHS triple load (meals x load x FFA)",
        "late-eating x large meal",
        "meals x compressed eating window",
        "FFA exposure integral (basal + meals x surge)",
        "postprandial FFA surge x meal load",
        "DNL : VLDL export bottleneck",
        "lipolysis x FFA (ATGL x FFA)",
        "unrestrained lipolysis in insulin resistance",
        "glycolytic clearance of glucose load (meal x PFK)",
        "hyperinsulinaemic SREBP-1c drive (insulin x sens x SREBP)",
        "unsuppressed gluconeogenesis in insulin resistance",
        "late eating x FFA",
        "square[ffa_base]",
        "square[meal_size]",
        "lipotoxicity hinge[ffa_base > 0.55]",
        "high-carb hinge[meal_size > 12]",
        "insulin-resistance hinge[ins_sens < 0.6]",
        "narrow window x late phase",
        "malonyl-CoA brake on CPT1 (FAO inhibition)",
        "lipogenic flux vs CPT1 capacity (ACC x FAS / CPT1)",
        # --- literature pass (literature: chrononutrition / circadian mistiming, PNPLA3-DNL,
        # mitochondrial FAO capacity, VLDL/MTP export bottleneck, lipotoxic ROS) ---
        # Residual diagnosis on the calibration pool pointed at meal-frequency curvature,
        # meal frequency x lipolysis (ATGL), FFA load x VLDL export and glycolytic flux.
        "square[n_meals] (meal-frequency curvature)",
        "meal frequency x lipolysis (n_meals x ATGL)",
        "meal load x lipolysis (meal_size x ATGL)",
        "meal load x FAO capacity (meal_size x CPT1)",
        "FFA load : VLDL export ratio (ffa_base / VLDL)",
        "FFA load x VLDL saturation hinge[vldl_max < 0.2]",
        "circadian mistiming load (n_meals x late phase x compressed window)",
        "nocturnal lipogenic load (meals x late phase / insulin sensitivity)",
        "glycolytic clearance x meal load (PFK x meal_size)",
        "glycolytic clearance x meal frequency (PFK x n_meals)",
        "DNL x insulin resistance (DNL capacity x (1.5 - ins_sens))",
        "lipotoxic ROS load (ffa_base x (1 - CPT1/1.2))",
        "VLDL export saturation (1 - exp(-vldl_max / 0.24))",
        "hepatic lipid retention index (DNL + FFA uptake) / (FAO + VLDL)",

        # ---- pass: PubMed/iCite literature candidates ----
        "lipogenic drive x FFA (dnl x ffa_base)",
        "lipogenic drive per meal (dnl x meal_size)",
        "DNL capacity x meal frequency (dnl x n_meals)",
        "insulin suppression of lipolysis (atgl / (0.2 + ins_sens))",
        "FFA uptake x VLDL export (vldl_max x ffa_base)",
        "fasting window / meal frequency (meal_window / n_meals)",
        "nocturnal FFA (meal_phase x ffa_base)",
    ]

    def base_fn(X):
        # centred log-like transform of parameters: use raw X (standardised by twin)
        return X

    def inter_fn(X):
        cols = [X[:, i] * X[:, j] for i, j in pairs]
        dnl = X[:, 8] * X[:, 9] * X[:, 10] * X[:, 11]          # SREBP x ChREBP x ACC x FAS
        cols += [
            np.log(dnl + 1e-6),
            np.log(dnl / X[:, 12] + 1e-6),
            X[:, 0] * X[:, 1] / X[:, 7],
            X[:, 0] * X[:, 1] * X[:, 4],
            X[:, 3] * X[:, 1],
            X[:, 0] * (1.0 - X[:, 2]),
            X[:, 4] + X[:, 0] * X[:, 5],
            X[:, 5] * X[:, 1],
            np.log(dnl / X[:, 14] + 1e-6),
            X[:, 13] * X[:, 4],
            X[:, 13] * (1.6 - X[:, 7]),
            X[:, 1] * X[:, 15],
            X[:, 6] * X[:, 7] * X[:, 8],
            X[:, 16] * (1.5 - X[:, 7]),
            X[:, 3] * X[:, 4],
            X[:, 4] ** 2,
            X[:, 1] ** 2,
            np.maximum(0.0, X[:, 4] - 0.55),
            np.maximum(0.0, X[:, 1] - 12.0),
            np.maximum(0.0, 0.6 - X[:, 7]),
            X[:, 2] * X[:, 3],
            X[:, 12] * (1.3 - X[:, 10] * X[:, 11] / 2.25),
            X[:, 10] * X[:, 11] / (X[:, 12] + 0.3),
        ]
        # ---- later-pass candidates ----
        nm = X[:, 0]; ms = X[:, 1]; win = X[:, 2]; ph = X[:, 3]; ffa = X[:, 4]
        ins = X[:, 7]; cpt = X[:, 12]; atgl = X[:, 13]; vldl = X[:, 14]; pfk = X[:, 15]
        cols += [
            nm ** 2,
            nm * atgl,
            ms * atgl,
            ms * cpt,
            ffa / np.maximum(vldl, 1e-3),
            ffa * np.maximum(0.0, 0.2 - vldl) * 10.0,
            nm * ph * (1.0 - win),
            nm * ph / np.maximum(ins, 0.2),
            pfk * ms,
            pfk * nm,
            dnl * (1.5 - ins),
            ffa * np.maximum(0.0, 1.0 - cpt / 1.2),
            1.0 - np.exp(-vldl / 0.24),
            (dnl + ffa) / (cpt + vldl + 0.3),
        ]

        # ---- pass: literature (PNPLA3-DNL x FFA; fructose/lipogenesis per meal; chrononutrition; VLDL export)
        cols += [
            dnl * ffa,
            dnl * ms,
            dnl * nm,
            atgl / (0.2 + ins),
            vldl * ffa,
            win / np.maximum(nm, 0.5),
            ph * ffa,
        ]
        return np.stack(cols, axis=1)

    return TwinSpec(
        slug="hepatocyte", title="Virtual Hepatocyte", slug_zh="虚拟肝细胞",
        base_fn=base_fn, base_names=names, inter_fn=inter_fn, inter_names=inter_names,
        base_sign=sign, task="regression", prior_w=prior, prior_b=0.0,
        max_active_genes=12, raw_feature_names=DIM,
        notes="Hypothesis space adds chrononutrition, lipotoxicity, VLDL-export and lipogenic-drive coupling terms from the lipid mass balance.",
    )

def main(quick=False):
    out_dir = os.path.join(HERE, "results")
    data_dir = ensure_dir(os.path.join(HERE, "data"))
    n = 300 if quick else 1200
    cache = os.path.join(data_dir, "diet_library.npy")
    if os.path.exists(cache) and not quick:
        blob = np.load(cache, allow_pickle=True).item()
        tasks, results = blob["tasks"], blob["results"]
        print(f"loaded cached library: {len(results)} scenarios")
    else:
        tasks, results = generate_dataset(n=n, n_workers=10)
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
    _aug_seed = 7717 + 2
    try:
        if os.path.exists(_cache_path):
            _z = np.load(_cache_path); X_aug, y_aug = _z["X"], _z["y"]
        else:
            X_aug, y_aug = _bench.dynamic_aug_dataset(HERE, "02", tasks, n=200, seed=_aug_seed)
            np.savez(_cache_path, X=X_aug, y=y_aug)
        data["X_aug"] = X_aug; data["y_aug"] = y_aug
        print(f"verifier corners: {len(X_aug)} synthetic scenarios beyond the library range")
    except Exception as _exc:
        print("corner augmentation skipped:", _exc)
    spec = _bench.extend_spec(twin_spec(), X[idx_tr])
    twin = StructuredTwin(spec, X[idx_tr])
    # Baseline = literature-sign-constrained linear model fitted on the training split
    # (magnitudes from data, directions from hepatic-lipid physiology).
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
                    seed=20261216, verbose=True, init_genome=(th0, genes0), complexity_penalty=0.003,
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
            _bm = _bench.evaluate_dynamic(HERE, "02", None, tasks, results, X, y, idx_tr, idx_dev,
                                          twin, best, th0, g0, th_boot, res, seed=20261215 + 2)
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
    print("\n== Hepatocyte RSI ==")
    print("tier:", res["tier"], "| baseline R2:", round(res["baseline"]["r2"], 4),
          "-> evolved R2:", round(res["evolved"]["r2"], 4),
          "| gate delta:", round(res["gate"]["delta_mean"], 2),
          "| perm pass rate:", res["probes"]["permutation_pass_rate"])
    print("active interactions:", res["architecture"]["active_interactions"])

    # ---------------- figures ----------------
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig_dir = ensure_dir(os.path.join(out_dir, "figures"))

    # 1) TG trajectories for four diets (representative scenarios from the simulated library)
    import hep_model as H
    import hep_model as HM
    _rev = {getattr(HM, v): k for k, v in PARAM_KEYS.items()}
    def run_diet(kw, duration=4320.0):
        vec = [np.nan] * len(DIM)
        p = default_params()
        for k, v in kw.items():
            name = _rev.get(k, "n_meals")
            vec[DIM.index(name)] = v
        for dim, v in zip(DIM, vec):
            if np.isfinite(v):
                p[getattr(HM, PARAM_KEYS[dim])] = float(v)
        return H.simulate(p, duration, 0.25)
    diets = [
        ("Chow 3 meals", {}),
        ("High-sucrose", {H.P_MEAL_SIZE: 15.0, H.P_INS_SENS: 0.75}),
        ("High-fat", {H.P_FFA_BASE: 0.7, H.P_FFA_PULSE: 0.25}),
        ("HFHS + insulin resistance", {H.P_MEAL_SIZE: 15.0, H.P_INS_SENS: 0.6, H.P_FFA_BASE: 0.7, H.P_FFA_PULSE: 0.25}),
        ("Late-night eating", {H.P_MEAL_WINDOW: 0.12, H.P_MEAL_PHASE: 0.78}),
    ]
    colors = ["#0f766e", "#2563eb", "#d97706", "#dc2626", "#7c3aed"]
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 3.8), dpi=140)
    curves = {}
    for (nm, kw), c in zip(diets, colors):
        t, tg, ros, g, ffa, ins = run_diet(kw)
        m = t >= 1440
        hrs = (t[m] - 1440) / 60.0
        axes[0].plot(hrs, tg[m], color=c, lw=1.5, label=nm)
        axes[1].plot(hrs, ros[m], color=c, lw=1.5, label=nm)
        curves[nm] = {"t_h": hrs[::6].tolist(), "tg": tg[m][::6].tolist(), "ros": ros[m][::6].tolist()}
    axes[0].set(xlabel="Time (h, day 2–3)", ylabel="Hepatocyte TG pool", title="Lipid droplet trajectory under diet rhythms")
    axes[0].legend(fontsize=7, frameon=False)
    axes[1].set(xlabel="Time (h, day 2–3)", ylabel="Oxidative stress marker", title="Lipotoxic stress")
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(os.path.join(fig_dir, "tg_trajectories.png")); plt.close(fig)

    # 2) RSI summary
    hist = res["history"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6), dpi=140)
    axes[0].plot([0] + [h["gen"] for h in hist],
                 [twin.score(th0, g0, data["X_dev"], data["y_dev"])["score"]] + [h["best_dev_score"] for h in hist],
                 color="#2563eb", lw=2)
    axes[0].set(xlabel="RSI generation", ylabel="Dev R²", title="Verifier-gated evolution (dev split only)")
    axes[0].spines[["top", "right"]].set_visible(False)
    axes[1].plot([0, 1], [res["baseline"]["r2"], res["evolved"]["r2"]], "o-", color="#0f766e", lw=2)
    axes[1].set_xticks([0, 1]); axes[1].set_xticklabels(["Literature prior", "Evolved twin"])
    axes[1].set(ylabel="Held-out R²", title="Held-out prediction of net 24-h lipid accumulation")
    axes[1].spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(os.path.join(fig_dir, "rsi_summary.png")); plt.close(fig)

    # 3) correlation scatter
    fig, ax = plt.subplots(figsize=(5.4, 4.6), dpi=140)
    yt = np.exp(np.asarray(data["y_test"])); pe = np.exp(np.asarray(res["_pred"]["pred_evolved"])); pb = np.exp(np.asarray(res["_pred"]["pred_baseline"]))
    ax.scatter(yt, pb, s=10, alpha=0.35, color="#94a3b8", label=f"prior (log R²={res['baseline']['r2']:.2f})")
    ax.scatter(yt, pe, s=10, alpha=0.65, color="#0f766e", label=f"evolved (log R²={res['evolved']['r2']:.2f})")
    lo, hi = 1, max(yt.max(), pe.max())
    ax.plot([lo, hi], [lo, hi], "k--", lw=0.8)
    ax.set(xlabel="Simulated TG balance point", ylabel="Predicted TG balance point", title="Held-out diet scenarios", xscale="log", yscale="log")
    ax.legend(fontsize=8, frameon=False); ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(os.path.join(fig_dir, "pred_vs_true.png")); plt.close(fig)

    res_public = {k: v for k, v in res.items() if not k.startswith("_")}
    if _bm is not None:
        _bench_summary = _bench.summarise_for_web(_bm)
    payload = {
        "slug": "hepatocyte", "title": "Virtual Hepatocyte", "index": 2,
        "headline": "Diet rhythms set the hepatocyte lipid balance point",
        "summary": "A rule-based hepatocyte metabolic network (GLUT2/GK glucose uptake, glycolysis, glycogen buffering, SREBP-1c/ChREBP-driven de novo lipogenesis, CPT1-governed β-oxidation, ATGL lipolysis and VLDL export) simulated across a virtual population of 1,200 diet rhythms. The RSI-evolved twin predicts the dynamic balance point of the lipid droplet pool and the daily time window of steatotic disequilibrium.",
        "mechanism": ["6-pool ODE: G6P, malonyl-CoA/ACC, TG lipid droplet, ROS, fatty-acyl-CoA, VLDL carrier",
                      "Periodic nutrient forcing: meal glucose pulses, FFA, insulin with hepatic insulin sensitivity",
                      "Malonyl-CoA -> CPT1 crosstalk couples DNL to β-oxidation (Randle-like switch)",
                      "Readout: TG balance point (time-averaged day-3 droplet pool), hours above steatosis threshold, lipotoxic ROS"],
        "data": {"source": "Rule-based hepatocyte model calibrated on classic hepatic lipid-handling phenotypes; see hep_model.py", "n_scenarios": len(results),
                 "steatotic_fraction": float(np.mean(np.exp(y) > 100))},
        "headline_metrics": {"baseline_r2": res["baseline"]["r2"], "evolved_r2": res["evolved"]["r2"],
                             "delta": res["gate"]["delta_mean"], "ci": [res["gate"]["ci_low"], res["gate"]["ci_high"]],
                             "tier": res["tier"], "n_genes": res["evolved"]["n_genes"], "n_scenarios": len(results)},
        "curves": curves,
    }
    if _bm is not None:
        payload["headline_metrics"]["benchmark"] = _bench_summary
    save_json({**payload, "result": res_public}, os.path.join(out_dir, "web_payload.json"))
    save_json({"curves": curves, "history": hist}, os.path.join(out_dir, "traces.json"))
    save_json({"baseline": res["baseline"], "evolved": res["evolved"], "gate": res["gate"], "tier": res["tier"],
               "probes": res["probes"], "active_interactions": res["architecture"]["active_interactions"],
               "training": {"train": len(idx_tr), "dev": len(idx_dev), "test": len(idx_te)}},
              os.path.join(out_dir, "summary.json"))
    return res


if __name__ == "__main__":
    main(quick="--quick" in sys.argv)
