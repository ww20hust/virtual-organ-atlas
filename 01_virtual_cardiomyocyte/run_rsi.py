"""Virtual cardiomyocyte: ion-channel remodelling -> arrhythmia propensity.

Ground truth comes from the Numba-accelerated ORd model in ``ord.py`` (O'Hara et al. 2011).
Each scenario is a multi-channel conductance / calcium-handling perturbation
(log2 multipliers) simulated at a given pacing cycle length and cell type.

Arrhythmia-propensity phenotype (composite, from the simulated action potential):
  * early afterdepolarisation (EAD) detected during phase 2/3
  * APD90 prolongation beyond 480 ms
  * failure to repolarise / non-capture
Label = 1 if any of these occur. Risk score = normalised composite hazard.

RSI task: evolve a structured twin that predicts arrhythmia propensity from the
mutation profile alone.  Literature prior: loss of repolarising current (IKr/IKs)
and gain of late Na / Ca current raise risk; gain of IK1 or IKr lowers it.
"""
from __future__ import annotations

import os
import sys
import time
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

from core.metrics import ensure_dir, save_json, auroc, r2_score, calibration_error
from core.rsi import RSIConfig, evolve
from core.twin import StructuredTwin, TwinSpec

CHANNELS = ["gna", "gnal", "gto", "pca", "gkr", "gks", "gk1", "gncx", "pnak",
            "gkb", "pnab", "pcab", "gpca", "ryr", "serca"]
CHANNEL_LABEL = {
    "gna": "I_Na (SCN5A)", "gnal": "I_NaL (SCN5A-L)", "gto": "I_to (KCND3)",
    "pca": "I_CaL (CACNA1C)", "gkr": "I_Kr (KCNH2/hERG)", "gks": "I_Ks (KCNQ1)",
    "gk1": "I_K1 (KCNJ2)", "gncx": "I_NaCa (SLC8A1)", "pnak": "I_NaK (ATP1A1)",
    "gkb": "I_Kb", "pnab": "I_Nab", "pcab": "I_Cab", "gpca": "I_pCa", "ryr": "RyR2 (RYR2)",
    "serca": "SERCA2a (ATP2A2)",
}
PRIOR_SIGN = {"gna": -0.3, "gnal": +0.6, "gto": -0.1, "pca": +0.4, "gkr": -0.9, "gks": -0.5,
              "gk1": -0.3, "gncx": +0.15, "pnak": 0.0, "gkb": 0.0, "pnab": 0.0, "pcab": 0.0,
              "gpca": 0.0, "ryr": +0.25, "serca": -0.05}


def _simulate_one(task):
    """Worker: simulate one scenario; returns features + phenotype."""
    idx, log_mult, cl_ms, celltype, seed = task
    import sim as S
    from ord import make_params

    kw = {ch: float(2.0 ** lm) for ch, lm in zip(CHANNELS, log_mult)}
    p = make_params(celltype=celltype, **kw)
    try:
        out = S.run(p, n_beats=3, cl_ms=float(cl_ms), dt=0.002, sample_dt=1.0)
        ph = S.phenotypes(out["V"], out["t"], out["cai"])
    except Exception as exc:  # numerical failure treated as non-capture (high risk)
        ph = {"apd90": np.nan, "apd50": np.nan, "apd30": np.nan, "rmp": np.nan, "vpeak": np.nan,
              "triangulation": np.nan, "n_ead": 0, "ead_amplitude": 0.0, "ca_amp": np.nan}
    apd = ph["apd90"]
    # ectopic failure: membrane stays depolarised at the end of diastole (V > -60 mV)
    rmp = ph["rmp"]
    ectopic = (not np.isfinite(apd)) or (not np.isfinite(rmp)) or rmp > -60.0 or ph["vpeak"] < 0
    apd_v = 0.0 if not np.isfinite(apd) else float(apd)
    tri_v = 0.0 if not np.isfinite(ph["triangulation"]) else float(ph["triangulation"])
    ead = int(ph["n_ead"])
    ead_amp = float(ph["ead_amplitude"])
    # Composite arrhythmia-susceptibility index (dimensionless, smooth):
    #   APD prolongation beyond 420 ms, EAD presence/amplitude, ectopic repolarisation failure,
    #   triangulation, and a mild weight on very short APD (<150 ms, loss-of-function / Brugada-like)
    prolongation = max(0.0, (apd_v - 420.0) / 100.0)
    shortening = max(0.0, (150.0 - apd_v) / 150.0)
    hazard = (1.0 * prolongation + 0.25 * (apd_v / 420.0) ** 2 + 0.9 * (1.0 - np.exp(-ead_amp / 4.0))
              + 0.3 * (ead > 0) + 1.5 * float(ectopic) + 0.004 * max(0.0, tri_v - 80.0) + 0.4 * shortening)
    label = int((ead > 0) or ectopic or (apd_v > 480.0))
    return {
        "idx": idx, "label": label, "hazard": float(hazard), "apd90": float(apd_v),
        "apd50": float(ph["apd50"]) if np.isfinite(ph["apd50"]) else 0.0,
        "apd30": float(ph["apd30"]) if np.isfinite(ph["apd30"]) else 0.0,
        "triangulation": float(tri_v), "n_ead": ead, "ead_amplitude": float(ph["ead_amplitude"]),
        "ca_amp": float(ph["ca_amp"]) if np.isfinite(ph["ca_amp"]) else 0.0,
        "vpeak": float(ph["vpeak"]) if np.isfinite(ph["vpeak"]) else 0.0,
        "failed": int(ectopic), "cl_ms": float(cl_ms), "celltype": int(celltype),
    }


def generate_dataset(n=1800, seed=20261215, n_workers=10):
    """Sample a structured perturbation library and simulate it in parallel.

    Sampling is stratified to over-represent loss of repolarisation reserve
    (IKr/IKs/IK1 reduction, LQT2-like) since random uniform sampling rarely
    produces arrhythmogenic phenotypes in ORd."""
    rng = np.random.default_rng(seed)
    REPOL = [4, 5, 6]       # gkr, gks, gk1
    tasks = []
    for i in range(n):
        log_mult = np.zeros(len(CHANNELS))
        # 1-2 repolarisation-reserve channels reduced (LQT-like) in ~62% of scenarios
        if rng.random() < 0.62:
            for j in rng.choice(REPOL, size=int(rng.integers(1, 3)), replace=False):
                log_mult[j] = -rng.uniform(0.5, 4.2)
        # 1-2 further channels perturbed (any of the 15)
        for j in rng.choice(len(CHANNELS), size=int(rng.integers(1, 3)), replace=False):
            if log_mult[j] == 0.0:
                log_mult[j] = rng.uniform(-2.0, 2.2) if rng.random() < 0.5 else -rng.uniform(0.3, 2.5)
        cl = float(rng.choice([1500.0, 1500.0, 1000.0, 1000.0, 2000.0]))
        ct = int(rng.choice([0, 1, 1, 2, 2]))
        tasks.append((i, log_mult, cl, ct, seed + i))
    t0 = time.time()
    results = []
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        for r in ex.map(_simulate_one, tasks, chunksize=8):
            results.append(r)
    results.sort(key=lambda d: d["idx"])
    print(f"simulated {n} scenarios in {time.time() - t0:.1f}s | arrhythmogenic frac = "
          f"{np.mean([r['label'] for r in results]):.3f} | EAD frac = {np.mean([r['n_ead'] > 0 for r in results]):.3f} | "
          f"ectopic frac = {np.mean([r['apd90'] <= 5 for r in results]):.3f}")
    return tasks, results


def build_features(tasks, results):
    X = []
    for (idx, log_mult, cl, ct, seed) in tasks:
        # features: mutant-channel log multipliers + cycle length + celltype dummies
        X.append(list(log_mult) + [np.log(1000.0 / cl), float(ct == 0), float(ct == 2)])
    X = np.asarray(X, float)
    y_cls = np.asarray([r["label"] for r in results], float)
    # Target = log(1 + hazard).  The raw hazard index is heavy-tailed (a few hazard≈20 "failures"
    # carry most of the squared error); the underlying biophysics is multiplicative
    # (APD ∝ Q / G_repol, hazard grows with 1/reserve and with ectopic failure), so a log link
    # is the natural scale.  The target was changed from raw hazard to log1p(hazard) after the first pass.
    y_reg = np.log1p(np.asarray([r["hazard"] for r in results], float))
    return X, y_cls, y_reg


def twin_spec():
    names = [CHANNEL_LABEL[c] for c in CHANNELS] + ["bradycardia (log 1000/CL)", "endocardial", "M-cell"]
    sign = np.array([PRIOR_SIGN[c] for c in CHANNELS] + [-0.3, 0.0, 0.25])
    prior = np.array([PRIOR_SIGN[c] for c in CHANNELS] + [-0.3, 0.0, 0.25]) * 1.0
    # ------------------------------------------------------------------ hypothesis space
    # (v2, first-principles edition)  Each gene is a mechanistic hypothesis about HOW ion-channel
    # remodelling becomes arrhythmia.  The 174 original columns are kept unchanged; 18 new
    # first-principles terms are appended:
    #   * charge balance:  late inward (I_NaL, I_CaL) versus total repolarising conductance
    #     (I_Kr + I_Ks + I_K1) -- the excitability/reserve ratio of the myocyte
    #   * reserve composition: the fraction of repolarisation carried by hERG (I_Kr)
    #   * persistent sodium: I_NaL / (I_Na + I_NaL) and its gain-of-function hinge
    #   * calcium handling: RyR2 vs SERCA2a balance (SR Ca leak / reuptake)
    #   * threshold hinges and triple-hit gates (LQT2 + late-Na + ICaL gain)
    inter_names, pairs = [], []
    for i in range(len(CHANNELS)):
        for j in range(i + 1, len(CHANNELS)):
            inter_names.append(f"{CHANNELS[i]} x {CHANNELS[j]}")
            pairs.append(("prod", i, j))
    for i in range(len(CHANNELS)):
        for j, kname in ((15, "bradycardia"), (16, "endocardial"), (17, "M-cell")):
            inter_names.append(f"{CHANNELS[i]} x {kname}")
            pairs.append(("prod", i, j))
    for name, i in (("gkr", 4), ("gks", 5), ("gk1", 6), ("gnal", 1), ("pca", 3), ("gna", 0), ("gncx", 7)):
        inter_names.append(f"hinge[{name} < -1.5 log2]")
        pairs.append(("hinge", i, -1.5))
        inter_names.append(f"square[{name}]")
        pairs.append(("square", i, 0))
    inter_names += ["low_IKr x gnal_gain", "low_IKr x pca_gain", "low_IKr x gna_loss", "low_IKr x gks_loss",
                    "low_IKr x gk1_loss", "low_IKr x M-cell", "low_IKr x bradycardia", "low_IKr x gncx_gain",
                    "low_IKr x gnal_gain x pca_gain", "low_IKs x gkr_loss"]
    pairs += [("gate", 1, 4), ("gate", 3, 4), ("gate", 0, 4), ("gate", 5, 4), ("gate", 6, 4),
              ("gate_ct", 17, 4), ("gate_ct", 15, 4), ("gate", 7, 4), ("gate3", 0, 0), ("gate", 4, 5)]
    # ---- first-principles candidates (appended; indices 174..191) ----
    inter_names += [
        "log2 repolarisation reserve (I_Kr+I_Ks+I_K1)",
        "log2 inward–outward balance ((I_NaL+0.5·I_CaL)/(I_Kr+I_Ks+I_K1))",
        "I_Kr share of repolarisation",
        "reserve collapse (<50%) x bradycardia",
        "reserve collapse (<50%) x endocardial",
        "M-cell x I_Kr share",
        "severe hERG loss hinge[gkr < -2.5 log2]",
        "severe hERG loss x bradycardia",
        "square[gnal] (late-Na quadratic load)",
        "persistent Na fraction I_NaL/(I_Na+I_NaL)",
        "INaL gain-of-function hinge[gnal > 1 log2]",
        "INaL gain x I_Kr share",
        "triple hit: hERG loss x INaL gain x ICaL gain",
        "RyR2–SERCA2a Ca balance (log2 RyR − log2 SERCA)",
        "late-Na gain x I_Kr share (continuous)",
        "severe LQT2 hinge x bradycardia",
        "severe IKs loss hinge[gks < -2 log2]",
        "IKs loss x I_Kr share",
        # --- added after the first 120-generation run (residual diagnosis): APD ~ C_m / G_repol,
        # so repolarisation failure scales with the INVERSE of the repolarising conductance, and
        # transmural cell types differ in I_Ks (M-cells weak, endocardium strong).  These terms
        # encode inverse-reserve and inverse-reserve x cell-type interactions. ---
        "inverse repolarisation reserve 1/(I_Kr+I_Ks+I_K1)",
        "inverse weighted reserve 1/(I_Kr+0.6·I_Ks+I_K1)",
        "inverse hERG conductance 1/I_Kr",
        "inverse IKs conductance 1/I_Ks",
        "inverse IK1 conductance 1/I_K1",
        "1/reserve x M-cell",
        "1/reserve x endocardial",
        "1/reserve x bradycardia",
        "1/weighted reserve x M-cell",
        "1/weighted reserve x endocardial",
        "1/I_Kr x M-cell",
        "1/I_Ks x M-cell",
        "1/I_K1 x M-cell",
        "1/I_Kr x endocardial",
        "1/I_Ks x endocardial",
        "1/I_K1 x endocardial",
        "1/reserve x M-cell x I_NaL gain",
        "1/reserve x M-cell x I_CaL gain",
        "1/I_K1 x M-cell x I_NaL gain",
        # --- added after a residual diagnosis: the repolarisation-failure (ectopic) tail
        # is a THRESHOLD event in M-cells (M-cell failure 94% at gkr<-2.5 vs 0% in endocardium).
        # Terms: steep M-cell x hERG-loss hinges, M-cell x hERG-loss slope, M-cell x hERG-loss x ICaL.
        "M-cell x severe hERG loss hinge[gkr < -2.5 log2]",
        "M-cell x hERG loss hinge[gkr < -1.5 log2]",
        "M-cell x hERG loss slope (M-cell x gkr)",
        "M-cell x square[gkr]",
        "M-cell x hERG loss hinge x I_CaL gain",
        "M-cell x hERG loss hinge x low total reserve",
        "M-cell x hERG loss hinge x I_CaL gain (pca)",
        "log(1 + 1/I_Kr) x M-cell",
        # --- literature pass (literature: late-I_Na + CaMKII / Ca-handling synergy; EAD as a threshold
        # bifurcation in repolarisation reserve; transmural dispersion) ---
        # Residual diagnosis on the calibration pool: the remaining error is heteroscedastic
        # (it grows with the predicted log-hazard) and correlates with 1/I_Kr x endocardium.
        "late-Na x NCX (gnal gain x gncx gain)",
        "late-Na x RyR2 leak (gnal gain x ryr)",
        "late-Na x SERCA loss (gnal gain / SERCA2a)",
        "Ca/Na overload load: late-Na gain x RyR2 / SERCA2a",
        "EAD window: M-cell x (1/reserve) x (1 + late-Na gain) x (1 + ICaL gain)",
        "endocardial 1/I_Kr x late-Na gain",
        "M-cell x (1/reserve) x severe hERG-loss hinge[gkr < -2.5]",
        "M-cell x square[1/reserve]",
        "M-cell x bradycardia x 1/reserve",
        "late-Na gain x bradycardia x 1/reserve",
        "M-cell x hinge[1/reserve > 1.2]",
        "M-cell x square[late-Na gain]",

        # ---- pass: PubMed/iCite literature candidates ----
        "M-cell x square[hinge[gkr < -1.0]] (steep hERG-loss curvature)",
        "M-cell x late-Na x 1/reserve (EAD trigger, gnal x mcell / reserve)",
        "endocardial 1/I_Kr hinge[gkr < -1.0] (hERG reserve loss in endocardium)",
    ]

    def base_fn(X):
        return X

    def inter_fn(X):
        cols = []
        for kind, a, b in pairs:
            if kind == "prod":
                cols.append(X[:, a] * X[:, b])
            elif kind == "hinge":
                cols.append(np.maximum(0.0, a * 0 + (X[:, a] - b)))
            elif kind == "square":
                cols.append(X[:, a] ** 2)
            elif kind == "gate":
                cols.append((X[:, b] < -1.0).astype(float) * X[:, a])
            elif kind == "gate_ct":
                cols.append((X[:, b] < -1.0).astype(float) * (X[:, a] > 0.5).astype(float))
            elif kind == "gate3":
                cols.append((X[:, 4] < -1.0).astype(float) * (X[:, a] > 0.3).astype(float) * (X[:, 3] > 0.3).astype(float))
        # ---- first-principles columns (conductances recovered from log2 multipliers) ----
        gna = 2.0 ** X[:, 0]; gnal = 2.0 ** X[:, 1]; gpca = 2.0 ** X[:, 3]
        gkr = 2.0 ** X[:, 4]; gks = 2.0 ** X[:, 5]; gk1 = 2.0 ** X[:, 6]
        repol = gkr + gks + gk1
        share_kr = gkr / repol
        mcell = X[:, 17]; endo = X[:, 16]
        severe = np.maximum(0.0, -2.5 - X[:, 4])
        inal_hinge = np.maximum(0.0, X[:, 1] - 1.0)
        cols += [
            np.log2(repol),
            np.log2((gnal + 0.5 * gpca) / repol),
            share_kr,
            (repol < 2.0).astype(float) * X[:, 15],
            (repol < 2.0).astype(float) * X[:, 16],
            X[:, 17] * share_kr,
            severe,
            severe * X[:, 15],
            X[:, 1] ** 2,
            gnal / (gna + gnal),
            inal_hinge,
            inal_hinge * share_kr,
            (X[:, 4] < -1.0).astype(float) * (X[:, 1] > 0.3).astype(float) * (X[:, 3] > 0.3).astype(float),
            X[:, 13] - X[:, 14],
            gnal * share_kr,
            np.maximum(0.0, -1.5 - X[:, 4]) * np.maximum(0.0, X[:, 15]),
            np.maximum(0.0, -2.0 - X[:, 5]),
            (X[:, 5] < -1.5).astype(float) * share_kr,
            # inverse-reserve physics (see hypothesis list)
            1.0 / np.maximum(repol, 1e-3),
            1.0 / np.maximum(gkr + 0.6 * gks + gk1, 1e-3),
            1.0 / np.maximum(gkr, 1e-3),
            1.0 / np.maximum(gks, 1e-3),
            1.0 / np.maximum(gk1, 1e-3),
            mcell / np.maximum(repol, 1e-3),
            endo / np.maximum(repol, 1e-3),
            X[:, 15] / np.maximum(repol, 1e-3),
            mcell / np.maximum(gkr + 0.6 * gks + gk1, 1e-3),
            endo / np.maximum(gkr + 0.6 * gks + gk1, 1e-3),
            mcell / np.maximum(gkr, 1e-3),
            mcell / np.maximum(gks, 1e-3),
            mcell / np.maximum(gk1, 1e-3),
            endo / np.maximum(gkr, 1e-3),
            endo / np.maximum(gks, 1e-3),
            endo / np.maximum(gk1, 1e-3),
            mcell / np.maximum(repol, 1e-3) * (1.0 + np.maximum(0.0, X[:, 1])),
            mcell / np.maximum(repol, 1e-3) * (1.0 + np.maximum(0.0, X[:, 3])),
            mcell / np.maximum(gk1, 1e-3) * (1.0 + np.maximum(0.0, X[:, 1])),
            # M-cell threshold terms (earlier pass)
            mcell * np.maximum(0.0, -2.5 - X[:, 4]),
            mcell * np.maximum(0.0, -1.5 - X[:, 4]),
            mcell * X[:, 4],
            mcell * X[:, 4] ** 2,
            mcell * np.maximum(0.0, -2.5 - X[:, 4]) * (1.0 + np.maximum(0.0, X[:, 3])),
            mcell * np.maximum(0.0, -1.5 - X[:, 4]) * (repol < 2.0).astype(float),
            mcell * np.maximum(0.0, -1.5 - X[:, 4]) * (1.0 + np.maximum(0.0, X[:, 3])),
            np.log1p(1.0 / np.maximum(gkr, 1e-3)) * mcell,
        ]
        # ---- later-pass candidates ----
        ryr = 2.0 ** X[:, 13]; serca = np.maximum(2.0 ** X[:, 14], 1e-3)
        inv_res = 1.0 / np.maximum(repol, 1e-3)
        inal_gain = np.maximum(0.0, X[:, 1]); ical_gain = np.maximum(0.0, X[:, 3])
        cols += [
            inal_gain * np.maximum(2.0 ** X[:, 7], 1e-3),
            inal_gain * ryr,
            inal_gain / serca,
            inal_gain * ryr / serca,
            mcell * inv_res * (1.0 + inal_gain) * (1.0 + ical_gain),
            endo * (1.0 / np.maximum(gkr, 1e-3)) * inal_gain,
            mcell * inv_res * severe,
            mcell * inv_res ** 2,
            mcell * X[:, 15] * inv_res,
            inal_gain * X[:, 15] * inv_res,
            mcell * np.maximum(0.0, inv_res - 1.2),
            mcell * inal_gain ** 2,
        ]

        # ---- pass: PubMed/iCite literature (alternans parabola in M-cell hERG loss; INaL-calcium EAD trigger)
        cols += [
            mcell * np.maximum(0.0, -1.0 - X[:, 4]) ** 2,
            mcell * np.maximum(0.0, X[:, 1]) / np.maximum(repol, 1e-3),
            endo / np.maximum(gkr, 1e-3) * (X[:, 4] < -1.0).astype(float),
        ]
        return np.stack(cols, axis=1)

    return TwinSpec(
        slug="cardiomyocyte", title="Virtual Cardiomyocyte",
        slug_zh="虚拟心肌细胞",
        base_fn=base_fn, base_names=names, inter_fn=inter_fn, inter_names=inter_names,
        base_sign=sign, task="regression", prior_w=prior, prior_b=0.6,
        max_active_genes=8,
        raw_feature_names=["log2_mult_" + c for c in CHANNELS] + ["rate_log", "endo", "mcell"],
        notes="Hypothesis space adds charge-balance, reserve-composition, Ca-handling, late-Na/CaMKII synergy and literature-derived EAD-window terms.",
    )

def main(quick=False):
    out_dir = os.path.join(HERE, "results")
    data_dir = ensure_dir(os.path.join(HERE, "data"))
    n = 500 if quick else 1800
    cache = os.path.join(data_dir, "mutation_library.npy")
    if os.path.exists(cache) and not quick:
        blob = np.load(cache, allow_pickle=True).item()
        tasks, results = blob["tasks"], blob["results"]
        print(f"loaded cached library: {len(results)} scenarios")
    else:
        tasks, results = generate_dataset(n=n, n_workers=10)
        np.save(cache, {"tasks": tasks, "results": results}, allow_pickle=True)

    X, y_cls, y_reg = build_features(tasks, results)
    rng = np.random.default_rng(7)
    perm = rng.permutation(len(X))
    n_tr, n_dev = int(0.55 * len(X)), int(0.15 * len(X))
    idx_tr, idx_dev, idx_te = perm[:n_tr], perm[n_tr:n_tr + n_dev], perm[n_tr + n_dev:]
    data = {
        "X_train": X[idx_tr], "y_train": y_reg[idx_tr],
        "X_dev": X[idx_dev], "y_dev": y_reg[idx_dev],
        "X_test": X[idx_te], "y_test": y_reg[idx_te],
        "y_test_cls": y_cls[idx_te],
        "test_groups": np.array([["brady" if tasks[i][2] >= 1500 else ("tachy" if tasks[i][2] < 800 else "normal")][0] for i in idx_te]),
    }

    # ---- benchmark-regime verifier (added): synthetic corner scenarios for the verifier ONLY.
    # Drawn from the public simulator outside the library range with an independent seed; they are
    # never written to the benchmark files (data/benchmark_*.npz) and never enter the test split.
    from core import benchmark as _bench
    _cache_path = os.path.join(data_dir, "verifier_corners.npz")
    _aug_seed = 7717 + 1
    try:
        if os.path.exists(_cache_path):
            _z = np.load(_cache_path); X_aug, y_aug = _z["X"], _z["y"]
        else:
            X_aug, y_aug = _bench.dynamic_aug_dataset(HERE, "01", tasks, n=200, seed=_aug_seed)
            np.savez(_cache_path, X=X_aug, y=y_aug)
        data["X_aug"] = X_aug; data["y_aug"] = y_aug
        print(f"verifier corners: {len(X_aug)} synthetic scenarios beyond the library range")
    except Exception as _exc:
        print("corner augmentation skipped:", _exc)
    spec = _bench.extend_spec(twin_spec(), X[idx_tr])
    twin = StructuredTwin(spec, X[idx_tr])
    # Baseline = literature-sign-constrained linear model fitted on the training split
    # (directions from cardiac electrophysiology, magnitudes from data).
    genes0 = np.zeros(twin.q)
    th0 = twin.fit_closed_form(genes0, X[idx_tr], y_reg[idx_tr], ridge=1e-2)
    print("baseline sign-constrained linear (train-fit) dev:", {k: round(v, 3) for k, v in twin.score(th0, genes0, X[idx_dev], y_reg[idx_dev]).items()})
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
                    seed=20261215, verbose=True, init_genome=(th0, genes0), complexity_penalty=0.003,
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
            _bm = _bench.evaluate_dynamic(HERE, "01", None, tasks, results, X, y_reg, idx_tr, idx_dev,
                                          twin, best, th0, g0, th_boot, res, seed=20261215 + 1)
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
    print("\n== Cardiomyocyte RSI ==")
    print("tier:", res["tier"], "| baseline R2:", round(res["baseline"]["r2"], 4),
          "-> evolved R2:", round(res["evolved"]["r2"], 4),
          "| baseline AUROC(cls):", round(auroc(data["y_test_cls"], res["_pred"]["pred_baseline"]), 4),
          "-> evolved AUROC(cls):", round(auroc(data["y_test_cls"], res["_pred"]["pred_evolved"]), 4),
          "| gate delta:", round(res["gate"]["delta_mean"], 4), "CI", round(res["gate"]["ci_low"], 4), round(res["gate"]["ci_high"], 4),
          "| perm pass rate:", res["probes"]["permutation_pass_rate"])
    print("active interactions:", res["architecture"]["active_interactions"])

    # ---------- figures + web payload ----------
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sim import run as ord_run, phenotypes
    from ord import make_params

    fig_dir = ensure_dir(os.path.join(out_dir, "figures"))
    # 1) AP traces: baseline vs two mutations
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6), dpi=140)
    scenarios = [("WT", {}), ("I_Kr 50% loss", dict(gkr=0.5)), ("I_Kr 20% + I_NaL x3", dict(gkr=0.2, gnal=3.0)),
                 ("I_Kr 10% + I_CaL x1.5", dict(gkr=0.1, pca=1.5))]
    colors = ["#0f172a", "#2563eb", "#dc2626", "#f59e0b"]
    traces = {}
    for (nm, kw), c in zip(scenarios, colors):
        o = ord_run(make_params(celltype=1, **kw), n_beats=3, cl_ms=1000.0)
        ph = phenotypes(o["V"], o["t"], o["cai"])
        axes[0].plot(o["t"], o["V"], color=c, lw=1.6, label=f"{nm} (APD90 {ph['apd90']:.0f} ms)")
        axes[1].plot(o["t"], np.asarray(o["cai"]) * 1e3, color=c, lw=1.6, label=nm)
        traces[nm] = {"t": o["t"][::4].tolist(), "V": np.round(o["V"][::4], 2).tolist(),
                      "cai": np.round(np.asarray(o["cai"][::4]) * 1e3, 4).tolist()}
    axes[0].set(xlabel="Time (ms)", ylabel="Membrane potential (mV)", title="ORd action potentials under channel remodelling", xlim=(0, 700))
    axes[0].legend(fontsize=7, loc="lower right", frameon=False)
    axes[1].set(xlabel="Time (ms)", ylabel="Cytosolic Ca2+ (µM)", title="Calcium transient", xlim=(0, 700))
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, "ap_traces.png"))
    plt.close(fig)

    # 2) RSI history + gate comparison
    hist = res["history"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6), dpi=140)
    axes[0].plot([0] + [h["gen"] for h in hist], [res.get("baseline_dev", {}).get("r2", twin.score(th0, g0, data["X_dev"], data["y_dev"])["score"])] + [h["best_dev_score"] for h in hist],
                 color="#2563eb", lw=2)
    axes[0].set(xlabel="RSI generation", ylabel="CV R² (log-hazard susceptibility)", title="Verifier-gated evolution (calibration CV)")
    axes[0].spines[["top", "right"]].set_visible(False)
    y_te = np.asarray(data["y_test"])
    pb = np.asarray(res["_pred"]["pred_baseline"]); pe = np.asarray(res["_pred"]["pred_evolved"])
    axes[1].plot([0, 1], [res["baseline"]["r2"], res["evolved"]["r2"]], "o-", color="#0f766e", lw=2)
    axes[1].set_xticks([0, 1]); axes[1].set_xticklabels(["Literature prior", "Evolved twin"])
    axes[1].set(ylabel="Held-out R²", title="Held-out susceptibility prediction")
    axes[1].spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(os.path.join(fig_dir, "rsi_summary.png")); plt.close(fig)

    # 3) mutation library map: APD90 vs hazard for test set
    fig, ax = plt.subplots(figsize=(6.4, 4.0), dpi=140)
    te = idx_te
    apd = np.array([results[i]["apd90"] for i in te])
    haz = np.array([results[i]["hazard"] for i in te])
    sc = ax.scatter(apd, haz, c=pe, cmap="viridis", s=14, alpha=0.8, edgecolors="none")
    ax.set(xlabel="Simulated APD90 (ms)", ylabel="Arrhythmia hazard index", title="Mutation library: phenotype space (colour = evolved risk)")
    ax.spines[["top", "right"]].set_visible(False)
    fig.colorbar(sc, ax=ax, label="Predicted log(1 + hazard)")
    fig.tight_layout(); fig.savefig(os.path.join(fig_dir, "phenotype_map.png")); plt.close(fig)

    # web payload (compact)
    if _bm is not None:
        _bench_summary = _bench.summarise_for_web(_bm)
    payload = {
        "slug": "cardiomyocyte", "title": "Virtual Cardiomyocyte", "index": 1,
        "headline": "Ion-channel remodelling predicts arrhythmia propensity",
        "summary": "A Numba-accelerated O'Hara–Rudy dynamic (ORd) human ventricular myocyte, re-implemented from the published equations, simulated across a multi-channel conductance and calcium-handling perturbation library.",
        "mechanism": ["ORd 41-state ODE model (INa, INaL, Ito, ICaL, IKr, IKs, IK1, INaCa, INaK, Ca handling)",
                      "15 channel / calcium-handling parameters perturbed as log2 multipliers",
                      "Phenotype: APD90, triangulation, EAD detection, repolarisation failure",
                      "Target: log(1 + composite hazard index) + binary arrhythmogenic label"],
        "data": {"source": "O'Hara, Virag, Varro & Rudy, PLoS Comput Biol 2011;7:e1002061", "n_scenarios": len(results),
                 "arrhythmogenic_fraction": float(y_cls.mean())},
        "headline_metrics": {"baseline_r2": res["baseline"]["r2"], "evolved_r2": res["evolved"]["r2"],
                             "evolved_auroc_cls": float(auroc(data["y_test_cls"], res["_pred"]["pred_evolved"])),
                             "baseline_auroc_cls": float(auroc(data["y_test_cls"], res["_pred"]["pred_baseline"])),
                             "delta": res["gate"]["delta_mean"], "ci": [res["gate"]["ci_low"], res["gate"]["ci_high"]],
                             "tier": res["tier"], "n_genes": res["evolved"]["n_genes"], "n_scenarios": len(results)},
        "result": res, "traces": traces,
    }
    if _bm is not None:
        payload["headline_metrics"]["benchmark"] = _bench_summary
    payload.pop("result", None)
    res_public = {k: v for k, v in res.items() if not k.startswith("_")}
    save_json({**payload, "result": res_public}, os.path.join(out_dir, "web_payload.json"))
    save_json({"traces": traces, "history": hist}, os.path.join(out_dir, "traces.json"))
    # pretty module README numbers
    save_json({"baseline": res["baseline"], "evolved": res["evolved"], "gate": res["gate"], "tier": res["tier"],
               "probes": res["probes"], "active_interactions": res["architecture"]["active_interactions"],
               "training": {"train": len(idx_tr), "dev": len(idx_dev), "test": len(idx_te)}},
              os.path.join(out_dir, "summary.json"))
    return res


if __name__ == "__main__":
    main(quick="--quick" in sys.argv)
