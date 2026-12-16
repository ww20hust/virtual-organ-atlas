"""Virtual alveolar epithelium–fibroblast communication RSI: when does fibrosis
become self-sustaining?

Ground truth: the bistable feedback circuit in ``pulmonary_model.py``.
Each scenario is a virtual patient defined by circuit gains (epithelial TGF-β
secretion, autocrine latent-TGF-β activation, stiffness mechanotransduction,
myofibroblast apoptosis, ECM degradation, senescence rate, regeneration, ...)
and an injury protocol (strength, duration).  The target is the *collagen burden
at day 28* (C_end, relative units) and the binary "self-sustaining fibrosis" flag
(C_end > 0.6).  The critical injury threshold is an emergent property of each
patient's circuit, not a hard-coded rule.

RSI task: evolve a structured twin that predicts the fibrotic outcome from the
circuit parameters, learning the interaction terms that gate the bistable switch
(e.g. injury duration × autocrine gain, senescence × regeneration).

Intervention analysis (performed with the final evolved twin + ABM): for every
break-point in the communication circuit, find the latest intervention time
(after injury) that still returns collagen to homeostasis, producing a ranked
table of "communication break-points that stop signal amplification".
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

DIM = ["injury", "injury_dur", "k_epi_tgf", "k_sen_tgf", "latent_act", "tgf_clear", "k_tgf_myo",
       "ecm_deposit", "ecm_degrad", "k_stiff_myo", "myo_apop", "k_epi_regen", "sen_rate",
       "mmp_inhibit", "tgf_basal"]
DIM_LABEL = {
    "injury": "initial injury strength", "injury_dur": "injury persistence (d)", "k_epi_tgf": "epithelial → TGF-β gain",
    "k_sen_tgf": "senescence SASP → TGF-β gain", "latent_act": "myofibroblast autocrine TGF-β activation",
    "tgf_clear": "TGF-β clearance", "k_tgf_myo": "TGF-β → myofibroblast activation",
    "ecm_deposit": "ECM deposition rate", "ecm_degrad": "MMP degradation rate", "k_stiff_myo": "stiffness → myofibroblast (mechano)",
    "myo_apop": "myofibroblast apoptosis / reversion", "k_epi_regen": "epithelial regeneration", "sen_rate": "epithelial senescence rate",
    "mmp_inhibit": "cross-linking MMP inhibition", "tgf_basal": "basal TGF-β tone",
}
# sign prior for fibrotic outcome (positive = increases collagen burden)
PRIOR_SIGN = {"injury": +0.45, "injury_dur": +0.45, "k_epi_tgf": +0.4, "k_sen_tgf": +0.3, "latent_act": +0.5,
              "tgf_clear": -0.45, "k_tgf_myo": +0.4, "ecm_deposit": +0.45, "ecm_degrad": -0.4, "k_stiff_myo": +0.35,
              "myo_apop": -0.5, "k_epi_regen": -0.35, "sen_rate": +0.3, "mmp_inhibit": +0.2, "tgf_basal": +0.1}
INTERACTION_DIMS = ["injury", "injury_dur", "k_epi_tgf", "latent_act", "k_tgf_myo", "tgf_clear",
                    "k_stiff_myo", "myo_apop", "sen_rate", "k_epi_regen", "ecm_degrad", "mmp_inhibit"]


def _simulate_one(task):
    idx, vec, seed = task
    import pulmonary_model as PM
    p = PM.default_params()
    (p[PM.P_INJURY], p[PM.P_INJURY_DUR], p[PM.P_K_EPITHELIAL_TGF], p[PM.P_K_SEN_TGF], p[PM.P_LATENT_ACT],
     p[PM.P_TGF_CLEAR], p[PM.P_K_TGF_MYO], p[PM.P_ECM_DEPOSIT], p[PM.P_ECM_DEGRADATION], p[PM.P_K_STIFF_MYO],
     p[PM.P_MYO_APOPTOSIS], p[PM.P_K_EPI_REGEN], p[PM.P_SEN_RATE], p[PM.P_MMP_INHIBIT], p[PM.P_TGF_BASAL]) = vec
    t, E, T, M, C = PM.simulate(p, days=28.0, dt=0.01)
    c_end = float(C[-1])
    c_peak = float(C.max())
    c_14 = float(C[min(len(C) - 1, 140)])
    # self-sustaining: from the day-28 state, remove the injury and continue 14 more days;
    # collagen stays high if the circuit is locked in the fibrotic attractor
    y = np.array([E[-1], T[-1], M[-1], C[-1]])
    q = p.copy(); q[PM.P_INJURY] = 0.0; q[PM.P_INJURY_T0] = -1e9
    c_off = c_end
    tt = np.arange(len(t)) * 0.0
    # simple RK4 continuation (reuse rhs)
    dt = 0.01
    yy = y.copy()
    for step in range(int(14.0 / dt)):
        tt_ = 28.0 + step * dt
        k1 = PM.rhs(yy, tt_, q)
        k2 = PM.rhs(yy + 0.5 * dt * k1, tt_ + 0.5 * dt, q)
        k3 = PM.rhs(yy + 0.5 * dt * k2, tt_ + 0.5 * dt, q)
        k4 = PM.rhs(yy + dt * k3, tt_ + dt, q)
        yy = yy + dt / 6.0 * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        for j in range(4):
            if yy[j] < 0: yy[j] = 0.0
            if yy[j] > 50: yy[j] = 50.0
    c_off = float(yy[3])
    self_sustaining = int((c_off > 0.5) and (c_off > 0.85 * c_end))
    return {"idx": idx, "c_end": c_end, "c_peak": c_peak, "c_14": c_14, "c_off": c_off,
            "self_sustaining": self_sustaining, "m_end": float(M[-1]), "t_end": float(T[-1]),
            "c_curve": np.round(C[::5], 3).tolist(), "m_curve": np.round(M[::5], 3).tolist()}


def generate_dataset(n=3600, seed=20261219):
    rng = np.random.default_rng(seed)
    tasks = []
    for i in range(n):
        injury = float(rng.uniform(0.1, 1.0))
        injury_dur = float(np.exp(rng.uniform(np.log(0.25), np.log(6.0))))
        k_epi = float(np.exp(rng.normal(0.0, 0.5)))
        k_sen = float(rng.uniform(0.1, 1.6))
        latent = float(np.exp(rng.normal(-1.2, 0.45)))
        tgf_clear = float(np.exp(rng.normal(-0.1, 0.35)))
        k_tgf_myo = float(np.exp(rng.normal(-0.2, 0.35)))
        ecm_dep = float(np.exp(rng.normal(-0.7, 0.35)))
        ecm_deg = float(np.exp(rng.normal(-0.7, 0.4)))
        k_stiff = float(np.exp(rng.normal(-1.05, 0.4)))
        myo_apop = float(np.exp(rng.normal(-0.5, 0.4)))
        k_regen = float(np.exp(rng.normal(-0.7, 0.4)))
        sen = float(rng.uniform(0.02, 0.6))
        mmp_inh = float(rng.uniform(0.2, 1.2))
        tgf_basal = float(rng.uniform(0.005, 0.05))
        vec = [injury, injury_dur, k_epi, k_sen, latent, tgf_clear, k_tgf_myo, ecm_dep, ecm_deg, k_stiff,
               myo_apop, k_regen, sen, mmp_inh, tgf_basal]
        tasks.append((i, vec, seed + i))
    t0 = time.time()
    res = []
    for t in tasks:
        res.append(_simulate_one(t))
    res.sort(key=lambda d: d["idx"])
    ce = np.array([r["c_end"] for r in res])
    ss = np.array([r["self_sustaining"] for r in res])
    print(f"simulated {n} virtual patients in {time.time()-t0:.1f}s | C_end mean={ce.mean():.2f} sd={ce.std():.2f} "
          f"| fibrotic (C_end>0.6) frac={np.mean(ce>0.6):.3f} | self-sustaining frac={ss.mean():.3f}")
    return tasks, res


def build_features(tasks, results):
    X = np.asarray([t[1] for t in tasks], float)
    y = np.log(np.clip(np.array([r["c_end"] for r in results]), 0.05, 20.0))
    return X, y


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
    inter_names += ["injury x injury_dur", "log(duration)", "dose = injury x sqrt(dur)", "latent_act x myo_apop",
                    "latent_act x tgf_clear", "sen_rate x k_epi_regen", "ecm_deposit x ecm_degrad", "stiffness x ecm_deposit"]
    # ---- first-principles candidates (appended; indices 74..99) ----
    # The Alveolar circuit:   injury -> E -> TGF-beta -> M -> ECM -> stiffness -> M   (and M -> TGF-beta autocrine)
    # is a positive-feedback loop with negative-arm resolution (apoptosis, clearance, MMP degradation, regeneration).
    # A fibrotic attractor exists when the LOOP GAIN (product of per-step gains) exceeds the damping.
    # The appended genes are that loop gain, its per-arm contributions, the cumulative injury dose and
    # dimensionless production/clearance ratios.
    inter_names += [
        "amplification loop gain (autocrine x TGF→Myo x ECM)",
        "stiffness loop gain (k_stiff x ECM deposit)",
        "epithelial TGF drive (k_epi_tgf x injury)",
        "senescence TGF drive (k_sen_tgf x sen_rate x injury)",
        "TGF production : clearance ratio",
        "damping: myo apoptosis x TGF clearance",
        "ECM turnover ratio (deposit / degrad)",
        "injury dose integral (injury x (1 - exp(-dur)))",
        "sustained injury hinge[dur > 1.5 d]",
        "senescence hinge[sen_rate > 0.3]",
        "autocrine hinge[latent_act > 0.4]",
        "myo apoptosis failure hinge[myo_apop < 0.3]",
        "TGF clearance failure hinge[tgf_clear < 0.6]",
        "MMP inhibition hinge[mmp_inhibit > 0.8]",
        "triple loop: latent_act x k_stiff_myo x ecm_deposit",
        "injury x (1 - k_epi_regen) (impaired resolution)",
        "senescence x MMP inhibition (cross-linked ECM)",
        "square[injury_dur]",
        "epithelial injury x senescence",
        "loop gain / damping ratio",
        "myo apoptosis hinge[myo_apop < 0.15]",
        "ecm deposit x mmp_inhibit",
        "k_tgf_myo x ecm_deposit",
        "injury_dur x ecm_deposit",
        "k_epi_regen x tgf_clear (resolution synergy)",
        # --- literature pass (literature: AT2 senescence / regenerative failure, TGF-beta -> myofibroblast
        # mechanotransduction, MMP/TIMP cross-linked ECM, multi-scale fibrosis models) ---
        # Residual diagnosis on the calibration pool: the twin misses the SHARP bistable switch
        # (the low-collagen attractor is over-predicted, the fibrotic attractor under-predicted) and
        # error correlates with ECP deposit x MMP inhibition and injury-duration x clearance.
        "bistable switch: tanh[log(loop gain / damping) - 0.5]",
        "bistable switch, upper threshold: tanh[log(loop gain / damping) - 1.2]",
        "injury-dose x loop gain (dose x autocrine x TGF->Myo)",
        "TGF production : (clearance x apoptosis) ratio",
        "ECM deposit x MMP inhibition (cross-linked collagen)",
        "injury duration x TGF clearance failure (dur x (1 - clr))",
        "myo apoptosis failure x autocrine activation",
        "senescence x regeneration failure (sen x (1 - regen))",
        "myofibroblast persistence (k_tgf_myo x (1 - apop))",
        "stiffness loop gain x MMP inhibition",
        "TGF drive x MMP inhibition",
        "square[injury] (injury nonlinearity)",
        "injury x square[dose]",
        "early vs late injury duration hinge[dur > 1 d] x autocrine",

        # ---- pass: PubMed/iCite literature candidates ----
        "TGF drive x injury duration (epithelial TGF x dur)",
        "TGF production : clearance ratio ((epi_drive + sen_drive + latent_act) / clr)",
        "AT2 autocrine TGF positive feedback (injury x latent_act)",
        "epithelial-autocrine loop (k_epi_tgf x latent_act x injury)",
        "injury duration x autocrine activation (dur x latent_act)",
        "injury x resolution failure ((1 - regen) x (1 - apop))",
    ]

    def base_fn(X):
        return X

    def inter_fn(X):
        cols = [X[:, i] * X[:, j] for i, j in pairs]
        cols += [X[:, idx_map["injury"]] * X[:, idx_map["injury_dur"]],
                 np.log(np.maximum(X[:, idx_map["injury_dur"]], 1e-3)),
                 X[:, idx_map["injury"]] * np.sqrt(np.maximum(X[:, idx_map["injury_dur"]], 1e-3)),
                 X[:, idx_map["latent_act"]] * X[:, idx_map["myo_apop"]],
                 X[:, idx_map["latent_act"]] * X[:, idx_map["tgf_clear"]],
                 X[:, idx_map["sen_rate"]] * X[:, idx_map["k_epi_regen"]],
                 X[:, idx_map["ecm_deposit"]] * X[:, idx_map["ecm_degrad"]],
                 X[:, idx_map["k_stiff_myo"]] * X[:, idx_map["ecm_deposit"]]]
        inj = X[:, idx_map["injury"]]; dur = np.maximum(X[:, idx_map["injury_dur"]], 1e-3)
        k_epi = X[:, idx_map["k_epi_tgf"]]; k_sen = X[:, idx_map["k_sen_tgf"]]
        lat = X[:, idx_map["latent_act"]]; clr = X[:, idx_map["tgf_clear"]]; k_myo = X[:, idx_map["k_tgf_myo"]]
        dep = X[:, idx_map["ecm_deposit"]]; deg = X[:, idx_map["ecm_degrad"]]; k_stiff = X[:, idx_map["k_stiff_myo"]]
        apop = X[:, idx_map["myo_apop"]]; regen = X[:, idx_map["k_epi_regen"]]; sen = X[:, idx_map["sen_rate"]]
        mmp = X[:, idx_map["mmp_inhibit"]]
        loop = lat * k_myo * dep
        stiff_loop = k_stiff * dep
        epi_drive = k_epi * inj
        sen_drive = k_sen * sen * inj
        prod = epi_drive + sen_drive + lat
        damping = apop * clr
        dose = inj * (1.0 - np.exp(-dur))
        cols += [
            np.log(loop + 1e-9),
            np.log(stiff_loop + 1e-9),
            epi_drive,
            sen_drive,
            np.log(prod / clr + 1e-9),
            np.log(damping + 1e-9),
            np.log(dep / deg),
            dose,
            np.maximum(0.0, dur - 1.5),
            np.maximum(0.0, sen - 0.3),
            np.maximum(0.0, lat - 0.4),
            np.maximum(0.0, 0.3 - apop),
            np.maximum(0.0, 0.6 - clr),
            np.maximum(0.0, mmp - 0.8),
            lat * k_stiff * dep,
            inj * (1.0 - regen),
            sen * mmp,
            dur ** 2,
            inj * sen,
            np.log(loop / damping + 1e-9),
            np.maximum(0.0, 0.15 - apop),
            dep * mmp,
            k_myo * dep,
            dur * dep,
            regen * clr,
        ]
        # ---- later-pass candidates ----
        lg = np.log(loop / damping + 1e-9)
        cols += [
            np.tanh(lg - 0.5),
            np.tanh(lg - 1.2),
            dose * lat * k_myo,
            prod / (clr * apop + 1e-9),
            dep * mmp,
            dur * (1.0 - clr),
            np.maximum(0.0, 0.3 - apop) * lat,
            sen * (1.0 - regen),
            k_myo * (1.0 - apop),
            np.log(stiff_loop * mmp + 1e-9),
            np.log((epi_drive + sen_drive) * mmp + 1e-9),
            inj ** 2,
            inj * dose ** 2,
            np.maximum(0.0, dur - 1.0) * lat,
        ]

        # ---- pass: literature (AT2 autocrine TGF-beta positive feedback; injury-duration x TGF drive; resolution failure)
        cols += [
            epi_drive * dur,
            prod / np.maximum(clr, 1e-6),
            inj * lat,
            k_epi * lat * inj,
            dur * lat,
            inj * (1.0 - regen) * (1.0 - apop),
        ]
        return np.stack(cols, axis=1)

    return TwinSpec(
        slug="alveolus", title="Virtual Alveolar Niche", slug_zh="虚拟肺泡上皮–成纤维细胞通讯",
        base_fn=base_fn, base_names=names, inter_fn=inter_fn, inter_names=inter_names,
        base_sign=sign, task="regression", prior_w=sign, prior_b=0.0, max_active_genes=8,
        raw_feature_names=DIM,
        notes="Hypothesis space adds loop-gain, damping, cumulative-dose, bistable-switch and autocrine-feedback terms.",
    )

def main(quick=False):
    out_dir = os.path.join(HERE, "results")
    data_dir = ensure_dir(os.path.join(HERE, "data"))
    n = 400 if quick else 3600
    cache = os.path.join(data_dir, "patient_library.npy")
    if os.path.exists(cache) and not quick:
        blob = np.load(cache, allow_pickle=True).item()
        tasks, results = blob["tasks"], blob["results"]
        print(f"loaded cached library: {len(results)} virtual patients")
    else:
        tasks, results = generate_dataset(n=n, seed=20261219)
        np.save(cache, {"tasks": tasks, "results": results}, allow_pickle=True)
    X, y = build_features(tasks, results)
    rng = np.random.default_rng(7)
    perm = rng.permutation(len(X))
    n_tr, n_dev = int(0.55 * len(X)), int(0.15 * len(X))
    idx_tr, idx_dev, idx_te = perm[:n_tr], perm[n_tr:n_tr + n_dev], perm[n_tr + n_dev:]
    y_cls = np.array([r["self_sustaining"] for r in results]).astype(float)
    data = {"X_train": X[idx_tr], "y_train": y[idx_tr], "X_dev": X[idx_dev], "y_dev": y[idx_dev],
            "X_test": X[idx_te], "y_test": y[idx_te]}

    # ---- benchmark-regime verifier (added): synthetic corner scenarios for the verifier ONLY.
    # Drawn from the public simulator outside the library range with an independent seed; they are
    # never written to the benchmark files (data/benchmark_*.npz) and never enter the test split.
    from core import benchmark as _bench
    _cache_path = os.path.join(data_dir, "verifier_corners.npz")
    _aug_seed = 7717 + 5
    try:
        if os.path.exists(_cache_path):
            _z = np.load(_cache_path); X_aug, y_aug = _z["X"], _z["y"]
        else:
            X_aug, y_aug = _bench.dynamic_aug_dataset(HERE, "05", tasks, n=200, seed=_aug_seed)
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
                    seed=20261219, verbose=True, init_genome=(th0, genes0), complexity_penalty=0.003,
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
            _bm = _bench.evaluate_dynamic(HERE, "05", None, tasks, results, X, y, idx_tr, idx_dev,
                                          twin, best, th0, g0, th_boot, res, seed=20261215 + 5)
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
    print("\n== Alveolar niche RSI ==")
    print("tier:", res["tier"], "| baseline R2:", round(res["baseline"]["r2"], 4), "-> evolved R2:", round(res["evolved"]["r2"], 4),
          "| gate delta:", round(res["gate"]["delta_mean"], 4), "| perm pass rate:", res["probes"]["permutation_pass_rate"])
    print("active interactions:", res["architecture"]["active_interactions"])
    mean_pred_te = np.asarray(res["_pred"]["pred_evolved"])
    cls_auroc = float(auroc(y_cls[idx_te], mean_pred_te))
    print("self-sustaining classification AUROC (evolved):", round(cls_auroc, 4))

    # ------------- communication break-point analysis -------------
    import pulmonary_model as PM
    p_base = PM.default_params(); p_base[PM.P_INJURY] = 0.8; p_base[PM.P_INJURY_DUR] = 2.0
    interventions = [
        ("Block epithelial → TGF-β secretion", {PM.P_K_EPITHELIAL_TGF: 0.0}),
        ("Block autocrine latent-TGF-β activation", {PM.P_LATENT_ACT: 0.0}),
        ("Block stiffness mechanotransduction (YAP/TAZ)", {PM.P_K_STIFF_MYO: 0.0}),
        ("Boost myofibroblast apoptosis / reversion", {PM.P_MYO_APOPTOSIS: 1.3}),
        ("Boost MMP-mediated ECM degradation", {PM.P_ECM_DEGRADATION: 1.2}),
        ("Accelerate TGF-β clearance (decorin-like)", {PM.P_TGF_CLEAR: 1.9}),
        ("Restore epithelial regeneration", {PM.P_K_EPI_REGEN: 1.3}),
    ]
    bp = []
    for name, changes in interventions:
        last_resolving = None
        for t_switch in np.arange(0.0, 16.01, 0.5):
            q = p_base.copy()
            for k, v in changes.items():
                q[k] = v
            t, C, My, Tend, Eend = PM.simulate_intervention(p_base, q, float(t_switch), days=28.0)
            if C[-1] < 0.4:
                last_resolving = float(t_switch)
        bp.append({"target": name, "latest_effective_switch_day": last_resolving,
                   "effective": last_resolving is not None})
    bp.sort(key=lambda d: -(d["latest_effective_switch_day"] if d["latest_effective_switch_day"] is not None else -1))
    print("communication break-points (latest intervention day that resolves fibrosis):")
    for b in bp:
        print(f"   {b['target']:48s} {b['latest_effective_switch_day']}")

    # ------------- figures -------------
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig_dir = ensure_dir(os.path.join(out_dir, "figures"))

    # 1) bistability: collagen trajectories vs injury duration + intervention curves
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 3.9), dpi=140)
    curves = {}
    for dur, col in ((0.5, "#0f766e"), (0.8, "#2563eb"), (1.0, "#d97706"), (2.0, "#dc2626"), (4.0, "#7c3aed")):
        q = p_base.copy(); q[PM.P_INJURY_DUR] = dur
        t, E, T, M, C = PM.simulate(q)
        axes[0].plot(t, C, color=col, lw=1.6, label=f"injury {dur:g} d")
        curves[f"injury {dur:g} d"] = {"t": t.tolist()[::3], "C": np.round(C[::3], 3).tolist()}
    axes[0].set(xlabel="Virtual time (days)", ylabel="Collagen / ECM burden", title="Bistable injury threshold (injury 0.8)")
    axes[0].legend(fontsize=7, frameon=False); axes[0].spines[["top", "right"]].set_visible(False)
    # intervention: autocrine block at t=3 vs untreated
    icurves = {}
    t, E, T, M, C = PM.simulate(p_base); axes[1].plot(t, C, color="#0f172a", lw=1.8, label="Untreated")
    icurves["Untreated"] = {"t": t.tolist()[::3], "C": np.round(C[::3], 3).tolist()}
    for (name, changes), col in zip(interventions[:4], ["#2563eb", "#dc2626", "#d97706", "#0f766e"]):
        q = p_base.copy()
        for k, v in changes.items(): q[k] = v
        tt, CC, MM, Tend, Eend = PM.simulate_intervention(p_base, q, 4.0, days=28.0)
        axes[1].plot(tt, CC, color=col, lw=1.5, ls="--", label=f"{name.split('(')[0].strip()} @d4")
        icurves[name] = {"t": tt.tolist()[::3], "C": np.round(CC[::3], 3).tolist()}
    axes[1].set(xlabel="Virtual time (days)", ylabel="Collagen / ECM burden", title="Communication break-points (intervention at day 4)")
    axes[1].legend(fontsize=6.5, frameon=False, loc="lower right"); axes[1].spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(os.path.join(fig_dir, "bistability_breakpoints.png")); plt.close(fig)

    # 2) RSI summary
    hist = res["history"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6), dpi=140)
    axes[0].plot([0] + [h["gen"] for h in hist],
                 [twin.score(th0, g0, data["X_dev"], data["y_dev"])["score"]] + [h["best_dev_score"] for h in hist], color="#2563eb", lw=2)
    axes[0].set(xlabel="RSI generation", ylabel="Dev R² (log collagen)", title="Verifier-gated evolution (dev split only)")
    axes[0].spines[["top", "right"]].set_visible(False)
    axes[1].plot([0, 1], [res["baseline"]["r2"], res["evolved"]["r2"]], "o-", color="#0f766e", lw=2)
    axes[1].set_xticks([0, 1]); axes[1].set_xticklabels(["Sign-constrained linear", "Evolved twin"])
    axes[1].set(ylabel="Held-out R²", title="Held-out prediction of day-28 collagen")
    axes[1].spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(os.path.join(fig_dir, "rsi_summary.png")); plt.close(fig)

    # 3) predicted vs true
    fig, ax = plt.subplots(figsize=(5.4, 4.6), dpi=140)
    yt = np.exp(np.asarray(data["y_test"])); pe = np.exp(np.asarray(res["_pred"]["pred_evolved"]))
    ax.scatter(yt, pe, c=X[idx_te, 1], cmap="viridis", norm=matplotlib.colors.LogNorm(), s=12, alpha=0.75, edgecolors="none")
    ax.plot([0.05, 5], [0.05, 5], "k--", lw=0.8)
    ax.set(xscale="log", yscale="log", xlabel="Simulated day-28 collagen (ABM)", ylabel="Twin-predicted collagen",
           title=f"Held-out virtual patients (R²={res['evolved']['r2']:.2f})")
    fig.colorbar(ax.collections[0], ax=ax, label="injury persistence (days)")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(os.path.join(fig_dir, "pred_vs_true.png")); plt.close(fig)

    res_public = {k: v for k, v in res.items() if not k.startswith("_")}
    if _bm is not None:
        _bench_summary = _bench.summarise_for_web(_bm)
    payload = {
        "slug": "alveolus", "title": "Virtual Alveolar Niche", "index": 5,
        "headline": "When injury crosses the threshold, fibrosis sustains itself",
        "summary": "A bistable four-variable ODE circuit (injured/senescent alveolar epithelium, active TGF-β, myofibroblasts, collagen/ECM) with epithelial secretome, myofibroblast autocrine latent-TGF-β activation, matrix-stiffness mechanotransduction and senescence-impaired resolution. The self-sustaining fibrotic attractor emerges from the feedback gains, and intervention analysis identifies the latest time each communication break-point can still restore homeostasis.",
        "mechanism": ["4-pool circuit: injured epithelium E, TGF-β T, myofibroblasts M, collagen C",
                      "Autocrine latent-TGF-β activation and stiffness mechanotransduction form the self-amplifying loop",
                      "Injury duration × circuit gains determine whether fibrosis resolves or becomes irreversible",
                      "Break-point screening: block epithelial TGF-β, autocrine activation, YAP/TAZ stiffness sensing, or boost apoptosis / MMP / TGF-β clearance"],
        "data": {"source": "Bistable feedback circuit (pulmonary_model.py); 3,600 virtual patient circuits", "n_scenarios": len(results),
                 "self_sustaining_fraction": float(np.mean(y_cls))},
        "headline_metrics": {"baseline_r2": res["baseline"]["r2"], "evolved_r2": res["evolved"]["r2"],
                             "delta": res["gate"]["delta_mean"], "ci": [res["gate"]["ci_low"], res["gate"]["ci_high"]],
                             "tier": res["tier"], "n_genes": res["evolved"]["n_genes"], "n_scenarios": len(results),
                             "self_sustaining_auroc": cls_auroc},
        "curves": {"bistability": curves, "interventions": icurves}, "breakpoints": bp,
    }
    if _bm is not None:
        payload["headline_metrics"]["benchmark"] = _bench_summary
    save_json({**payload, "result": res_public}, os.path.join(out_dir, "web_payload.json"))
    save_json({"curves": {"bistability": curves, "interventions": icurves}, "history": hist, "breakpoints": bp}, os.path.join(out_dir, "traces.json"))
    save_json({"baseline": res["baseline"], "evolved": res["evolved"], "gate": res["gate"], "tier": res["tier"],
               "probes": res["probes"], "active_interactions": res["architecture"]["active_interactions"],
               "self_sustaining_auroc": cls_auroc, "breakpoints": bp,
               "training": {"train": len(idx_tr), "dev": len(idx_dev), "test": len(idx_te)}},
              os.path.join(out_dir, "summary.json"))
    return res


if __name__ == "__main__":
    main(quick="--quick" in sys.argv)
