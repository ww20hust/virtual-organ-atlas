"""Virtual pancreatic β-cell RSI: ion-channel & metabolic remodelling → insulin
secretion fitness.

Ground truth: the metabolic–electrical β-cell model in ``beta_model.py``
(K_ATP-channel-dependent bursting coupled to glycolysis/ATP; Ca²⁺-triggered granule
exocytosis with a readily-releasable pool + reserve recruitment).  Each scenario
is a virtual β-cell with its own channel conductances (K_ATP, CaV1.2, Kv, KCa),
Ca²⁺ pump, metabolic ATP set-point, granule pool and a glucose step (basal → G_step).

Readouts over a 60-min perifusion:
  * basal insulin secretion, stimulated (second-phase) secretion, fold-response
  * pulsatility: coefficient of variation of the insulin secretion rate
  * bursting period (FFT of V)
Target: *secretion fitness index* = log10(1 + stimulated insulin output)
        × pulsatility bonus, with non-responders (fold < 1.5, no bursting) penalised.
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

DIM = ["gk_atp_max", "g_cal_max", "g_kdr_max", "g_kca_max", "ca_pump", "atp_max",
       "atp_katp_ki", "kca_gain", "rrp_max", "reserve_recruit", "potentiation", "g_base", "g_step", "gck_km"]
DIM_LABEL = {
    "gk_atp_max": "K_ATP conductance (KCNJ11/ABCC8)", "g_cal_max": "CaV1.2 conductance (CACNA1C)",
    "g_kdr_max": "Kv2.1 conductance (KCNB1)", "g_kca_max": "K_Ca conductance (KCNN/BK)",
    "ca_pump": "SERCA/PMCA Ca²⁺ extrusion", "atp_max": "max ATP/ADP ratio (metabolic capacity)",
    "atp_katp_ki": "K_ATP ATP sensitivity (IC50)", "kca_gain": "K_Ca Ca²⁺ sensitivity",
    "rrp_max": "readily-releasable pool (exocytosis)", "reserve_recruit": "reserve-pool recruitment",
    "potentiation": "metabolic amplification of exocytosis", "g_base": "basal glucose",
    "g_step": "stimulatory glucose", "gck_km": "glucokinase Km (GCK)",
}
PRIOR_SIGN = {"gk_atp_max": -0.5, "g_cal_max": +0.3, "g_kdr_max": -0.25, "g_kca_max": -0.25, "ca_pump": +0.1,
              "atp_max": +0.3, "atp_katp_ki": -0.35, "kca_gain": -0.05, "rrp_max": +0.5, "reserve_recruit": +0.35,
              "potentiation": +0.4, "g_base": -0.3, "g_step": +0.5, "gck_km": -0.4}
INTERACTION_DIMS = ["gk_atp_max", "g_cal_max", "g_kdr_max", "g_kca_max", "ca_pump", "atp_max",
                    "atp_katp_ki", "rrp_max", "reserve_recruit", "g_step", "gck_km"]


def _simulate_one(task):
    idx, vec, seed = task
    import beta_model as B
    p = B.default_params()
    (p[B.P_GKATP_MAX], p[B.P_GCAL_MAX], p[B.P_GK_DR_MAX], p[B.P_GKCA_MAX], p[B.P_CA_PUMP], p[B.P_ATP_MAX],
     p[B.P_ATP_KATP_KI], p[B.P_KCA_GAIN], p[B.P_RRP_MAX], p[B.P_RESERVE_RECRUIT], p[B.P_POTENTIATION],
     p[B.P_G_BASE], p[B.P_G_STEP], p[B.P_GCK_KM]) = vec
    t, V, c, a, ins, g = B.simulate(p, dt=0.05, total_min=60.0)
    stim = t >= 8.0
    basal = (t >= 1.0) & (t < 4.8)
    first = (t >= 5.0) & (t < 10.0)
    basal_rate = float(ins[basal].mean())
    stim_rate = float(ins[stim].mean())
    first_peak = float(ins[first].max())
    fold = (stim_rate + 1e-4) / (basal_rate + 1e-4)
    vstd = float(V[stim].std())
    cv = float(ins[stim].std() / (stim_rate + 1e-6))
    # bursting period from FFT of V
    v = V[stim] - V[stim].mean()
    freqs = np.fft.rfftfreq(len(v), d=0.1)
    P = np.abs(np.fft.rfft(v))
    if len(P) > 2 and vstd > 0.5:
        period = float(1.0 / freqs[1 + int(np.argmax(P[1:]))])
    else:
        period = float("nan")
    # secretion fitness: log output with a pulsatility bonus; non-responders penalised
    bursting = float(vstd > 2.0)
    fitness = (np.log10(1.0 + stim_rate) * (1.0 + 0.35 * min(cv, 1.5)) * (0.4 + 0.6 * bursting)
               + 0.25 * np.log10(1.0 + max(fold, 0.0)))
    responder = int((fold > 1.8) and (vstd > 2.0))
    return {"idx": idx, "basal_rate": basal_rate, "stim_rate": stim_rate, "first_peak": first_peak,
            "fold": float(fold), "vstd": vstd, "cv": cv, "period": period, "fitness": float(fitness),
            "responder": responder, "atp_stim": float(a[stim].mean()),
            "ins_curve": np.round(ins[::5][:120], 3).tolist(), "v_curve": np.round(V[::5][:120], 1).tolist(),
            "ca_curve": np.round(c[::5][:120], 3).tolist()}


def generate_dataset(n=2400, seed=20261220, n_workers=1):
    rng = np.random.default_rng(seed)
    tasks = []
    for i in range(n):
        gk_atp = float(np.exp(rng.normal(np.log(0.12), 0.35)))
        g_cal = float(np.exp(rng.normal(np.log(0.30), 0.3)))
        g_kdr = float(np.exp(rng.normal(np.log(0.45), 0.3)))
        g_kca = float(np.exp(rng.normal(np.log(0.28), 0.35)))
        ca_pump = float(np.exp(rng.normal(np.log(0.62), 0.25)))
        atp_max = float(np.exp(rng.normal(np.log(4.6), 0.18)))
        ki = float(np.exp(rng.normal(np.log(2.0), 0.2)))
        kca_gain = float(rng.uniform(0.7, 1.4))
        rrp = float(np.exp(rng.normal(np.log(0.045), 0.35)))
        recruit = float(rng.uniform(0.2, 1.2))
        pot = float(rng.uniform(0.4, 1.8))
        g_base = float(rng.uniform(2.0, 5.0))
        g_step = float(rng.uniform(8.0, 20.0))
        gck = float(rng.uniform(5.0, 12.0))
        vec = [gk_atp, g_cal, g_kdr, g_kca, ca_pump, atp_max, ki, kca_gain, rrp, recruit, pot, g_base, g_step, gck]
        tasks.append((i, vec, seed + i))
    t0 = time.time()
    if n_workers > 1:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(max_workers=n_workers) as ex:
            res = list(ex.map(_simulate_one, tasks, chunksize=16))
    else:
        res = [_simulate_one(t) for t in tasks]
    res.sort(key=lambda d: d["idx"])
    fit = np.array([r["fitness"] for r in res]); resp = np.array([r["responder"] for r in res])
    per = np.array([r["period"] for r in res if np.isfinite(r["period"])])
    print(f"simulated {n} β-cell scenarios in {time.time()-t0:.1f}s | fitness mean={fit.mean():.2f} sd={fit.std():.2f} "
          f"| responders frac={resp.mean():.3f} | oscillators period median={np.median(per):.2f} min")
    return tasks, res


def build_features(tasks, results):
    X = np.asarray([t[1] for t in tasks], float)
    # log-transform positive multiplicative parameters for a well-behaved regression surface
    Xl = X.copy()
    for j in (0, 1, 2, 3, 4, 5, 6, 7, 8, 11, 12, 13):
        Xl[:, j] = np.log(X[:, j])
    # keep glucose step on its natural scale (linear effect)
    Xl[:, 12] = X[:, 12]
    y = np.asarray([r["fitness"] for r in results], float)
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
    inter_names += ["K_ATP x G_step", "CaV1.2 x KCa", "K_ATP x ATP_max", "RRP x potentiation",
                    "hinge[G_step - 10]", "hinge[K_ATP > median]", "pump x KCa",
                    "G_step / Km (glucokinase threshold)", "log(G_step / Km)", "hinge[G_step > Km]", "hinge[Km > 9 mM]"]
    # ---- first-principles candidates (appended; indices 66..91) ----
    # Stimulus–secretion coupling in four steps:
    #   (1) metabolism:   ATP_inf(G) = 0.55 + ATP_max * G^3 / (G^3 + Km^3)   (glucokinase threshold)
    #   (2) K_ATP closure: k_open = 1 / (1 + (ATP / IC50)^3)
    #   (3) electrical:   Ca influx ~ g_CaV / (g_CaV + g_Kdr + g_KCa + g_KATP*k_open)
    #   (4) exocytosis:   RRP_max x potentiation x reserve recruitment
    # The appended genes compute these latent biophysical quantities at basal and stimulatory
    # glucose, so the verifier can test whole-pathway hypotheses instead of loose products.
    inter_names += [
        "ATP fold at stim glucose: ATP(G_step) - ATP(G_base)",
        "ATP_inf at stim glucose (metabolic output)",
        "K_ATP open fraction at stim glucose",
        "K_ATP closure drive (1 - k_open)",
        "electrical excitability g_CaV / (g_Kdr + g_KCa)",
        "total opposing K+ conductance (Kv + KCa + K_ATP)",
        "g_CaV gap hinge[g_CaV < 0.2] (CaV1.2 loss)",
        "K_ATP surge hinge[K_ATP > 0.16] (channel gain-of-function)",
        "K_ATP ATP-sensitivity shift (IC50)",
        "secretory gain: RRP x potentiation x recruitment",
        "second-phase amplification (RRP x recruitment x ATP_inf)",
        "Ca2+ extrusion load (pump / g_CaV)",
        "glucokinase Km hinge[Km < 6.5 mM] (left-shifted threshold)",
        "hinge[ATP_inf(G_step) > IC50]",
        "stimulus : threshold margin (G_step/Km - 1)",
        "K_ATP IC50 : ATP_max ratio",
        "g_CaV x (1 - K_ATP open fraction)",
        "square[g_CaV loss] (log gap below nominal)",
        "g_Kdr x g_KCa (redundant repolarisation)",
        "triple: g_CaV x RRP x potentiation",
        "metabolic reserve (ATP_max - IC50)",
        "low metabolic reserve hinge[ATP_max - IC50 < 1.8]",
        "glucose step x K_ATP closure drive",
        "KCa gain x CaV1.2 (burst termination)",
        "pump hinge[pump > 0.8]",
        # --- literature pass (literature: K_ATP closure / metabolism-secretion coupling, CaV1.2 gating,
        # KCa burst termination, granule RRP recruitment, beta-cell dedifferentiation) ---
        # Residual diagnosis on the calibration pool: low-fitness (non-responder) floor and
        # K_ATP conductance x KCa interaction dominate the remaining error.
        "K_ATP x KCa (redundant repression of excitability)",
        "K_ATP conductance x glucose step (gk_atp x g_step)",
        "K_ATP closure amplitude: K_ATP conductance x (1 - k_open)",
        "K_ATP leak at basal glucose: gk_atp x k_open(G_base)",
        "K_ATP reserve-to-close: gk_atp x k_open x ATP_max / IC50",
        "CaV1.2 drive x potentiation (g_CaV x potentiation)",
        "RRP x glucose step (rrp_max x g_step)",
        "KCa gain x potentiation (kca_gain x potentiation)",
        "K_ATP ATP-sensitivity x glucose step (IC50 x G_step)",
        "metabolic amplification second-phase (ATP_max x G_step/Km)",
        "excitability margin: g_CaV / (total K at stim glucose)",
        "non-responder floor: hinge[fold response < 1.5] proxy (k_open > 0.5)",
        "K_ATP x KDr (residual repolarisation with K_ATP gain)",
        "square[K_ATP conductance] (K_ATP gain-of-function nonlinearity)",
        "CaV1.2 x K_ATP (influx vs K_ATP shunt)",
        "secretory capacity x metabolic output (RRP x ATP_max)",
        "glucose step x K_ATP x KCa (triple conductance load)",

        # ---- pass: PubMed/iCite literature candidates ----
        "cAMP potentiation x CaV1.2 (potentiation x g_cal_max)",
        "potentiation x ATP sensitivity (potentiation x atp_katp_ki)",
        "incretin potentiation x glucose step (potentiation x g_step)",
        "second-phase reserve (rrp_max x reserve_recruit)",
    ]

    def base_fn(X):
        return X

    def inter_fn(X):
        cols = [X[:, i] * X[:, j] for i, j in pairs]
        cols += [X[:, idx_map["gk_atp_max"]] * X[:, idx_map["g_step"]],
                 X[:, idx_map["g_cal_max"]] * X[:, idx_map["g_kca_max"]],
                 X[:, idx_map["gk_atp_max"]] * X[:, idx_map["atp_max"]],
                 X[:, idx_map["rrp_max"]] * X[:, idx_map["potentiation"]],
                 np.maximum(0.0, X[:, idx_map["g_step"]] - 10.0),
                 np.maximum(0.0, X[:, idx_map["gk_atp_max"]] + 2.1),
                 X[:, idx_map["ca_pump"]] * X[:, idx_map["g_kca_max"]],
                 # glucokinase threshold: gck_km enters as log(Km), g_step on its linear mM scale
                 X[:, idx_map["g_step"]] * np.exp(-X[:, idx_map["gck_km"]]),
                 X[:, idx_map["g_step"]] * 0.0 + np.log(X[:, idx_map["g_step"]]) - X[:, idx_map["gck_km"]],
                 np.maximum(0.0, X[:, idx_map["g_step"]] * np.exp(-X[:, idx_map["gck_km"]]) - 1.0),
                 np.maximum(0.0, X[:, idx_map["gck_km"]] - np.log(9.0))]
        # latent biophysics (multiplicative parameters recovered from their logs)
        gk = np.exp(X[:, 0]); gcal = np.exp(X[:, 1]); gkdr = np.exp(X[:, 2]); gkca = np.exp(X[:, 3])
        pump = np.exp(X[:, 4]); atpmax = np.exp(X[:, 5]); ki = np.exp(X[:, 6]); rrp = np.exp(X[:, 8])
        rec = X[:, 9]; pot = X[:, 10]; gbase = np.exp(X[:, 11]); gstep = X[:, 12]; km = np.exp(X[:, 13])
        atp_inf = 0.55 + atpmax * (gstep ** 3) / (gstep ** 3 + km ** 3)          # at G = G_step
        atp_base = 0.55 + atpmax * (gbase ** 3) / (gbase ** 3 + km ** 3)        # at G = G_base
        k_open = 1.0 / (1.0 + (atp_inf / ki) ** 3.0)
        k_tot = gkdr + gkca + gk * k_open
        cols += [
            atp_inf - atp_base,
            atp_inf,
            k_open,
            1.0 - k_open,
            gcal / (gkdr + gkca + 1e-6),
            k_tot,
            np.maximum(0.0, 0.2 - gcal),
            np.maximum(0.0, gk - 0.16),
            ki,
            rrp * pot * rec,
            rrp * rec * atp_inf,
            pump / gcal,
            np.maximum(0.0, 6.5 - km),
            (atp_inf > ki).astype(float) * (atp_inf - ki),
            gstep / km - 1.0,
            ki / atpmax,
            gcal * (1.0 - k_open),
            np.maximum(0.0, np.log(0.30) - X[:, 1]) ** 2,
            gkdr * gkca,
            gcal * rrp * pot,
            atpmax - ki,
            np.maximum(0.0, 1.8 - (atpmax - ki)),
            gstep * (1.0 - k_open),
            gkca * gcal,
            np.maximum(0.0, pump - 0.8),
        ]
        # ---- later-pass candidates ----
        kg = np.exp(X[:, 0]); kgca = np.exp(X[:, 3]); kdr = np.exp(X[:, 2]); kcal = np.exp(X[:, 1])
        gs = X[:, 12]; km2 = np.exp(X[:, 13]); atpm = np.exp(X[:, 5]); ki2 = np.exp(X[:, 6])
        rrp2 = np.exp(X[:, 8]); rec2 = X[:, 9]; pot2 = X[:, 10]; gb = np.exp(X[:, 11])
        atp_b = 0.55 + atpm * (gb ** 3) / (gb ** 3 + km2 ** 3)
        k_open_b = 1.0 / (1.0 + (atp_b / ki2) ** 3.0)
        cols += [
            kg * kgca,
            kg * gs,
            kg * (1.0 - k_open),
            kg * k_open_b,
            kg * k_open * atpm / ki2,
            kcal * pot2,
            rrp2 * gs,
            X[:, 7] * pot2,
            ki2 * gs,
            atpm * (gs / km2),
            kcal / (k_tot + 1e-6),
            (k_open > 0.5).astype(float),
            kg * kdr,
            kg ** 2,
            kcal * kg,
            rrp2 * atpm,
            gs * kg * kgca,
        ]

        # ---- pass: literature (GLP-1/GIP cAMP potentiation of CaV1.2 and granule recruitment; ATP/K_ATP sensitivity)
        cols += [
            pot2 * kcal,
            pot2 * ki2,
            pot2 * gs,
            rrp2 * rec2,
        ]
        return np.stack(cols, axis=1)

    return TwinSpec(
        slug="beta_cell", title="Virtual Pancreatic β-cell", slug_zh="虚拟胰岛β细胞",
        base_fn=base_fn, base_names=names, inter_fn=inter_fn, inter_names=inter_names,
        base_sign=sign, task="regression", prior_w=sign, prior_b=0.0, max_active_genes=8,
        raw_feature_names=DIM,
        notes="Hypothesis space adds latent stimulus-secretion quantities, K_ATP/KCa coupling and incretin-potentiation terms.",
    )

def main(quick=False):
    out_dir = os.path.join(HERE, "results")
    data_dir = ensure_dir(os.path.join(HERE, "data"))
    n = 400 if quick else 2400
    cache = os.path.join(data_dir, "beta_library.npy")
    if os.path.exists(cache) and not quick:
        blob = np.load(cache, allow_pickle=True).item()
        tasks, results = blob["tasks"], blob["results"]
        print(f"loaded cached library: {len(results)} scenarios")
    else:
        tasks, results = generate_dataset(n=n, seed=20261220, n_workers=min(10, os.cpu_count() or 1))
        np.save(cache, {"tasks": tasks, "results": results}, allow_pickle=True)
    X, y = build_features(tasks, results)
    rng = np.random.default_rng(7)
    perm = rng.permutation(len(X))
    n_tr, n_dev = int(0.55 * len(X)), int(0.15 * len(X))
    idx_tr, idx_dev, idx_te = perm[:n_tr], perm[n_tr:n_tr + n_dev], perm[n_tr + n_dev:]
    resp = np.array([r["responder"] for r in results]).astype(float)
    data = {"X_train": X[idx_tr], "y_train": y[idx_tr], "X_dev": X[idx_dev], "y_dev": y[idx_dev],
            "X_test": X[idx_te], "y_test": y[idx_te]}

    # ---- benchmark-regime verifier (added): synthetic corner scenarios for the verifier ONLY.
    # Drawn from the public simulator outside the library range with an independent seed; they are
    # never written to the benchmark files (data/benchmark_*.npz) and never enter the test split.
    from core import benchmark as _bench
    _cache_path = os.path.join(data_dir, "verifier_corners.npz")
    _aug_seed = 7717 + 6
    try:
        if os.path.exists(_cache_path):
            _z = np.load(_cache_path); X_aug, y_aug = _z["X"], _z["y"]
        else:
            X_aug, y_aug = _bench.dynamic_aug_dataset(HERE, "06", tasks, n=200, seed=_aug_seed)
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
                    seed=20261220, verbose=True, init_genome=(th0, genes0), complexity_penalty=0.003,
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
            _bm = _bench.evaluate_dynamic(HERE, "06", None, tasks, results, X, y, idx_tr, idx_dev,
                                          twin, best, th0, g0, th_boot, res, seed=20261215 + 6)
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
    print("\n== β-cell RSI ==")
    print("tier:", res["tier"], "| baseline R2:", round(res["baseline"]["r2"], 4), "-> evolved R2:", round(res["evolved"]["r2"], 4),
          "| gate delta:", round(res["gate"]["delta_mean"], 4), "| perm pass rate:", res["probes"]["permutation_pass_rate"])
    print("active interactions:", res["architecture"]["active_interactions"])
    resp_auroc = float(auroc(resp[idx_te], np.asarray(res["_pred"]["pred_evolved"])))
    print("responder classification AUROC (evolved):", round(resp_auroc, 4))

    # ---------- functional-decline predictions: channel knockdown / gain ----------
    import beta_model as B
    pb = B.default_params()
    perturbations = [
        ("Healthy β-cell", {}),
        ("K_ATP gain-of-function (neonatal diabetes-like)", {B.P_GKATP_MAX: 0.17}),
        ("CaV1.2 loss (50%)", {B.P_GCAL_MAX: 0.15}),
        ("Kv2.1 gain (25% remaining)", {B.P_GK_DR_MAX: 0.9}),
        ("K_Ca gain (glucose-blind termination)", {B.P_GKCA_MAX: 0.6}),
        ("GCK loss (Km × 1.5)", {B.P_GCK_KM: 11.25}),
        ("Metabolic failure (ATP max 70%)", {B.P_ATP_MAX: 3.2}),
        ("Exocytotic machinery loss (RRP 50%)", {B.P_RRP_MAX: 0.022}),
    ]
    decline = []
    fig_dir = ensure_dir(os.path.join(out_dir, "figures"))
    for name, kw in perturbations:
        q = pb.copy()
        for k, v in kw.items():
            q[k] = v
        t, V, c, a, ins, g = B.simulate(q, dt=0.05, total_min=60.0)
        stim = t >= 8.0
        res_d = {"name": name, "stim_rate": float(ins[stim].mean()), "first_peak": float(ins[(t >= 5) & (t < 10)].max()),
                 "vstd": float(V[stim].std()), "cv": float(ins[stim].std() / (ins[stim].mean() + 1e-6)),
                 "atp": float(a[stim].mean()), "period": float("nan")}
        v = V[stim] - V[stim].mean(); freqs = np.fft.rfftfreq(len(v), d=0.1); P = np.abs(np.fft.rfft(v))
        if v.std() > 0.5 and len(P) > 2:
            res_d["period"] = float(1.0 / freqs[1 + int(np.argmax(P[1:]))])
        res_d["ins_curve"] = np.round(ins[::4][:150], 4).tolist()
        res_d["v_curve"] = np.round(V[::4][:150], 1).tolist()
        res_d["t_min"] = np.round(t[::4][:150], 2).tolist()
        decline.append(res_d)
        print(f"  {name:52s} stim={res_d['stim_rate']:8.3f} first={res_d['first_peak']:7.3f} Vstd={res_d['vstd']:5.1f} period={res_d['period']:.2f}")

    # ------------- figures -------------
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    # 1) glucose dose-response: insulin output vs glucose step for healthy vs 3 declined states
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 3.9), dpi=140)
    gs = [4, 6, 8, 10, 12, 15, 20]
    curves = {}
    states = [("Healthy β-cell", {}, "#0f766e"), ("K_ATP gain-of-function", {B.P_GKATP_MAX: 0.17}, "#dc2626"),
              ("GCK loss (Km × 1.5)", {B.P_GCK_KM: 11.25}, "#d97706"), ("CaV1.2 loss (50%)", {B.P_GCAL_MAX: 0.15}, "#2563eb")]
    for name, kw, col in states:
        ys = []
        for G in gs:
            q = pb.copy(); q[B.P_G_STEP] = float(G)
            for k, v in kw.items():
                q[k] = v
            t, V, c, a, ins, g = B.simulate(q, dt=0.05, total_min=45.0)
            ys.append(float(ins[t >= 8.0].mean()))
        axes[0].plot(gs, ys, "o-", color=col, lw=1.8, ms=4, label=name)
        curves[name] = [round(v, 4) for v in ys]
    axes[0].set(xlabel="Glucose step (mM)", ylabel="Mean insulin secretion rate", title="Glucose dose–response (virtual perifusion)")
    axes[0].legend(fontsize=7, frameon=False); axes[0].spines[["top", "right"]].set_visible(False)
    # 2) healthy trace: V and insulin over time
    t, V, c, a, ins, g = B.simulate(pb, dt=0.05, total_min=60.0)
    ax2 = axes[1]
    ax2.plot(t, V, color="#1d4ed8", lw=0.6, alpha=0.8, label="V (mV)")
    ax2.set(xlabel="Time (min; glucose step at 5 min)", ylabel="Membrane potential (mV)", title="Metabolic–electrical coupling & insulin pulses")
    ax2.axvline(5.0, color="#94a3b8", ls=":", lw=1)
    ax2b = ax2.twinx()
    ax2b.plot(t, ins, color="#dc2626", lw=0.9, alpha=0.85, label="insulin secretion")
    ax2b.set_ylabel("Insulin secretion rate", color="#dc2626")
    ax2.spines[["top"]].set_visible(False); ax2b.spines[["top"]].set_visible(False)
    fig.tight_layout(); fig.savefig(os.path.join(fig_dir, "beta_dynamics.png")); plt.close(fig)

    # 3) RSI summary
    hist = res["history"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6), dpi=140)
    axes[0].plot([0] + [h["gen"] for h in hist],
                 [twin.score(th0, g0, data["X_dev"], data["y_dev"])["score"]] + [h["best_dev_score"] for h in hist], color="#0f766e", lw=2)
    axes[0].set(xlabel="RSI generation", ylabel="Dev R²", title="Verifier-gated evolution (dev split only)")
    axes[0].spines[["top", "right"]].set_visible(False)
    axes[1].plot([0, 1], [res["baseline"]["r2"], res["evolved"]["r2"]], "o-", color="#0f766e", lw=2)
    axes[1].set_xticks([0, 1]); axes[1].set_xticklabels(["Sign-constrained linear", "Evolved twin"])
    axes[1].set(ylabel="Held-out R²", title="Held-out prediction of secretion fitness")
    axes[1].spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(os.path.join(fig_dir, "rsi_summary.png")); plt.close(fig)

    # 4) predicted vs true
    fig, ax = plt.subplots(figsize=(5.4, 4.6), dpi=140)
    yt = np.asarray(data["y_test"]); pe = np.asarray(res["_pred"]["pred_evolved"])
    ax.scatter(yt, pe, c=X[idx_te, 12], cmap="viridis", s=12, alpha=0.7, edgecolors="none")
    ax.plot([yt.min(), yt.max()], [yt.min(), yt.max()], "k--", lw=0.8)
    ax.set(xlabel="Simulated secretion fitness", ylabel="Twin-predicted fitness", title=f"Held-out β-cell scenarios (R²={res['evolved']['r2']:.2f})")
    fig.colorbar(ax.collections[0], ax=ax, label="stimulatory glucose (mM)")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(os.path.join(fig_dir, "pred_vs_true.png")); plt.close(fig)

    res_public = {k: v for k, v in res.items() if not k.startswith("_")}
    if _bm is not None:
        _bench_summary = _bench.summarise_for_web(_bm)
    payload = {
        "slug": "beta_cell", "title": "Virtual Pancreatic β-cell", "index": 6,
        "headline": "Channel remodelling reshapes the insulin pulse",
        "summary": "A coupled metabolic–electrical β-cell model: glucose metabolism sets the ATP/ADP ratio, which closes K_ATP channels to drive CaV1.2-dependent bursting; cytosolic Ca²⁺ triggers exocytosis from a readily-releasable pool plus reserve recruitment. 2,400 virtual β-cells vary K_ATP, CaV1.2, Kv2.1, K_Ca conductances, Ca²⁺ extrusion, metabolic ATP capacity and granule-pool parameters under a 60-min glucose step.",
        "mechanism": ["Glucose → Hill-type ATP/ADP → K_ATP closure → depolarisation and CaV1.2 bursting",
                      "Ca²⁺-dependent inactivation and K_Ca feedback terminate each burst (period 1–5 min)",
                      "Exocytosis = RRP × Ca²⁺-Hill × metabolic amplification + reserve-pool recruitment",
                      "Readout: first-phase peak, second-phase output, pulsatility CV, bursting period, secretion fitness"],
        "data": {"source": "Metabolic–electrical β-cell model (beta_model.py)", "n_scenarios": len(results),
                 "responder_fraction": float(np.mean(resp))},
        "headline_metrics": {"baseline_r2": res["baseline"]["r2"], "evolved_r2": res["evolved"]["r2"],
                             "delta": res["gate"]["delta_mean"], "ci": [res["gate"]["ci_low"], res["gate"]["ci_high"]],
                             "tier": res["tier"], "n_genes": res["evolved"]["n_genes"], "n_scenarios": len(results),
                             "responder_auroc": resp_auroc},
        "curves": curves, "decline": decline,
    }
    if _bm is not None:
        payload["headline_metrics"]["benchmark"] = _bench_summary
    save_json({**payload, "result": res_public}, os.path.join(out_dir, "web_payload.json"))
    save_json({"curves": curves, "history": hist, "decline": [{k: v for k, v in d.items() if not k.endswith("_curve")} for d in decline]},
              os.path.join(out_dir, "traces.json"))
    save_json({"baseline": res["baseline"], "evolved": res["evolved"], "gate": res["gate"], "tier": res["tier"],
               "probes": res["probes"], "active_interactions": res["architecture"]["active_interactions"],
               "responder_auroc": resp_auroc, "decline": [{k: v for k, v in d.items() if not k.endswith("_curve")} for d in decline],
               "training": {"train": len(idx_tr), "dev": len(idx_dev), "test": len(idx_te)}},
              os.path.join(out_dir, "summary.json"))
    return res


if __name__ == "__main__":
    main(quick="--quick" in sys.argv)
