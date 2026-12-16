"""Virtual tumour–immune co-culture RSI: predict the immune escape index.

Ground truth: the rule-based agent-based co-culture in ``coculture_model.py``
(72-h virtual co-culture; escape index = surviving tumour log-burden weighted by
escape-prone state composition).  Each scenario is a baseline co-culture with its
own T-cell quality, checkpoint tone, antigen landscape and tumour state composition.
Three independent simulation seeds are averaged per scenario to define the expected
escape index.

RSI task: evolve a structured twin that predicts the escape index from baseline
co-culture features, learning the interaction rules between T-cell quality and
tumour state composition (e.g. checkpoint blockade only works when T cells are not
exhausted, and fails when antigen presentation is low).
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

from core.metrics import ensure_dir, save_json, auroc, r2_score
from core.rsi import RSIConfig, evolve
from core.twin import StructuredTwin, TwinSpec

DIM = ["tumor_n", "t_cell_n", "avidity", "pd1_block", "ifn_gamma", "tgfb", "pdl1_base",
       "mhc_base", "exhaustion_rate", "ag_present", "stress", "frac_immsup",
       "frac_stem", "frac_agdown", "frac_mes", "kill_rate"]
DIM_LABEL = {
    "tumor_n": "tumour cell number", "t_cell_n": "T-cell number (E:T)", "avidity": "TCR avidity",
    "pd1_block": "anti-PD-1 blockade", "ifn_gamma": "IFN-γ tone", "tgfb": "TGF-β (stromal)",
    "pdl1_base": "baseline PD-L1", "mhc_base": "baseline MHC-I", "exhaustion_rate": "exhaustion propensity",
    "ag_present": "antigen-positive fraction", "stress": "metabolic stress", "frac_immsup": "immunosuppressive fraction",
    "frac_stem": "stem-like fraction", "frac_agdown": "antigen-down fraction", "frac_mes": "mesenchymal fraction",
    "kill_rate": "per-contact kill rate",
}
# sign prior for the escape index (higher = more immune escape)
PRIOR_SIGN = {"tumor_n": +0.1, "t_cell_n": -0.7, "avidity": -0.5, "pd1_block": -0.5, "ifn_gamma": -0.25,
              "tgfb": +0.25, "pdl1_base": +0.5, "mhc_base": -0.5, "exhaustion_rate": +0.6,
              "ag_present": -0.45, "stress": +0.05, "frac_immsup": +0.6, "frac_stem": +0.2,
              "frac_agdown": +0.65, "frac_mes": +0.3, "kill_rate": -0.4}
INTERACTION_DIMS = ["t_cell_n", "avidity", "pd1_block", "tgfb", "pdl1_base", "mhc_base",
                    "exhaustion_rate", "ag_present", "frac_immsup", "frac_agdown", "frac_mes"]


def default_params():
    import coculture_model as C
    p = np.zeros(C.N_P)
    p[C.P_TUMOR_N] = 120; p[C.P_T_N] = 40; p[C.P_AVIDITY] = 0.6; p[C.P_PD1_BLOCK] = 0.0
    p[C.P_IFN_GAMMA] = 1.0; p[C.P_TGFB] = 0.5; p[C.P_PDL1_BASE] = 0.5; p[C.P_MHC_BASE] = 0.8
    p[C.P_EXHAUST_RATE] = 0.4; p[C.P_AG_PRESENT] = 0.8; p[C.P_STRESS] = 0.2; p[C.P_HOURS] = 72
    p[C.P_SEED] = 1; p[C.P_KILL_RATE] = 0.9; p[C.P_PROLIFF] = 1.0
    p[C.P_FRAC_IMMSUP] = 0.1; p[C.P_FRAC_STEM] = 0.15; p[C.P_FRAC_AGDOWN] = 0.05; p[C.P_FRAC_MES] = 0.05
    return p


def _simulate_one(task):
    idx, vec, seed = task
    import coculture_model as C
    p = default_params()
    pmap = {"tumor_n": C.P_TUMOR_N, "t_cell_n": C.P_T_N, "avidity": C.P_AVIDITY, "pd1_block": C.P_PD1_BLOCK,
            "ifn_gamma": C.P_IFN_GAMMA, "tgfb": C.P_TGFB, "pdl1_base": C.P_PDL1_BASE, "mhc_base": C.P_MHC_BASE,
            "exhaustion_rate": C.P_EXHAUST_RATE, "ag_present": C.P_AG_PRESENT, "stress": C.P_STRESS,
            "frac_immsup": C.P_FRAC_IMMSUP, "frac_stem": C.P_FRAC_STEM, "frac_agdown": C.P_FRAC_AGDOWN,
            "frac_mes": C.P_FRAC_MES, "kill_rate": C.P_KILL_RATE}
    for k, v in zip(DIM, vec):
        p[pmap[k]] = float(v)
    escapes = []; alives = []; comps = []; exhs = []
    for s in range(3):
        p[C.P_SEED] = seed + 7919 * s
        alive, esc, comp, exh, killed, tgfb = C.simulate(p)
        escapes.append(esc); alives.append(alive); comps.append(comp); exhs.append(exh)
    return {"idx": idx, "escape": float(np.mean(escapes)), "escape_sd": float(np.std(escapes)),
            "alive_frac": float(np.mean(alives)), "comp": np.mean(comps, axis=0).tolist(),
            "exhaustion": float(np.mean(exhs))}


def generate_dataset(n=3000, seed=20261217, n_workers=1):
    rng = np.random.default_rng(seed)
    tasks = []
    for i in range(n):
        tumor_n = int(rng.choice([60, 120, 200]))
        t_cell_n = int(rng.choice([5, 10, 20, 30, 40, 60, 80, 120]))
        avidity = float(rng.uniform(0.15, 1.0))
        pd1_block = float(rng.choice([0.0, 0.0, 0.0, 0.3, 0.6, 0.9, 1.0]))
        ifn = float(rng.uniform(0.2, 2.0))
        tgfb = float(rng.uniform(0.0, 1.5))
        pdl1 = float(rng.uniform(0.1, 1.3))
        mhc = float(rng.uniform(0.2, 1.2))
        exh = float(rng.uniform(0.1, 0.95))
        ag = float(rng.uniform(0.1, 1.0))
        stress = float(rng.uniform(0.0, 1.0))
        # initial composition: Dirichlet-like, escape-prone states can be enriched
        w = rng.dirichlet([5.0, 2.0, 0.8, 0.8, 0.8])
        f_imm, f_stem, f_ag, f_mes = float(w[3]), float(w[1]), float(w[2]), float(w[4])
        kill = float(rng.uniform(0.5, 1.3))
        vec = [tumor_n, t_cell_n, avidity, pd1_block, ifn, tgfb, pdl1, mhc, exh, ag, stress,
               f_imm, f_stem, f_ag, f_mes, kill]
        tasks.append((i, vec, seed + i))
    t0 = time.time()
    res = []
    why = None
    if n_workers > 1 and os.name != "nt":
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(max_workers=n_workers) as ex:
            res = list(ex.map(_simulate_one, tasks, chunksize=32))
    else:
        for t in tasks:
            res.append(_simulate_one(t))
    res.sort(key=lambda d: d["idx"])
    esc = np.array([r["escape"] for r in res])
    print(f"simulated {n} co-culture scenarios in {time.time()-t0:.1f}s | escape mean={esc.mean():.2f} sd={esc.std():.2f} "
          f"| q10={np.quantile(esc,0.1):.2f} q90={np.quantile(esc,0.9):.2f} | escape>0.5 frac={np.mean(esc>0.5):.3f}")
    return tasks, res


def build_features(tasks, results):
    X = np.asarray([t[1] for t in tasks], float)
    y = np.asarray([r["escape"] for r in results], float)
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
    # biophysical hinges / gates
    inter_names += ["log_T_cell", "hinge[T_N < 20]", "avidity x (1 - ag_present)",
                    "pd1_block x exhaustion_propensity", "pd1_block x (1 - ag_present)",
                    "tgf_beta x frac_immsup", "pdl1_base x mhc_base"]
    # ---- first-principles candidates (appended; indices 62..85) ----
    # Immuno-oncology as a kill/birth balance:  net tumour growth = proliferation - killing.
    # Killing flux ~ (E:T) x avidity x antigen x MHC-I x (1 - exhaustion) / (1 + PD-L1 brake)
    #                 / (1 + TGF-beta suppression)
    # Escape is driven by the composition of state-escape fractions and by the checkpoint
    # "brake" ratio.  Terms below encode these dimensionless groups and their threshold hinges.
    inter_names += [
        "effector : target ratio (T / tumour)",
        "killing capacity = T x avidity / (1 + T/50)",
        "antigen presentation (ag_present x mhc_base)",
        "checkpoint brake (pdl1_base x (1 - pd1_block))",
        "brake : recognition ratio",
        "PD-1 blockade hinge[pd1_block > 0.5]",
        "exhaustion hinge[exhaustion_rate > 0.6]",
        "avidity hinge[avidity < 0.4] (low-avidity T cells)",
        "escape-prone composition (imm + agdown + mes)",
        "stem-like x immunosuppressive niche",
        "IFN-gamma tone hinge[ifn_gamma > 1] (adaptive PD-L1)",
        "IFN-gamma x tgfb antagonism",
        "tumour burden x kill rate (antigen load)",
        "triple checkpoint: imm x agdown x mes",
        "T-cell exhaustion x TGF-beta",
        "MHC loss x IFN-gamma (IFN-resistant antigen loss)",
        "T-cell density hinge[t_cell_n < 20] x avidity",
        "peak killing hinge: T x avidity x ag x mhc",
        "PD-1 blockade x T-cell help (T x block)",
        "antigen-down fraction x PD-L1",
        "stem-like fraction x exhaustion",
        "mesenchymal fraction x TGF-beta",
        "kill rate x (1 - imm fraction)",
        # --- literature pass (literature: T-cell exhaustion dynamics, MHC-I loss / antigen heterogeneity,
        # adaptive IFN-gamma -> PD-L1 resistance, saturating killing at high E:T) ---
        # Residual diagnosis on the calibration pool: antigen heterogeneity (ag_present x frac_agdown),
        # avidity x frac_agdown, T-cell density x PD-1 blockade, and a low-escape floor nonlinearity.
        "antigen heterogeneity load (ag_present x frac_agdown)",
        "low-avidity cross-reactivity loss (avidity x frac_agdown)",
        "PD-1 blockade x T-cell pressure saturation (block x T/(T+50))",
        "PD-1 blockade diminishing returns (block x T / (T + 20))",
        "chronic stimulation load (exhaustion_rate x T-cell density)",
        "exhaustion : T-cell pressure ratio (exhaustion_rate / (T + 10))",
        "antigen load x exhaustion (ag_present x exhaustion_rate)",
        "IFN-gamma adaptive resistance (ifn_gamma x (1 - pd1_block) x pdl1_base)",
        "residual peptide presentation (ag_present x (1 - frac_agdown))",
        "killing saturation ratio (T/(T+40)) x kill_rate x (1 - frac_immsup)",
        "checkpoint brake x antigen heterogeneity (pdl1 x (1-block) x frac_agdown)",
        "suppressive stroma x exclusion (tgfb x (1 - T/(T+40)))",
        "stem-like escape reservoir (frac_stem x (1 - kill_rate))",
        "escape-prone composition x low kill (imm+agdown+mes x (1 - kill_rate))",

        # ---- pass: PubMed/iCite literature candidates ----
        "T-cell pressure x antigen heterogeneity (T x ag x frac_agdown)",
        "avidity x antigen heterogeneity x T (escape pressure)",
        "checkpoint blockade activation hinge[blk > 0.2] x T",
        "antigen-loss escape of T-cell control (fa x T^2/(T^2+40^2))",
        "exhaustion x low antigen (exh x (1 - ag_present))",
        "metabolic stress x tumour burden (stress x tumour_n)",
    ]
    special = ["log_T", "lowT", "avid_noag", "block_exh", "block_noag", "tgfb_imm", "pdl1_mhc"]

    def base_fn(X):
        return X

    def inter_fn(X):
        cols = [X[:, i] * X[:, j] for i, j in pairs]
        cols += [np.log1p(X[:, idx_map["t_cell_n"]]),
                 (X[:, idx_map["t_cell_n"]] < 20).astype(float),
                 X[:, idx_map["avidity"]] * (1.0 - X[:, idx_map["ag_present"]]),
                 X[:, idx_map["pd1_block"]] * X[:, idx_map["exhaustion_rate"]],
                 X[:, idx_map["pd1_block"]] * (1.0 - X[:, idx_map["ag_present"]]),
                 X[:, idx_map["tgfb"]] * X[:, idx_map["frac_immsup"]],
                 X[:, idx_map["pdl1_base"]] * X[:, idx_map["mhc_base"]]]
        T = X[:, idx_map["t_cell_n"]]; av = X[:, idx_map["avidity"]]; ag = X[:, idx_map["ag_present"]]
        mhc = X[:, idx_map["mhc_base"]]; pdl1 = X[:, idx_map["pdl1_base"]]; blk = X[:, idx_map["pd1_block"]]
        exh = X[:, idx_map["exhaustion_rate"]]; tgfb = X[:, idx_map["tgfb"]]; ifn = X[:, idx_map["ifn_gamma"]]
        fi = X[:, idx_map["frac_immsup"]]; fs = X[:, idx_map["frac_stem"]]; fa = X[:, idx_map["frac_agdown"]]
        fm = X[:, idx_map["frac_mes"]]; kr = X[:, idx_map["kill_rate"]]
        brake = pdl1 * (1.0 - blk)
        recog = ag * mhc
        cols += [
            T / X[:, idx_map["tumor_n"]],
            T * av / (1.0 + T / 50.0),
            recog,
            brake,
            brake / (recog + 0.05),
            np.maximum(0.0, blk - 0.5),
            np.maximum(0.0, exh - 0.6),
            np.maximum(0.0, 0.4 - av),
            fi + fa + fm,
            fs * fi,
            np.maximum(0.0, ifn - 1.0),
            ifn / (1.0 + tgfb),
            X[:, idx_map["tumor_n"]] / 100.0 * kr,
            fi * fa * fm,
            exh * tgfb,
            (1.0 - mhc) * ifn,
            (T < 20).astype(float) * av,
            np.log1p(T * av * recog),
            T * blk / 50.0,
            fa * pdl1,
            fs * exh,
            fm * tgfb,
            kr * (1.0 - fi),
        ]
        # ---- later-pass candidates ----
        cols += [
            ag * fa,
            av * fa,
            blk * (T / (T + 50.0)),
            blk * (T / (T + 20.0)),
            exh * T,
            exh / (T + 10.0),
            ag * exh,
            ifn * (1.0 - blk) * pdl1,
            ag * (1.0 - fa),
            (T / (T + 40.0)) * kr * (1.0 - fi),
            pdl1 * (1.0 - blk) * fa,
            tgfb * (1.0 - T / (T + 40.0)),
            fs * (1.0 - kr),
            (fi + fa + fm) * (1.0 - kr),
        ]

        # ---- pass: literature (antigen-density threshold for CAR/TCR killing; transient rest restores exhausted T cells; metabolic stress)
        cols += [
            T * ag * fa,
            av * fa * T / (T + 20.0),
            np.maximum(0.0, blk - 0.2) * T,
            fa * T ** 2 / (T ** 2 + 1600.0),
            exh * (1.0 - ag),
            X[:, idx_map["stress"]] * X[:, idx_map["tumor_n"]],
        ]
        return np.stack(cols, axis=1)

    return TwinSpec(
        slug="tumor_immune", title="Virtual Tumour–Immune Co-culture", slug_zh="虚拟肿瘤–免疫共培养",
        base_fn=base_fn, base_names=names, inter_fn=inter_fn, inter_names=inter_names,
        base_sign=sign, task="regression", prior_w=sign, prior_b=0.0, max_active_genes=8,
        raw_feature_names=DIM,
        notes="Hypothesis space adds kill/birth flux groups, checkpoint-brake ratios, escape-composition, antigen-heterogeneity and antigen-density terms.",
    )

def main(quick=False):
    out_dir = os.path.join(HERE, "results")
    data_dir = ensure_dir(os.path.join(HERE, "data"))
    n = 600 if quick else 3000
    cache = os.path.join(data_dir, "coculture_library.npy")
    if os.path.exists(cache) and not quick:
        blob = np.load(cache, allow_pickle=True).item()
        tasks, results = blob["tasks"], blob["results"]
        print(f"loaded cached library: {len(results)} scenarios")
    else:
        tasks, results = generate_dataset(n=n, seed=20261217)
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
    _aug_seed = 7717 + 3
    try:
        if os.path.exists(_cache_path):
            _z = np.load(_cache_path); X_aug, y_aug = _z["X"], _z["y"]
        else:
            X_aug, y_aug = _bench.dynamic_aug_dataset(HERE, "03", tasks, n=200, seed=_aug_seed)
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
                    seed=20261217, verbose=True, init_genome=(th0, genes0), complexity_penalty=0.003,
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
            _bm = _bench.evaluate_dynamic(HERE, "03", None, tasks, results, X, y, idx_tr, idx_dev,
                                          twin, best, th0, g0, th_boot, res, seed=20261215 + 3)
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
    print("\n== Tumour–immune co-culture RSI ==")
    print("tier:", res["tier"], "| baseline R2:", round(res["baseline"]["r2"], 4), "-> evolved R2:", round(res["evolved"]["r2"], 4),
          "| gate delta:", round(res["gate"]["delta_mean"], 4), "| perm pass rate:", res["probes"]["permutation_pass_rate"])
    print("active interactions:", res["architecture"]["active_interactions"])

    # ------------- virtual organoid re-test: rank state-combination escape niches -------------
    # Enumerate the composition simplex on a coarse grid and predict escape for each
    # (immunosuppressive x antigen-down x stem-like x mesenchymal composition) at fixed
    # baseline T-cell quality, then pick the top niche for wet-lab organoid validation.
    import coculture_model as C
    grid = []
    levels = [0.0, 0.3, 0.6]
    for fi in levels:
        for fa in levels:
            for fs in [0.0, 0.2, 0.4]:
                fm = max(0.0, 1.0 - fi - fa - fs)
                grid.append([fi, fs, fa, fm])
    grid = np.unique(np.round(np.asarray(grid), 4), axis=0)
    base_scenario = np.array([120.0, 40.0, 0.6, 0.0, 1.0, 0.5, 0.5, 0.8, 0.4, 0.8, 0.2])
    G = np.zeros((len(grid), len(DIM)))
    G[:, :11] = base_scenario
    G[:, 11] = grid[:, 0]; G[:, 12] = grid[:, 1]; G[:, 13] = grid[:, 2]; G[:, 14] = grid[:, 3]; G[:, 15] = 0.9
    mean_pred, sd_pred = twin.predict_interval(th_boot, best["genes"], G)
    # model-free ABM ranking of the same grid (ground-truth niche ranking)
    abm_escape = []
    for gi, g in enumerate(grid):
        vec = base_scenario.tolist() + [0.9]
        vec[11:15] = g.tolist()
        r = _simulate_one((gi, vec, 20261217 + gi))
        abm_escape.append(r["escape"])
    abm_escape = np.asarray(abm_escape)
    from core.metrics import spearman
    niche_rho = float(spearman(abm_escape, mean_pred))
    order = np.argsort(-mean_pred)
    top = [{"composition": {"immunosuppressive": float(grid[i, 0]), "stem_like": float(grid[i, 1]),
                            "antigen_down": float(grid[i, 2]), "mesenchymal": float(grid[i, 3]),
                            "proliferative": float(1 - grid[i].sum())},
            "predicted_escape": float(mean_pred[i]), "predicted_sd": float(sd_pred[i]), "abm_escape": float(abm_escape[i])}
           for i in order[:6]]
    print(f"virtual organoid re-test: niche ranking Spearman rho = {niche_rho:.3f} over {len(grid)} compositions")

    # ---------------- figures ----------------
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig_dir = ensure_dir(os.path.join(out_dir, "figures"))
    # 1) immune escape vs T-cell number & checkpoint blockade (ABM dose-response)
    p = default_params()
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 3.8), dpi=140)
    tn_list = [5, 10, 20, 40, 60, 80, 120, 160]
    curves = {}
    for block, col in ((0.0, "#dc2626"), (0.9, "#0f766e")):
        vals = []
        for tn in tn_list:
            esc = []
            for s in range(4):
                q = p.copy(); q[C.P_T_N] = tn; q[C.P_PD1_BLOCK] = block; q[C.P_SEED] = 100 + 17 * s + tn
                esc.append(C.simulate(q)[1])
            vals.append(float(np.mean(esc)))
        axes[0].plot(tn_list, vals, "o-", color=col, lw=2, ms=5, label="anti-PD-1" if block else "no blockade")
        curves["anti-PD-1" if block else "no blockade"] = [round(v, 3) for v in vals]
    axes[0].set(xlabel="T-cell number per well", ylabel="Immune escape index", title="Virtual co-culture dose–response")
    axes[0].legend(fontsize=8, frameon=False); axes[0].spines[["top", "right"]].set_visible(False)
    # 2) initial composition -> escape heatmap (immunosuppressive x antigen-down at fixed stem/mes)
    fi_grid = [0.0, 0.15, 0.3, 0.45, 0.6]
    fa_grid = [0.0, 0.15, 0.3, 0.45]
    Hm = np.zeros((len(fi_grid), len(fa_grid)))
    for a, fi in enumerate(fi_grid):
        for b, fa in enumerate(fa_grid):
            fs = 0.15; fm = max(0.0, 1.0 - fi - fa - fs)
            vec = [120, 40, 0.6, 0.0, 1.0, 0.5, 0.5, 0.8, 0.4, 0.8, 0.2, fi, fs, fa, fm, 0.9]
            Hm[a, b] = _simulate_one((a * 10 + b, vec, 555 + a * 10 + b))["escape"]
    im = axes[1].imshow(Hm, origin="lower", aspect="auto", cmap="magma")
    axes[1].set_xticks(range(len(fa_grid))); axes[1].set_xticklabels(fa_grid)
    axes[1].set_yticks(range(len(fi_grid))); axes[1].set_yticklabels(fi_grid)
    axes[1].set(xlabel="Antigen-down fraction", ylabel="Immunosuppressive fraction", title="Escape niche map (ABM)")
    fig.colorbar(im, ax=axes[1], label="escape index")
    fig.tight_layout(); fig.savefig(os.path.join(fig_dir, "coculture_response.png")); plt.close(fig)

    # 3) RSI summary
    hist = res["history"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6), dpi=140)
    axes[0].plot([0] + [h["gen"] for h in hist],
                 [twin.score(th0, g0, data["X_dev"], data["y_dev"])["score"]] + [h["best_dev_score"] for h in hist], color="#7c3aed", lw=2)
    axes[0].set(xlabel="RSI generation", ylabel="Dev R²", title="Verifier-gated evolution (dev split only)")
    axes[0].spines[["top", "right"]].set_visible(False)
    axes[1].plot([0, 1], [res["baseline"]["r2"], res["evolved"]["r2"]], "o-", color="#0f766e", lw=2)
    axes[1].set_xticks([0, 1]); axes[1].set_xticklabels(["Sign-constrained linear", "Evolved twin"])
    axes[1].set(ylabel="Held-out R²", title="Held-out prediction of immune escape")
    axes[1].spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(os.path.join(fig_dir, "rsi_summary.png")); plt.close(fig)

    # 4) predicted vs ABM for niche grid
    fig, ax = plt.subplots(figsize=(5.4, 4.4), dpi=140)
    ax.scatter(abm_escape, mean_pred, c=grid[:, 0], cmap="plasma", s=28, edgecolors="none")
    lo, hi = min(abm_escape.min(), mean_pred.min()), max(abm_escape.max(), mean_pred.max())
    ax.plot([lo, hi], [lo, hi], "k--", lw=0.8)
    ax.set(xlabel="ABM escape index (virtual organoid)", ylabel="Twin-predicted escape", title=f"State-combination niche ranking (ρ={niche_rho:.2f})")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(os.path.join(fig_dir, "niche_validation.png")); plt.close(fig)

    res_public = {k: v for k, v in res.items() if not k.startswith("_")}
    if _bm is not None:
        _bench_summary = _bench.summarise_for_web(_bm)
    payload = {
        "slug": "tumor_immune", "title": "Virtual Tumour–Immune Co-culture", "index": 3,
        "headline": "State combinations that let tumours escape T-cell killing",
        "summary": "A rule-based agent-based co-culture of tumour-cell phenotypic states (proliferative, stem-like, antigen-down, immunosuppressive, mesenchymal) and CD8+ cytotoxic T cells, capturing TCR recognition, PD-1/PD-L1 checkpoint braking, exhaustion and IFN-γ feedback across 3,000 virtual co-cultures.",
        "mechanism": ["5 tumour cell states with stochastic plastic switching + antigen-loss de-differentiation",
                      "T-cell killing = avidity × MHC-I × activation / (1 + PD-L1 checkpoint brake) / (1 + TGF-β)",
                      "Exhaustion accumulation from chronic stimulation; relieved by checkpoint blockade",
                      "IFN-γ released on killing upregulates MHC-I and PD-L1 (adaptive resistance)"],
        "data": {"source": "Rule-based agent-based model (coculture_model.py); 3 seeds averaged per scenario", "n_scenarios": len(results),
                 "mean_escape": float(y.mean())},
        "headline_metrics": {"baseline_r2": res["baseline"]["r2"], "evolved_r2": res["evolved"]["r2"],
                             "delta": res["gate"]["delta_mean"], "ci": [res["gate"]["ci_low"], res["gate"]["ci_high"]],
                             "tier": res["tier"], "n_genes": res["evolved"]["n_genes"], "n_scenarios": len(results),
                             "niche_spearman": niche_rho},
        "curves": curves, "niche_top": top, "niche_grid": {"abm": abm_escape.tolist(), "pred": mean_pred.tolist(),
                                                          "imm_sup": grid[:, 0].tolist(), "ag_down": grid[:, 2].tolist()},
    }
    if _bm is not None:
        payload["headline_metrics"]["benchmark"] = _bench_summary
    save_json({**payload, "result": res_public}, os.path.join(out_dir, "web_payload.json"))
    save_json({"curves": curves, "history": hist, "niche_top": top}, os.path.join(out_dir, "traces.json"))
    save_json({"baseline": res["baseline"], "evolved": res["evolved"], "gate": res["gate"], "tier": res["tier"],
               "probes": res["probes"], "active_interactions": res["architecture"]["active_interactions"],
               "niche_spearman": niche_rho,
               "training": {"train": len(idx_tr), "dev": len(idx_dev), "test": len(idx_te)}},
              os.path.join(out_dir, "summary.json"))
    return res


if __name__ == "__main__":
    main(quick="--quick" in sys.argv)
