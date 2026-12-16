"""Virtual neural stem cell RSI: morphogen + transcription-factor perturbation →
lineage fate probability.

Ground truth: the four-module gene-regulatory network in ``nsc_model.py``
(progenitor, neuronal, astrocytic, oligodendroglial modules with self-activation,
mutual cross-inhibition and morphogen inputs).  Each scenario is a perturbation
vector: seven morphogen/injury inputs (Wnt, Shh, BMP4, Notch, FGF, TH, IL-6) and
four transcription-factor dosage multipliers (KD/OE of the progenitor, neuronal,
astrocytic and oligodendroglial regulators), plus cross-inhibition coupling
strengths.

Targets:
  * neuron-lineage probability (primary) — logit-transformed fraction of virtual
    NSCs (100 cells) that commit to the neuronal attractor
  * astrocyte and oligodendrocyte probabilities (secondary readouts)
  * fate-bias direction after single-node TF perturbations (virtual KO/OE screen)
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

DIM = ["wnt", "shh", "bmp4", "notch", "fgf", "th", "il6",
       "tf_prog", "tf_neuro", "tf_astro", "tf_oligo",
       "inh_a_to_n", "inh_n_to_a", "inh_o_to_n", "inh_n_to_o"]
DIM_LABEL = {
    "wnt": "Wnt dose", "shh": "Shh dose", "bmp4": "BMP4 dose", "notch": "Notch dose",
    "fgf": "FGF dose", "th": "TH dose", "il6": "IL-6 / JAK-STAT dose",
    "tf_prog": "progenitor TF dosage (Sox2/Hes1/Pax6)", "tf_neuro": "neurogenic TF dosage (Neurog2/NeuroD1)",
    "tf_astro": "astrocytic TF dosage (Sox9/Nfia/Gfap)", "tf_oligo": "oligodendroglial TF dosage (Olig2/Sox10)",
    "inh_a_to_n": "astrocyte → neuron inhibition", "inh_n_to_a": "neuron → astrocyte inhibition",
    "inh_o_to_n": "oligodendrocyte → neuron inhibition", "inh_n_to_o": "neuron → oligodendrocyte inhibition",
}
# sign prior for neuron-lineage probability
PRIOR_SIGN = {"wnt": +0.45, "shh": -0.25, "bmp4": -0.35, "notch": -0.55, "fgf": +0.3, "th": -0.2, "il6": -0.35,
              "tf_prog": -0.2, "tf_neuro": +0.65, "tf_astro": -0.45, "tf_oligo": -0.35,
              "inh_a_to_n": -0.35, "inh_n_to_a": +0.0, "inh_o_to_n": -0.3, "inh_n_to_o": +0.0}
INTERACTION_DIMS = ["wnt", "shh", "bmp4", "notch", "fgf", "th", "il6", "tf_prog", "tf_neuro", "tf_astro", "tf_oligo"]


def _simulate_one(task):
    idx, vec, seed = task
    import nsc_model as N
    p = N.default_params()
    (p[N.P_WNT], p[N.P_SHH], p[N.P_BMP4], p[N.P_NOTCH], p[N.P_FGF], p[N.P_TH], p[N.P_IL6]) = vec[:7]
    for j in range(4):
        p[12 + j] = vec[7 + j]
    p[23] = vec[11]; p[24] = vec[12]; p[25] = vec[13]; p[26] = vec[14]
    frac, act = N.simulate(p, cells=80, t_end=60.0, dt=0.02, seed=seed, heterogeneity=0.20)
    n_prob = float(frac[1]); a_prob = float(frac[2]); o_prob = float(frac[3])
    n_c = float(np.clip(n_prob, 0.0125, 0.9875))
    return {"idx": idx, "p_prob": float(frac[0]), "n_prob": n_prob, "a_prob": a_prob, "o_prob": o_prob,
            "logit_n": float(np.log(n_c / (1.0 - n_c))),
            "act_n": float(act[1]), "act_a": float(act[2]), "act_o": float(act[3]), "act_p": float(act[0])}


def generate_dataset(n=3200, seed=20261222, n_workers=1):
    rng = np.random.default_rng(seed)
    tasks = []
    for i in range(n):
        wnt = float(rng.uniform(0.0, 1.2)); shh = float(rng.uniform(0.0, 1.2)); bmp = float(rng.uniform(0.0, 1.2))
        notch = float(rng.uniform(0.0, 1.2)); fgf = float(rng.uniform(0.0, 1.2)); th = float(rng.uniform(0.0, 0.8))
        il6 = float(rng.uniform(0.0, 1.0))
        tfp = float(np.exp(rng.normal(0.0, 0.35))); tfn = float(np.exp(rng.normal(0.0, 0.35)))
        tfa = float(np.exp(rng.normal(0.0, 0.35))); tfo = float(np.exp(rng.normal(0.0, 0.35)))
        inh1 = float(rng.uniform(0.4, 1.6)); inh2 = float(rng.uniform(0.4, 1.6))
        inh3 = float(rng.uniform(0.4, 1.6)); inh4 = float(rng.uniform(0.4, 1.6))
        vec = [wnt, shh, bmp, notch, fgf, th, il6, tfp, tfn, tfa, tfo, inh1, inh2, inh3, inh4]
        tasks.append((i, vec, seed + i))
    t0 = time.time()
    if n_workers > 1:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(max_workers=n_workers) as ex:
            res = list(ex.map(_simulate_one, tasks, chunksize=16))
    else:
        res = [_simulate_one(t) for t in tasks]
    res.sort(key=lambda d: d["idx"])
    np_ = np.array([r["n_prob"] for r in res])
    print(f"simulated {n} perturbation scenarios in {time.time()-t0:.1f}s | neuron prob mean={np_.mean():.3f} "
          f"| quantiles {np.round(np.quantile(np_, [0.1, 0.5, 0.9]), 2)} | committed (>0.5) frac={np.mean(np_ > 0.5):.3f}")
    return tasks, res


def build_features(tasks, results):
    X = np.asarray([t[1] for t in tasks], float)
    Xl = X.copy()
    for j in range(7, 15):
        Xl[:, j] = np.log(X[:, j])
    y = np.asarray([r["logit_n"] for r in results], float)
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
    inter_names += ["notch vs wnt (balance)", "notch x tf_neuro", "wnt x tf_neuro", "shh x tf_oligo",
                    "bmp4 x tf_astro", "notch x tf_astro", "tf_neuro x tf_astro", "tf_neuro x tf_oligo",
                    "hinge[notch - wnt]", "notch^2", "tf_neuro^2"]
    # ---- first-principles candidates (appended; indices 66..93) ----
    # Four-module GRN (P/N/A/O) with Hill-2 self-activation, morphogen priming u_i, and winner-take-all
    # cross-inhibition.  Neurogenic bias is set by
    #   (i)  neurogenic priming   u_N = 0.8*wnt + 0.5*fgf + 0.08 - 0.30*(notch/(0.6+notch))
    #   (ii) astrocytic priming   u_A = 0.8*notch + 0.55*bmp4 + 0.45*0.8*il6 + 0.2*th + 0.04
    #   (iii) oligodendroglial    u_O = 0.8*shh + 0.18*fgf + 0.04
    #   (iv) progenitor priming   u_P = 0.25*notch + 0.10*wnt + 0.05
    # and by the TF dosage multipliers (tf_neuro, tf_astro, tf_oligo, tf_prog).  The appended
    # genes are priming differences, lineage-attractor ratios, and TF-dosage switches.
    inter_names += [
        "neurogenic priming u_N",
        "astrocytic priming u_A",
        "oligodendroglial priming u_O",
        "progenitor priming u_P",
        "neurogenic - astrocytic drive",
        "neurogenic - oligodendroglial drive",
        "neurogenic - progenitor drive",
        "Notch inhibition of neurogenesis (saturating)",
        "pro-neural switch (Wnt + FGF) hinge[drive > 0.6]",
        "BMP + IL-6 astrocytic surge",
        "Notch + BMP astrocytic commitment gate",
        "neurogenic TF hinge[tf_neuro > 0.5 log2]",
        "astrocytic TF hinge[tf_astro > 0.5 log2] (gliogenic shift)",
        "TF dominance tf_neuro / (tf_neuro + tf_astro + tf_oligo)",
        "TF neuro : astro ratio",
        "Shh + FGF oligodendroglial synergy",
        "Wnt x FGF x tf_neuro (pro-neural triad)",
        "Notch x BMP x IL-6 (astrocytic triad)",
        "progenitor self-renewal drive (Notch + Wnt)",
        "neurogenic TF x (1 - Notch)",
        "mitogen hinge: FGF + Wnt + Shh (total morphogen load)",
        "FGF hinge[drive > 0.8] (caudalising)",
        "BMP x LIF/IL-6 x th (reactive astrocyte triad)",
        "neurogenic commitment square[ring drive]",
        "Shh x (1 - Notch) (ventral neurogenesis disinhibition)",
        "Wnt x BMP (dorsal-ventral antagonism)",
        "tf_neuro x tf_prog",
        "astrocytic TF x Notch (Hes1-dependent astrogliogenesis)",
        # --- literature pass (literature: brain-organoid cell-fate regulomes; Notch/ERK/SHH control of
        # cortical glia vs neurons; Wnt-Notch interactions in neural/astroglial patterning) ---
        # Residual diagnosis on the calibration pool: tf_neuro x inh_n_to_a dominates the remaining
        # error (the neurogenic TF dosage interacts with the N->A repression weight), and the
        # outcome is nearly bimodal (all-or-none fate), so switch-like terms are added.
        "neurogenic TF x N->A repression (tf_neuro x inh_n_to_a)",
        "oligo TF x O->N repression (tf_oligo x inh_o_to_n)",
        "oligo TF x N->A repression (tf_oligo x inh_n_to_a)",
        "progenitor TF x A->N repression (tf_prog x inh_a_to_n)",
        "fate switch: tanh[ring drive - 0.5]",
        "fate switch: tanh[neurogenic priming - astrocytic priming]",
        "Notch gate on neurogenic TF (exp(notch) x tf_neuro)",
        "progenitor-to-neuron ratio ((wnt+fgf) / (notch+bmp+il6))",
        "bimodal commit: square[exp(tf_neuro) x uN]",
        "morphogen balance (wnt+fgf+shh) - (notch+bmp) x TF dominance",
        "gliogenic shift: exp(tf_astro) / (1 + exp(tf_neuro))",
        "TF dosage log-ratio (tf_neuro - tf_astro)",
        "neurogenic TF x FGF (tf_neuro x fgf)",
        "neurogenic TF x Wnt (tf_neuro x wnt)",
        "Sox2/Neurog2 mutual antagonism (tf_prog x tf_neuro)",
        "cross-inhibition load from astrocyte lineage (inh_a_to_n x exp(tf_astro))",

        # ---- pass: PubMed/iCite literature candidates ----
        "Notch^2 x neurogenic TF (Hes1 repression)",
        "Notch threshold hinge[notch > 0.6] x tf_neuro",
        "SHH x oligo TF x (1 - Notch) ventral oligodendrogenesis",
        "FGF x SHH caudalising (fgf x shh x tf_oligo)",
        "neurogenic TF x Notch antagonism hinge (exp(tf_neuro)/(1+notch))",
        "inflammatory IL-6 shift (il6 x tf_astro)",
    ]

    def base_fn(X):
        return X

    def inter_fn(X):
        cols = [X[:, i] * X[:, j] for i, j in pairs]
        cols += [X[:, idx_map["notch"]] - X[:, idx_map["wnt"]],
                 X[:, idx_map["notch"]] * X[:, idx_map["tf_neuro"]],
                 X[:, idx_map["wnt"]] * X[:, idx_map["tf_neuro"]],
                 X[:, idx_map["shh"]] * X[:, idx_map["tf_oligo"]],
                 X[:, idx_map["bmp4"]] * X[:, idx_map["tf_astro"]],
                 X[:, idx_map["notch"]] * X[:, idx_map["tf_astro"]],
                 X[:, idx_map["tf_neuro"]] * X[:, idx_map["tf_astro"]],
                 X[:, idx_map["tf_neuro"]] * X[:, idx_map["tf_oligo"]],
                 np.maximum(0.0, X[:, idx_map["notch"]] - X[:, idx_map["wnt"]]),
                 X[:, idx_map["notch"]] ** 2,
                 X[:, idx_map["tf_neuro"]] ** 2]
        # morphogens raw (linear doses); TF dosages in log units -> recover multipliers
        wnt = X[:, idx_map["wnt"]]; shh = X[:, idx_map["shh"]]; bmp = X[:, idx_map["bmp4"]]
        notch = X[:, idx_map["notch"]]; fgf = X[:, idx_map["fgf"]]; th = X[:, idx_map["th"]]; il6 = X[:, idx_map["il6"]]
        tfn = np.exp(X[:, idx_map["tf_neuro"]]); tfa = np.exp(X[:, idx_map["tf_astro"]])
        tfo = np.exp(X[:, idx_map["tf_oligo"]]); tfp = np.exp(X[:, idx_map["tf_prog"]])
        uN = 0.8 * wnt + 0.5 * fgf + 0.08 - 0.30 * (notch / (0.6 + notch))
        uA = 0.8 * notch + 0.55 * bmp + 0.45 * 0.8 * il6 + 0.2 * th + 0.04
        uO = 0.8 * shh + 0.18 * fgf + 0.04
        uP = 0.25 * notch + 0.10 * wnt + 0.05
        ring = 0.8 * wnt + 0.5 * fgf - 0.30 * (notch / (0.6 + notch))
        cols += [
            uN, uA, uO, uP,
            uN - uA, uN - uO, uN - uP,
            notch / (0.6 + notch),
            np.maximum(0.0, ring - 0.6),
            bmp + il6,
            (notch > 0.5).astype(float) * (bmp > 0.5).astype(float),
            np.maximum(0.0, X[:, idx_map["tf_neuro"]] - 0.5),
            np.maximum(0.0, X[:, idx_map["tf_astro"]] - 0.5),
            tfn / (tfn + tfa + tfo),
            X[:, idx_map["tf_neuro"]] - X[:, idx_map["tf_astro"]],
            shh * fgf,
            wnt * fgf * tfn,
            notch * bmp * il6,
            notch + wnt,
            tfn * (1.0 - notch),
            fgf + wnt + shh,
            np.maximum(0.0, fgf - 0.8),
            bmp * il6 * th,
            np.maximum(0.0, ring) ** 2,
            shh * (1.0 - notch),
            wnt * bmp,
            X[:, idx_map["tf_neuro"]] * X[:, idx_map["tf_prog"]],
            tfa * notch,
        ]
        # ---- later-pass candidates ----
        a2n = X[:, idx_map["inh_n_to_a"]]; o2n = X[:, idx_map["inh_o_to_n"]]
        n2a = X[:, idx_map["inh_a_to_n"]]; n2o = X[:, idx_map["inh_n_to_o"]]
        cols += [
            X[:, idx_map["tf_neuro"]] * a2n,
            X[:, idx_map["tf_oligo"]] * o2n,
            X[:, idx_map["tf_oligo"]] * a2n,
            X[:, idx_map["tf_prog"]] * n2a,
            np.tanh(ring - 0.5),
            np.tanh(uN - uA),
            np.exp(notch) * tfn,
            (wnt + fgf) / (notch + bmp + il6 + 0.1),
            (tfn * uN) ** 2,
            (wnt + fgf + shh - notch - bmp) * tfn / (tfn + tfa + tfo),
            tfa / (1.0 + tfn),
            X[:, idx_map["tf_neuro"]] - X[:, idx_map["tf_astro"]],
            tfn * fgf,
            tfn * wnt,
            tfp * tfn,
            n2a * tfa,
        ]

        # ---- pass: literature (Notch/Hes1 oscillatory repression of neurogenic TFs; SHH/FGF caudalising oligodendrogenesis; IL-6 astrogliogenesis)
        cols += [
            notch ** 2 * X[:, idx_map["tf_neuro"]],
            np.maximum(0.0, notch - 0.6) * X[:, idx_map["tf_neuro"]],
            shh * tfo * (1.0 - notch),
            fgf * shh * tfo,
            tfn / (1.0 + notch),
            il6 * tfa,
        ]
        return np.stack(cols, axis=1)

    return TwinSpec(
        slug="neural_stem_cell", title="Virtual Neural Stem Cell", slug_zh="虚拟神经干细胞",
        base_fn=base_fn, base_names=names, inter_fn=inter_fn, inter_names=inter_names,
        base_sign=sign, task="regression", prior_w=sign, prior_b=0.0, max_active_genes=8,
        raw_feature_names=DIM,
        notes="Hypothesis space adds module-priming drives, lineage-drive differences, TF-dosage switches and Notch/Hes1/HH signalling terms.",
    )

def main(quick=False):
    out_dir = os.path.join(HERE, "results")
    data_dir = ensure_dir(os.path.join(HERE, "data"))
    n = 500 if quick else 3200
    cache = os.path.join(data_dir, "nsc_library.npy")
    if os.path.exists(cache) and not quick:
        blob = np.load(cache, allow_pickle=True).item()
        tasks, results = blob["tasks"], blob["results"]
        print(f"loaded cached library: {len(results)} scenarios")
    else:
        tasks, results = generate_dataset(n=n, seed=20261222, n_workers=min(10, os.cpu_count() or 1))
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
    _aug_seed = 7717 + 8
    try:
        if os.path.exists(_cache_path):
            _z = np.load(_cache_path); X_aug, y_aug = _z["X"], _z["y"]
        else:
            X_aug, y_aug = _bench.dynamic_aug_dataset(HERE, "08", tasks, n=200, seed=_aug_seed)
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
                    seed=20261222, verbose=True, init_genome=(th0, genes0), complexity_penalty=0.003,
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
            _bm = _bench.evaluate_dynamic(HERE, "08", None, tasks, results, X, y, idx_tr, idx_dev,
                                          twin, best, th0, g0, th_boot, res, seed=20261215 + 8)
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
    print("\n== Neural stem cell RSI ==")
    print("tier:", res["tier"], "| baseline R2:", round(res["baseline"]["r2"], 4), "-> evolved R2:", round(res["evolved"]["r2"], 4),
          "| gate delta:", round(res["gate"]["delta_mean"], 4), "| perm pass rate:", res["probes"]["permutation_pass_rate"])
    print("active interactions:", res["architecture"]["active_interactions"])
    # probability-space calibration
    from core.metrics import brier, calibration_error
    yt_prob = np.array([results[i]["n_prob"] for i in idx_te]); pred_logit = np.asarray(res["_pred"]["pred_evolved"])
    pred_prob = 1.0 / (1.0 + np.exp(-pred_logit))
    brier_v = float(brier(yt_prob, pred_prob)); ece_v = float(calibration_error(yt_prob, pred_prob))
    base_prob = 1.0 / (1.0 + np.exp(-np.asarray(res["_pred"]["pred_baseline"])))
    print(f"prob-space: Brier {brier(yt_prob, base_prob):.4f} -> {brier_v:.4f} | ECE {calibration_error(yt_prob, base_prob):.4f} -> {ece_v:.4f}")

    # ---------- virtual perturbation screen: TF / morphogen node pull → fate shift ----------
    import nsc_model as NS
    # multipotent reference condition (progenitor pool poised at a fate boundary):
    # Wnt 0.22, Shh 0.78, BMP4 0.07, Notch 0.24, FGF 0.31, TH 0.34, IL-6 0.36
    base = NS.default_params()
    base[NS.P_WNT] = 0.22; base[NS.P_SHH] = 0.78; base[NS.P_BMP4] = 0.07; base[NS.P_NOTCH] = 0.24
    base[NS.P_FGF] = 0.31; base[NS.P_TH] = 0.34; base[NS.P_IL6] = 0.36
    f0, a0 = NS.simulate(base, cells=160, t_end=72.0, seed=11, heterogeneity=0.20)
    base_line = {"P": float(f0[0]), "N": float(f0[1]), "A": float(f0[2]), "O": float(f0[3])}
    screen = []
    nodes = [
        ("Neurog2 knockdown", {13: 0.4}), ("Neurog2 overexpression", {13: 1.8}),
        ("Hes1 knockdown (progenitor module)", {12: 0.45}), ("Sox2 overexpression (progenitor module)", {12: 1.7}),
        ("Sox9 overexpression (astrocyte module)", {14: 1.8}), ("Sox9 knockdown", {14: 0.45}),
        ("Olig2 overexpression (oligo module)", {15: 1.9}), ("Olig2 knockdown", {15: 0.4}),
        ("Notch inhibition (DAPT-like)", {NS.P_NOTCH: 0.05}), ("Notch activation", {NS.P_NOTCH: 1.25}),
        ("Wnt activation (CHIR-like)", {NS.P_WNT: 1.25}), ("Shh activation (SAG-like)", {NS.P_SHH: 1.3}),
        ("BMP4 activation", {NS.P_BMP4: 1.25}), ("IL-6 inflammatory tone", {NS.P_IL6: 1.2}),
        ("FGF withdrawal", {NS.P_FGF: 0.05}), ("Thyroid hormone (TH) addition", {NS.P_TH: 0.8}),
    ]
    for name, ch in nodes:
        q = base.copy()
        for k, v in ch.items(): q[k] = v
        f, a = NS.simulate(q, cells=160, t_end=72.0, seed=11, heterogeneity=0.20)
        dN = float(f[1] - f0[1]); dA = float(f[2] - f0[2]); dO = float(f[3] - f0[3])
        # fate-bias direction = the lineage whose probability increases most relative to baseline
        gains = {"→ neuron": dN, "→ astrocyte": dA, "→ oligodendrocyte": dO}
        best_dir = max(gains, key=gains.get)
        direction = best_dir if gains[best_dir] > 0.05 else "no shift"
        screen.append({"perturbation": name, "neuron": float(f[1]), "astrocyte": float(f[2]), "oligodendrocyte": float(f[3]),
                       "progenitor": float(f[0]), "delta_neuron": dN, "delta_astro": dA, "delta_oligo": dO, "direction": direction})
    print("baseline composition:", {k: round(v, 2) for k, v in base_line.items()})
    for s in screen:
        print(f"  {s['perturbation']:42s} N={s['neuron']:.2f} A={s['astrocyte']:.2f} O={s['oligodendrocyte']:.2f}  {s['direction']}")

    # ---------- trajectory portrait: module activity over pseudotime for 3 conditions ----------
    def trajectory(changes, seed=11, cells=1):
        p = base.copy()
        for k, v in changes.items(): p[k] = v
        W = None
        # integrate a single deterministic cell from NSC state; record activities
        x = np.array([0.62, 0.22, 0.20, 0.10])
        dt = 0.05; steps = int(72.0 / dt)
        out = np.zeros((steps, 4))
        for s in range(steps):
            k1 = NS.rhs(x, 0.0, p); k2 = NS.rhs(x + 0.5 * dt * k1, 0.0, p)
            k3 = NS.rhs(x + 0.5 * dt * k2, 0.0, p); k4 = NS.rhs(x + dt * k3, 0.0, p)
            x = x + dt / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)
            x = np.clip(x, 0.0, 1.5)
            out[s] = x
        return out
    traj = {}
    for nm, ch in [("Baseline", {}), ("Notch inhibition (DAPT-like)", {NS.P_NOTCH: 0.05}),
                   ("Shh activation (SAG-like)", {NS.P_SHH: 1.3}), ("BMP4 + IL-6 (reactive astrocyte cues)", {NS.P_BMP4: 1.25, NS.P_IL6: 1.2}), ("IL-6 inflammatory tone", {NS.P_IL6: 1.2})]:
        tr = trajectory(ch)
        traj[nm] = {"t_h": (np.arange(len(tr)) * 0.05)[::20].tolist(),
                    "P": np.round(tr[::20, 0], 3).tolist(), "N": np.round(tr[::20, 1], 3).tolist(),
                    "A": np.round(tr[::20, 2], 3).tolist(), "O": np.round(tr[::20, 3], 3).tolist()}

    # ------------- figures -------------
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig_dir = ensure_dir(os.path.join(out_dir, "figures"))
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 3.9), dpi=140)
    cols = {"P": "#64748b", "N": "#2563eb", "A": "#d97706", "O": "#7c3aed"}
    for nm, ax in zip(["Baseline", "Notch inhibition (DAPT-like)", "Shh activation (SAG-like)"], axes[:2]):
        pass
    # panel 1: trajectories for baseline and two pulls
    for nm, c in [("Baseline", "#0f172a"), ("Notch inhibition (DAPT-like)", "#2563eb"), ("Shh activation (SAG-like)", "#7c3aed")]:
        tr = traj[nm]; th = np.array(tr["t_h"])
        axes[0].plot(th, tr["N"], color=c, lw=1.6, label=f"{nm}: neuron")
        axes[0].plot(th, tr["A"], color=c, lw=1.0, ls="--")
        axes[0].plot(th, tr["O"], color=c, lw=1.0, ls=":")
    axes[0].set(xlabel="Differentiation time (h)", ylabel="Module activity", title="GRN trajectories (— neuron, -- astrocyte, ·· oligo)")
    axes[0].legend(fontsize=6, frameon=False); axes[0].spines[["top", "right"]].set_visible(False)
    # panel 2: perturbation screen stacked bars
    names_s = [s["perturbation"] for s in screen][:10]
    idx_s = range(len(names_s))
    bottom = np.zeros(len(names_s))
    for comp, key, col in [("N", "neuron", cols["N"]), ("A", "astrocyte", cols["A"]), ("O", "oligodendrocyte", cols["O"]), ("P", "progenitor", cols["P"])]:
        vals = np.array([screen[i][key] for i in idx_s])
        axes[1].barh(np.arange(len(names_s)), vals, left=bottom, color=col, label=comp, height=0.7)
        bottom += vals
    axes[1].set_yticks(np.arange(len(names_s))); axes[1].set_yticklabels(names_s, fontsize=6)
    axes[1].invert_yaxis(); axes[1].set_xlabel("Lineage fraction"); axes[1].set_title("Virtual TF / morphogen perturbation screen")
    axes[1].legend(fontsize=6, frameon=False, loc="lower right", ncol=4); axes[1].spines[["top", "right"]].set_visible(False)
    # panel 3: calibration
    axes[2].scatter(yt_prob, pred_prob, s=9, alpha=0.55, color="#2563eb", edgecolors="none")
    axes[2].plot([0, 1], [0, 1], "k--", lw=0.8)
    axes[2].set(xlabel="Simulated neuron probability", ylabel="Twin-predicted probability", title=f"Held-out calibration (Brier {brier_v:.3f})")
    axes[2].spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(os.path.join(fig_dir, "nsc_dynamics.png")); plt.close(fig)

    hist = res["history"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6), dpi=140)
    axes[0].plot([0] + [h["gen"] for h in hist],
                 [twin.score(th0, g0, data["X_dev"], data["y_dev"])["score"]] + [h["best_dev_score"] for h in hist], color="#2563eb", lw=2)
    axes[0].set(xlabel="RSI generation", ylabel="Dev R² (logit neuron prob.)", title="Verifier-gated evolution (dev split only)")
    axes[0].spines[["top", "right"]].set_visible(False)
    axes[1].plot([0, 1], [res["baseline"]["r2"], res["evolved"]["r2"]], "o-", color="#0f766e", lw=2)
    axes[1].set_xticks([0, 1]); axes[1].set_xticklabels(["Sign-constrained linear", "Evolved twin"])
    axes[1].set(ylabel="Held-out R²", title="Held-out prediction of fate bias")
    axes[1].spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(os.path.join(fig_dir, "rsi_summary.png")); plt.close(fig)

    res_public = {k: v for k, v in res.items() if not k.startswith("_")}
    if _bm is not None:
        _bench_summary = _bench.summarise_for_web(_bm)
    payload = {
        "slug": "neural_stem_cell", "title": "Virtual Neural Stem Cell", "index": 8,
        "headline": "Transcription-factor pulls steer neural stem cell fate",
        "summary": "A four-module gene-regulatory network (progenitor Sox2/Hes1/Pax6, neuronal Neurog2/NeuroD1/Tbr1, astrocytic Sox9/Nfia/Gfap, oligodendroglial Olig2/Sox10) with self-activation, mutual cross-inhibition and morphogen inputs (Wnt, Shh, BMP4, Notch, FGF, TH, IL-6). 3,200 virtual perturbation scenarios drawn in morphogen × TF-dosage space predict lineage probability and fate-bias direction after single-node perturbations.",
        "mechanism": ["4 lineage modules with Hill-2 self-activation and winner-take-all cross-inhibition",
                      "Morphogen priming: Wnt/FGF→neuronal; Notch/BMP4/IL-6/TH→astrocytic; Shh→oligodendroglial",
                      "TF dosage multipliers implement knockdown / overexpression of each module's regulators",
                      "80 virtual cells per scenario capture single-cell-like heterogeneity around the NSC state"],
        "data": {"source": "Four-module GRN (nsc_model.py); 3,200 perturbation scenarios", "n_scenarios": len(results),
                 "committed_neuronal_fraction": float(np.mean([r["n_prob"] > 0.5 for r in results]))},
        "headline_metrics": {"baseline_r2": res["baseline"]["r2"], "evolved_r2": res["evolved"]["r2"],
                             "delta": res["gate"]["delta_mean"], "ci": [res["gate"]["ci_low"], res["gate"]["ci_high"]],
                             "tier": res["tier"], "n_genes": res["evolved"]["n_genes"], "n_scenarios": len(results),
                             "brier": brier_v, "ece": ece_v},
        "curves": {"trajectories": traj}, "screen": screen, "baseline_composition": base_line,
    }
    if _bm is not None:
        payload["headline_metrics"]["benchmark"] = _bench_summary
    save_json({**payload, "result": res_public}, os.path.join(out_dir, "web_payload.json"))
    save_json({"curves": payload["curves"], "history": hist, "screen": screen}, os.path.join(out_dir, "traces.json"))
    save_json({"baseline": res["baseline"], "evolved": res["evolved"], "gate": res["gate"], "tier": res["tier"],
               "probes": res["probes"], "active_interactions": res["architecture"]["active_interactions"],
               "brier": brier_v, "ece": ece_v, "screen": screen,
               "training": {"train": len(idx_tr), "dev": len(idx_dev), "test": len(idx_te)}},
              os.path.join(out_dir, "summary.json"))
    return res


if __name__ == "__main__":
    main(quick="--quick" in sys.argv)
