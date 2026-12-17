"""Verifier-gated Recursive Self-Improvement (RSI) engine.

Each virtual organ is a *structured twin* whose genome is (weights, architecture genes).
The engine runs a closed loop:

    propose mutations -> evaluate on dev split -> keep only if dev fitness improves
    -> archive elites -> repeat

The test split is never touched during the loop.  After evolution a statistical
gate compares the evolved twin against the literature-prior baseline using a
*paired bootstrap* over held-out scenarios.  Two falsification probes run on the
gate itself: a label-permutation probe (the evolved structure refit on permuted
training labels, gate re-run on the real held-out labels) and a leakage probe
(evolved twin refit on shuffled training labels).  A tier is assigned only if the
gate passes.

Upgraded (benchmark-regime) verifier, enabled by RSIConfig.group_cv=True:
  * distribution-block grouped folds on the calibration pool (core.benchmark.calibration_folds)
  * two synthetic corner folds drawn outside the library range (data["X_aug"], data["y_aug"])
    appended to every calibration fold's training rows
  * fitness = (1 - aug_fold_weight) * mean(block folds) + aug_fold_weight * mean(corner folds),
    then (1 - cvar_weight) * fitness + cvar_weight * CVaR_alpha(folds) - penalty * genes
When out_dir/results/benchmark_result.json exists, the frozen multi-regime benchmark
(core.benchmark) decides the shipped tier; the library-split rule is kept as library_tier.
"""
from __future__ import annotations

import copy
import os
import time
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from .metrics import auroc, brier, calibration_error, ensure_dir, logloss, r2_score, save_json
from .twin import StructuredTwin


@dataclass
class RSIConfig:
    generations: int = 28
    candidates_per_gen: int = 14
    sigma: float = 0.22
    sigma_decay: float = 0.985
    acceptance_tol: float = 1e-4
    complexity_penalty: float = 0.004
    archive_size: int = 8
    bootstrap_ensemble: int = 48
    bootstrap_gate: int = 2000
    permutation_probe: int = 200
    alpha: float = 0.05
    ridge: float = 1e-2
    seed: int = 20261215
    refit_prob: float = 0.22
    verbose: bool = True
    init_genome: Optional[tuple] = None
    # --- exploration / "open-minded" search knobs (added for >=100-generation runs) ---
    swap_prob: float = 0.06          # drop one active gene and add one inactive gene, then refit
    residual_scan_prob: float = 0.35 # residual-guided hypothesis proposal (OMP-style forward step; beam over elites)
    crossover_prob: float = 0.06     # recombine two elite gene sets, then refit
    reheat_every: int = 40           # restart the sigma schedule every N generations (0 = off)
    milestone_gain: float = 0.01     # verification-score gain that is recorded as a major improvement milestone
    cv_folds: int = 5                # >1: the verifier is k-fold CV on train+dev (structure-level selection);
                                     #     0/1: classic single dev-split fitness (kept for comparison)
    beam_width: int = 3              # structure beams explored in parallel (each with its own residual scan)
    verify_scan_every: int = 1       # every K generations run a verifier-guided sweep over ALL inactive genes
                                     #          (accept the single best CV-improving addition) and a pruning pass
    ridge_grid: tuple = (1e-3, 1e-2, 1e-1)   # ridge chosen per structure by inner CV (verifier-tuned regularisation)
    cv_repeats: int = 1              # repeated k-fold CV on the calibration pool (different fold seeds);
                                     #          averaged over repeats to stabilise structure selection
    conformal_level: float = 0.90    # split/cross-conformal interval level on calibration out-of-fold residuals
    sign_audit: bool = False         # release main-effect sign priors that the calibration-pool data contradicts
                                     # (decided by fold-wise sign agreement, never on the test split); see evolve()
    sign_audit_min_agree: float = 0.85   # a contradicted prior is released only if >= this fraction of CV folds agree on the opposite sign
    sign_audit_min_effect: float = 0.03  # ... and the standardised linear effect is at least this large (in target SDs per feature SD)
    sign_audit_exclude: tuple = ()        # axes kept out of the audit (already free or biophysically ambiguous)
    init_genes: Optional[list] = None     # resume from a previously evolved architecture (gene vector); theta is refitted on train
    dedupe_candidates: bool = True        # collapse candidate terms that are numerically identical on the calibration pool
    dedupe_corr: float = 0.9995
    # --- benchmark-regime verifier (see research/benchmark_protocols/README.md) ---
    group_cv: bool = False            # verifier folds = distribution blocks of the calibration pool (PC quantile blocks, 2 orientations)
                                      #   + synthetic corner folds (data["X_aug"], data["y_aug"]: public simulator, fixed seed, never in the benchmark)
    cvar_weight: float = 0.0          # weight of the worst-fold CVaR term in the verifier objective: (1-w)*mean + w*CVaR_alpha
    cvar_alpha: float = 0.2           # bottom fraction of folds averaged by the CVaR term
    aug_weight: float = 1.0           # sample weight of synthetic corner scenarios when fitting the twin
    aug_fold_weight: float = 0.25     # weight of the synthetic-corner folds in the verifier objective (group_cv)


def _bucket_metric(task, y, p):
    y = np.asarray(y, float)
    if task == "classification":
        return float(np.mean((np.asarray(p) > 0.5) == (y > 0.5)))
    return float(r2_score(y, p))


def paired_bootstrap_gate(loss_base, loss_evolved, n_boot=2000, alpha=0.05, seed=0):
    """Paired bootstrap on per-scenario losses. Positive delta = evolved better."""
    rng = np.random.default_rng(seed)
    lb = np.asarray(loss_base, float)
    le = np.asarray(loss_evolved, float)
    d = lb - le
    n = len(d)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot = d[idx].mean(axis=1)
    lo, hi = np.percentile(boot, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    # one-sided p: fraction of resamples with delta <= 0
    p_one = float(np.mean(boot <= 0))
    return {
        "delta_mean": float(d.mean()),
        "delta_median": float(np.median(d)),
        "ci_low": float(lo),
        "ci_high": float(hi),
        "p_one_sided": p_one,
        "frac_improved": float(np.mean(d > 0)),
        "significant": bool(lo > 0),
        "n": int(n),
    }


def _mutate(twin: StructuredTwin, theta, genes, rng, sigma, refit_prob, X, y, ridge, weights=None, allowed=None):
    """Propose one mutated genome. Returns (theta_new, genes_new, move_name)."""
    if allowed is None:
        allowed = np.ones(twin.q, dtype=bool)
    sub = rng.random()
    theta = theta.copy()
    genes = genes.copy()
    p = twin.p
    move = "weight_jitter"

    if sub < refit_prob:
        # structure proposal: optionally toggle one gene, swap a gene, then closed-form refit
        r_move = rng.random()
        inactive = np.where((genes < 0.5) & allowed)[0]
        active = np.where(genes > 0.5)[0]
        if r_move < 0.65 and twin.q > 0:
            if len(inactive) and len(active) and rng.random() < 0.25:
                # swap: drop one active gene and add one inactive gene
                genes[rng.choice(active)] = 0.0
                genes[rng.choice(inactive)] = 1.0
                move = "refit+swap_gene"
            elif len(inactive) and (len(active) == 0 or rng.random() < 0.62):
                j = rng.choice(inactive)
                genes[j] = 1.0
                move = "refit+add_gene"
            elif len(active):
                j = rng.choice(active)
                genes[j] = 0.0
                move = "refit+drop_gene"
        else:
            move = "refit_structure"
        try:
            th = twin.fit_closed_form(genes, X, y, ridge=ridge, weights=weights)
            # optionally blend toward current weights to stabilise
            if rng.random() < 0.35 and move == "refit_structure":
                th = 0.5 * th + 0.5 * theta
                th, genes = twin.project(th, genes)
            return th, genes, move
        except np.linalg.LinAlgError:
            return theta, genes, "refit_failed"

    r = rng.random()
    if r < 0.16 and twin.q > 0 and allowed.any():
        j = int(rng.choice(np.where(allowed)[0]))
        genes[j] = 1.0 - genes[j]
        if genes[j] > 0.5 and abs(theta[1 + p + j]) < 1e-6:
            theta[1 + p + j] = rng.normal(0, 0.25)
        move = "toggle_gene"
    elif r < 0.28:
        theta[0] += rng.normal(0, 0.15 * sigma / 0.22)
        move = "jitter_bias"
    elif r < 0.52:
        w = theta[1:1 + p]
        w += rng.normal(0, sigma, size=p)
        theta[1:1 + p] = w
        move = "jitter_main"
    elif r < 0.74:
        theta[0] += rng.normal(0, 0.3 * sigma)
        theta[1:1 + p] += rng.normal(0, sigma, size=p)
        move = "jitter_all"
    else:
        act = np.where(genes > 0.5)[0]
        if len(act):
            k = rng.choice(act)
            theta[1 + p + k] += rng.normal(0, 1.3 * sigma)
            if rng.random() < 0.15:
                genes[k] = 0.0
            move = "jitter_interaction"
        else:
            theta[1:1 + p] += rng.normal(0, sigma, size=p)
            move = "jitter_main"
    th_p, g_p = twin.project(theta, genes)
    return th_p, g_p, move


def library_split_probes(twin: StructuredTwin, theta0, genes0, genes, X_tr, y_tr, X_te, y_te, *, ridge=0.01,
                         n_perm=120, alpha=0.05, rng=None, weights=None):
    """Falsification probes for the library-split gate (shared by evolve() and scripts/reprobe_library.py).

    permutation: refit the evolved structure on permuted training labels (n_perm times) and run the
    paired-bootstrap gate against the prior (theta0) on the real held-out labels; the gate should
    fire at most ~alpha of the time.  Returns the fire rate (<= 0.10 required).
    leakage: refit the evolved structure on permuted training labels and compare its held-out
    score with the prior's; a structure that still beats the prior was leaking, not learning.
    """
    rng = rng if rng is not None else np.random.default_rng(0)
    task = twin.spec.task
    X_tr = np.asarray(X_tr, float); y_tr = np.asarray(y_tr, float)
    X_te = np.asarray(X_te, float); y_te = np.asarray(y_te, float)
    genes = np.asarray(genes, float); genes0 = np.asarray(genes0, float)
    n_te = len(y_te)
    p0 = np.asarray(twin.predict(theta0, genes0, X_te), float)
    fires = 0
    for _ in range(int(n_perm)):
        yp = rng.permutation(y_tr)
        try:
            th_p = twin.fit_closed_form(genes, X_tr, yp, ridge=ridge, weights=weights)
        except np.linalg.LinAlgError:
            continue
        pe = np.asarray(twin.predict(th_p, genes, X_te), float)
        if task == "classification":
            lpe = -(y_te * np.log(np.clip(pe, 1e-9, 1)) + (1 - y_te) * np.log(np.clip(1 - pe, 1e-9, 1)))
            lp0 = -(y_te * np.log(np.clip(p0, 1e-9, 1)) + (1 - y_te) * np.log(np.clip(1 - p0, 1e-9, 1)))
        else:
            lpe = (y_te - pe) ** 2; lp0 = (y_te - p0) ** 2
        idx = rng.integers(0, n_te, size=(300, n_te))
        d = (lp0 - lpe)[idx].mean(axis=1)
        if np.percentile(d, 100 * alpha / 2) > 0:
            fires += 1
    perm_rate = fires / max(1, int(n_perm))
    y_tr_perm = rng.permutation(y_tr)
    leak_theta = twin.fit_closed_form(genes, X_tr, y_tr_perm, ridge=ridge, weights=weights)
    leak_metrics = twin.score(leak_theta, genes, X_te, y_te)
    base_metrics = twin.score(theta0, genes0, X_te, y_te)
    leak_delta = float(leak_metrics["score"] - base_metrics["score"])
    leak_flag = bool(task == "regression" and leak_delta > 0.05) or bool(task == "classification" and leak_delta > 0.03)
    return {"permutation_pass_rate": float(perm_rate), "permutation_n": int(n_perm),
            "leakage_delta": float(leak_delta), "leakage_flag": bool(leak_flag)}

def evolve(twin: StructuredTwin, data: dict, cfg: RSIConfig, out_dir: Optional[str] = None):
    """Run the RSI loop. `data` must contain X_train,y_train,X_dev,y_dev,X_test,y_test."""
    rng = np.random.default_rng(cfg.seed)
    X_tr, y_tr = data["X_train"], data["y_train"]
    X_dev, y_dev = data["X_dev"], data["y_dev"]
    X_te, y_te = data["X_test"], data["y_test"]
    sw = data.get("sample_weight_train")

    P = twin.p
    Q = twin.q

    use_cv = bool(cfg.cv_folds and cfg.cv_folds > 1)
    _repeats = 1
    _folds = []
    _aug_folds = False
    _aug_idx = np.arange(0)
    _fit_X, _fit_y, _fit_sw = X_tr, y_tr, sw
    _X_cv, _y_cv, _sw_cv = X_tr, y_tr, sw
    if use_cv:
        # Verifier = k-fold cross-validation on calibration data (train + dev).  Weights are
        # always closed-form ridge/logistic refits inside each fold, so selection is at the
        # level of architecture genes and cannot exploit noise in a single 15 % dev split.
        X_cal = np.vstack([X_tr, X_dev]); y_cal = np.concatenate([y_tr, y_dev])
        sw_cal = np.concatenate([sw, sw]) if sw is not None else None
        _repeats = max(1, int(cfg.cv_repeats))
        _folds = []
        if cfg.group_cv:
            # ---- regime-aware verifier ----
            # (i) distribution-block folds: the calibration pool is cut into PC-quantile blocks in
            #     two orientations (each scenario is held out exactly twice, every fold is a coherent
            #     region of perturbation space); (ii) synthetic corner folds: scenarios drawn outside
            #     the library range from the public simulator (data["X_aug"], data["y_aug"], fixed
            #     seed, never part of the benchmark).  The corners are appended to EVERY calibration
            #     fold's training part as weighted rows, and the last two folds validate on held-out
            #     corners (training part = calibration pool + the other half of the corners).
            from .benchmark import calibration_folds, cvar
            _n_cal = len(X_cal)
            for fid in calibration_folds(X_cal, cfg.cv_folds):
                for f in range(cfg.cv_folds):
                    _folds.append((np.where(fid != f)[0], np.where(fid == f)[0]))
            X_aug = data.get("X_aug"); y_aug = data.get("y_aug")
            if X_aug is not None and y_aug is not None and len(X_aug) >= 10:
                X_aug = np.asarray(X_aug, float); y_aug = np.asarray(y_aug, float)
                n_a = len(X_aug); half = n_a // 2
                _X_cv = np.vstack([X_cal, X_aug]); _y_cv = np.concatenate([y_cal, y_aug])
                _sw_cv = np.concatenate([np.ones(_n_cal), np.full(n_a, float(cfg.aug_weight))])
                _aug_idx = np.arange(_n_cal, _n_cal + n_a)
                _aug_folds = True
                for h in range(2):
                    va = np.arange(h * half, half if h == 0 else n_a)
                    tr = np.concatenate([np.arange(_n_cal), np.arange(half, n_a) if h == 0 else np.arange(0, half)])
                    _folds.append((tr, va))
                # final twin: library training split + all synthetic corners
                _fit_X = np.vstack([X_tr, X_aug]); _fit_y = np.concatenate([y_tr, y_aug])
                _fit_sw = np.concatenate([np.ones(len(X_tr)), np.full(n_a, float(cfg.aug_weight))])
            else:
                _X_cv, _y_cv, _sw_cv = X_cal, y_cal, (sw_cal if sw_cal is not None else np.ones(len(y_cal)))
                _fit_X, _fit_y, _fit_sw = X_tr, y_tr, sw
        else:
            for _r in range(_repeats):
                _fold_id = np.arange(len(X_cal)) % cfg.cv_folds
                np.random.default_rng(cfg.seed + 17 + 101 * _r).shuffle(_fold_id)
                _folds += [(np.where(_fold_id != f)[0], np.where(_fold_id == f)[0]) for f in range(cfg.cv_folds)]
            _X_cv, _y_cv, _sw_cv = X_cal, y_cal, sw_cal
        _cv_cache = {}
        _fold_log = {}
        # (_aug_folds / _aug_idx were set above when group_cv is on and corner rows are supplied;
        #  resetting them here was an early bug that silently dropped the corners from the folds)
        if not cfg.group_cv:
            _aug_folds = False
            _aug_idx = np.arange(0)
        _ridge_log = {}

        # ---- candidate de-duplication: terms that are numerically identical on the calibration
        # pool (same formula under two names) are redundant genes; keep the first, mask the rest.
        _allowed = np.ones(Q, dtype=bool)
        _dups = []
        if cfg.dedupe_candidates and Q > 0:
            U_cal = twin.inter(X_cal)
            kept_cols, kept_idx = [], []
            for j in range(Q):
                col = U_cal[:, j]
                sdj = float(col.std())
                if sdj < 1e-12:
                    continue
                is_dup = False
                for kc in kept_cols:
                    if abs(float(np.dot(kc, col)) / (np.linalg.norm(kc) * np.linalg.norm(col))) >= cfg.dedupe_corr:
                        is_dup = True
                        break
                if is_dup:
                    _allowed[j] = False
                    _dups.append(twin.spec.inter_names[j])
                else:
                    kept_cols.append(col)
                    kept_idx.append(j)
        dedupe_info = {"n_named": int(Q), "n_unique": int(_allowed.sum()), "n_duplicates": len(_dups),
                       "duplicates": _dups, "corr_threshold": float(cfg.dedupe_corr)}

        def _objective(ss):
            ss = np.asarray(ss, float)
            if cfg.group_cv and _aug_folds:
                wa = min(float(cfg.aug_fold_weight), 0.35)
                main, aug = ss[:-2], ss[-2:]
                mean = (1.0 - wa) * float(np.mean(main)) + wa * float(np.mean(aug))
                if cfg.cvar_weight > 0 and len(ss) >= 3:
                    k = max(1, int(np.ceil(cfg.cvar_alpha * len(ss))))
                    cvv = float(np.sort(ss)[:k].mean())
                    return (1.0 - cfg.cvar_weight) * mean + cfg.cvar_weight * cvv
                return mean
            v = float(np.mean(ss))
            if cfg.cvar_weight > 0 and len(ss) >= 3:
                v = (1.0 - cfg.cvar_weight) * v + cfg.cvar_weight * cvar(ss, cfg.cvar_alpha)
            return v

        def _fit_fold(genes, alpha, tr_i, va_i):
            if cfg.group_cv and _aug_folds and va_i[0] < _n_cal:
                # calibration fold: training part = fold's calibration rows + ALL synthetic corners
                Xf = np.vstack([_X_cv[tr_i], _X_cv[_aug_idx]])
                yf = np.concatenate([_y_cv[tr_i], _y_cv[_aug_idx]])
                wf = np.concatenate([_sw_cv[tr_i], _sw_cv[_aug_idx]])
                return twin.fit_closed_form(genes, Xf, yf, ridge=alpha, weights=wf)
            return twin.fit_closed_form(genes, _X_cv[tr_i], _y_cv[tr_i], ridge=alpha,
                                        weights=(_sw_cv[tr_i] if _sw_cv is not None else None))

        # Fast path for the regression verifier: for every fitness evaluation the design
        # matrices of all folds are identical up to which interaction columns are active.
        # Precompute each fold's weighted normal-equation blocks once (main + all interaction
        # columns), then every candidate genome only solves a small (1 + p + n_active)^2 system
        # per fold and ridge.  This is algebraically the same ridge fit that
        # StructuredTwin.fit_closed_form performs inside _fit_fold (same normalisation, same
        # weights, same projection/clipping), just without rebuilding the features per fold.
        fast = None
        if twin.spec.task == "regression" and cfg.group_cv and _aug_folds and len(_folds) <= 128:
            try:
                p_, q_ = twin.p, twin.q
                Bfi = twin.inter(_fit_X)
                G_ = twin.spec.weight_bound
                sgn_ = np.sign(np.asarray(twin.spec.base_sign, float))
                fold_pre = []
                for tr_i, va_i in _folds:
                    if va_i[0] < _n_cal:
                        # calibration fold: training part = fold's calibration rows + ALL synthetic corners
                        Xf = np.vstack([_X_cv[tr_i], _X_cv[_aug_idx]])
                        yf = np.concatenate([_y_cv[tr_i], _y_cv[_aug_idx]])
                        wf = np.concatenate([_sw_cv[tr_i], _sw_cv[_aug_idx]])
                    else:
                        Xf = _X_cv[tr_i]; yf = _y_cv[tr_i]
                        wf = _sw_cv[tr_i] if _sw_cv is not None else None
                    Phi = np.hstack([np.ones((len(Xf), 1)), twin.base(Xf), twin.inter(Xf)])
                    if wf is not None:
                        sw_ = np.sqrt(np.asarray(wf, float))[:, None]
                        Phi_w, y_w = Phi * sw_, yf * sw_[:, 0]
                    else:
                        Phi_w, y_w = Phi, yf
                    A_all = Phi_w.T @ Phi_w
                    b_all = Phi_w.T @ y_w
                    Xv = _X_cv[va_i]; yv = _y_cv[va_i]
                    Pv = np.hstack([np.ones((len(Xv), 1)), twin.base(Xv), twin.inter(Xv)])
                    sst = float(np.sum((yv - np.mean(yv)) ** 2))
                    fold_pre.append((A_all, b_all, Pv, yv, sst))
                fast = {"p": p_, "q": q_, "n_beta": 1 + p_, "G": G_, "sgn": sgn_, "folds": fold_pre}
            except Exception:
                fast = None

        def _cv_fast(genes):
            p_, q_, nb, G_, sgn_ = fast["p"], fast["q"], fast["n_beta"], fast["G"], fast["sgn"]
            act = np.where(np.asarray(genes) > 0.5)[0]
            idx = np.concatenate([np.arange(nb), nb + act]) if len(act) else np.arange(nb)
            k = len(idx)
            reg0 = np.full(k, 1e-6); reg0[1:] = 0.0
            best_v, best_r, best_ss = -1e9, cfg.ridge, None
            for alpha in cfg.ridge_grid:
                reg = reg0 + alpha
                ss = []
                for A_all, b_all, Pv, yv, sst in fast["folds"]:
                    try:
                        coef = np.linalg.solve(A_all[np.ix_(idx, idx)] + np.diag(reg), b_all[idx])
                    except np.linalg.LinAlgError:
                        ss.append(-1.0); continue
                    # project(): clip bias/main to +-G, enforce main signs, clip interactions
                    c = coef.copy()
                    c[0] = np.clip(c[0], -G_, G_)
                    w = np.clip(c[1:nb], -G_, G_)
                    w = np.where(sgn_ != 0, sgn_ * np.maximum(0.0, sgn_ * w), w)
                    c[1:nb] = w
                    if k > nb:
                        c[nb:] = np.clip(c[nb:], -G_, G_)
                    yhat = Pv[:, idx] @ c
                    if sst < 1e-12:
                        ss.append(1.0 if float(np.sum((yv - yhat) ** 2)) < 1e-12 else 0.0)
                    else:
                        ss.append(1.0 - float(np.sum((yv - yhat) ** 2)) / sst)
                v = _objective(ss)
                if v > best_v:
                    best_v, best_r, best_ss = v, alpha, list(ss)
            return best_v, best_r, best_ss

        def cv_score(genes, return_ridge=False):
            key = tuple(np.where(np.asarray(genes) > 0.5)[0].tolist())
            if key in _cv_cache:
                return (_cv_cache[key], _ridge_log[key]) if return_ridge else _cv_cache[key]
            if fast is not None:
                best_v, best_r, best_ss = _cv_fast(genes)
            else:
                best_v, best_r = -1e9, cfg.ridge
                best_ss = None
                for alpha in cfg.ridge_grid:
                    ss = []
                    for tr_i, va_i in _folds:
                        try:
                            th_f = _fit_fold(genes, alpha, tr_i, va_i)
                        except np.linalg.LinAlgError:
                            ss.append(-1.0); continue
                        ss.append(twin.score(th_f, genes, _X_cv[va_i], _y_cv[va_i])["score"])
                    v = _objective(ss)
                    if v > best_v:
                        best_v, best_r, best_ss = v, alpha, list(ss)
            _cv_cache[key] = best_v; _ridge_log[key] = best_r; _fold_log[key] = best_ss
            return (best_v, best_r) if return_ridge else best_v

        def ridge_for(genes):
            cv_score(genes)
            return _ridge_log[tuple(np.where(np.asarray(genes) > 0.5)[0].tolist())]

        def fitness(theta, genes, X=None, y=None):
            return cv_score(genes) - cfg.complexity_penalty * twin.complexity(genes)

        def verify_score(theta, genes):
            return cv_score(genes)
    else:
        def fitness(theta, genes, X, y):
            s = twin.score(theta, genes, X, y)["score"]
            return s - cfg.complexity_penalty * twin.complexity(genes)

        def verify_score(theta, genes):
            return twin.score(theta, genes, X_dev, y_dev)["score"]

        def ridge_for(genes):
            return cfg.ridge

    # ---------------------------------------------------------------- prior sign audit
    # A sign prior is a qualitative statement from the literature.  When the simulator
    # (the ground truth of this atlas) behaves differently on an axis, keeping the prior
    # would make the baseline and every twin wrong in a known direction.  On the calibration
    # pool only, fit the sign-constrained linear prior inside each CV training fold and
    # check whether the unconstrained ridge fit of every main effect has the opposite sign
    # in >= sign_audit_min_agree of the folds.  Such priors are released (sign -> 0) and the
    # baseline is refitted as a free linear model on the released axes.
    sign_audit = {"enabled": bool(cfg.sign_audit), "released": [], "kept": 0, "test_used": False}
    if cfg.sign_audit and use_cv and twin.p > 0:
        orig_base_sign_vals = tuple(float(v) for v in np.asarray(twin.spec.base_sign, float).tolist())
        sgn = np.sign(np.asarray(twin.spec.base_sign, float))
        votes = np.zeros(twin.p)
        eff = np.zeros(twin.p)
        for tr_i, va_i in (_folds[:2 * cfg.cv_folds] if cfg.group_cv else _folds):
            Bf = twin.base(X_cal[tr_i])
            A = np.hstack([np.ones((len(Bf), 1)), Bf])
            reg = np.full(A.shape[1], 1e-2); reg[0] = 1e-6
            wf = np.linalg.solve(A.T @ A + np.diag(reg), A.T @ y_cal[tr_i])[1:]
            votes += ((np.sign(wf) != sgn) & (sgn != 0)).astype(float)
            # standardised effect of the axis on the target (per 1 SD of the feature, in target SDs)
            _sd_y = max(float(np.std(y_cal[tr_i])), 1e-9)
            for j in range(twin.p):
                eff[j] += wf[j] * Bf[:, j].std() / _sd_y
        agree = votes / max(1, len(_folds[:2 * cfg.cv_folds]) if cfg.group_cv else len(_folds))
        eff = eff / max(1, len(_folds[:2 * cfg.cv_folds]) if cfg.group_cv else len(_folds))
        base_sign = np.asarray(twin.spec.base_sign, float).copy()
        released = []
        for j in range(twin.p):
            _ax = twin.spec.raw_feature_names[j] if j < len(twin.spec.raw_feature_names) else twin.spec.base_names[j]
            if sgn[j] != 0 and agree[j] >= cfg.sign_audit_min_agree and abs(eff[j]) >= cfg.sign_audit_min_effect and _ax not in cfg.sign_audit_exclude:
                base_sign[j] = 0.0
                released.append({"axis": twin.spec.raw_feature_names[j] if j < len(twin.spec.raw_feature_names) else twin.spec.base_names[j],
                                 "prior_sign": int(sgn[j]), "fold_agreement_opposite": float(agree[j]),
                                 "standardised_effect": float(eff[j]),
                                 "learned_sign": int(np.sign(eff[j]))})
        if released:
            twin.spec.base_sign = base_sign
            if twin.spec.prior_w is not None:
                pw = np.asarray(twin.spec.prior_w, float).copy()
                for j in range(twin.p):
                    if base_sign[j] == 0.0 and sgn[j] != 0:
                        pw[j] = 0.0
                twin.spec.prior_w = pw
            # prior direction changes: refit the initial genome and invalidate the CV cache
            _cv_cache.clear(); _ridge_log.clear()
            if cfg.init_genome is not None:
                genes_i = cfg.init_genome[1]
                try:
                    cfg.init_genome = (twin.fit_closed_form(genes_i, _fit_X, _fit_y, ridge=cfg.ridge, weights=_fit_sw), genes_i)
                except np.linalg.LinAlgError:
                    pass
        if not released:
            # no prior contradicted by the data: restore the spec as it was handed in
            twin.spec.base_sign = np.where(sgn != 0, sgn, np.asarray(orig_base_sign_vals, float))
        sign_audit = {"enabled": True, "released": released, "kept": int(twin.p - len(released) - int(np.sum(sgn == 0))),
                      "n_axes": int(twin.p), "min_fold_agreement": float(cfg.sign_audit_min_agree),
                      "method": "fold-wise ridge sign vote on the calibration pool; test split never used"}
    else:
        sign_audit = {"enabled": False, "released": [], "kept": 0, "test_used": False}

    if cfg.init_genome is not None:
        theta0, genes0 = cfg.init_genome[0].copy(), cfg.init_genome[1].copy()
    else:
        theta0, genes0 = twin.init_genome(rng)
    fit0 = fitness(theta0, genes0, X_dev, y_dev)
    gen_log = []
    archive = [{"theta": theta0.copy(), "genes": genes0.copy(), "fitness": fit0, "origin": "prior"}]
    # resume: continue from the previously evolved architecture (initialised from the best-screened
    # entry of the search history when the hypothesis space has grown since then).  Its weights
    # are refitted on train; only the verifier decides whether it is better than the prior.
    resumed = False
    genes_resumed = None
    if cfg.init_genes is not None and use_cv and Q > 0:
        g_res = np.zeros(Q)
        prev = np.asarray(cfg.init_genes, float)
        m_len = min(len(prev), Q)
        g_res[:m_len] = prev[:m_len]
        g_res = np.where(_allowed, g_res, 0.0)
        cap = twin.spec.max_active_genes
        if g_res.sum() > 0.5 and cap is not None and g_res.sum() > cap:
            # over the cap (the kept architecture grew beyond it in the previous pass): trim to the cap
            # by the magnitude of the REFITTED interaction weights of the resumed architecture itself,
            # not by the weights of cfg.init_genome (which belong to the linear prior and are zero on
            # every interaction gene).
            try:
                th_tmp = twin.fit_closed_form(g_res, _fit_X, _fit_y, ridge=ridge_for(g_res), weights=_fit_sw)
                w_prev = np.asarray(th_tmp[1 + twin.p:], float)
            except np.linalg.LinAlgError:
                w_prev = g_res
            keep = np.argsort(-np.abs(np.where(g_res > 0.5, w_prev[:Q], 0.0)))[:int(cap)]
            g_new = np.zeros(Q); g_new[keep] = 1.0
            g_res = g_new
        if g_res.sum() > 0.5:
            try:
                th_res = twin.fit_closed_form(g_res, _fit_X, _fit_y, ridge=ridge_for(g_res), weights=_fit_sw)
                f_res = fitness(th_res, g_res, X_dev, y_dev)
                if f_res > fit0:
                    archive = [{"theta": th_res.copy(), "genes": g_res.copy(), "fitness": f_res,
                                "origin": "resume: architecture from the previous pass, refitted"}]
                    fit0 = f_res
                    resumed = True
                    genes_resumed = g_res.copy()
            except np.linalg.LinAlgError:
                pass
    best = archive[0]
    history_best = [fit0]

    def register(th, ge, move, gen, parent_fit=None):
        """Evaluate a proposal on dev; if it improves the global best, add it to the archive."""
        nonlocal best
        if not np.all(_allowed | (ge < 0.5)):
            ge = np.where(_allowed, ge, 0.0).astype(float)
            try:
                th = twin.fit_closed_form(ge, _fit_X, _fit_y, ridge=ridge_for(ge), weights=_fit_sw)
            except np.linalg.LinAlgError:
                return False
        f = fitness(th, ge, X_dev, y_dev)
        if f > best["fitness"] + cfg.acceptance_tol:
            try:
                th = twin.fit_closed_form(ge, _fit_X, _fit_y, ridge=ridge_for(ge), weights=_fit_sw)
            except Exception:
                pass
            cand = {"theta": th, "genes": ge, "fitness": f, "origin": f"gen{gen}:{move}",
                    "gen": gen, "parent_fitness": (best["fitness"] if parent_fit is None else parent_fit)}
            archive.append(cand)
            archive[:] = _prune_archive(archive, cfg.archive_size)
            if f > best["fitness"]:
                best = cand
            return True
        return False

    def residual_scan(gen):
        """Residual-guided hypothesis (beam): for each of the top-elite genome structures, score
        every inactive candidate term by its correlation with that structure's training residual,
        switch on the strongest terms one at a time and refit; any structure that improves the
        verifier is registered."""
        U = twin.inter(_fit_X)                                   # normalised candidate terms (n, q)
        elites = sorted(archive, key=lambda a: -a["fitness"])[:max(1, cfg.beam_width)]
        hit = False
        n_try = 0
        for parent in elites:
            t = np.zeros(twin.n_theta); t[:] = parent["theta"]
            g = parent["genes"].copy()
            r = _fit_y - twin.predict(t, g, _fit_X)              # training residual
            r = r - r.mean()
            denom = np.linalg.norm(U, axis=0) * (np.linalg.norm(r) + 1e-12)
            corr = np.abs(U.T @ r) / np.maximum(denom, 1e-12)
            corr[g > 0.5] = -1.0
            corr[~_allowed] = -1.0
            order = np.argsort(-corr)[:2]
            for j in order:
                if corr[j] <= 0 or n_try >= 5:
                    break
                n_try += 1
                g2 = g.copy(); g2[j] = 1.0
                try:
                    t2 = twin.fit_closed_form(g2, _fit_X, _fit_y, ridge=ridge_for(g2), weights=_fit_sw)
                except np.linalg.LinAlgError:
                    continue
                if register(t2, g2, f"residual_scan:{twin.spec.inter_names[j]}", gen, parent_fit=parent["fitness"]):
                    hit = True
        return hit

    def verifier_scan(gen):
        """Verifier-guided hypothesis sweep (best-first forward step + pruning pass).
        Unlike the residual scan (which ranks by one training-residual correlation), this
        evaluates every inactive candidate gene with the verifier itself (k-fold CV on
        calibration data) added to the current best structure, and accepts the single best
        improving addition. Then tries dropping each active gene; any removal that does not
        hurt the verifier is accepted as a simplification."""
        if not use_cv:
            return False
        hit = False
        g = best["genes"].copy()
        base_f = best["fitness"]
        inactive = np.where((g < 0.5) & _allowed)[0]
        best_j, best_f = -1, base_f
        for j in inactive:
            g2 = g.copy(); g2[j] = 1.0
            if twin.spec.max_active_genes is not None and int(g2.sum()) > twin.spec.max_active_genes:
                continue
            f = fitness(None, g2, X_dev, y_dev)
            if f > best_f + cfg.acceptance_tol:
                best_f, best_j = f, int(j)
        if best_j >= 0:
            g2 = g.copy(); g2[best_j] = 1.0
            try:
                t2 = twin.fit_closed_form(g2, _fit_X, _fit_y, ridge=ridge_for(g2), weights=_fit_sw)
            except np.linalg.LinAlgError:
                t2 = None
            if t2 is not None and register(t2, g2, f"verifier_sweep:{twin.spec.inter_names[best_j]}", gen, parent_fit=base_f):
                hit = True
        # pruning pass: simplify if the verifier does not get worse
        g = best["genes"].copy()
        for j in np.where(g > 0.5)[0]:
            g2 = g.copy(); g2[j] = 0.0
            f = fitness(None, g2, X_dev, y_dev)
            if f > best["fitness"] + cfg.acceptance_tol:
                try:
                    t2 = twin.fit_closed_form(g2, _fit_X, _fit_y, ridge=ridge_for(g2), weights=_fit_sw)
                except np.linalg.LinAlgError:
                    continue
                if register(t2, g2, f"prune:{twin.spec.inter_names[j]}", gen):
                    hit = True
                    g = best["genes"].copy()
        return hit

    def crossover(gen):
        """Recombine the gene sets of two elite archive members and refit."""
        if len(archive) < 2:
            return False
        ranked = sorted(archive, key=lambda a: -a["fitness"])[:min(6, len(archive))]
        ia, ib = rng.choice(len(ranked), size=2, replace=False)
        ga, gb = ranked[ia]["genes"], ranked[ib]["genes"]
        g = np.where(np.abs(ga - gb) < 1e-9, ga, (rng.random(twin.q) < 0.5).astype(float))
        try:
            t = twin.fit_closed_form(g, _fit_X, _fit_y, ridge=ridge_for(g), weights=_fit_sw)
        except np.linalg.LinAlgError:
            return False
        return register(t, g, "crossover", gen)

    milestones = [{"gen": 0, "gen_label": "prior", "dev_score": float(verify_score(theta0, genes0)),
                   "delta": 0.0, "n_genes": int(twin.complexity(genes0)),
                   "active_interactions": [], "origin": "sign-constrained linear prior", "candidates_tried": 0}]
    resume_block = None
    if resumed:
        resume_block = {"dev_score": float(verify_score(best["theta"], best["genes"])),
                        "delta": float(verify_score(best["theta"], best["genes"]) - milestones[0]["dev_score"]),
                        "n_genes": int(twin.complexity(best["genes"])),
                        "active_interactions": [twin.spec.inter_names[j] for j in np.where(best["genes"] > 0.5)[0]],
                        "origin": str(best["origin"])}
    tried_total = 0

    t0 = time.time()
    for gen in range(1, cfg.generations + 1):
        if cfg.reheat_every and cfg.reheat_every > 0:
            sigma = cfg.sigma * (cfg.sigma_decay ** (gen % cfg.reheat_every))
        else:
            sigma = cfg.sigma * (cfg.sigma_decay ** gen)
        parent_pool = sorted(archive, key=lambda a: -a["fitness"])[:4]
        accepted = 0
        tried = 0
        if cfg.verify_scan_every and cfg.verify_scan_every > 0 and (gen % cfg.verify_scan_every == 0 or gen == 1):
            if verifier_scan(gen):
                accepted += 1
        for ci in range(cfg.candidates_per_gen):
            tried += 1
            # --- open-minded exploration moves interleaved with local mutations ---
            if ci == 0 and rng.random() < cfg.residual_scan_prob:
                if residual_scan(gen):
                    accepted += 1
                continue
            if ci == 1 and rng.random() < cfg.crossover_prob:
                if crossover(gen):
                    accepted += 1
                continue
            parent = parent_pool[int(rng.integers(0, len(parent_pool)))]
            th, ge, move = _mutate(twin, parent["theta"], parent["genes"], rng, sigma,
                                   (1.0 if use_cv else cfg.refit_prob), _fit_X, _fit_y, cfg.ridge, _fit_sw, allowed=_allowed)
            f = fitness(th, ge, X_dev, y_dev)
            if f > parent["fitness"] + cfg.acceptance_tol and f > best["fitness"] + 1e-9:
                accepted += 1
                cand = {"theta": th, "genes": ge, "fitness": f, "origin": f"gen{gen}:{move}",
                        "gen": gen, "parent_fitness": parent["fitness"]}
                archive.append(cand)
                # deduplicate on (genes, rounded theta)
                archive = _prune_archive(archive, cfg.archive_size)
                if f > best["fitness"]:
                    best = cand
        tried_total += tried
        # occasional pure refit of the best structure (exploitation)
        try:
            th_ref = twin.fit_closed_form(best["genes"], _fit_X, _fit_y, ridge=cfg.ridge, weights=_fit_sw)
            f_ref = fitness(th_ref, best["genes"], X_dev, y_dev)
            if f_ref > best["fitness"] + cfg.acceptance_tol:
                cand = {"theta": th_ref, "genes": best["genes"].copy(), "fitness": f_ref,
                        "origin": f"gen{gen}:closed_form_refit", "gen": gen}
                archive.append(cand)
                archive = _prune_archive(archive, cfg.archive_size)
                best = cand
        except np.linalg.LinAlgError:
            pass
        history_best.append(best["fitness"])
        gen_log.append({
            "gen": gen, "best_dev_fitness": float(best["fitness"]),
            "best_dev_score": float(verify_score(best["theta"], best["genes"])),
            "best_dev_split_score": float(twin.score(best["theta"], best["genes"], X_dev, y_dev)["score"]),
            "n_genes": twin.complexity(best["genes"]), "accepted": accepted, "tried": tried,
            "sigma": float(sigma),
            "origin": str(best["origin"]),
            "active_interactions": [twin.spec.inter_names[j] for j in np.where(best["genes"] > 0.5)[0]],
        })
        cur_dev = gen_log[-1]["best_dev_score"]
        if cur_dev - milestones[-1]["dev_score"] >= cfg.milestone_gain:
            milestones.append({
                "gen": gen, "gen_label": f"gen {gen}", "dev_score": float(cur_dev),
                "delta": float(cur_dev - milestones[-1]["dev_score"]),
                "n_genes": int(gen_log[-1]["n_genes"]),
                "active_interactions": list(gen_log[-1]["active_interactions"]),
                "origin": str(best["origin"]), "candidates_tried": int(tried_total),
            })
            if cfg.verbose:
                print(f"  ★ MILESTONE gen {gen:03d}  dev R2={cur_dev:.4f} (+{cur_dev - milestones[-2]['dev_score']:.4f})  "
                      f"genes={gen_log[-1]['n_genes']}  origin={best['origin']}  active={gen_log[-1]['active_interactions']}")
        if cfg.verbose and (gen % 10 == 0 or gen == 1 or gen == cfg.generations):
            print(f"  gen {gen:03d}  dev_fit={best['fitness']:.4f}  genes={twin.complexity(best['genes'])}  "
                  f"accepted={accepted}/{tried}  origin={best['origin']}")

    # ------------------------------------------------------------------ ensemble
    th_boot = []
    n_fit = len(_fit_X)
    _ridge_best = ridge_for(best["genes"]) if use_cv else cfg.ridge
    for b in range(cfg.bootstrap_ensemble):
        idx = rng.integers(0, n_fit, size=n_fit)
        Xb = _fit_X[idx]
        yb = _fit_y[idx]
        wb = _fit_sw[idx] if _fit_sw is not None else None
        try:
            th = twin.fit_closed_form(best["genes"], Xb, yb, ridge=_ridge_best, weights=wb)
        except np.linalg.LinAlgError:
            continue
        # normalisation stays fixed to calibration set; refit uses same design
        th_boot.append(th)
    th_boot = np.asarray(th_boot)
    if len(th_boot) < 8:
        # fall back: jittered copies of best
        th_boot = np.stack([twin.project(best["theta"] + rng.normal(0, 0.03, twin.n_theta), best["genes"])[0]
                            for _ in range(16)])

    # --------------------------------------------------------- baseline ensemble
    th0_boot = []
    n_tr = len(X_tr)
    for b in range(cfg.bootstrap_ensemble):
        idx = rng.integers(0, n_tr, size=n_tr)
        Xb, yb = X_tr[idx], y_tr[idx]
        wb = sw[idx] if sw is not None else None
        try:
            th = twin.fit_closed_form(genes0, Xb, yb, ridge=cfg.ridge, weights=wb)
        except np.linalg.LinAlgError:
            continue
        th0_boot.append(th)
    if len(th0_boot) < 8:
        th0_boot = [twin.project(np.asarray(theta0, float), genes0)[0]] * 16
    th0_boot = np.asarray(th0_boot)

    # ------------------------------------------------------------ held-out test
    task = twin.spec.task
    if use_cv:
        try:
            best = dict(best); best["theta"] = twin.fit_closed_form(best["genes"], _fit_X, _fit_y, ridge=_ridge_best, weights=_fit_sw)
        except np.linalg.LinAlgError:
            pass
    base_metrics = twin.score(theta0, genes0, X_te, y_te)
    evo_metrics = twin.score(best["theta"], best["genes"], X_te, y_te)
    mean_b, sd_b = twin.predict_interval(th_boot, best["genes"], X_te)
    mean_0, sd_0 = twin.predict_interval(th0_boot, genes0, X_te)

    lb = twin.item_loss(theta0, genes0, X_te, y_te)
    le = twin.item_loss(best["theta"], best["genes"], X_te, y_te)
    gate = paired_bootstrap_gate(lb, le, n_boot=cfg.bootstrap_gate, alpha=cfg.alpha, seed=cfg.seed + 1)

    # ---------------------------------------------------------- falsification probes
    # 1) label-permutation probe (permuted-refit form): refit the evolved structure on *permuted
    #    training labels* and run the same paired-bootstrap gate on the real held-out labels.
    #    Under the null (the structure carries no information beyond the prior) that gate should
    #    fire at most ~alpha of the time.  Shuffling the test labels while keeping the fitted
    #    weights would instead fire whenever the twin is merely closer to the target mean than
    #    the prior, which is not a test of leakage (it fired on the best organs).
    # 2) leakage probe: refit the evolved structure on shuffled training labels; if it still beats
    #    the prior on real test labels the "improvement" was structural leakage, not learning.
    probes = library_split_probes(twin, theta0, genes0, best["genes"], X_tr, y_tr, X_te, y_te,
                                  ridge=cfg.ridge, n_perm=cfg.permutation_probe, alpha=cfg.alpha,
                                  rng=rng, weights=sw)
    perm_rate = probes["permutation_pass_rate"]; leak_flag = probes["leakage_flag"]

    # ------------------------------------------------------------- tier assignment
    improved = bool(gate["significant"] and (evo_metrics["score"] - base_metrics["score"]) > 0.01)
    probes_ok = (perm_rate <= 0.10) and (not leak_flag)
    if improved and probes_ok and task == "regression" and evo_metrics["score"] >= 0.60:
        library_tier = "A"
    elif improved and probes_ok and task == "classification" and evo_metrics.get("auroc", 0) >= 0.80:
        library_tier = "A"
    elif improved and probes_ok:
        library_tier = "B"
    elif gate["delta_mean"] > 0 and probes_ok:
        library_tier = "C"
    else:
        library_tier = "D"

    # ---- final tier: the frozen multi-regime benchmark decides when it is available; otherwise
    # (quick runs) the library-split rule above is used.
    _bm_path = os.path.join(out_dir, "benchmark_result.json") if out_dir else None
    tier = library_tier
    if _bm_path and os.path.exists(_bm_path):
        try:
            import json as _json
            _bmt = _json.load(open(_bm_path)).get("tier")
            if _bmt:
                tier = _bmt
        except Exception:
            pass

    # slice diagnostics (OOD / hard regimes) if groups provided
    slices = {}
    if data.get("test_groups") is not None:
        g = np.asarray(data["test_groups"])
        for gname in np.unique(g):
            m = g == gname
            if m.sum() < 3:
                continue
            if task == "classification":
                a_b = auroc(y_te[m], mean_0[m]) if len(np.unique(y_te[m])) > 1 else float("nan")
                a_e = auroc(y_te[m], mean_b[m]) if len(np.unique(y_te[m])) > 1 else float("nan")
                slices[str(gname)] = {"n": int(m.sum()), "baseline_auroc": float(a_b), "evolved_auroc": float(a_e)}
            else:
                slices[str(gname)] = {"n": int(m.sum()),
                                      "baseline_r2": float(r2_score(y_te[m], mean_0[m])),
                                      "evolved_r2": float(r2_score(y_te[m], mean_b[m]))}

    # ---- cross-conformal intervals: out-of-fold residuals on the calibration
    # pool give a distribution-free |residual| quantile q; the held-out test coverage is
    # then measured honestly (no test data used to compute q).
    conformal = {}
    if task == "regression":
        try:
            n_cal = len(y_cal)
            if cfg.group_cv:
                # block-grouped out-of-fold residuals: each calibration scenario is held out once per
                # orientation (twice in total).  The folds are fitted with the SAME recipe as the
                # verifier's calibration folds (block complement + all synthetic corners when corner
                # rows are present), so the residuals describe the model that is actually shipped.
                # The conformal quantile is taken over the pooled |residual| of every held-out
                # evaluation (2 * n_cal values), NOT over residuals averaged between the two
                # orientations (averaging before the absolute value cancels noise between the two
                # fits and narrows the interval: it under-covered).
                abs_pool = []
                for tr_i, va_i in _folds[:2 * cfg.cv_folds]:
                    idx_c = va_i[va_i < n_cal]
                    if len(idx_c) == 0:
                        continue
                    th_f = _fit_fold(best["genes"], ridge_for(best["genes"]), tr_i, va_i)
                    abs_pool.append(np.abs(np.asarray(twin.predict(th_f, best["genes"], X_cal[idx_c])) - y_cal[idx_c]))
                a = np.concatenate(abs_pool) if abs_pool else np.abs(y_cal - mean_b[:n_cal])
                n_r = len(a)
                k_q = int(np.ceil((n_r + 1) * cfg.conformal_level)) / n_r
                q_hat = float(np.quantile(a, min(1.0, k_q), method="higher"))
                cov_test = float(np.mean(np.abs(y_te - mean_b) <= q_hat))
                cov_cal = float(np.mean(a <= q_hat))
                conformal = {"level": float(cfg.conformal_level), "q_hat": q_hat,
                             "coverage_calibration_oof": cov_cal, "coverage_test": cov_test,
                             "mean_width": float(2.0 * q_hat), "method": "cross-conformal (block-grouped out-of-fold residuals, pooled)"}
            else:
                res_oof = np.empty(len(y_cal))
                for tr_i, va_i in _folds:
                    th_f = twin.fit_closed_form(best["genes"], X_cal[tr_i], y_cal[tr_i],
                                                ridge=ridge_for(best["genes"]),
                                                weights=(sw_cal[tr_i] if sw_cal is not None else None))
                    res_oof[va_i] = np.asarray(twin.predict(th_f, best["genes"], X_cal[va_i])) - y_cal[va_i]
                # average residuals over repeats (each point appears _repeats times)
                res_avg = res_oof.reshape(_repeats, n_cal).mean(axis=0) if len(res_oof) == _repeats * n_cal else res_oof[:n_cal]
                a = np.abs(res_avg)
                n_r = len(a)
                k_q = int(np.ceil((n_r + 1) * cfg.conformal_level)) / n_r
                q_hat = float(np.quantile(a, min(1.0, k_q), method="higher"))
                cov_test = float(np.mean(np.abs(y_te - mean_b) <= q_hat))
                cov_cal = float(np.mean(a <= q_hat))
                conformal = {"level": float(cfg.conformal_level), "q_hat": q_hat,
                             "coverage_calibration_oof": cov_cal, "coverage_test": cov_test,
                             "mean_width": float(2.0 * q_hat), "method": "cross-conformal (repeated out-of-fold residuals)"}
        except Exception as e:  # noqa
            conformal = {"error": str(e)}

    # calibration diagnostics on test
    cal = {}
    if task == "classification":
        cal = {"brier_base": brier(y_te, mean_0), "brier_evolved": brier(y_te, mean_b),
               "ll_base": logloss(y_te, mean_0), "ll_evolved": logloss(y_te, mean_b),
               "ece_base": calibration_error(y_te, mean_0), "ece_evolved": calibration_error(y_te, mean_b),
               "mean_uncertainty": float(sd_b.mean())}
    else:
        cal = {"mean_uncertainty": float(sd_b.mean()), "coverage90": float(np.mean(np.abs(y_te - mean_b) <= 1.645 * np.maximum(sd_b, 1e-6)))}

    result = {
        "slug": twin.spec.slug, "title": twin.spec.title, "task": task,
        "config": {k: v for k, v in cfg.__dict__.items() if k not in ("init_genome", "init_genes")},
        "baseline": {**base_metrics, "n_calibration": int(len(X_tr)), "n_dev": int(len(X_dev)), "n_test": int(len(X_te))},
        "baseline_dev": ({"score": float(verify_score(theta0, genes0)), "r2": float(verify_score(theta0, genes0))}
                         if use_cv else twin.score(theta0, genes0, X_dev, y_dev)),
        "verifier": {"type": ("regime_group_cv" if cfg.group_cv else "kfold_cv") if use_cv else "dev_split",
                     "folds": (len(_folds) if cfg.group_cv else int(cfg.cv_folds)) if use_cv else 1,
                     "repeats": (2 if cfg.group_cv else int(max(1, cfg.cv_repeats))) if use_cv else 1,
                     "cvar_weight": float(cfg.cvar_weight) if cfg.group_cv else 0.0,
                     "cvar_alpha": float(cfg.cvar_alpha),
                     "n_aug_corners": int(len(_fit_X) - len(X_tr)),
                     "n_calibration": int(len(X_tr) + (len(X_dev) if use_cv else 0))},
        "evolved": {**evo_metrics, "n_genes": twin.complexity(best["genes"]), "origin": best["origin"]},
        "gate": gate, "tier": tier, "library_tier": library_tier, "improved": improved,
        "tier_rule": "benchmark gate (B>=0.60, worst regime R2>=0, extrap R2>=0.60, aux rho>=0.60, probes clear; B<0 -> D) when benchmark_result.json exists, else library-split rule",
        "probes": probes,
        "calibration": cal, "conformal": conformal, "slices": slices, "sign_audit": sign_audit,
        "dedupe": dedupe_info, "resumed": bool(resumed), "resume_block": resume_block,
        "history": gen_log,
        "milestones": milestones,
        "architecture": {
            "active_interactions": [twin.spec.inter_names[j] for j in np.where(best["genes"] > 0.5)[0]],
            "theta": best["theta"].tolist(), "genes": best["genes"].tolist(),
            "theta_boot": th_boot.tolist()[:12],
        },
        "architecture_base": {"genes": genes0.tolist(), "theta": theta0.tolist()},
        "verifier_folds_final": (list(map(float, _fold_log.get(tuple(np.where(best["genes"] > 0.5)[0].tolist()), []) or []))
                                 if (use_cv and cfg.group_cv) else []),
        "verifier_prior_folds": (list(map(float, _fold_log.get(tuple(np.where(np.asarray(genes0) > 0.5)[0].tolist()), []) or []))
                                 if (use_cv and cfg.group_cv) else []),
        "runtime_sec": float(time.time() - t0),
        "seed": cfg.seed,
    }
    if out_dir:
        ensure_dir(out_dir)
        save_json(result, f"{out_dir}/rsi_result.json")
    # attach predictions for plotting / web
    y_te_arr = np.asarray(y_te)
    pred = {"y_test": y_te_arr.tolist(), "pred_baseline": np.asarray(mean_0).tolist(),
            "pred_evolved": np.asarray(mean_b).tolist(), "unc_evolved": np.asarray(sd_b).tolist(),
            "pred_baseline_point": np.asarray(twin.predict(theta0, genes0, X_te)).tolist(),
            "pred_evolved_point": np.asarray(twin.predict(best["theta"], best["genes"], X_te)).tolist()}
    result["_pred"] = pred
    return result, best, (theta0, genes0), th_boot


def _prune_archive(archive, size):
    """Keep best + diverse elites (distinct gene vectors)."""
    archive = sorted(archive, key=lambda a: -a["fitness"])
    kept, seen = [], set()
    for a in archive:
        key = tuple(np.where(a["genes"] > 0.5)[0].tolist())
        if key not in seen:
            kept.append(a)
            seen.add(key)
        if len(kept) >= size:
            break
    return kept
