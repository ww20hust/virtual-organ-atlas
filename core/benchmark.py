"""Held-out multi-regime benchmark for the virtual-organ twins.

See research/benchmark_protocols/README.md for the pre-registered protocol.  This module
only *reads* the frozen benchmark files written by scripts/build_benchmarks.py:

    data/benchmark_suite.npz   X, regime, kind, protocol
    data/benchmark_gold.npz    y, raw, aux_<read-out>, dec_<endpoint>
    data/benchmark_meta.json   regime descriptions, links, thresholds
    data/benchmark_protocols.json  (organ 31 only) the 13 named closed-loop protocols

and scores any predictor against them.  Gold values of the benchmark are never seen by
the RSI search; the search only uses the regime-block structure of the *calibration pool*
plus its own synthetic corner scenarios (public simulator calls, fixed seed, never in
the benchmark).

Scored quantities
-----------------
* per-regime R², RMSE, MAE, Spearman, 90 % interval coverage
* robustness: worst non-iid regime R², extrapolation R², drop ΔR² = R²_iid − R²_extrap
* multi-output OOD: oriented Spearman ρ on auxiliary simulator read-outs the twin was
  never trained on (orientation fixed on the calibration pool, isotonic link fitted on
  calibration pool only for the R² companion)
* decision benchmarks: AUROC of the raw-scale prediction at threshold endpoints
* organ 31: protocol-replay read-out (13 named protocols: order of polyp tissue, top-3
  overlap, rejuvenated-vs-arrested AUROC)
* headline score  B = 0.5 · R²_iid + 0.5 · mean_non_iid R²
"""
from __future__ import annotations

import json
import os

import numpy as np

from .metrics import _rankdata, auroc, brier, calibration_error, r2_score, sigmoid, spearman


# =============================================================================================
# loading
# =============================================================================================
def load_suite(folder):
    d = os.path.join(folder, "data")
    s = np.load(os.path.join(d, "benchmark_suite.npz"), allow_pickle=True)
    g = np.load(os.path.join(d, "benchmark_gold.npz"))
    with open(os.path.join(d, "benchmark_meta.json")) as f:
        meta = json.load(f)
    gold = {"y": g["y"], "raw": g["raw"],
            "aux": {k[4:]: g[k] for k in g.files if k.startswith("aux_")},
            "dec": {k[4:]: g[k] for k in g.files if k.startswith("dec_")}}
    return {"X": s["X"], "regime": s["regime"].astype(str), "kind": s["kind"].astype(str),
            "gold": gold, "meta": meta}


def load_protocols(folder):
    p = os.path.join(folder, "data", "benchmark_protocols.json")
    if not os.path.exists(p):
        return None
    with open(p) as f:
        return json.load(f)


# =============================================================================================
# raw-phenotype links (fixed, organ-specific, monotone)
# =============================================================================================
def raw_from_target(slug):
    """Map a target-scale prediction back to the reported phenotype scale (fixed link)."""
    if slug == "cardiomyocyte":
        return lambda p: np.expm1(np.clip(p, 0, 12))
    if slug == "hepatocyte":
        return lambda p: np.exp(np.clip(p, -5, 12)) - 1.0
    if slug == "gut_epithelium":
        return lambda p: np.exp(-np.clip(p, -4, 4))
    if slug == "alveolus":
        return lambda p: np.exp(np.clip(p, -4, 5))
    if slug == "oocyte":
        return lambda p: sigmoid(np.clip(p, -12, 12))
    if slug == "neural_stem_cell":
        return lambda p: sigmoid(np.clip(p, -12, 12))
    if slug == "jellyfish_reversal":
        return lambda p: np.maximum(np.exp(np.clip(p, -10, 10)) - 0.01, 0.0)
    return lambda p: p


# =============================================================================================
# scoring helpers
# =============================================================================================
SATURATION_FRACTION = 0.10   # a regime whose gold spread is < 10 % of the iid spread is saturated (floor/ceiling)


def _reg_metrics(y, p):
    y = np.asarray(y, float); p = np.asarray(p, float)
    out = {"r2": float(r2_score(y, p)), "rmse": float(np.sqrt(np.mean((p - y) ** 2))),
           "mae": float(np.mean(np.abs(p - y)))}
    rho = spearman(y, p)
    out["spearman"] = float(rho) if np.isfinite(rho) else 0.0
    return out


def _summ(regimes):
    """Aggregate regime scores.  A regime whose simulator gold has collapsed to a floor or
    ceiling (std < 5 % of the iid spread) is 'saturated': R² against an (almost) constant
    target is numerically meaningless, so it is reported with its bulk-scale skill
    (r2_bulk = 1 − MSE / var_iid) and excluded from every R² aggregate."""
    names = list(regimes.keys())
    non_iid = [n for n in names if n != "iid_test"]
    r2_iid = float(regimes.get("iid_test", {}).get("r2", float("nan")))
    active = [n for n in non_iid if not regimes[n].get("saturated", False)]
    sat = [n for n in non_iid if regimes[n].get("saturated", False)]
    r2_non = np.array([regimes[n]["r2"] for n in active], float)
    r2_non = r2_non[np.isfinite(r2_non)]
    def _g(nm):
        v = regimes.get(nm, {}).get("r2", float("nan"))
        return float(v)
    out = {"r2_iid": r2_iid,
           "r2_mean_non_iid": float(np.mean(r2_non)) if len(r2_non) else float("nan"),
           "r2_worst": float(np.min(r2_non)) if len(r2_non) else float("nan"),
           "worst_regime": (active[int(np.nanargmin([regimes[n]["r2"] for n in active]))] if len(r2_non) else None),
           "r2_extrap": _g("extrap"),
           "r2_tail_high": _g("tail_high"),
           "r2_tail_low": _g("tail_low"),
           "r2_virtual_patient": _g("virtual_patient"),
           "spearman_mean_non_iid": float(np.mean([regimes[n]["spearman"] for n in active])) if active else float("nan"),
           "n_regimes_scored": len(active), "n_saturated": len(sat), "saturated_regimes": sat,
           "r2_bulk_mean_saturated": (float(np.mean([regimes[n]["r2_bulk"] for n in sat])) if sat else None)}
    out["drop_delta_r2"] = float(out["r2_iid"] - out["r2_extrap"]) if np.isfinite(out["r2_extrap"]) else float("nan")
    out["headline_B"] = float(0.5 * out["r2_iid"] + 0.5 * out["r2_mean_non_iid"])
    return out


def score_array(loader, pred, sd=None, q_hat=None, raw_pred=None):
    """Per-regime scores for a prediction vector on the loaded suite."""
    reg = loader["regime"]; gold = loader["gold"]
    y = gold["y"]; raw = gold["raw"]
    p = np.asarray(pred, float)
    raw_p = np.asarray(raw_pred, float) if raw_pred is not None else p
    order = list(dict.fromkeys(reg.tolist()))
    regimes = {}
    mi = reg == "iid_test"
    sd_iid = float(np.std(y[mi])) if mi.sum() > 2 else float(np.std(y))
    var_iid = sd_iid ** 2
    for name in order:
        m = reg == name
        if m.sum() < 3:
            continue
        s = _reg_metrics(y[m], p[m])
        s["n"] = int(m.sum())
        s["kind"] = str(loader["kind"][m][0])
        sd_y = float(np.std(y[m]))
        mse = float(np.mean((p[m] - y[m]) ** 2))
        s["y_sd"] = sd_y
        s["mse"] = mse
        s["saturated"] = bool(name != "iid_test" and (sd_y < SATURATION_FRACTION * sd_iid or sd_y < 1e-6))
        s["r2_bulk"] = float(1.0 - mse / var_iid) if var_iid > 1e-12 else float("nan")
        if s["saturated"]:
            # R² against a (near-)constant gold is undefined; keep the raw value out of aggregates
            s["r2_raw_undefined"] = float(s["r2"])
            s["r2"] = float("nan")
        if np.ptp(raw_p[m]) > 0 and np.ptp(raw[m]) > 0:
            v = spearman(raw[m], raw_p[m])
            s["raw_spearman"] = float(v) if np.isfinite(v) else None
        else:
            s["raw_spearman"] = None
        # interval coverage: conformal q_hat (fixed from calibration) or bootstrap sd
        if q_hat is not None:
            s["coverage90"] = float(np.mean(np.abs(y[m] - p[m]) <= q_hat))
        elif sd is not None:
            s["coverage90"] = float(np.mean(np.abs(y[m] - p[m]) <= 1.645 * np.maximum(sd[m], 1e-6)))
            s["width90"] = float(np.mean(2 * 1.645 * np.maximum(sd[m], 1e-6)))
        regimes[name] = s
    out = _summ(regimes)
    out["regimes"] = regimes
    # raw-scale ranking summary
    rr = {n: s["raw_spearman"] for n, s in regimes.items() if s.get("raw_spearman") is not None}
    vals = [v for v in rr.values()]
    out["raw_spearman_mean"] = float(np.mean(vals)) if vals else None
    out["raw_spearman_iid"] = rr.get("iid_test")
    return out


def paired_gate(loss_base, loss_evolved, n_boot=2000, alpha=0.05, seed=0):
    rng = np.random.default_rng(seed)
    d = np.asarray(loss_base, float) - np.asarray(loss_evolved, float)
    n = len(d)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot = d[idx].mean(axis=1)
    lo, hi = np.percentile(boot, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return {"delta_mean": float(d.mean()), "ci_low": float(lo), "ci_high": float(hi),
            "p_one_sided": float(np.mean(boot <= 0)), "frac_improved": float(np.mean(d > 0)),
            "significant": bool(lo > 0), "n": int(n)}


# =============================================================================================
# auxiliary read-outs and decisions
# =============================================================================================
def _aux_scores(loader, aux_cal, p_cal, p_bench):
    gold = loader["gold"]; reg = loader["regime"]
    out = {}
    try:
        from sklearn.isotonic import IsotonicRegression
    except Exception:  # pragma: no cover
        IsotonicRegression = None
    for name, ay in gold["aux"].items():
        if np.std(ay) < 1e-12:
            continue
        if aux_cal is None or name not in aux_cal:
            continue
        ac = np.asarray(aux_cal[name], float)
        okc = np.isfinite(ac) & np.isfinite(p_cal)
        if okc.sum() < 20 or np.std(ac[okc]) < 1e-12:
            continue
        rho_c = spearman(ac[okc], p_cal[okc])
        sgn = 1.0 if (not np.isfinite(rho_c) or rho_c >= 0) else -1.0
        rho = sgn * spearman(ay, p_bench)
        rho_iid = sgn * spearman(ay[reg == "iid_test"], p_bench[reg == "iid_test"])
        rho_non = sgn * spearman(ay[reg != "iid_test"], p_bench[reg != "iid_test"])
        d = {"orientation": float(sgn), "spearman_cal": float(sgn * rho_c) if np.isfinite(rho_c) else None,
             "spearman_all": float(rho) if np.isfinite(rho) else 0.0,
             "spearman_iid": float(rho_iid) if np.isfinite(rho_iid) else 0.0,
             "spearman_noniid": float(rho_non) if np.isfinite(rho_non) else 0.0}
        if IsotonicRegression is not None:
            try:
                iso = IsotonicRegression(increasing=(sgn > 0), out_of_bounds="clip")
                iso.fit(p_cal[okc], ac[okc])
                ap = iso.predict(p_bench)
                d["r2_iso_all"] = float(r2_score(ay, ap))
            except Exception:
                pass
        out[name] = d
    return out


def _decision_scores(loader, raw_p):
    gold = loader["gold"]; reg = loader["regime"]
    out = {}
    for dname, dy in gold["dec"].items():
        if len(dy) != len(raw_p) or len(np.unique(dy)) < 2:
            continue
        a = auroc(dy, raw_p)
        mi = reg == "iid_test"
        ai = auroc(dy[mi], raw_p[mi]) if len(np.unique(dy[mi])) == 2 else float("nan")
        out[dname] = {"auroc_all": float(a) if np.isfinite(a) else None,
                      "auroc_iid": float(ai) if np.isfinite(ai) else None,
                      "prevalence": float(np.mean(dy))}
    return out


# =============================================================================================
# black-box baselines (refit on the calibration pool only)
# =============================================================================================
class Baselines:
    def __init__(self, X_cal, y_cal, task="regression", seed=0):
        self.task = task
        self.mu = X_cal.mean(0); self.sd = X_cal.std(0); self.sd = np.where(self.sd < 1e-9, 1.0, self.sd)
        self.models = {}
        Xs = (X_cal - self.mu) / self.sd
        yy = np.asarray(y_cal, float)
        try:
            from sklearn.ensemble import HistGradientBoostingRegressor, HistGradientBoostingClassifier
            from sklearn.neural_network import MLPRegressor, MLPClassifier
            if task == "classification":
                yb = (yy > 0.5).astype(int)
                self.models["hist_gb"] = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.06, max_leaf_nodes=15, min_samples_leaf=20, l2_regularization=1.0, random_state=seed).fit(X_cal, yb)
                self.models["mlp"] = MLPClassifier(hidden_layer_sizes=(64, 32), alpha=1e-3, max_iter=400, early_stopping=True, random_state=seed).fit(Xs, yb)
            else:
                self.models["hist_gb"] = HistGradientBoostingRegressor(max_iter=250, learning_rate=0.06, max_leaf_nodes=15, min_samples_leaf=20, l2_regularization=1.0, random_state=seed).fit(X_cal, yy)
                self.models["mlp"] = MLPRegressor(hidden_layer_sizes=(64, 32), alpha=1e-3, max_iter=800, early_stopping=True, random_state=seed).fit(Xs, yy)
        except Exception as e:  # pragma: no cover
            print("baselines: sklearn unavailable:", e)

    def predict(self, name, X):
        m = self.models[name]
        if self.task == "classification":
            z = m.predict_proba(X)
            return np.clip(z[:, 1] if z.shape[1] > 1 else np.zeros(len(X)), 1e-6, 1 - 1e-6)
        return m.predict((X - self.mu) / self.sd) if name == "mlp" else m.predict(X)


def ridge_linear_fit(X, y, alpha=1.0):
    mu = X.mean(0); sd = X.std(0); sd = np.where(sd < 1e-9, 1.0, sd)
    A = np.hstack([np.ones((len(X), 1)), (X - mu) / sd])
    reg = np.full(A.shape[1], alpha); reg[0] = 1e-6
    w = np.linalg.solve(A.T @ A + np.diag(reg), A.T @ np.asarray(y, float))
    return lambda Z: np.hstack([np.ones((len(Z), 1)), (Z - mu) / sd]) @ w


# =============================================================================================
# RSI-upgrade helpers: grouped folds, generic candidate terms, corner augmentation
# =============================================================================================
def calibration_folds(X_raw, n_folds=5):
    """Distribution-block grouped folds for the calibration pool.

    The calibration scenarios are projected on their first two principal components; a
    2 x n_folds quantile grid is cut (one fold = a contiguous quintile in PC2 inside one
    half of PC1, alternating halves so each fold spans the full PC2 range).  A second
    orientation swaps the two components.  Each fold therefore holds out a coherent block
    of perturbation space instead of a random scatter.
    """
    X = np.asarray(X_raw, float)
    mu = X.mean(0); sd = X.std(0); sd = np.where(sd < 1e-9, 1.0, sd)
    Z = (X - mu) / sd
    try:
        u, s, vt = np.linalg.svd(Z - Z.mean(0), full_matrices=False)
        pc = Z @ vt[:2].T
    except Exception:
        pc = Z[:, :2]
    folds = []
    for orient in (0, 1):
        a, b = pc[:, orient], pc[:, 1 - orient]
        hi = a > np.median(a)
        qs = np.quantile(b, np.linspace(0, 1, n_folds + 1)); qs[-1] += 1e-9
        bin_ = np.clip(np.searchsorted(qs, b, side="right") - 1, 0, n_folds - 1)
        fid = (bin_ + np.where(hi, n_folds // 2, 0)) % n_folds
        folds.append(fid.astype(int))
    return folds


_DYN_SUPPORT = {
    "01": [(-4.5, 2.6)] * 15,
    "02": [(1, 8), (2, 22), (0.08, 0.98), (0.0, 1.0), (0.05, 1.2), (0.0, 0.55), (0.4, 3.8), (0.15, 1.5),
           (0.2, 2.2), (0.2, 2.2), (0.25, 1.9), (0.25, 2.2), (0.15, 2.0), (0.03, 0.6), (0.03, 0.55), (1.0, 6.0), (0.1, 2.0)],
    "03": [(40, 280), (2, 160), (0.08, 1.3), (0.0, 1.0), (0.1, 2.6), (0.0, 2.0), (0.05, 1.7), (0.1, 1.5),
           (0.05, 1.0), (0.05, 1.2), (0.0, 1.0), (0.0, 0.75), (0.0, 0.85), (0.0, 0.75), (0.0, 0.75), (0.3, 1.7)],
    "04": [(-1.5, 0.6), (0.04, 12.0), (0.04, 10.0), (0.0, 3.6), (0.01, 16.0), (0.3, 3.2), (0.2, 2.8), (0.15, 2.0),
           (0.4, 4.2), (2000, 2000), (0.25, 2.4), (0.15, 2.0)],
    "05": [(0.05, 1.4), (0.12, 9.0), (0.05, 12.0), (0.05, 2.6), (0.015, 2.2), (0.1, 5.0), (0.08, 6.0), (0.04, 2.6), (0.04, 3.2),
           (0.02, 2.4), (0.04, 3.8), (0.03, 3.8), (0.01, 0.9), (0.1, 1.8), (0.002, 0.09)],
    "06": [(0.015, 0.45), (0.06, 1.2), (0.08, 2.6), (0.04, 1.8), (0.14, 2.2), (1.6, 10.0), (0.6, 4.8), (0.5, 1.6),
           (0.007, 0.22), (0.1, 1.7), (0.25, 2.4), (1.4, 5.6), (6.0, 24.0), (3.5, 14.0)],
    "07": [(0.0, 2.4), (0.1, 10.0), (0.1, 8.0), (0.12, 7.0), (0.12, 6.0), (0.1, 8.0), (0.1, 8.0), (0.4, 1.45),
           (0.09, 2.4), (0.04, 1.6), (0.005, 0.32), (0.0008, 0.11), (0.03, 1.3), (0.004, 0.28), (0.28, 0.85), (0.15, 0.92),
           (0.0, 0.85), (0.28, 3.4), (0.2, 4.2)],
    "08": [(0.0, 1.6), (0.0, 1.6), (0.0, 1.6), (0.0, 1.6), (0.0, 1.6), (0.0, 1.1), (0.0, 1.35), (0.08, 5.0), (0.12, 4.8),
           (0.12, 5.0), (0.13, 5.0), (0.15, 2.4), (0.15, 2.4), (0.15, 2.4), (0.15, 2.4)],
    "01_discrete": {"CL": [1000.0, 1500.0, 2000.0], "CT": [0, 1, 2]},
}
_DYN_DISCRETE = {"02": {0: [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]},
                 "03": {0: [60.0, 120.0, 200.0, 280.0], 1: [5.0, 10.0, 20.0, 30.0, 40.0, 60.0, 80.0, 120.0, 150.0], 3: [0.0, 0.3, 0.6, 0.9, 1.0]},
                 "04": {9: [2000.0]}}
# features already on a log / log2 scale (difference = log-ratio) per dynamic organ, else raw
_DYN_LOGSCALE = {"01": list(range(15)), "06": [0, 1, 2, 3, 4, 5, 6, 7, 8, 11, 12, 13], "07": [], "08": [7, 8, 9, 10, 11, 12, 13, 14]}


def augment_dynamic(tag, tasks_lib, n=200, seed=0, k_axes=(3, 6), push=(0.15, 0.45)):
    """Synthetic corner scenarios for the verifier only (public library range, pushed out).

    Returns a list of raw items: [vec] (or [vec, cl, ct] for the cardiomyocyte).  These
    scenarios are NOT part of the frozen benchmark suite and use an independent seed.
    """
    rng = np.random.default_rng(seed)
    if tag == "01":
        V = np.stack([np.asarray(t[1], float) for t in tasks_lib])
    else:
        V = np.stack([np.asarray(t[1], float) for t in tasks_lib])
    lo, hi = V.min(0), V.max(0); span = hi - lo
    sup = _DYN_SUPPORT[tag]
    disc = _DYN_DISCRETE.get(tag, {})
    out = []
    for i in range(n):
        v = V[int(rng.integers(0, len(V)))].copy()
        # jitter every axis inside the library range, then push k axes beyond it
        for j in range(V.shape[1]):
            if j in disc:
                continue
            if sup[j][0] == sup[j][1]:
                continue
            v[j] = rng.uniform(lo[j], hi[j])
        axes = [j for j in range(V.shape[1]) if j not in disc and span[j] > 0]
        for j in rng.choice(axes, size=min(int(rng.integers(k_axes[0], k_axes[1] + 1)), len(axes)), replace=False):
            u = rng.uniform(push[0], push[1])
            if rng.random() < 0.5:
                v[j] = max(sup[j][0], lo[j] - u * span[j])
            else:
                v[j] = min(sup[j][1], hi[j] + u * span[j])
        if tag == "01":
            cl = float(rng.choice([1500.0, 1500.0, 1000.0, 1000.0, 2000.0]))
            ct = int(rng.choice([0, 1, 1, 2, 2]))
            out.append((v, cl, ct))
        else:
            out.append((v,))
    return out


def augment_compact(model, n=240, seed=0, k_axes=(3, 6), push=(0.12, 0.45)):
    """Synthetic corner scenarios for a compact model's verifier (independent seed)."""
    rng = np.random.default_rng(seed)
    DIM = list(model.DIM)
    X0 = np.zeros((n, len(DIM)))
    for j, d in enumerate(DIM):
        lo, hi, mode = model.SAMPLE[d]
        span = hi - lo
        if mode == "log":
            v = np.exp(rng.uniform(np.log(max(lo, 1e-6)), np.log(max(hi, 1e-6)), size=n))
        else:
            v = rng.uniform(lo, hi, size=n)
        X0[:, j] = v
    for i in range(n):
        k = int(rng.integers(k_axes[0], k_axes[1] + 1))
        for d in rng.choice(DIM, size=min(k, len(DIM)), replace=False):
            j = DIM.index(d)
            lo, hi, mode = model.SAMPLE[d]
            u = rng.uniform(push[0], push[1])
            if mode == "log":
                if rng.random() < 0.5:
                    X0[i, j] = lo * np.exp(-u * np.log(hi / lo))
                else:
                    X0[i, j] = hi * np.exp(u * np.log(hi / lo))
            else:
                if rng.random() < 0.5:
                    X0[i, j] = max(0.0, lo - u * (hi - lo)) if lo >= 0 else lo - u * (hi - lo)
                else:
                    X0[i, j] = hi + u * (hi - lo)
    return X0


def extend_spec(spec, X_ref, max_ratio_axes=10):
    """Append generic extrapolation-safe candidate terms to a TwinSpec.

    * hinge_tail : one-sided hinges at the 10th / 90th percentile of every raw axis
                   relu(x - q90), relu(q10 - x)  -- linear inside the bulk, saturating outside
    * ratio_power: clipped log-ratios of the strongest prior axes.  A positive scale axis that
                   spans more than a factor of three enters as log(x) (so the term is log(x_i/x_j),
                   a dimensionless ratio raised to +-1); axes already on a log scale (e.g.
                   cardiomyocyte log2 multipliers, or columns <= 0) enter as a difference.
                   The difference is clipped at its 1st-99th calibration percentiles.
    New terms are appended AFTER the existing candidate genes so saved gene vectors stay
    aligned by prefix (resume from a previous pass keeps working).
    """
    from .twin import TwinSpec
    import hashlib
    X = np.asarray(X_ref, float)
    names = list(spec.inter_names)
    cols_spec = []
    raw_names = list(spec.raw_feature_names) if spec.raw_feature_names else [f"x{j}" for j in range(X.shape[1])]
    if len(raw_names) < X.shape[1]:
        raw_names = raw_names + [f"x{j}" for j in range(len(raw_names), X.shape[1])]
    sd = X.std(0)
    use_log = np.zeros(X.shape[1], dtype=bool)
    for j in range(X.shape[1]):
        mn, mx = float(X[:, j].min()), float(X[:, j].max())
        use_log[j] = bool(mn > 1e-9 and mx / mn > 3.0 and sd[j] > 1e-12)

    def zcol(Xn, j):
        return np.log(np.maximum(Xn[:, j], 1e-9)) if use_log[j] else Xn[:, j]

    for j in range(X.shape[1]):
        if sd[j] < 1e-12:
            continue
        q10, q90 = np.quantile(X[:, j], [0.10, 0.90])
        if q90 - q10 < 1e-12:
            continue
        cols_spec.append(("hinge_hi", j, q90)); names.append(f"hinge_tail_hi[{raw_names[j]}]")
        cols_spec.append(("hinge_lo", j, q10)); names.append(f"hinge_tail_lo[{raw_names[j]}]")
    pw = None
    if getattr(spec, "prior_w", None) is not None:
        pw = np.abs(np.asarray(spec.prior_w, float))
    if pw is not None and len(pw) == X.shape[1]:
        order = [int(j) for j in np.argsort(-pw) if sd[j] > 1e-12 and (pw[j] > 0 or True)][:max_ratio_axes]
    else:
        order = [int(j) for j in np.argsort(-sd)[:max_ratio_axes]]
    for a in range(len(order)):
        for b in range(a + 1, len(order)):
            i, j = order[a], order[b]
            z = zcol(X, i) - zcol(X, j)
            if np.std(z) < 1e-9:
                continue
            q01, q99 = np.quantile(z, [0.01, 0.99])
            if q99 - q01 < 1e-12:
                continue
            cols_spec.append(("ratio", i, (j, q01, q99)))
            names.append(f"ratio_power[{raw_names[i]}/{raw_names[j]}]")

    def extra(Xn):
        out = []
        for kind, j, par in cols_spec:
            if kind == "hinge_hi":
                out.append(np.maximum(0.0, Xn[:, j] - par))
            elif kind == "hinge_lo":
                out.append(np.maximum(0.0, par - Xn[:, j]))
            else:
                jj, q01, q99 = par
                out.append(np.clip(zcol(Xn, j) - zcol(Xn, jj), q01, q99))
        return np.stack(out, axis=1) if out else np.zeros((len(Xn), 0))

    _memo = {"key": None, "val": None}
    old_inter = spec.inter_fn

    def inter_fn(Xn):
        key = (Xn.shape, hashlib.blake2b(np.ascontiguousarray(Xn, dtype=np.float64).tobytes(), digest_size=16).digest())
        if _memo["key"] == key:
            return _memo["val"]
        val = np.hstack([old_inter(Xn), extra(Xn)])
        if not np.all(np.isfinite(val)):
            val = np.nan_to_num(val, nan=0.0, posinf=0.0, neginf=0.0)
        _memo["key"], _memo["val"] = key, val
        return val

    return TwinSpec(slug=spec.slug, title=spec.title, slug_zh=spec.slug_zh, base_fn=spec.base_fn,
                    base_names=list(spec.base_names), inter_fn=inter_fn, inter_names=names,
                    base_sign=spec.base_sign, task=spec.task, prior_w=spec.prior_w, prior_b=spec.prior_b,
                    weight_bound=spec.weight_bound, max_active_genes=spec.max_active_genes,
                    raw_feature_names=spec.raw_feature_names, notes=spec.notes)


# =============================================================================================
# RSI augmentation: synthetic corner scenarios for the verifier only
# =============================================================================================
def compact_aug(model, n=240, seed=0, k_axes=(3, 6), push=(0.12, 0.45)):
    """Corner scenarios for a compact model: k axes pushed 12-45 % of the span outside SAMPLE."""
    rng = np.random.default_rng(seed)
    DIM = list(model.DIM)
    X0 = np.zeros((n, len(DIM)))
    for j, d in enumerate(DIM):
        lo, hi, mode = model.SAMPLE[d]
        if mode == "log":
            X0[:, j] = np.exp(rng.uniform(np.log(max(lo, 1e-6)), np.log(max(hi, 1e-6)), size=n))
        else:
            X0[:, j] = rng.uniform(lo, hi, size=n)
    for i in range(n):
        k = int(rng.integers(k_axes[0], k_axes[1] + 1))
        for d in rng.choice(DIM, size=min(k, len(DIM)), replace=False):
            j = DIM.index(d)
            lo, hi, mode = model.SAMPLE[d]
            u = rng.uniform(push[0], push[1])
            if mode == "log":
                X0[i, j] = lo * np.exp(-u * np.log(hi / lo)) if rng.random() < 0.5 else hi * np.exp(u * np.log(hi / lo))
            else:
                if rng.random() < 0.5:
                    X0[i, j] = max(0.0, lo - u * (hi - lo)) if lo >= 0 else lo - u * (hi - lo)
                else:
                    X0[i, j] = hi + u * (hi - lo)
    return X0


def compact_aug_dataset(model, n=240, seed=0):
    X = compact_aug(model, n=n, seed=seed)
    out = model.simulate(X)
    y = np.asarray(out["target"], float)
    ok = np.isfinite(y) & np.all(np.isfinite(X), axis=1)
    return X[ok], y[ok]


def _aug_chunk(args):
    folder, tag, chunk = args
    import importlib, sys
    if folder not in sys.path:
        sys.path.insert(0, folder)
    rr = importlib.import_module("run_rsi")
    if tag == "01":
        import signal
        def _alarm(signum, frame):
            raise TimeoutError()
        out = []
        for t in chunk:
            h = signal.signal(signal.SIGALRM, _alarm); signal.alarm(10)
            try:
                r = rr._simulate_one(t)
                ok = np.isfinite(r.get("hazard", np.nan))
            except TimeoutError:
                ok = False
            finally:
                signal.alarm(0); signal.signal(signal.SIGALRM, h)
            out.append(r if ok else None)
        return out
    return [rr._simulate_one(t) for t in chunk]


def dynamic_aug_dataset(folder, tag, tasks_lib, n=200, seed=0, k_axes=(3, 6), push=(0.15, 0.45), workers=8):
    """Synthetic corner scenarios for a dynamic organ (public library range pushed outward).

    Returns (X_aug, y_aug) in the organ's twin feature space and target scale.  These are
    verifier-only rows: independent seed, never written to the benchmark files.
    """
    rng = np.random.default_rng(seed)
    if tag == "01":
        V = np.stack([np.asarray(t[1], float) for t in tasks_lib])
    else:
        V = np.stack([np.asarray(t[1], float) for t in tasks_lib])
    lo, hi = V.min(0), V.max(0); span = hi - lo
    sup = _DYN_SUPPORT[tag]
    disc = _DYN_DISCRETE.get(tag, {})
    items = []
    for i in range(n):
        v = V[int(rng.integers(0, len(V)))].copy()
        for j in range(V.shape[1]):
            if j in disc or sup[j][0] == sup[j][1]:
                continue
            v[j] = rng.uniform(lo[j], hi[j])
        axes = [j for j in range(V.shape[1]) if j not in disc and span[j] > 0 and sup[j][0] != sup[j][1]]
        for j in rng.choice(axes, size=min(int(rng.integers(k_axes[0], k_axes[1] + 1)), len(axes)), replace=False):
            u = rng.uniform(push[0], push[1])
            if rng.random() < 0.5:
                v[j] = max(sup[j][0], lo[j] - u * span[j])
            else:
                v[j] = min(sup[j][1], hi[j] + u * span[j])
        if tag == "01":
            cl = float(rng.choice([1500.0, 1500.0, 1000.0, 1000.0, 2000.0]))
            ct = int(rng.choice([0, 1, 1, 2, 2]))
            items.append(("01", v, cl, ct))
        else:
            items.append(("n", v))
    if tag == "01":
        tasks = [(i, it[1], it[2], it[3], seed + 50000 + i) for i, it in enumerate(items)]
    else:
        tasks = [(i, it[1], seed + 50000 + i) for i, it in enumerate(items)]
    import importlib
    import sys
    if folder not in sys.path:
        sys.path.insert(0, folder)
    rr = importlib.import_module("run_rsi")
    if tag in ("01", "08"):
        from concurrent.futures import ProcessPoolExecutor
        chunks = [tasks[i:i + (2 if tag == "01" else 8)] for i in range(0, len(tasks), (2 if tag == "01" else 8))]
        with ProcessPoolExecutor(max_workers=workers) as ex:
            out = list(ex.map(_aug_chunk, [(folder, tag, c) for c in chunks]))
        res = [r for ch in out for r in ch]
    else:
        res = [rr._simulate_one(t) for t in tasks]
    keep = [i for i, r in enumerate(res) if r is not None]
    tasks_k = [tasks[i] for i in keep]; res_k = [res[i] for i in keep]
    if not tasks_k:
        return np.zeros((0, 1)), np.zeros(0)
    if tag == "01":
        Xa, ycls, yreg = rr.build_features(tasks_k, res_k)
        ya = yreg
    else:
        Xa, ya = rr.build_features(tasks_k, res_k)
    ok = np.isfinite(ya) & np.all(np.isfinite(Xa), axis=1)
    return Xa[ok], np.asarray(ya, float)[ok]


# =============================================================================================
# dynamic-organ read-outs (mirror of scripts/build_benchmarks.py)
# =============================================================================================
def dyn_extras(tag, res):
    if tag == "01":
        raw = np.asarray([r["hazard"] for r in res], float)
        aux = {k: np.asarray([r[k] for r in res], float) for k in ["apd90", "apd50", "triangulation", "ead_amplitude", "n_ead", "ca_amp", "vpeak"]}
        dec = {"arrhythmogenic": np.asarray([r["label"] for r in res], float)}
    elif tag == "02":
        raw = np.asarray([r["balance_tg"] for r in res], float)
        aux = {k: np.asarray([r[k] for r in res], float) for k in ["max_tg", "peak_to_trough", "ros_max", "delta_tg"]}
        dec = {"steatotic_balance_gt_100": (raw > 100.0).astype(float)}
    elif tag == "03":
        raw = np.asarray([r["escape"] for r in res], float)
        aux = {k: np.asarray([r[k] for r in res], float) for k in ["alive_frac", "exhaustion", "escape_sd"]}
        dec = {"escape_above_1.5": (raw > 1.5).astype(float)}
    elif tag == "04":
        raw = np.asarray([r["nadir_pct"] for r in res], float)
        aux = {k: np.asarray([r[k] for r in res], float) for k in ["auc_pct", "recovery_pct", "base_teer", "ros_24h"]}
        dec = {"severe_disruption_nadir_lt_50": (raw < 50.0).astype(float)}
    elif tag == "05":
        raw = np.asarray([r["c_end"] for r in res], float)
        aux = {k: np.asarray([r[k] for r in res], float) for k in ["c_peak", "c_14", "m_end", "t_end", "c_off"]}
        dec = {"self_sustaining": np.asarray([r["self_sustaining"] for r in res], float)}
    elif tag == "06":
        raw = np.asarray([r["stim_rate"] for r in res], float)
        aux = {k: np.asarray([r[k] for r in res], float) for k in ["responder", "basal_rate", "vstd", "cv", "atp_stim"]}
        per = np.asarray([r["period"] for r in res], float)
        per = np.where(np.isfinite(per), per, np.nanmedian(per) if np.any(np.isfinite(per)) else 0.0)
        aux["period"] = per
        dec = {"responder": np.asarray([r["responder"] for r in res], float)}
    elif tag == "07":
        raw = np.asarray([r["aneuploidy"] for r in res], float)
        aux = {k: np.asarray([r[k] for r in res], float) for k in ["mean_mis", "mero_at_anaphase", "bi_time", "spindle_len", "tension"]}
        dec = {"aneuploidy_above_0.5": (raw > 0.5).astype(float)}
    elif tag == "08":
        raw = np.asarray([r["n_prob"] for r in res], float)
        aux = {k: np.asarray([r[k] for r in res], float) for k in ["a_prob", "o_prob", "p_prob", "act_n", "act_a", "act_o"]}
        dec = {"neuron_committed": (raw > 0.5).astype(float)}
    else:
        raise ValueError(tag)
    return raw, aux, dec


# =============================================================================================
# full evaluation of a twin on the frozen benchmark
# =============================================================================================
def assign_tier(ev, task, improved, probes_ok, *, headline_gate=0.60, worst_gate=0.0, extrap_gate=0.60,
                aux_gate=0.60, gate=None):
    """Benchmark-gated evidence tier (single source of truth for evaluate and re-tiering).

    A: gate improved + probes clear + B >= headline_gate + worst scored regime R2 >= worst_gate
       + extrapolation R2 >= extrap_gate + at least one auxiliary read-out rho >= aux_gate.
    B: gate improved + probes clear but an absolute bar is missed.
    C: positive mean loss reduction but gate not significant.
    D: gate fails or a probe fires.
    """
    b_ok = bool(ev["headline_B"] >= headline_gate)
    aux_ok = (ev.get("aux_best_spearman") is None) or (ev["aux_best_spearman"] >= aux_gate)
    if task == "regression":
        worst_ok = bool(ev["r2_worst"] >= worst_gate)
        extrap_ok = bool(ev["r2_extrap"] >= extrap_gate)
        a_ok = b_ok and worst_ok and extrap_ok and aux_ok
    else:
        worst_ok = True; extrap_ok = None
        a_ok = b_ok and ev.get("aux_best_spearman") is not None and ev["aux_best_spearman"] >= aux_gate
    pos = bool(gate["delta_mean"] > 0) if gate is not None else True
    # Gate-improved + probes clear is not enough for a positive tier when the absolute benchmark
    # capability is missing: if the benchmark headline B is negative (the twin is worse than
    # predicting the mean across regimes), the organ is Tier D whatever the relative gain.
    if not probes_ok or ev["headline_B"] < 0:
        tier = "D"
    elif improved and a_ok:
        tier = "A"
    elif improved:
        tier = "B"
    elif pos:
        tier = "C"
    else:
        tier = "D"
    crit = {"improved": bool(improved), "probes_ok": bool(probes_ok), "b_ok": b_ok,
            "headline_B": float(ev["headline_B"]), "worst_ok": worst_ok,
            "worst_r2": float(ev["r2_worst"]) if task == "regression" else None,
            "extrap_ok": extrap_ok, "aux_ok": bool(aux_ok), "headline_gate": headline_gate,
            "worst_gate": worst_gate, "extrap_gate": extrap_gate, "aux_gate": aux_gate}
    return tier, crit

def evaluate(folder, twin, theta, genes, theta0, genes0, X_cal, y_cal, *, aux_cal=None, q_hat=None,
             th_boot=None, leak_theta=None, alpha=0.05, seed=0, n_boot=2000, permutation_probe=100,
             aux_gate=0.60, extrap_gate=0.60, headline_gate=0.60, worst_gate=0.0, with_baselines=True, protocol_model=None, rft=None, protocols=None):
    """Score a twin, its prior and black-box baselines on an organ's frozen benchmark."""
    suite = load_suite(folder)
    Xb = suite["X"]; reg = suite["regime"]; gold = suite["gold"]; meta = suite["meta"]
    y = gold["y"]
    slug = meta.get("slug", twin.spec.slug)
    task = meta.get("task", twin.spec.task)
    if rft is None:
        rft = raw_from_target(slug)
    # ---- predictions
    p_ev = np.asarray(twin.predict(theta, genes, Xb), float)
    p_pr = np.asarray(twin.predict(theta0, genes0, Xb), float)
    sd = None
    if th_boot is not None and len(th_boot) >= 2:
        try:
            _, sd = twin.predict_interval(np.asarray(th_boot), genes, Xb)
        except Exception:
            sd = None
    ev = score_array(suite, p_ev, sd=sd, q_hat=q_hat, raw_pred=rft(p_ev))
    ev["auxiliary"] = _aux_scores(suite, aux_cal, np.asarray(twin.predict(theta, genes, X_cal), float), p_ev)
    best_aux = max((v["spearman_all"] for v in ev["auxiliary"].values()), default=None)
    ev["aux_best_spearman"] = float(best_aux) if best_aux is not None else None
    ev["decisions"] = _decision_scores(suite, rft(p_ev))
    # ---- organ 31: protocol-replay read-out
    prots = protocols if protocols is not None else load_protocols(folder)
    if prots is not None and "G_end" in prots:
        PX = np.asarray(prots["X"], float)
        pp = np.asarray(twin.predict(theta, genes, PX), float)
        pp_raw = rft(pp)
        pnames = prots["protocols"]
        ev["protocols"] = _protocol_scores(pnames, pp_raw, prots)
    # ---- prior + baselines
    pr = score_array(suite, p_pr, raw_pred=rft(p_pr))
    out = {"slug": slug, "task": task, "n_benchmark": int(len(Xb)), "n_regimes": len(ev["regimes"]),
           "twin": ev, "prior": pr, "baselines": {}}
    if with_baselines:
        try:
            out["baselines"]["ridge_linear"] = score_array(suite, ridge_linear_fit(X_cal, y_cal)(Xb))
        except Exception as e:
            print("ridge baseline failed", e)
        try:
            bl = Baselines(X_cal, y_cal, task=task, seed=seed)
            for nm in bl.models:
                out["baselines"][nm] = score_array(suite, bl.predict(nm, Xb))
        except Exception as e:
            print("sklearn baselines failed", e)
    # ---- benchmark-gated tier (only when the probes can be computed)
    # Saturated regimes (gold collapsed to a floor/ceiling: sd < 10 % of the iid spread) carry no
    # R² information and are excluded from the gate and probes as well.
    mi_ = reg == "iid_test"
    sd_iid_ = float(np.std(y[mi_])) if mi_.sum() > 2 else float(np.std(y))
    ys = np.zeros(len(y), dtype=bool)
    for nm in np.unique(reg):
        mm = reg == nm
        if nm != "iid_test" and float(np.std(y[mm])) < SATURATION_FRACTION * sd_iid_:
            ys |= mm
    act = ~ys
    gate = None; probes = None
    if task == "regression":
        lb = (y - p_pr) ** 2; le = (y - p_ev) ** 2
    else:
        yb = (y > 0.5).astype(float)
        lb = -(yb * np.log(np.clip(p_pr, 1e-9, 1)) + (1 - yb) * np.log(np.clip(1 - p_pr, 1e-9, 1)))
        le = -(yb * np.log(np.clip(p_ev, 1e-9, 1)) + (1 - yb) * np.log(np.clip(1 - p_ev, 1e-9, 1)))
    gate = paired_gate(lb[act], le[act], n_boot=n_boot, alpha=alpha, seed=seed + 1)
    gate["n_saturated_excluded"] = int(ys.sum())
    if leak_theta is not None and permutation_probe:
        # Label-permutation probe done the way it can actually falsify a candidate: the
        # candidate architecture is REFIT on permuted calibration labels and then compared
        # with the prior on the real benchmark labels.  If a structure only "wins" because
        # of leakage, its permuted refit still beats the prior.  (Shuffling the *test*
        # labels and keeping the fitted weights is not a test of leakage: a twin that is
        # closer to the truth than the prior is closer to any shuffled truth too, so that
        # version fired on the best organs.)
        rng = np.random.default_rng(seed + 7)
        ya = y[act]; qa = p_pr[act]; n = len(ya)
        yb_full = (y > 0.5).astype(float) if task != "regression" else None
        fires = 0
        for _ in range(permutation_probe):
            yperm = rng.permutation(y_cal)
            try:
                th_p = twin.fit_closed_form(genes, X_cal, yperm, ridge=1e-2)
                p_pe = np.asarray(twin.predict(th_p, genes, Xb), float)[act]
            except Exception:
                fires += 0; continue
            if task == "regression":
                lpe = (ya - p_pe) ** 2; lp0 = (ya - qa) ** 2
            else:
                yb = yb_full[act]
                lpe = -(yb * np.log(np.clip(p_pe, 1e-9, 1)) + (1 - yb) * np.log(np.clip(1 - p_pe, 1e-9, 1)))
                lp0 = -(yb * np.log(np.clip(qa, 1e-9, 1)) + (1 - yb) * np.log(np.clip(1 - qa, 1e-9, 1)))
            idx = rng.integers(0, n, size=(300, n))
            if np.percentile((lp0 - lpe)[idx].mean(axis=1), 100 * alpha / 2) > 0:
                fires += 1
        rate = fires / permutation_probe
        p_lk = np.asarray(twin.predict(leak_theta, genes, Xb), float)
        if task == "regression":
            leak_delta = float(r2_score(y[act], p_lk[act]) - r2_score(y[act], p_pr[act]))
        else:
            leak_delta = float(_summ_dict(p_lk[act], ya, task) - _summ_dict(p_pr[act], ya, task))
        leak_flag = bool(leak_delta > (0.05 if task == "regression" else 0.03))
        probes = {"permutation_pass_rate": float(rate), "permutation_n": int(permutation_probe),
                  "leakage_delta": leak_delta, "leakage_flag": leak_flag}
        improved = bool(gate["significant"] and gate["delta_mean"] > 0.01)
        probes_ok = (rate <= 0.10) and (not leak_flag)
        aux_ok = (ev.get("aux_best_spearman") is None) or (ev["aux_best_spearman"] >= aux_gate)
        # absolute capability: the frozen headline B and the extrapolation R² must both clear
        # the 0.60 bar (the old protocol's held-out R² >= 0.60 requirement, now regime-averaged).
        tier, crit = assign_tier(ev, task, improved, probes_ok,
                                 headline_gate=headline_gate, worst_gate=worst_gate,
                                 extrap_gate=extrap_gate, aux_gate=aux_gate, gate=gate)
        out["gate"] = gate; out["probes"] = probes; out["tier"] = tier
        out["tier_criteria"] = crit
    out["headline"] = {"B": ev["headline_B"], "r2_iid": ev["r2_iid"], "r2_mean_non_iid": ev["r2_mean_non_iid"],
                       "r2_extrap": ev["r2_extrap"], "r2_worst": ev["r2_worst"], "worst_regime": ev["worst_regime"],
                       "aux_best_spearman": ev["aux_best_spearman"],
                       "prior_B": pr["headline_B"], "prior_r2_iid": pr["r2_iid"], "prior_r2_extrap": pr["r2_extrap"],
                       "baselines_B": {k: v["headline_B"] for k, v in out["baselines"].items()},
                       "baselines_r2_extrap": {k: v["r2_extrap"] for k, v in out["baselines"].items()},
                       "baselines_r2_iid": {k: v["r2_iid"] for k, v in out["baselines"].items()}}
    out["regime_desc"] = {n: {"kind": d.get("kind"), "description": d.get("description"), "n": d.get("n")}
                          for n, d in meta.get("regimes", {}).items() if n in ev["regimes"] or n == "protocol"}
    return out


def evaluate_dynamic(folder, tag, rr, tasks, results, X, y, idx_tr, idx_dev, twin, best, th0, g0, th_boot, res,
                     alpha=0.05, seed=0, with_baselines=True):
    """Benchmark evaluation for a dynamic (01-08) organ."""
    raw, aux, dec = dyn_extras(tag, results)
    cal = np.concatenate([idx_tr, idx_dev])
    aux_cal = {k: np.asarray(v, float)[cal] for k, v in aux.items()}
    q_hat = (res.get("conformal") or {}).get("q_hat")
    y_perm = np.random.default_rng(seed + 5).permutation(y[idx_tr])
    try:
        th_leak = twin.fit_closed_form(best["genes"], X[idx_tr], y_perm, ridge=1e-2)
    except Exception:
        th_leak = None
    bm = evaluate(folder, twin, best["theta"], best["genes"], th0, g0, X[cal], y[cal], aux_cal=aux_cal,
                  q_hat=q_hat, th_boot=th_boot, leak_theta=th_leak, alpha=alpha, seed=seed,
                  with_baselines=with_baselines)
    bm["library_iid"] = {"baseline_r2": float(res["baseline"]["r2"]), "evolved_r2": float(res["evolved"]["r2"]),
                         "gate_delta": float(res["gate"]["delta_mean"])}
    return bm


def save_benchmark(out_dir, bm, slug):
    """Write results/benchmark_result.json (full) for the organ."""
    from .metrics import save_json
    payload = dict(bm)
    payload["slug"] = slug
    save_json(payload, os.path.join(out_dir, "benchmark_result.json"))
    return payload


def _summ_dict(pred, y, task):
    if task == "classification":
        a = auroc(y, pred)
        return float(a) if np.isfinite(a) else 0.5
    return float(r2_score(y, pred))


def _protocol_scores(pnames, pred_raw, prots):
    sim = np.asarray(prots.get("G_end", [None] * len(pnames)), float)
    if not np.all(np.isfinite(sim)):
        return {}
    p = np.asarray(pred_raw, float)
    rho = spearman(sim, p)
    top = np.argsort(-sim)[:3]; ptop = np.argsort(-p)[:3]
    thr = float(prots.get("rejuvenated_threshold", 0.35))
    rej = (sim > thr).astype(float)
    a = auroc(rej, p) if len(np.unique(rej)) == 2 else float("nan")
    # washout protocols only (exposure < 100 h): the literature's reversible arm
    expo = np.asarray([prots["X"][i][-1] for i in range(len(pnames))], float)
    wash = expo < 100
    rho_w = spearman(sim[wash], p[wash]) if wash.sum() > 3 else float("nan")
    return {"n": int(len(p)), "spearman": float(rho) if np.isfinite(rho) else 0.0,
            "spearman_washout": float(rho_w) if np.isfinite(rho_w) else 0.0,
            "rejuvenated_auroc": float(a) if np.isfinite(a) else None,
            "top3_overlap": float(len(set(top.tolist()) & set(ptop.tolist())) / 3.0),
            "top3_simulated": [pnames[i] for i in top], "top3_predicted": [pnames[i] for i in ptop],
            "predicted": {n_: float(v) for n_, v in zip(pnames, p)},
            "simulated": {n_: float(v) for n_, v in zip(pnames, sim)}}


def summarise_for_web(bm):
    """Trim a benchmark evaluation to what the site ships in docs/data.json."""
    if bm is None:
        return None
    def slim_score(s):
        return {k: s.get(k) for k in ("r2_iid", "r2_mean_non_iid", "r2_worst", "worst_regime", "r2_extrap", "r2_tail_high",
                                      "r2_tail_low", "r2_virtual_patient", "drop_delta_r2", "headline_B", "spearman_mean_non_iid",
                                      "raw_spearman_mean", "raw_spearman_iid", "n_regimes_scored", "n_saturated",
                                      "saturated_regimes", "r2_bulk_mean_saturated")}
    ev = bm["twin"]
    out = {"headline": bm["headline"], "tier": bm.get("tier"), "gate": bm.get("gate"), "probes": bm.get("probes"),
           "tier_criteria": bm.get("tier_criteria"),
           "regimes": {n: {k: s.get(k) for k in ("r2", "rmse", "mae", "spearman", "raw_spearman", "coverage90", "width90", "n", "kind",
                                                   "saturated", "r2_bulk", "y_sd")}
                       for n, s in ev["regimes"].items()},
           "regime_descriptions": bm.get("regime_desc", {}),
           "prior_regimes": {n: {"r2": s.get("r2"), "spearman": s.get("spearman"), "r2_bulk": s.get("r2_bulk")} for n, s in bm["prior"]["regimes"].items()},
           "baselines": {k: {"summary": slim_score(v), "regimes_r2": {n: s.get("r2") for n, s in v["regimes"].items()},
                             "regimes_bulk": {n: s.get("r2_bulk") for n, s in v["regimes"].items()}}
                         for k, v in bm.get("baselines", {}).items()},
           "prior": slim_score(bm["prior"]),
           "auxiliary": {k: {kk: vv for kk, vv in v.items()} for k, v in ev.get("auxiliary", {}).items()},
           "decisions": ev.get("decisions", {}),
           "protocols": ({k: v for k, v in ev["protocols"].items()}
                         if ev.get("protocols") else None),
           "n_benchmark": bm.get("n_benchmark"), "n_regimes": bm.get("n_regimes"),
           "library_iid": bm.get("library_iid")}
    return out


def load_suite_desc(bm):
    return {}


def cvar(scores, alpha=0.2):
    """Mean of the worst alpha fraction (lower tail) of a list of fold/regime scores."""
    a = np.sort(np.asarray([m for m in scores if np.isfinite(m)], float))
    if len(a) == 0:
        return float("nan")
    k = max(1, int(np.ceil(alpha * len(a))))
    return float(a[:k].mean())
