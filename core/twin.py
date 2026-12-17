"""Structured 'virtual organ twin': an interpretable, evolvable model.

A twin has two parts of its genome:

* ``theta``  -- continuous weights (intercept, main-effect weights, interaction weights)
* ``genes``  -- binary architecture genes: which candidate interaction terms are switched on

Prediction::

    eta(x) = b + sum_k w_k * z_k(x) + sum_j genes_j * v_j * u_j(x)

where ``z`` are normalised main-effect features and ``u`` are normalised candidate
interaction terms.  Regression heads use ``eta`` directly; classification heads pass
it through a logistic link.

Main-effect weights can carry *sign priors* (e.g. "loss of IKr prolongs APD") that are
enforced by projection after every mutation, so the evolutionary search cannot drift
into biophysically implausible territory on those axes.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Optional

import numpy as np

from .metrics import auroc, logloss, r2_score, sigmoid


@dataclass
class TwinSpec:
    slug: str
    title: str
    slug_zh: str
    base_fn: Callable[[np.ndarray], np.ndarray]
    base_names: list
    inter_fn: Callable[[np.ndarray], np.ndarray]
    inter_names: list
    base_sign: np.ndarray              # (p,) in {-1, 0, +1} sign constraints on main weights
    task: str = "regression"           # 'regression' | 'classification'
    prior_w: Optional[np.ndarray] = None   # (p,) literature-informed initial main weights
    prior_b: Optional[float] = None
    weight_bound: float = 8.0
    max_active_genes: Optional[int] = None
    raw_feature_names: list = field(default_factory=list)
    notes: str = ""


class StructuredTwin:
    """Holds normalisation statistics and evaluates the structured model."""

    def __init__(self, spec: TwinSpec, X_cal: np.ndarray):
        self.spec = spec
        self.mu_b, self.sd_b = self._stats(spec.base_fn(X_cal))
        self.mu_i, self.sd_i = self._stats(spec.inter_fn(X_cal))
        self.p = len(spec.base_names)
        self.q = len(spec.inter_names)
        self.n_theta = 1 + self.p + self.q
        # small memo of normalised feature matrices: the verifier refits the same design
        # (calibration pool, folds, training + synthetic corners) hundreds of times per
        # generation; a 3-entry cache keyed by array bytes removes the repeated feature build.
        self._mat = {}
        self._mat_order = []

    def _cached(self, X, kind):
        import hashlib
        X = np.asarray(X, dtype=np.float64)
        key = (kind, X.shape, hashlib.blake2b(np.ascontiguousarray(X).tobytes(), digest_size=16).digest())
        hit = self._mat.get(key)
        if hit is not None:
            return hit
        if kind == "b":
            val = (self.spec.base_fn(X) - self.mu_b) / self.sd_b
        elif kind == "i":
            val = (self.spec.inter_fn(X) - self.mu_i) / self.sd_i
        else:
            val = self.base(X)
        self._mat[key] = val
        self._mat_order.append(key)
        if len(self._mat_order) > 4:
            self._mat.pop(self._mat_order.pop(0), None)
        return val

    @staticmethod
    def _stats(M):
        mu = M.mean(axis=0)
        sd = M.std(axis=0)
        sd = np.where(sd < 1e-9, 1.0, sd)
        return mu, sd

    # ---- feature normalisation -------------------------------------------------
    def base(self, X):
        if isinstance(X, np.ndarray):
            return self._cached(X, "b")
        return (self.spec.base_fn(X) - self.mu_b) / self.sd_b

    def inter(self, X):
        if isinstance(X, np.ndarray):
            return self._cached(X, "i")
        return (self.spec.inter_fn(X) - self.mu_i) / self.sd_i

    def design(self, theta, genes, X):
        """Active design matrix (n, 1 + p + n_active)."""
        B = self.base(X)
        I = self.inter(X)
        genes = np.asarray(genes, dtype=float)
        act = np.where(genes > 0.5)[0]
        if len(act):
            return np.hstack([np.ones((len(B), 1)), B, I[:, act]]), act
        return np.hstack([np.ones((len(B), 1)), B]), act

    def eta(self, theta, genes, X):
        B = self.base(X)
        I = self.inter(X)
        genes = np.asarray(genes, dtype=float)
        eta = theta[0] + B @ theta[1:1 + self.p] + (I * genes) @ theta[1 + self.p:]
        return eta

    def predict(self, theta, genes, X):
        eta = self.eta(theta, genes, X)
        if self.spec.task == "classification":
            return sigmoid(eta)
        return eta

    def predict_interval(self, thetas, genes, X):
        """Ensemble prediction: mean and standard deviation over bootstrap members."""
        P = np.stack([self.predict(th, genes, X) for th in thetas], axis=0)
        return P.mean(axis=0), P.std(axis=0)

    # ---- genome helpers ----------------------------------------------------------
    def project(self, theta, genes):
        theta = np.asarray(theta, float).copy()
        genes = np.asarray(genes, dtype=float).copy()
        genes = (genes > 0.5).astype(float)
        b = float(np.clip(theta[0], -self.spec.weight_bound, self.spec.weight_bound))
        theta[0] = b
        w = theta[1:1 + self.p]
        w = np.clip(w, -self.spec.weight_bound, self.spec.weight_bound)
        # Sign constraints are signs (+1 / -1 / 0), NOT magnitudes.  The spec stores ordinal
        # prior magnitudes in base_sign, so we must take np.sign() here: multiplying by the
        # raw value would shrink weights by sign^2 (fixed after the first pass; all baselines regenerated after the fix).
        sign = np.sign(np.asarray(self.spec.base_sign, float))
        w = np.where(sign != 0, sign * np.maximum(0.0, sign * w), w)
        theta[1:1 + self.p] = w
        v = theta[1 + self.p:]
        v = np.clip(v, -self.spec.weight_bound, self.spec.weight_bound)
        theta[1 + self.p:] = v
        # inactive genes carry zero weight
        theta[1 + self.p:][genes < 0.5] = 0.0
        if self.spec.max_active_genes is not None and genes.sum() > self.spec.max_active_genes:
            # keep the genes with the largest |weight|
            keep = np.argsort(-np.abs(theta[1 + self.p:]))[: self.spec.max_active_genes]
            g2 = np.zeros_like(genes)
            g2[keep] = 1.0
            genes = g2
            theta[1 + self.p:][genes < 0.5] = 0.0
        return theta, genes

    def init_genome(self, rng=None):
        theta = np.zeros(self.n_theta)
        if self.spec.prior_b is not None:
            theta[0] = self.spec.prior_b
        if self.spec.prior_w is not None:
            theta[1:1 + self.p] = self.spec.prior_w
        genes = np.zeros(self.q)
        theta, genes = self.project(theta, genes)
        return theta, genes

    def complexity(self, genes):
        return int(np.sum(np.asarray(genes) > 0.5))

    # ---- per-item loss & scores -------------------------------------------------
    def item_loss(self, theta, genes, X, y):
        """Per-scenario loss (used for paired bootstrap)."""
        p = self.predict(theta, genes, X)
        if self.spec.task == "classification":
            return -(np.asarray(y, float) * np.log(np.clip(p, 1e-9, 1)) +
                     (1 - np.asarray(y, float)) * np.log(np.clip(1 - p, 1e-9, 1)))
        return (p - np.asarray(y, float)) ** 2

    def score(self, theta, genes, X, y):
        """Scalar gate score; higher is better. Also returns extra diagnostics."""
        pred = self.predict(theta, genes, X)
        y = np.asarray(y, float)
        if self.spec.task == "classification":
            a = auroc(y, pred)
            if not np.isfinite(a):
                a = 0.5
            return {
                "score": float(a),
                "auroc": float(a),
                "logloss": logloss(y, pred),
                "brier": float(np.mean((pred - y) ** 2)),
                "accuracy": float(np.mean((pred > 0.5) == (y > 0.5))),
            }
        return {
            "score": float(r2_score(y, pred)),
            "r2": float(r2_score(y, pred)),
            "rmse": float(np.sqrt(np.mean((pred - y) ** 2))),
            "mae": float(np.mean(np.abs(pred - y))),
        }

    # ---- closed-form (re)fit for a fixed structure --------------------------------
    def fit_closed_form(self, genes, X, y, ridge=1e-2, weights=None):
        """Ridge (regression) or IRLS logistic (classification) fit for active structure."""
        Phi, act = self.design(None, genes, X)
        y = np.asarray(y, float)
        n, k = Phi.shape
        if weights is not None:
            sw = np.sqrt(np.asarray(weights, float))[:, None]
            Phi_w = Phi * sw
            y_w = y * sw[:, 0]
        else:
            Phi_w, y_w = Phi, y
        reg = np.full(k, ridge)
        reg[0] = 1e-6
        if self.spec.task == "regression":
            A = Phi_w.T @ Phi_w + np.diag(reg)
            coef = np.linalg.solve(A, Phi_w.T @ y_w)
        else:
            coef = np.zeros(k)
            coef[0] = np.log(np.clip(y.mean(), 1e-3, 1 - 1e-3) / (1 - np.clip(y.mean(), 1e-3, 1 - 1e-3)))
            for _ in range(40):
                eta = Phi_w @ coef
                p = sigmoid(eta)
                W = np.maximum(p * (1 - p), 1e-6)
                g = Phi_w.T @ (p - y_w) + reg * coef
                H = (Phi_w * W[:, None]).T @ Phi_w + np.diag(reg)
                step = np.linalg.solve(H, g)
                coef = coef - step
                if np.max(np.abs(step)) < 1e-8:
                    break
        theta = np.zeros(self.n_theta)
        theta[0] = coef[0]
        theta[1:1 + self.p] = coef[1:1 + self.p]
        if len(act):
            theta[1 + self.p + act] = coef[1 + self.p:]
        return self.project(theta, genes)[0]
