"""Shared metrics and small utilities for the Virtual Organ Atlas."""
from __future__ import annotations

import json
import math
import os
import numpy as np


def sigmoid(x):
    x = np.asarray(x, dtype=float)
    out = np.empty_like(x)
    pos = x >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-x[pos]))
    ex = np.exp(x[~pos])
    out[~pos] = ex / (1.0 + ex)
    return out


def logit(p, eps=1e-6):
    p = np.clip(np.asarray(p, dtype=float), eps, 1 - eps)
    return np.log(p / (1 - p))


def r2_score(y, yhat):
    y = np.asarray(y, float)
    yhat = np.asarray(yhat, float)
    ss_res = float(np.sum((y - yhat) ** 2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    if ss_tot < 1e-12:
        return 1.0 if ss_res < 1e-12 else 0.0
    return 1.0 - ss_res / ss_tot


def rmse(y, yhat):
    y = np.asarray(y, float)
    yhat = np.asarray(yhat, float)
    return float(np.sqrt(np.mean((y - yhat) ** 2)))


def spearman(y, yhat):
    """Spearman rank correlation (average ranks for ties)."""
    y = np.asarray(y, float)
    yhat = np.asarray(yhat, float)
    if len(y) < 3:
        return float("nan")
    ry = _rankdata(y)
    rh = _rankdata(yhat)
    ry = ry - ry.mean()
    rh = rh - rh.mean()
    den = math.sqrt(float(np.sum(ry ** 2) * np.sum(rh ** 2)))
    return float(np.sum(ry * rh) / den) if den > 0 else 0.0


def _rankdata(a):
    a = np.asarray(a, float)
    order = np.argsort(a, kind="mergesort")
    ranks = np.empty(len(a), float)
    sa = a[order]
    i = 0
    n = len(a)
    while i < n:
        j = i
        while j + 1 < n and sa[j + 1] == sa[i]:
            j += 1
        avg = 0.5 * (i + j) + 1.0
        ranks[order[i:j + 1]] = avg
        i = j + 1
    return ranks


def auroc(y_true, score):
    """Area under ROC by the Mann-Whitney U statistic (ties: 0.5)."""
    y_true = np.asarray(y_true).astype(int)
    score = np.asarray(score, float)
    n1 = int(np.sum(y_true == 1))
    n0 = int(np.sum(y_true == 0))
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = _rankdata(score)
    u = float(np.sum(r[y_true == 1]) - n1 * (n1 + 1) / 2.0)
    return u / (n1 * n0)


def brier(y, p):
    y = np.asarray(y, float)
    p = np.asarray(p, float)
    return float(np.mean((p - y) ** 2))


def logloss(y, p, eps=1e-9):
    y = np.asarray(y, float)
    p = np.clip(np.asarray(p, float), eps, 1 - eps)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def calibration_error(y, p, bins=10):
    """Expected calibration error (ECE)."""
    y = np.asarray(y, float)
    p = np.asarray(p, float)
    edges = np.linspace(0, 1, bins + 1)
    ece = 0.0
    n = len(y)
    for i in range(bins):
        lo, hi = edges[i], edges[i + 1]
        m = (p >= lo) & (p < hi) if i < bins - 1 else (p >= lo) & (p <= hi)
        if m.sum() == 0:
            continue
        ece += (m.sum() / n) * abs(float(np.mean(y[m]) - np.mean(p[m])))
    return float(ece)


def ensure_dir(path):
    os.makedirs(path, exist_ok=True)
    return path


def save_json(obj, path):
    ensure_dir(os.path.dirname(os.path.abspath(path)))

    def _default(o):
        if isinstance(o, (np.floating, np.integer)):
            return o.item()
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, (np.bool_,)):
            return bool(o)
        return str(o)

    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=1, default=_default)


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)
