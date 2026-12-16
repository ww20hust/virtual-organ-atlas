"""Small numeric helpers shared by the compact organ simulators."""
from __future__ import annotations

import numpy as np


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -40.0, 40.0)))


def logit(p, eps=1e-4):
    p = np.clip(p, eps, 1.0 - eps)
    return np.log(p / (1.0 - p))


def hill(x, k, n=1.0):
    """x^n / (k^n + x^n), x >= 0."""
    x = np.maximum(x, 0.0)
    xn = x ** n
    return xn / (k ** n + xn + 1e-12)


def mm(s, vmax, km):
    """Michaelis-Menten rate."""
    s = np.maximum(s, 0.0)
    return vmax * s / (km + s)


def relu(x):
    return np.maximum(x, 0.0)


def clip01(x, lo=0.0, hi=1.0):
    return np.clip(x, lo, hi)
