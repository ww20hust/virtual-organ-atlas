"""Virtual neural stem cell (NSC): gene-regulatory-network model of the
NSC → neuron / astrocyte / oligodendrocyte differentiation trajectory.

Mechanistic core: a transparent four-module gene-regulatory network (GRN) with
mutual cross-inhibition — a Waddington-type fate landscape — driven by the
canonical cortical morphogens and inflammatory cues.

Modules (activity 0..1, Hill-type regulation):
  P  progenitor / self-renewal    (Sox2, Hes1, Pax6)
  N  neurogenic                   (Neurog2 → NeuroD1 → Tbr1)
  A  astrocytic                   (Sox9, Nfia, Gfap)
  O  oligodendroglial             (Olig2, Sox10)

Each module has
  * a basal production rate and a self-activation (Hill-2) arm
  * lineage-specific morphogen inputs:
        N: +Wnt, +FGF, −Hes1/Notch crosstalk
        A: +Notch(Hes1), +BMP4, +IL-6/JAK-STAT, +TH
        O: +Shh, +FGF (weak)
        P: +Notch (Hes1), +Wnt (weak)
  * cross-lineage repression terms (Hill-2): once a module is high it represses
    the competing lineages, creating winner-take-all attractors
  * first-order degradation

Transcription-factor dosage / perturbation multipliers act as a multiplier on
each module's regulatory output (knockdown < 1, overexpression > 1), so that
"pulling transcription-factor weights" on the virtual GRN predicts the fate-bias
direction after perturbing a node.

A population of virtual cells with single-cell-like heterogeneity is integrated
from the NSC state for 72 h; each cell is classified into the dominant lineage
attractor, giving lineage probabilities.
"""
from __future__ import annotations

import numpy as np
from numba import njit

(P_, N_, A_, O_) = range(4)
MODULE_NAMES = ["Progenitor (Sox2/Hes1/Pax6)", "Neuronal (Neurog2/NeuroD1/Tbr1)",
                "Astrocytic (Sox9/Nfia/Gfap)", "Oligodendroglial (Olig2/Sox10)"]
N_MOD = 4

# parameter vector layout:
#  0..3    module dosage (basal production)             P,N,A,O
#  4..7    degradation rates γ
#  8..11   self-activation gain
#  12..15  TF perturbation multipliers (KD/OE of module regulatory output)
#  16 Wnt, 17 Shh, 18 BMP4, 19 Notch, 20 FGF, 21 TH, 22 IL6
#  23..26  cross-inhibition weights from (N→A, A→N, N→O, O→N)
#  27..30  morphogen sensitivity (wnt→N, notch→A, shh→O, il6→A)
#  31      differentiation time (h)
#  32      global cross-inhibition strength (retuned so the default state is multipotent)
#  33      progenitor-repression strength
N_P = 34
P_WNT, P_SHH, P_BMP4, P_NOTCH, P_FGF, P_TH, P_IL6 = range(16, 23)


@njit(cache=True)
def hill(x, K, n):
    if x <= 1e-9:
        return 0.0
    return (x ** n) / (K ** n + x ** n)


@njit(cache=True)
def rhs(x, t, p):
    # effective regulatory outputs after TF perturbation multipliers
    e = np.empty(N_MOD)
    for i in range(N_MOD):
        e[i] = x[i] * p[12 + i]
    wnt = p[P_WNT]; shh = p[P_SHH]; bmp = p[P_BMP4]; notch = p[P_NOTCH]; fgf = p[P_FGF]; th = p[P_TH]; il6 = p[P_IL6]
    # morphogen inputs to each module's production (lineage priming)
    u = np.empty(N_MOD)
    u[P_] = 0.25 * notch + 0.10 * wnt + 0.05
    u[N_] = p[27] * wnt + 0.50 * fgf + 0.08 - 0.30 * bisect(notch)
    u[A_] = p[29] * notch + 0.55 * bmp + 0.45 * p[30] * il6 + 0.20 * th + 0.04
    u[O_] = p[28] * shh + 0.18 * fgf + 0.04
    dx = np.empty(N_MOD)
    for i in range(N_MOD):
        hi = hill(e[i], 0.30, 2.0)                      # self-activation
        prod = p[i] * (0.02 + 0.30 * u[i] + p[8 + i] * hi * (0.35 + 0.65 * (1.0 - hi_other(i, e))))
        dx[i] = prod - p[4 + i] * x[i]
    # cross-lineage repression (winner-take-all): subtract from production
    # p[32] scales the global cross-inhibition strength (retuned to 0.5 so the default
    # morphogen mix sits in a multipotent, graded region of the fate landscape)
    inhN = p[23] * (hill(e[A_], 0.35, 2.0) + hill(e[O_], 0.35, 2.0))            # A,O repress N
    inhA = p[24] * (hill(e[N_], 0.35, 2.0) + 0.6 * hill(e[O_], 0.35, 2.0))       # N,O repress A
    inhO = p[26] * (hill(e[N_], 0.35, 2.0) + 0.6 * hill(e[A_], 0.35, 2.0))       # N,A repress O
    inhP = 0.8 * hill(e[N_], 0.4, 2.0) + 0.5 * hill(e[A_], 0.4, 2.0) + 0.4 * hill(e[O_], 0.4, 2.0)
    dx[N_] -= p[32] * inhN
    dx[A_] -= p[32] * inhA
    dx[O_] -= p[32] * inhO
    dx[P_] -= p[33] * inhP * (0.2 + x[P_])
    # small noise-like crosstalk: progenitor promotes priming of all lineages gently
    return dx


@njit(cache=True)
def bisect(notch):
    """Notch effect on neurogenesis is inhibitory at high Hes1; smooth saturation."""
    return notch / (0.6 + notch)


@njit(cache=True)
def hi_other(i, e):
    """Mean activity of the two competing lineage modules (for self-activation gating)."""
    if i == P_:
        return (hill(e[N_], 0.3, 2.0) + hill(e[A_], 0.3, 2.0) + hill(e[O_], 0.3, 2.0)) / 3.0
    s = 0.0; c = 0
    for j in range(N_MOD):
        if j != i:
            s += hill(e[j], 0.3, 2.0); c += 1
    return s / c


@njit(cache=True)
def simulate(p, cells=100, t_end=72.0, dt=0.02, seed=1, heterogeneity=0.15):
    """Integrate a virtual NSC population. Returns (fractions[P,N,A,O], mean module activities)."""
    rng = np.empty(1, np.int64)
    rng[0] = (seed * 2654435761 + 12345) & 0x7FFFFFFF + 1
    if rng[0] == 0:
        rng[0] = 7
    x0 = np.array([0.62, 0.22, 0.20, 0.10])
    counts = np.zeros(4)
    acc = np.zeros(4)
    for c in range(cells):
        x = np.empty(4)
        for j in range(4):
            x[j] = (rng[0] & 0xFFFFFF) / 16777216.0
            rng[0] = (rng[0] * 1103515245 + 12345) & 0x7FFFFFFF
        # initial state around NSC with single-cell-like variability
        x = x0 * (1.0 + heterogeneity * (x - 0.5) * 2.0)
        x = np.maximum(x, 0.01)
        nsteps = int(t_end / dt)
        for step in range(nsteps):
            k1 = rhs(x, 0.0, p)
            k2 = rhs(x + 0.5 * dt * k1, 0.0, p)
            k3 = rhs(x + 0.5 * dt * k2, 0.0, p)
            k4 = rhs(x + dt * k3, 0.0, p)
            x = x + dt / 6.0 * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
            for j in range(4):
                if x[j] < 0.0: x[j] = 0.0
                if x[j] > 1.5: x[j] = 1.5
        for j in range(4):
            acc[j] += x[j]
        # classify by dominant lineage module (excluding progenitor if a lineage module is high)
        best = 0; bv = x[0] * 0.9
        for j in range(1, 4):
            if x[j] > bv:
                bv = x[j]; best = j
        counts[best] += 1.0
    return counts / cells, acc / cells


def default_params():
    p = np.zeros(N_P)
    for i in range(4):
        p[i] = 1.0            # module dosage
        p[4 + i] = 1.0        # degradation
    p[8] = 0.8; p[9] = 1.25; p[10] = 1.25; p[11] = 1.25   # self-activation gains
    for i in range(4):
        p[12 + i] = 1.0       # TF perturbation multipliers
    p[P_WNT] = 0.45; p[P_SHH] = 0.35; p[P_BMP4] = 0.25; p[P_NOTCH] = 0.45; p[P_FGF] = 0.45; p[P_TH] = 0.20; p[P_IL6] = 0.15
    p[23] = 1.0; p[24] = 1.0; p[25] = 1.0; p[26] = 1.0   # cross-inhibition A→N, N→A, O→N, N→O
    p[27] = 0.8; p[28] = 0.8; p[29] = 0.8; p[30] = 0.8   # morphogen sensitivities
    p[31] = 72.0
    p[32] = 0.5      # global cross-inhibition strength
    p[33] = 0.08     # progenitor repression by lineage modules
    p[8] = 0.8       # progenitor self-activation gain
    p[9] = 1.0; p[10] = 1.0; p[11] = 1.0   # lineage self-activation gains
    return p
