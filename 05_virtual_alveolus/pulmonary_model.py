"""Virtual alveolar epithelium–fibroblast communication model: fibrosis signal
amplification as a bistable feedback circuit.

A 4-variable ODE model of the alveolar epithelial injury → fibroblast activation →
extracellular-matrix (ECM) axis.  It encodes the canonical feedback loops that make
pulmonary fibrosis self-sustaining:

  E  injured / senescent alveolar epithelial cells (AT2), release damage-associated
     signals and TGF-β (epithelial secretome, proportional to injury I and to a
     senescence-associated secretory phenotype)
  T  active TGF-β in the alveolar niche (produced by epithelium, latent-TGF-β
     activation by myofibroblasts and by stiff matrix, cleared by decorin / feedback)
  M  myofibroblasts (activated fibroblasts; driven by TGF-β and YAP/TAZ
     mechanotransduction from matrix stiffness; cleared by apoptosis / reversion)
  C  collagen / ECM burden (deposited by myofibroblasts; degraded by MMPs,
     whose activity falls with cross-linking and with senescence)

Circuit motifs
  + epithelium → TGF-β → myofibroblast (canonical injury arm)
  + myofibroblast → TGF-β (autocrine amplification: latent TGF-β activation)
  + myofibroblast → ECM → mechanotransduction → myofibroblast (stiffness loop)
  + senescence SASP → TGF-β (ageing amplifier; impaired resolution)
  − epithelial regeneration (injury-driven but capped by the injury ceiling)
  − myofibroblast apoptosis / reversion (resolution arm)

Bistability: at low initial injury the circuit resolves back to the healthy
baseline; above a critical injury threshold it locks into a high-collagen
self-maintaining fibrotic state that persists after the injury is removed.
The model is calibrated so that the critical threshold and the irreversibility
of the fibrotic attractor emerge from the feedback gains (not hard-coded).

RSI task: predict the *fibrotic outcome* (collagen burden at 28 virtual days and
a binary self-sustaining flag) from a virtual patient's circuit parameters and
initial injury; the evolved twin identifies which communication break-points
(preventing the cascade) are sufficient to return to homeostasis.
"""
from __future__ import annotations

import numpy as np
from numba import njit

# parameter indices
(P_INJURY, P_INJURY_T0, P_INJURY_DUR, P_K_EPITHELIAL_TGF, P_K_SEN_TGF,
 P_LATENT_ACT, P_TGF_CLEAR, P_K_TGF_MYO, P_ECM_DEPOSIT, P_ECM_DEGRADATION,
 P_K_STIFF_MYO, P_MYO_APOPTOSIS, P_K_EPI_REGEN, P_SEN_RATE, P_ECM_THRESHOLD,
 P_TGF_DECAY, P_DAMAGE_MAX, P_SEN_FEEDBACK, P_MMP_INHIBIT, P_K_STIFF_ECM,
 P_INJURY_SHAPE, P_K_MYO_SEN, P_TGF_BASAL, P_STIFF_ECM) = range(24)
N_P = 24

ECM0 = 0.15          # healthy collagen baseline
EPI0 = 1.0


@njit(cache=True)
def rhs(y, t, p):
    """State y = [E injured epithelium, T active TGF-β, M myofibroblasts, C collagen/ECM]."""
    E = y[0]; T = y[1]; M = y[2]; C = y[3]
    # ---- injury protocol: pulse (exponential decay) or sustained
    if t < p[P_INJURY_T0]:
        injury = 0.0
    else:
        dt = t - p[P_INJURY_T0]
        if p[P_INJURY_DUR] > 1e-6:
            injury = p[P_INJURY] * np.exp(-dt / p[P_INJURY_DUR])
        else:
            injury = p[P_INJURY] if dt < 1.0 else 0.0
    sen = p[P_SEN_RATE]

    # ---- injured / senescent alveolar epithelium (fraction, 0..1)
    #      recruitment proportional to injury; regeneration slowed by senescence and ECM
    regen = p[P_K_EPI_REGEN] * (1.0 - 0.65 * sen) * (1.0 - 0.6 * C / (C + 1.0))
    dE = 0.9 * injury * (1.0 - E) - regen * E - 0.03 * E

    # ---- active TGF-β pool
    #      epithelial secretome + senescent SASP + myofibroblast autocrine latent activation
    #      (amplified by matrix stiffness) − clearance
    stiff = C * C / (p[P_ECM_THRESHOLD] * p[P_ECM_THRESHOLD] + C * C)     # stiffness switch, ~0.5 at C = threshold
    prod = p[P_K_EPITHELIAL_TGF] * E + p[P_K_SEN_TGF] * sen * E \
        + p[P_LATENT_ACT] * M * (1.0 + 1.2 * stiff)
    dT = p[P_TGF_BASAL] + prod - p[P_TGF_CLEAR] * T

    # ---- myofibroblast pool: TGF-β (Hill-2) and mechanotransduction (Hill-2 in stiffness)
    #      activation with logistic carrying capacity Mmax = 2.0; apoptosis when TGF-β low
    tgf_drive = T * T / (0.3 * 0.3 + T * T)
    act = p[P_K_TGF_MYO] * tgf_drive * (0.4 + 0.6 * 0.5) + p[P_K_STIFF_MYO] * stiff * stiff
    apop = p[P_MYO_APOPTOSIS] * (1.0 - 0.6 * tgf_drive)
    dM = act * (1.0 - M / 2.0) - apop * M

    # ---- collagen / ECM: deposition by myofibroblasts − MMP-mediated degradation
    #      (degradation inhibited by cross-linking / senescence)
    mmp = p[P_ECM_DEGRADATION] / (1.0 + p[P_MMP_INHIBIT] * C * (0.4 + 0.6 * sen))
    if C > ECM0:
        deg = mmp * (C - ECM0)
    else:
        deg = 0.0
    dC = p[P_ECM_DEPOSIT] * M - deg

    return np.array([dE, dT, dM, dC])


@njit(cache=True)
def simulate(p, days=28.0, dt=0.01):
    """Integrate the circuit. Simulates an injury phase of P_INJURY_DUR then continues.
    Returns (t, E, T, M, C) sampled every 0.1 day."""
    y = np.array([0.0, 0.02, 0.01, ECM0])      # healthy baseline: no injury, low TGF-β, quiescent fibroblasts
    n = int(days / dt)
    sample_every = max(1, int(round(0.1 / dt)))
    n_samp = n // sample_every + 1
    t_out = np.empty(n_samp); e_out = np.empty(n_samp); tg_out = np.empty(n_samp)
    m_out = np.empty(n_samp); c_out = np.empty(n_samp)
    k = 0
    for step in range(n):
        t = step * dt
        k1 = rhs(y, t, p)
        k2 = rhs(y + 0.5 * dt * k1, t + 0.5 * dt, p)
        k3 = rhs(y + 0.5 * dt * k2, t + 0.5 * dt, p)
        k4 = rhs(y + dt * k3, t + dt, p)
        y = y + dt / 6.0 * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        for j in range(4):
            if y[j] < 0.0:
                y[j] = 0.0
            if y[j] > 50.0:
                y[j] = 50.0
        if step % sample_every == 0 and k < n_samp:
            t_out[k] = t; e_out[k] = y[0]; tg_out[k] = y[1]; m_out[k] = y[2]; c_out[k] = y[3]
            k += 1
    return t_out[:k], e_out[:k], tg_out[:k], m_out[:k], c_out[:k]


def default_params():
    p = np.zeros(N_P)
    p[P_INJURY] = 0.6; p[P_INJURY_T0] = 0.0; p[P_INJURY_DUR] = 2.0
    p[P_K_EPITHELIAL_TGF] = 0.8; p[P_K_SEN_TGF] = 0.8
    p[P_LATENT_ACT] = 0.30; p[P_TGF_CLEAR] = 0.9; p[P_K_TGF_MYO] = 0.8
    p[P_ECM_DEPOSIT] = 0.5; p[P_ECM_DEGRADATION] = 0.5
    p[P_K_STIFF_MYO] = 0.35; p[P_MYO_APOPTOSIS] = 0.6; p[P_K_EPI_REGEN] = 0.5
    p[P_SEN_RATE] = 0.15; p[P_ECM_THRESHOLD] = 1.0
    p[P_TGF_DECAY] = 0.35; p[P_DAMAGE_MAX] = 1.0; p[P_SEN_FEEDBACK] = 0.0
    p[P_MMP_INHIBIT] = 0.6; p[P_K_STIFF_ECM] = 2.5
    p[P_INJURY_SHAPE] = 1.0; p[P_K_MYO_SEN] = 0.0; p[P_TGF_BASAL] = 0.02
    p[P_STIFF_ECM] = 1.0
    return p


@njit(cache=True)
def simulate_intervention(p, p_after, t_switch, days=28.0, dt=0.01):
    """Integrate with a parameter switch at t = t_switch (therapeutic intervention).
    Returns final state (E, T, M, C) and the collagen trajectory (t, C)."""
    y = np.array([0.0, 0.02, 0.01, ECM0])
    n = int(days / dt)
    sample_every = max(1, int(round(0.1 / dt)))
    n_samp = n // sample_every + 1
    t_out = np.empty(n_samp); c_out = np.empty(n_samp); m_out = np.empty(n_samp)
    k = 0
    for step in range(n):
        t = step * dt
        pe = p if t < t_switch else p_after
        k1 = rhs(y, t, pe)
        k2 = rhs(y + 0.5 * dt * k1, t + 0.5 * dt, pe)
        k3 = rhs(y + 0.5 * dt * k2, t + 0.5 * dt, pe)
        k4 = rhs(y + dt * k3, t + dt, pe)
        y = y + dt / 6.0 * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        for j in range(4):
            if y[j] < 0.0:
                y[j] = 0.0
            if y[j] > 50.0:
                y[j] = 50.0
        if step % sample_every == 0 and k < n_samp:
            t_out[k] = t; c_out[k] = y[3]; m_out[k] = y[2]
            k += 1
    return t_out[:k], c_out[:k], m_out[:k], y[1], y[0]
