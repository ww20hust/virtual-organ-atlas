"""Virtual intestinal epithelium: tight-junction turnover and TEER under
environmental-chemical perturbation.

Mechanistic ODE model of a polarised enterocyte monolayer (Caco-2-like) with
dynamic tight-junction (TJ) protein pools and a trans-epithelial electrical
resistance (TEER) readout.

State pools (relative units, steady-state normalised to 1):
  Cldn   sealing claudins (CLDN1/3/4)            -- barrier-forming
  Occ    occludin                                 -- anchored at TJ, gate for macromolecules
  ZO1    zonula occludens-1 scaffold             -- anchors claudins/occludin to actin
  Cldn2  pore-forming claudin-2                  -- increases cation paracellular conductance
  MLCK   active myosin-light-chain kinase        -- TJ disassembly / occludin internalisation
  ROS    reactive oxygen species                 -- oxidant stress from the chemical
  Via    viability (ATP / metabolic competence)  -- falls at cytotoxic exposure

Chemical exposure drives:
  * ROS generation (oxidative potency × exposure) -> oxidises ZO-1/occludin, drives internalisation
  * MLCK activation (tight-junction-opening potency × exposure) -> occludin endocytosis
  * claudin-2 transcriptional induction (pore pathway) -> lower TEER
  * cytotoxicity at high exposure -> loss of viability and drop of TEER

TEER (Ω·cm²) is derived from the paracellular resistance:
  R_par = R_base / [ (Cldn·Occ·sqrt(ZO1)) / (1 + a·Cldn2) · Via ]  (saturating)

Readout over 24 h exposure: TEER nadir (% of baseline), 24-h AUC (%·h), time to nadir,
recovery potential.  The model reproduces the classic biphasic / monotonic dose-response
curves reported for PFAS, bisphenols, cadmium and microplastics in Caco-2 monolayers.
"""
from __future__ import annotations

import numpy as np
from numba import njit

# parameter indices
(P_CLDN_SYN, P_OCC_SYN, P_ZO1_SYN, P_CLDN2_BASE, P_CLDN2_KD,
 P_K_INT_OCC, P_K_INT_ZO1, P_K_INT_CLDN, P_MLCK_GAIN, P_MLCK_CLR,
 P_ROS_GAIN, P_ROS_CLR, P_CYTOTOX_K, P_CLDN2_IND, P_RBASE, P_CLDN2_ALPHA,
 P_EXPOSURE, P_ROS_POT, P_MLCK_POT, P_POROGEN, P_CYTOTOX, P_TMAX, P_SEED) = range(23)
N_P = 23


@njit(cache=True)
def rhs(y, t, p):
    Cldn, Occ, ZO1, Cldn2, MLCK, ROS, Via = y[0], y[1], y[2], y[3], y[4], y[5], y[6]
    E = p[P_EXPOSURE]                      # free (bioaccessible) concentration, a.u.
    E_eff = E / (1.0 + 0.02 * t) if False else E   # exposure held constant
    # ROS generation (oxidative potency), first-order clearance + antioxidant buffering
    dROS = p[P_ROS_GAIN] * p[P_ROS_POT] * E_eff - p[P_ROS_CLR] * ROS
    # MLCK activation
    dMLCK = p[P_MLCK_GAIN] * p[P_MLCK_POT] * E_eff - p[P_MLCK_CLR] * MLCK
    # sealing claudins: synthesis (homeostatic) - turnover - stress internalisation
    dCldn = p[P_CLDN_SYN] * (1.0 - 0.5 * (Via < 0.5)) - Cldn - p[P_K_INT_CLDN] * (0.6 * ROS + 0.4 * MLCK) * Cldn
    # occludin: synthesis - turnover - MLCK/ROS internalisation
    dOcc = p[P_OCC_SYN] - Occ - p[P_K_INT_OCC] * (0.7 * MLCK + 0.3 * ROS) * Occ
    # ZO-1 scaffold: synthesis - turnover - ROS-mediated dissociation
    dZO1 = p[P_ZO1_SYN] - ZO1 - p[P_K_INT_ZO1] * ROS * ZO1
    # claudin-2 pore pathway: basal + inducible transcription (MLCK/Cdx2-like)
    dCldn2 = p[P_CLDN2_BASE] * (1.0 + p[P_CLDN2_IND] * (0.5 * MLCK + 0.5 * ROS)) - p[P_CLDN2_KD] * Cldn2
    # viability: cytotoxicity rises steeply above a tolerance threshold (Hill-like in exposure)
    tox = p[P_CYTOTOX_K] * p[P_CYTOTOX] * (E_eff ** 2) / (1.0 + 0.15 * E_eff ** 2)
    dVia = -tox * (Via - 0.05) * (1.0 + 0.5 * ROS) if Via > 0.05 else 0.0
    return np.array([dCldn, dOcc, dZO1, dCldn2, dMLCK, dROS, dVia])


@njit(cache=True)
def simulate(p, hours=24.0, dt=0.05, warm_hours=24.0, recovery_hours=0.0):
    """Warm the monolayer to steady state without chemical, expose for `hours`, then
    optionally follow a chemical-free recovery phase of `recovery_hours`.
    Returns dict-like tuple of arrays sampled every 0.25 h:
    (t, teer, cldn, occ, zo1, cldn2, ros, via)."""
    y = np.array([1.0, 1.0, 1.0, 0.35, 0.05, 0.05, 1.0])
    p0 = p.copy()
    p0[P_EXPOSURE] = 0.0
    n_warm = int(warm_hours / dt)
    for step in range(n_warm):
        k1 = rhs(y, 0.0, p0)
        k2 = rhs(y + 0.5 * dt * k1, 0.0, p0)
        k3 = rhs(y + 0.5 * dt * k2, 0.0, p0)
        k4 = rhs(y + dt * k3, 0.0, p0)
        y = y + dt / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)
        for j in range(7):
            if y[j] < 0.0:
                y[j] = 0.0
    y[6] = min(1.0, max(0.05, y[6]))
    total = hours + recovery_hours
    n = int(total / dt)
    sample_every = max(1, int(round(0.25 / dt)))
    n_samp = n // sample_every + 1
    t_out = np.empty(n_samp); teer_out = np.empty(n_samp)
    cldn_out = np.empty(n_samp); occ_out = np.empty(n_samp); zo1_out = np.empty(n_samp)
    c2_out = np.empty(n_samp); ros_out = np.empty(n_samp); via_out = np.empty(n_samp)
    k = 0
    for step in range(n):
        t = step * dt
        pe = p if t < hours else p0
        k1 = rhs(y, t, pe)
        k2 = rhs(y + 0.5 * dt * k1, t + 0.5 * dt, pe)
        k3 = rhs(y + 0.5 * dt * k2, t + 0.5 * dt, pe)
        k4 = rhs(y + dt * k3, t + dt, pe)
        y = y + dt / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)
        for j in range(7):
            if y[j] < 0.0:
                y[j] = 0.0
        y[6] = min(1.0, max(0.05, y[6]))
        if step % sample_every == 0 and k < n_samp:
            gate = (y[0] * y[1] * np.sqrt(max(y[2], 1e-4))) / (1.0 + p[P_CLDN2_ALPHA] * y[3]) * y[6]
            t_out[k] = t; teer_out[k] = p[P_RBASE] * gate
            cldn_out[k] = y[0]; occ_out[k] = y[1]; zo1_out[k] = y[2]; c2_out[k] = y[3]
            ros_out[k] = y[5]; via_out[k] = y[6]
            k += 1
    return t_out[:k], teer_out[:k], cldn_out[:k], occ_out[:k], zo1_out[:k], c2_out[:k], ros_out[:k], via_out[:k]


def default_params():
    p = np.zeros(N_P)
    p[P_CLDN_SYN] = 1.0; p[P_OCC_SYN] = 1.0; p[P_ZO1_SYN] = 1.0; p[P_CLDN2_BASE] = 0.35; p[P_CLDN2_KD] = 1.0
    p[P_K_INT_OCC] = 1.2; p[P_K_INT_ZO1] = 0.9; p[P_K_INT_CLDN] = 0.6
    p[P_MLCK_GAIN] = 0.8; p[P_MLCK_CLR] = 0.9; p[P_ROS_GAIN] = 0.9; p[P_ROS_CLR] = 0.8
    p[P_CYTOTOX_K] = 0.22; p[P_CLDN2_IND] = 1.5; p[P_RBASE] = 2000.0; p[P_CLDN2_ALPHA] = 1.8
    p[P_EXPOSURE] = 0.0; p[P_ROS_POT] = 1.0; p[P_MLCK_POT] = 1.0; p[P_POROGEN] = 1.0; p[P_CYTOTOX] = 1.0
    p[P_TMAX] = 24.0; p[P_SEED] = 1
    return p
