"""Virtual pancreatic β-cell: metabolic–electrical coupling and pulsatile insulin
secretion.

The model couples two modules:

  1. Glucose metabolism (glycolytic + mitochondrial stimulus-secretion coupling):
       G      intracellular glucose-6-phosphate / glycolytic flux
       ATP    ATP/ADP ratio (rises with glucose; controls K_ATP channels)
       Ca     cytosolic Ca2+ (enters through voltage-gated CaV1.2 during spikes)
  2. Membrane electrophysiology (modified bursting β-cell model, Magnus & Keizer 1998;
     Bertram/Chay-style):
       V      membrane potential
       n      K_ATP-channel open probability / inactivation gating (ATP-sensitive K+ channels)
       h, m   delayed-rectifier K+ and L-type Ca2+ channel gates (fast-activated)
       c      slow cytosolic Ca2+ that feeds back on K_ATP and on insulin granule exocytosis

Insulin secretion has two components:
  * first phase: release of a readily-releasable granule pool (RRP) triggered by the
    initial Ca2+ rise (K_ATP closure → depolarisation → Ca2+ influx)
  * second phase: sustained recruitment from a reserve pool, proportional to the
    average Ca2+ and potentiated by glucose metabolism (amplification pathway)

Channel parameters (K_ATP conductance, CaV1.2 conductance, K_v, K_Ca) are exposed so
that functional decline (channel remodelling) can be simulated.

Readouts over a 60-min glucose step (e.g. 5→11 mM):
  first-phase peak (fold), second-phase plateau, pulsatility index / oscillation
  period of Ca2+ and insulin, total insulin output.

RSI task: predict the *insulin secretion fitness* (total output + first-phase peak
+ pulsatility score) from ion-channel and metabolic parameters, i.e. the functional
decline phenotype of the β-cell.
"""
from __future__ import annotations

import numpy as np
from numba import njit

# parameter indices
(P_G_BASE, P_G_STEP, P_G_STEP_T, P_GCK_KM, P_VMAX_PFK, P_ATP_MAX, P_ATP_KM, P_ATP_KATP_KI,
 P_GLYCOLYSIS_GAIN, P_MITO_GAIN, P_GKATP_MAX, P_GKATP_KM_ATP, P_GCAL_MAX, P_GCAL_KM,
 P_GK_DR_MAX, P_GKCA_MAX, P_CA_PUMP, P_KCA_GAIN, P_CA_EXT, P_VOLT_REF,
 P_RRP_MAX, P_RRP_CA_HALF, P_RESERVE_RECRUIT, P_POTENTIATION, P_DECAY_RRP,
 P_BETA_TOTAL, P_SIM_MIN, P_SEED, P_CACOCH, P_UNUSED) = range(30)
N_P = 30

# Nernst / gating constants (β-cell, in mV)
VK = -75.0
VCa = 110.0
VNa = 50.0


@njit(cache=True)
def _inf(x, half, slope):
    return 1.0 / (1.0 + np.exp(-(x - half) / slope))


@njit(cache=True)
def glucose(t, p):
    """Step protocol: basal glucose P_G_BASE, raised to P_G_STEP at P_G_STEP_T min."""
    if t < p[P_G_STEP_T]:
        return p[P_G_BASE]
    return p[P_G_STEP]


@njit(cache=True)
def rhs(y, t, p):
    """State y = [V, n(Kv gate), m(Ca gate), h(Ca inactivation), c(Ca_i), atp, G6P, rrp, ins_out]."""
    V = y[0]; nk = y[1]; m = y[2]; h = y[3]; c = y[4]; atp = y[5]; g6p = y[6]; rrp = y[7]
    # ---- glucose metabolism -> ATP/ADP (steep Hill; glucokinase Km sets the glucose threshold)
    G = glucose(t, p)
    atp_inf = 0.55 + p[P_ATP_MAX] * (G ** 3) / (G ** 3 + p[P_GCK_KM] ** 3) * p[P_MITO_GAIN]
    datp = 0.30 * (atp_inf - atp)
    # glycolytic intermediate pool (for DNL-like readouts / metabolic fitness)
    dg6p = p[P_GLYCOLYSIS_GAIN] * (G - g6p) - 0.35 * g6p * G / (G + p[P_GCK_KM])
    # ---- K_ATP conductance: open fraction falls steeply as ATP rises
    k_atp_open = 1.0 / (1.0 + (atp / p[P_ATP_KATP_KI]) ** 3.0)
    I_kATP = p[P_GKATP_MAX] * k_atp_open * (V - VK)
    # ---- L-type Ca2+ (CaV1.2): fast activation, Ca-dependent inactivation
    m_inf = 1.0 / (1.0 + np.exp(-(V + 20.0) / 6.0))
    tau_m = 0.25
    dm = (m_inf - m) / tau_m
    h_inf = 1.0 / (1.0 + (c / 0.55) ** 2.0)
    tau_h = 400.0
    dh = (h_inf - h) / tau_h
    I_cal = p[P_GCAL_MAX] * m * h * (V - VCa)
    # ---- delayed-rectifier K+ (Kv2.1)
    n_inf = 1.0 / (1.0 + np.exp(-(V + 12.0) / 8.0))
    tau_n = 8.0
    dn = (n_inf - nk) / tau_n
    I_kdr = p[P_GK_DR_MAX] * nk * (V - VK)
    # ---- Ca-activated K+ (KCa3.1 / BK): opens as cytosolic Ca2+ rises -> terminates burst
    kca = c * c / (p[P_KCA_GAIN] * 0.22 * 0.22 + c * c)
    I_kca = p[P_GKCA_MAX] * kca * (V - VK)
    # ---- background non-selective leak
    I_leak = 0.025 * (V - (-35.0))
    Cm = 1.0
    dV = -(I_kATP + I_cal + I_kdr + I_kca + I_leak) / Cm
    # ---- cytosolic Ca2+: influx through CaV1.2 minus SERCA/PMCA extrusion
    J_in = -I_cal * 0.035
    J_pump = p[P_CA_PUMP] * c / (c + 0.15)
    dc = J_in - J_pump
    # ---- insulin secretion: RRP exocytosis (Ca-dependent) + reserve recruitment (amplification)
    exo = p[P_RRP_MAX] * rrp * c * c / (p[P_RRP_CA_HALF] ** 2 + c * c)
    drrp = p[P_RESERVE_RECRUIT] * (1.0 - rrp) * (0.15 + 0.85 * c / (c + 0.3)) * (0.3 + 0.7 * (atp / (atp + 1.5))) - exo * 0.8
    ins = exo * p[P_POTENTIATION] * (1.0 + 0.8 * atp / (atp + 2.0))
    return np.array([dV, dn, dm, dh, dc, datp, dg6p, drrp, ins])


@njit(cache=True)
def simulate(p, dt=0.05, total_min=60.0, warm_min=5.0):
    """Integrate from a resting state for warm_min at basal glucose, then continue to total_min.
    Returns (t_min, V, cai, atp, ins_rate, glucose) sampled every 0.1 min (6 s)."""
    y = np.array([-58.0, 0.05, 0.01, 1.0, 0.06, 0.9, p[P_G_BASE], 0.9, 0.0])
    n_warm = int(warm_min * 60.0 / dt)
    n_tot = int(total_min * 60.0 / dt)
    sample_every = max(1, int(round(0.1 * 60.0 / dt)))
    n_samp = n_tot // sample_every + 1
    t_out = np.empty(n_samp); v_out = np.empty(n_samp); c_out = np.empty(n_samp)
    a_out = np.empty(n_samp); i_out = np.empty(n_samp); g_out = np.empty(n_samp)
    k = 0
    for step in range(n_tot):
        t_min = step * dt / 60.0
        k1 = rhs(y, t_min, p)
        k2 = rhs(y + 0.5 * dt * k1, t_min + 0.5 * dt / 60.0, p)
        k3 = rhs(y + 0.5 * dt * k2, t_min + 0.5 * dt / 60.0, p)
        k4 = rhs(y + dt * k3, t_min + dt / 60.0, p)
        y2 = y + dt / 6.0 * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        # clamp non-negatives
        for j in range(9):
            if j != 0 and y2[j] < 0.0:
                y2[j] = 0.0
        if y2[4] > 50.0: y2[4] = 50.0
        if y2[5] > 30.0: y2[5] = 30.0
        if y2[0] > 80.0: y2[0] = 80.0
        if y2[0] < -120.0: y2[0] = -120.0
        if y2[7] > 1.0: y2[7] = 1.0
        # accumulate secretion over the interval (insulin rate -> per-min output)
        ins_rate = y[8] / dt * 0.0001 if False else y[8]
        y = y2
        if step % sample_every == 0 and k < n_samp:
            t_out[k] = t_min; v_out[k] = y[0]; c_out[k] = y[4]; a_out[k] = y[5]
            i_out[k] = y[8]; g_out[k] = glucose(t_min, p)
            k += 1
    return t_out[:k], v_out[:k], c_out[:k], a_out[:k], i_out[:k], g_out[:k]


def default_params():
    p = np.zeros(N_P)
    p[P_G_BASE] = 3.0; p[P_G_STEP] = 11.0; p[P_G_STEP_T] = 5.0
    p[P_GCK_KM] = 7.5; p[P_VMAX_PFK] = 1.0; p[P_ATP_MAX] = 4.6; p[P_ATP_KM] = 0.5
    p[P_ATP_KATP_KI] = 2.0; p[P_GLYCOLYSIS_GAIN] = 1.5; p[P_MITO_GAIN] = 1.0
    p[P_GKATP_MAX] = 0.11; p[P_GKATP_KM_ATP] = 2.4; p[P_GCAL_MAX] = 0.30; p[P_GCAL_KM] = 0.3
    p[P_GK_DR_MAX] = 0.45; p[P_GKCA_MAX] = 0.28; p[P_CA_PUMP] = 0.62; p[P_KCA_GAIN] = 1.0
    p[P_CA_EXT] = 1.0; p[P_VOLT_REF] = 0.0
    p[P_RRP_MAX] = 0.045; p[P_RRP_CA_HALF] = 0.35; p[P_RESERVE_RECRUIT] = 0.6; p[P_POTENTIATION] = 1.0
    p[P_DECAY_RRP] = 0.02; p[P_BETA_TOTAL] = 1.0; p[P_SIM_MIN] = 60.0; p[P_SEED] = 1
    p[P_CACOCH] = 1.0; p[P_UNUSED] = 0.0
    return p
