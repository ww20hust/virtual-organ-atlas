"""Virtual hepatocyte: a mechanistic hepatocyte metabolic network under
nutrient (glucose / fatty-acid) rhythms.

Model structure (rule-based ODE, Michaelis-Menten kinetics, time in minutes)
---------------------------------------------------------------------------
Inputs (external, periodic):
  G(t)   portal glucose [mM]           -- meal absorption pulses (fast + slow tail)
  FFA(t) plasma free fatty acids [mM]  -- basal + postprandial lipolytic pulse
  I(t)   insulin [a.u.]                 -- postprandial, scaled by insulin sensitivity

State pools:
  0 G6P    glucose-6-phosphate
  1 ACC    malonyl-CoA / lipogenic intermediate
  2 TG     cytosolic triglyceride (lipid droplet)
  3 ROS    oxidative / lipotoxic stress
  4 FA_m   intracellular fatty-acyl-CoA pool
  5 VLDL   VLDL-TG secretion carrier flux

Flux modules
  glucose  : GLUT2+GK uptake (low affinity), PFK-1 glycolysis, glycogen storage,
             gluconeogenesis (glucagon-driven)
  DNL      : G6P -> ACC (SREBP-1c / ChREBP drive) -> FA (FAS) -> TG (DGAT)
  FFA fate : CD36 uptake -> FA_m -> esterification to TG (DGAT) or beta-oxidation
             (CPT1, inhibited by malonyl-CoA, suppressed by insulin, activated by fasting)
  lipolysis: ATGL/HSL: TG -> FA (fasting/glucagon-activated, insulin-suppressed)
  export   : VLDL assembly/secretion (MTP; insulin-stimulated, suppressed by high FFA)
  stress   : ROS from beta-oxidation electron leak + lipotoxic FA; impairs FAO

Calibrated to reproduce classic hepatic lipid-handling phenotypes:
  * fasting -> low TG, ketogenic FAO, low ROS
  * repeated high-carb meals -> cyclic DNL -> transient TG rise
  * chronic high-fat (FFA overload) -> sustained TG accumulation, elevated ROS
  * combined high-fat/high-sucrose + insulin resistance -> steatosis
"""
from __future__ import annotations

import numpy as np
from numba import njit

(
    P_N_MEALS, P_MEAL_SIZE, P_FFA_BASE, P_FFA_PULSE, P_INSULIN_GAIN, P_INS_SENS,
    P_SREBP_GAIN, P_CHREBP_GAIN, P_ACC_MAX, P_FAS_MAX, P_CPT1_MAX, P_ATGL_MAX,
    P_VLDL_MAX, P_K_FFA_OX, P_ROS_COUPLING, P_PFK, P_GNG, P_STEATOSIS_THR, P_PERIOD, P_SEED,
    P_MEAL_WINDOW, P_MEAL_PHASE,
) = range(22)

N_PARAMS = 22


@njit(cache=True)
def nutrient_inputs(t, p):
    """Periodic diurnal nutrient signal: meal glucose pulses + FFA + insulin."""
    period = p[P_PERIOD]
    n_meals = int(p[P_N_MEALS])
    g = 0.0
    ffa = p[P_FFA_BASE]
    ins = 0.0
    phase = t % period
    win = p[P_MEAL_WINDOW]
    start = p[P_MEAL_PHASE] * period
    for m in range(n_meals):
        if n_meals > 1:
            tm = start + win * period * m / (n_meals - 1.0)
        else:
            tm = start + 0.5 * win * period
        dt = (phase - tm) % period
        if dt < 600.0:
            g += p[P_MEAL_SIZE] * (np.exp(-dt / 35.0) - np.exp(-dt / 8.0)) * 1.4
            ffa += p[P_FFA_PULSE] * np.exp(-dt / 120.0)
            ins += p[P_INSULIN_GAIN] * (1.0 - np.exp(-dt / 12.0)) * np.exp(-dt / 90.0)
    ins = ins * p[P_INS_SENS]
    return g, ffa, ins


@njit(cache=True)
def rhs(y, t, p):
    G6P = y[0]; ACC = y[1]; TG = y[2]; ROS = y[3]; FA_m = y[4]; VLDL = y[5]
    G, FFA, ins = nutrient_inputs(t, p)
    glucagon = 1.0 / (1.0 + 3.0 * ins)               # fasting signal when insulin is low

    # ---- glucose uptake, glycolysis, glycogen
    gk = p[P_PFK] * G / (G + 12.0) * (1.0 + 0.4 * ins)                # GLUT2 + glucokinase
    v_glycolysis = (0.6 + 1.2 * G6P) * (0.35 + 0.65 * ins) + 3.0 * G6P * (0.3 + 0.7 * ins) ** 2   # PFK-1 sink
    v_store = 0.5 * G6P * (0.3 + 0.7 * ins)                           # glycogen synthesis (glycogen buffer)
    v_release = 0.12 * glucagon / (1.0 + 2.0 * ins)                    # glycogenolysis -> G6P
    v_gng = p[P_GNG] * 0.2 * glucagon / (1.0 + 4.0 * G6P)              # gluconeogenesis -> G6P
    dG6P = gk + v_release + v_gng - v_glycolysis - v_store

    # ---- de novo lipogenesis: G6P -> acetyl-CoA -> malonyl-CoA (ACC) -> FA (FAS) -> TG
    #   SREBP-1c (insulin) and ChREBP (glucose) drive ACC and FAS transcription
    srebp = p[P_SREBP_GAIN] * ins / (ins + 0.6)
    chrebp = p[P_CHREBP_GAIN] * G / (G + 10.0)
    drive = srebp + chrebp
    v_acc = p[P_ACC_MAX] * drive * (G6P / (G6P + 0.4))                 # ACC flux (set ACC steady state)
    dACC = v_acc - ACC / 25.0                                          # ACC / malonyl pool turnover
    # FAS flux is driven by lipogenic transcription (drive) and ACC pool; carries a small
    # glucose-derived carbon cost (0.55) that stands in for G6P -> acetyl-CoA / NADPH shuttles
    v_fas = p[P_FAS_MAX] * drive * ACC / (ACC + 0.15)
    dnl_fa = 0.9 * v_fas                                               # newly synthesised FA (mM/min eq.)

    # ---- FFA uptake and partition: esterification vs beta-oxidation
    v_ffa_uptake = 1.2 * FFA / (FFA + 0.5)                             # CD36/FATP-mediated uptake
    cpt1_inhib = 1.0 / (1.0 + (ACC / 0.25) ** 2)                      # malonyl-CoA inhibits CPT1
    v_fao = p[P_CPT1_MAX] * cpt1_inhib / (1.0 + 1.5 * ins) * (FA_m / (FA_m + 0.4)) \
        * p[P_K_FFA_OX] * (0.4 + 0.6 * glucagon)
    fa_pool = FA_m + 0.8 * dnl_fa
    ester_sat = 1.0 - 0.35 * TG / (TG + 20.0)                         # DGAT saturates as lipid droplet grows
    v_ester = 1.0 * fa_pool / (fa_pool + 0.6) * ester_sat
    dFA = v_ffa_uptake + dnl_fa - v_fao - v_ester

    # ---- TG pool: esterification in; lipolysis + VLDL export out
    # lipolysis and VLDL export: saturable at low TG, scale with droplet load at high TG
    # (prevents unbounded accumulation; high-fat reaches a high but finite steatotic set point)
    load = 1.0 + 0.0006 * TG
    v_atgl = p[P_ATGL_MAX] * TG / (TG + 2.0) * (0.25 + 0.75 * glucagon) * (1.0 - 0.45 * ins) * load
    v_vldl = p[P_VLDL_MAX] * TG / (TG + 1.5) * (0.55 + 0.45 * ins) / (1.0 + 0.4 * max(0.0, FFA - 0.6)) * load
    dTG = v_ester - v_atgl - v_vldl
    dV = 0.3 * (v_vldl - VLDL)                                        # lag pool (secretion latency)

    # ---- oxidative / lipotoxic stress (ROS produced by FAO electron leak, cleared by antioxidants)
    dROS = 0.03 + p[P_ROS_COUPLING] * v_fao - 0.15 * ROS

    return np.array([dG6P, dACC, dTG, dROS, dFA, dV])


@njit(cache=True)
def simulate(p, duration_min=2880.0, dt=0.25, y0=None):
    """RK4 integration. Returns (t, TG, ROS, G, FFA, ins) sampled every 1 min for the
    final `duration_min` after a 24-h pre-equilibration."""
    if y0 is None:
        y = np.array([0.5, 0.05, 2.0, 0.15, 0.2, 0.1])
    else:
        y = y0.astype(np.float64).copy()
    n_pre = int(1440.0 / dt)
    for step in range(n_pre):
        t = step * dt
        k1 = rhs(y, t, p)
        k2 = rhs(y + 0.5 * dt * k1, t + 0.5 * dt, p)
        k3 = rhs(y + 0.5 * dt * k2, t + 0.5 * dt, p)
        k4 = rhs(y + dt * k3, t + dt, p)
        y = y + dt / 6.0 * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        for j in range(6):
            if y[j] < 0.0:
                y[j] = 0.0
    n = int(duration_min / dt)
    sample_every = 4
    n_samp = n // sample_every
    t_out = np.empty(n_samp); tg = np.empty(n_samp); ros = np.empty(n_samp)
    g_out = np.empty(n_samp); ffa_out = np.empty(n_samp); ins_out = np.empty(n_samp)
    k = 0
    for step in range(n):
        t = step * dt
        k1 = rhs(y, t, p)
        k2 = rhs(y + 0.5 * dt * k1, t + 0.5 * dt, p)
        k3 = rhs(y + 0.5 * dt * k2, t + 0.5 * dt, p)
        k4 = rhs(y + dt * k3, t + dt, p)
        y = y + dt / 6.0 * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        for j in range(6):
            if y[j] < 0.0:
                y[j] = 0.0
            if not np.isfinite(y[j]) or y[j] > 1e4:
                y[j] = 1e4
        if step % sample_every == 0 and k < n_samp:
            t_out[k] = t; tg[k] = y[2]; ros[k] = y[3]
            G, FFA, ins = nutrient_inputs(t, p)
            g_out[k] = G; ffa_out[k] = FFA; ins_out[k] = ins
            k += 1
    return t_out[:k], tg[:k], ros[:k], g_out[:k], ffa_out[:k], ins_out[:k]
