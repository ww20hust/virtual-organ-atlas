"""Virtual oocyte: mechanochemical model of meiotic spindle assembly and
chromosome segregation fidelity.

The model has two linked layers:

1. Spindle mechanics (deterministic, per oocyte)
     Microtubule mass M  : nucleation (Ran-GTP/chromatin-driven) − catastrophe; oxidative
                           stress destabilises microtubules (increased catastrophe) and
                           depolymerises the spindle.
     Spindle length L    : set by the balance of kinesin-5 (Eg5, outward) and dynein
                           (inward) sliding forces; both motors are ROS-sensitive.
     Tension per kinetochore pair: proportional to microtubule mass and spindle
     geometry (inter-kinetochore stretch); weakened by oxidative damage to the
     spindle and by reduced cohesion protection.

2. Kinetochore–microtubule attachment state machine (stochastic, per chromosome)
     States: 0 unattached, 1 monotelic, 2 syntelic (both sisters to one pole),
             3 merotelic (one kinetochore attached to both poles — the dominant
             oocyte error), 4 amphitelic (bioriented, under tension)
     Transitions (per time step):
       unattached → monotelic       k_att · M
       monotelic  → amphitelic      k_bi · M · (1 + tension_gain)
       monotelic  → syntelic        k_syn
       monotelic  → merotelic       k_mero · L_factor · ROS_factor
       syntelic   → unattached      k_corr · AuroraB · (1 − τ/τ*)
       merotelic  → monotelic       k_corr · AuroraB · (1 − 0.5·τ/τ*)   (partial correction)
       amphitelic → unattached      k_err · (1 − τ/τ*)   (tension-sensitive Aurora B)
     Tension τ is the normalised stretch of the bivalent, computed from M and L.

3. Spindle assembly checkpoint (SAC) and anaphase onset
     Time to anaphase = time when all chromosomes reach amphitelic with τ > τ_SAC,
     but with a finite SAC strength: a fraction of oocytes undergo precocious anaphase
     (SAC slippage) before full biorientation, with hazard increasing as SAC weakens.
     At anaphase, chromosomes still in error states (merotelic, syntelic, unattached)
     mis-segregate with state-specific probabilities, producing aneuploid oocytes.

Readouts (averaged over `n_oocytes` virtual oocytes per condition):
  * aneuploidy probability (fraction of oocytes with ≥1 segregation error)
  * mean error-free biorientation time
  * spindle length, spindle microtubule mass, mean kinetochore tension
  * fraction of oocytes with merotelic attachments at anaphase

Parameters that vary across scenarios: oxidative stress level, microtubule
nucleation, catastrophe rate, kinesin-5 activity, dynein activity, Aurora B
activity, SAC strength, cohesion protection, mero rate, tension sensitivity.
"""
from __future__ import annotations

import numpy as np
from numba import njit

(P_ROS, P_NUC, P_CATA, P_EG5, P_DYNEIN, P_AURORA, P_SAC, P_COHESIN, P_K_ATT, P_K_BI,
 P_K_SYN, P_K_MERO, P_K_CORR, P_K_ERR, P_TAU_SAC, P_P_LAG, P_P_SYN_MIS, P_TENSION_GAIN,
 P_SPINDLE_L0, P_MT0, P_SEED, P_MAX_WAIT, P_N_CHROM) = range(23)
N_P = 23
N_CHROM = 12          # chromosome pairs tracked per oocyte (scaled mouse-like; human = 23)
N_OOCYTES = 200       # virtual oocytes per condition


@njit(cache=True)
def _u(s):
    x = s[0]
    x ^= (x << 13) & 0xFFFFFFFF
    x ^= (x >> 17) & 0xFFFFFFFF
    x ^= (x << 5) & 0xFFFFFFFF
    s[0] = x & 0x7FFFFFFF
    if s[0] == 0:
        s[0] = 2463534242
    return (s[0] & 0xFFFFFF) / 16777216.0


@njit(cache=True)
def spindle_steady(p):
    """Mechanochemical steady state of the spindle under oxidative stress p[P_ROS] in [0,2]."""
    ros = p[P_ROS]
    # microtubule mass: nucleation / catastrophe balance; ROS raises catastrophe
    M = p[P_MT0] * p[P_NUC] / (1.0 + p[P_CATA] * (0.35 + 0.75 * ros) + 0.25 * ros * ros)
    # spindle length: Eg5 outward vs dynein inward; ROS weakens both but more strongly Eg5
    eg5 = p[P_EG5] * (1.0 - 0.22 * ros)
    dynein = p[P_DYNEIN] * (1.0 - 0.08 * ros)
    L = p[P_SPINDLE_L0] * (0.55 + 0.45 * eg5 / (eg5 + 0.35 * dynein + 1e-3))
    # tension per kinetochore pair: microtubule mass × geometry × cohesion protection, damaged by ROS
    tau_max = (M / (M + 0.45)) * (L / (L + 0.4)) * p[P_COHESIN] * (1.0 - 0.22 * ros) * (1.0 + p[P_TENSION_GAIN])
    return M, L, tau_max


@njit(cache=True)
def run_oocyte(p, seed):
    """Simulate one virtual oocyte. Returns (aneuploid, n_mis, n_mero, n_syn, n_unatt, bi_time, M, L, tau_max)."""
    s = np.empty(1, np.int64)
    s[0] = (seed * 2654435761 + 12345) & 0x7FFFFFFF
    if s[0] == 0: s[0] = 1
    M, L, tau_max = spindle_steady(p)
    ros = p[P_ROS]
    n = N_CHROM
    state = np.zeros(n, np.int64)          # 0 unattached,1 mono,2 syntelic,3 merotelic,4 amphitelic
    n_steps = 400
    dt = 1.0
    k_att = p[P_K_ATT] * M
    k_bi = p[P_K_BI] * M
    k_syn = p[P_K_SYN] * (0.6 + 0.5 * ros)
    k_mero = p[P_K_MERO] * (0.5 + L) * (0.5 + 0.9 * ros)
    k_corr = p[P_K_CORR] * p[P_AURORA] * (1.0 - 0.18 * ros)
    k_err = p[P_K_ERR] * (1.0 + 0.5 * ros)
    # tension per state (fraction of tau_max)
    tau_state = np.array([0.0, 0.10, 0.18, 0.42, 1.0])
    sac_strength = p[P_SAC] * (1.0 - 0.25 * ros)
    tau_sac = p[P_TAU_SAC] * 0.6 * tau_max
    anaphase = False
    bi_time = -1.0
    # heterogenous SAC slippage hazard: increases as SAC strength falls
    slip_hazard = 0.004 * (1.0 / (0.2 + sac_strength)) * (0.5 + 0.8 * ros)
    for step in range(n_steps):
        t = step * dt
        # ---- attachment state transitions
        for i in range(n):
            st = state[i]
            tau = tau_state[st] * tau_max
            u = _u(s)
            if st == 0:
                if u < k_att * dt:
                    state[i] = 1
            elif st == 1:
                if u < k_bi * dt:
                    state[i] = 4
                elif u < k_bi * dt + k_syn * dt:
                    state[i] = 2
                elif u < k_bi * dt + k_syn * dt + k_mero * dt * 0.35:
                    state[i] = 3
            elif st == 2:
                if u < k_corr * dt * max(0.05, 1.0 - tau / tau_sac):
                    state[i] = 0
            elif st == 3:
                if u < k_corr * dt * 0.6 * max(0.05, 1.0 - 0.5 * tau / tau_sac):
                    state[i] = 1
            elif st == 4:
                if u < k_err * dt * max(0.0, 1.0 - tau / tau_sac) * 0.5:
                    state[i] = 0
                    # merotelic attachments can arise from erroneous re-attachment
                    if _u(s) < 0.10 * (0.5 + ros):
                        state[i] = 3
        # ---- SAC checkpoint: all chromosomes amphitelic with tension?
        all_ok = True
        n_bad = 0
        for i in range(n):
            if state[i] != 4:
                all_ok = False
                n_bad += 1
        if all_ok and bi_time < 0.0:
            bi_time = t
        # anaphase onset: checkpoint satisfied (or SAC slippage before full biorientation)
        if all_ok:
            anaphase = True
            break
        if n_bad > 0 and _u(s) < slip_hazard * (1.0 + 0.15 * n_bad) * dt:
            # precocious anaphase: only allowed if at least half of chromosomes engaged
            engaged = 0
            for i in range(n):
                if state[i] > 0:
                    engaged += 1
            if engaged >= n // 2:
                anaphase = True
                break
    # ---- anaphase: mis-segregation of chromosomes not properly bioriented
    n_mis = 0; n_mero = 0; n_syn = 0; n_unatt = 0
    for i in range(n):
        st = state[i]
        if st == 4:
            # even bioriented chromosomes can mis-segregate if cohesion protection is weak (age-like)
            if _u(s) < 0.02 * (1.0 - p[P_COHESIN]):
                n_mis += 1
            continue
        if st == 3:
            n_mero += 1
            if _u(s) < p[P_P_LAG] * (0.6 + 0.4 * ros):
                n_mis += 1
        elif st == 2:
            n_syn += 1
            if _u(s) < p[P_P_SYN_MIS]:
                n_mis += 1
        elif st == 0:
            n_unatt += 1
            n_mis += 1                    # unattached chromatid mis-segregates randomly
        elif st == 1:
            if _u(s) < 0.6:
                n_mis += 1
    aneuploid = 1 if n_mis > 0 else 0
    if bi_time < 0.0:
        bi_time = float(n_steps)          # never reached full biorientation (timeout)
    return aneuploid, n_mis, n_mero, n_syn, n_unatt, bi_time, M, L, tau_max


@njit(cache=True)
def simulate(p, n_oocytes=N_OOCYTES):
    """Simulate a population of virtual oocytes under one parameter set.
    Returns aggregate readouts + per-oocyte aneuploid count."""
    n = int(n_oocytes)
    aneu = np.zeros(n); mis = np.zeros(n); mero = np.zeros(n); syn = np.zeros(n); unatt = np.zeros(n)
    bit = np.zeros(n); ms = np.zeros(n); ls = np.zeros(n); taus = np.zeros(n)
    seed0 = int(p[P_SEED])
    for k in range(n):
        a, nm, nmo, ns, nu, bt, M, L, tau = run_oocyte(p, seed0 + k * 7919 + 13)
        aneu[k] = a; mis[k] = nm; mero[k] = nmo; syn[k] = ns; unatt[k] = nu; bit[k] = bt
        ms[k] = M; ls[k] = L; taus[k] = tau
    return aneu, mis, mero, syn, unatt, bit, ms, ls, taus


def default_params():
    p = np.zeros(N_P)
    p[P_ROS] = 0.25; p[P_NUC] = 1.0; p[P_CATA] = 1.0; p[P_EG5] = 1.0; p[P_DYNEIN] = 1.0
    p[P_AURORA] = 1.0; p[P_SAC] = 1.0; p[P_COHESIN] = 1.0
    p[P_K_ATT] = 0.55; p[P_K_BI] = 0.30; p[P_K_SYN] = 0.045; p[P_K_MERO] = 0.012
    p[P_K_CORR] = 0.22; p[P_K_ERR] = 0.03; p[P_TAU_SAC] = 0.55; p[P_P_LAG] = 0.55; p[P_P_SYN_MIS] = 0.85
    p[P_TENSION_GAIN] = 0.25; p[P_SPINDLE_L0] = 1.0; p[P_MT0] = 1.0; p[P_SEED] = 1
    p[P_MAX_WAIT] = 400.0; p[P_N_CHROM] = N_CHROM
    return p
