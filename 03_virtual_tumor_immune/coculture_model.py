"""Virtual tumour–immune co-culture: a rule-based agent-based model (ABM).

A well-mixed virtual co-culture of tumour cells and CD8+ cytotoxic T lymphocytes
(CTLs).  Each tumour cell carries a discrete *phenotype state* that switches
stochastically under microenvironmental signals; each T cell carries activity and
exhaustion state.  The rules encode canonical immuno-oncology mechanisms:

Tumour cell states
  0 PROLIF   proliferative, MHC-I high, PD-L1 low
  1 STEM     slow-cycling stem-like, MHC-I moderate, plastic
  2 AG_DOWN  antigen-presentation loss (MHC-I/B2M low; IFN-γ resistant)
  3 IMM_SUP  immunosuppressive (PD-L1 high, TGF-β/IL-10 secretion, IDO)
  4 MES      mesenchymal / dedifferentiated, resistant to killing

T-cell rules
  * antigen recognition = avidity * MHC-I * state-MHC factor * antigen-present fraction
  * checkpoint brake: PD-1/PD-L1 engagement divides killing efficacy by (1 + k * PD-L1);
    anti-PD-1 blockade (PD1_BLOCK -> 1) removes the brake
  * exhaustion accumulates with chronic antigen stimulation and is partly relieved by
    checkpoint blockade; exhausted T cells kill less
  * IFN-γ released on killing upregulates MHC-I on neighbours but also induces PD-L1
    (adaptive immune resistance)

Readout over a 72-h virtual co-culture:
  * immune escape index (primary): surviving tumour log-fold change weighted by
    escape-prone state composition (immunosuppressive, antigen-down, mesenchymal)
  * killing efficiency, final composition, T-cell exhaustion

RSI task: predict the immune escape index from baseline co-culture features
(T-cell quality, antigen load, checkpoint tone, tumour composition).  The evolved
twin is then used to rank *state-combination* escape niches for organoid validation.
"""
from __future__ import annotations

import numpy as np
from numba import njit

(P_TUMOR_N, P_T_N, P_AVIDITY, P_PD1_BLOCK, P_IFN_GAMMA, P_TGFB, P_PDL1_BASE,
 P_MHC_BASE, P_EXHAUST_RATE, P_AG_PRESENT, P_STRESS, P_HOURS, P_SEED,
 P_KILL_RATE, P_PROLIFF, P_FRAC_IMMSUP, P_FRAC_STEM, P_FRAC_AGDOWN, P_FRAC_MES) = range(19)
N_P = 19

PROLIF, STEM, AG_DOWN, IMM_SUP, MES = 0, 1, 2, 3, 4
STATE_NAMES = ["Proliferative", "Stem-like", "Antigen-down", "Immunosuppressive", "Mesenchymal"]


@njit(cache=True)
def _u(rng_state):
    x = rng_state[0]
    x ^= (x << 13) & 0xFFFFFFFF
    x ^= (x >> 17) & 0xFFFFFFFF
    x ^= (x << 5) & 0xFFFFFFFF
    rng_state[0] = x & 0x7FFFFFFF
    if rng_state[0] == 0:
        rng_state[0] = 12345
    return (rng_state[0] & 0xFFFFFF) / 16777216.0


@njit(cache=True)
def simulate(p):
    """Run the virtual co-culture and return summary readouts."""
    rng = np.empty(1, np.int64)
    rng[0] = (int(p[P_SEED]) * 2654435761 + 12345) % 0x7FFFFFFF + 1

    n_tum = int(p[P_TUMOR_N])
    n_t = int(p[P_T_N])
    hours = int(p[P_HOURS])
    n_tmax = n_tum * 3

    state = np.zeros(n_tum, np.int64)
    alive = np.ones(n_tum, np.bool_)
    mhc = np.empty(n_tum)
    pdl1 = np.empty(n_tum)
    # initial composition driven by explicit fractions (escape niches can be enriched)
    f_imm = p[P_FRAC_IMMSUP]
    f_stem = p[P_FRAC_STEM]
    f_ag = p[P_FRAC_AGDOWN]
    f_mes = p[P_FRAC_MES]
    for i in range(n_tum):
        u = _u(rng)
        if u < f_imm:
            state[i] = IMM_SUP
        elif u < f_imm + f_ag:
            state[i] = AG_DOWN
        elif u < f_imm + f_ag + f_mes:
            state[i] = MES
        elif u < f_imm + f_ag + f_mes + f_stem:
            state[i] = STEM
        else:
            state[i] = PROLIF
        v = p[P_MHC_BASE] * (0.6 + 0.8 * _u(rng))
        mhc[i] = min(1.5, max(0.0, v))
        v = p[P_PDL1_BASE] * (0.5 + 1.0 * _u(rng))
        pdl1[i] = min(1.5, max(0.0, v))

    T_exh = np.empty(n_t)
    T_act = np.empty(n_t)
    for j in range(n_t):
        T_exh[j] = min(1.0, max(0.0, p[P_EXHAUST_RATE] * (0.4 + 0.9 * _u(rng))))
        T_act[j] = 0.6 + 0.4 * _u(rng)

    # per-state properties
    kill_sus = np.array([1.0, 0.55, 0.18, 0.45, 0.5])
    prolif_rate = np.array([0.022, 0.006, 0.014, 0.012, 0.008])
    mhc_factor = np.array([1.0, 0.70, 0.10, 0.75, 0.55])
    pdl1_state = np.array([0.5, 0.6, 0.15, 1.5, 0.9])
    tgfb_state = np.array([0.0, 0.0, 0.0, 1.0, 0.35])

    killed_total = 0
    for hour in range(hours):
        # ---- microenvironment
        n_al = 0
        imm_n = 0
        for i in range(n_tum):
            if alive[i]:
                n_al += 1
                if state[i] == IMM_SUP:
                    imm_n += 1
        tgfb = p[P_TGFB] * 0.15 + 0.5 * imm_n / max(1, n_al)
        ifn = p[P_IFN_GAMMA] * 0.4 / (1.0 + tgfb)
        block = p[P_PD1_BLOCK]

        # ---- T-cell state
        for j in range(n_t):
            # exhaustion rises with chronic stimulation (tumour burden) and falls with rest/blockade
            drive = 0.010 * (1.0 + 0.9 * p[P_EXHAUST_RATE]) * (n_al / float(n_tum)) * (1.0 - 0.8 * block)
            T_exh[j] = min(1.0, max(0.0, T_exh[j] + drive - 0.018 * block))
            T_act[j] = max(0.05, (1.0 - 0.80 * T_exh[j] * (1.0 - 0.7 * block)) * (1.0 + 0.5 * ifn))

        # ---- killing: each T cell samples up to 2 alive tumour cells per hour
        if n_al > 0 and n_t > 0:
            for j in range(n_t):
                for _c in range(3):
                    i = int(_u(rng) * n_tum)
                    if not alive[i]:
                        continue
                    recog = p[P_AVIDITY] * mhc[i] * mhc_factor[state[i]] * p[P_AG_PRESENT]
                    if recog <= 0.02:
                        continue
                    checkpoint = pdl1[i] * pdl1_state[state[i]] * (1.0 - 0.92 * block)
                    # TGF-β suppresses effector function
                    eff = recog * T_act[j] * kill_sus[state[i]] * p[P_KILL_RATE] / (1.0 + 2.2 * checkpoint) / (1.0 + 1.2 * tgfb)
                    if eff > 0.01 and _u(rng) < eff:
                        alive[i] = False
                        killed_total += 1
                        n_al -= 1
                        # killing releases IFN-γ: adaptive MHC-I upregulation and PD-L1 induction
                        if _u(rng) < 0.6:
                            k = int(_u(rng) * n_tum)
                            if alive[k]:
                                mhc[k] = min(1.5, mhc[k] + 0.05 * ifn)
                                pdl1[k] = min(1.5, pdl1[k] + 0.03 * (0.4 + ifn))
        # ---- tumour state switching and proliferation
        n_now = 0
        for i in range(n_tum):
            if alive[i]:
                n_now += 1
        cap = max(0.0, 1.0 - n_now / float(n_tmax))
        births = 0
        for i in range(n_tum):
            if not alive[i]:
                continue
            u = _u(rng)
            st = state[i]
            if st == PROLIF:
                if u < 0.010 * (1.0 + tgfb):
                    state[i] = IMM_SUP
                elif u < 0.020:
                    state[i] = STEM
            elif st == STEM:
                if u < 0.010 + 0.012 * tgfb:
                    state[i] = MES
                elif u < 0.022:
                    state[i] = PROLIF
            elif st == IMM_SUP:
                if u < 0.010:
                    state[i] = PROLIF
            elif st == MES:
                if u < 0.010:
                    state[i] = STEM
            elif st == AG_DOWN:
                if u < 0.006:
                    state[i] = STEM
            # de-differentiation / antigen loss under immune pressure
            if state[i] == PROLIF and mhc[i] < 0.30 and _u(rng) < 0.015 * (1.0 - 0.6 * block):
                state[i] = AG_DOWN
            # IFN-γ can rescue antigen presentation in AG_DOWN
            if state[i] == AG_DOWN and _u(rng) < 0.010 * ifn * p[P_AG_PRESENT]:
                state[i] = PROLIF
            pr = prolif_rate[state[i]] * p[P_PROLIFF] * cap * (1.0 - 0.35 * p[P_STRESS])
            if pr > 0.0 and _u(rng) < pr and n_now + births < n_tmax:
                for k in range(n_tum):
                    if not alive[k]:
                        alive[k] = True
                        state[k] = state[i]
                        mhc[k] = mhc[i] * 0.95
                        pdl1[k] = pdl1[i] * 0.95
                        births += 1
                        break

    # ---- readouts
    surv = 0
    comp = np.zeros(5)
    for i in range(n_tum):
        if alive[i]:
            surv += 1
            comp[state[i]] += 1.0
    if surv > 0:
        comp = comp / surv
    alive_frac = surv / float(n_tum)
    # log-fold survival relative to a fully killed culture; bounded, smooth
    #   escape = log10(surv / n_tum + 0.02) shifted to be >= 0
    log_surv = np.log((surv + 1.0) / (n_tum * 0.25))
    escape = log_surv + 0.9 * comp[IMM_SUP] + 0.8 * comp[AG_DOWN] + 0.5 * comp[MES] + 0.3 * comp[STEM]
    mean_exh = 0.0
    for j in range(n_t):
        mean_exh += T_exh[j]
    mean_exh = mean_exh / max(1, n_t)
    return alive_frac, escape, comp, mean_exh, killed_total, tgfb
