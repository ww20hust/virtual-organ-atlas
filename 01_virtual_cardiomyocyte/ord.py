"""Numba-accelerated O'Hara-Rudy dynamic (ORd) human ventricular cardiomyocyte.

Re-implemented from the published model formulation:
  O'Hara T, Virag L, Varro A, Rudy Y. "Simulation of the undiseased human cardiac
  ventricular action potential: model formulation and experimental validation."
  PLoS Comput Biol. 2011;7(5):e1002061.  doi:10.1371/journal.pcbi.1002061

State vector (41 variables, same order as the published model):
  v, nai, nass, ki, kss, cai, cass, cansr, cajsr,
  m, hf, hs, j, hsp, jp, mL, hL, hLp, a, iF, iS, ap, iFp, iSp,
  d, ff, fs, fcaf, fcas, jca, nca, ffp, fcafp,
  xrf, xrs, xs1, xs2, xk1, Jrelnp, Jrelp, CaMKt

All ionic currents in uA/uF, voltages in mV, time in ms, concentrations in mM.
The model exposes conductance / calcium-handling multipliers (``P_*`` constants)
so that ion-channel gene variants can be simulated by changing one or more of them.
"""
from __future__ import annotations

import numpy as np
from numba import njit

# ---- parameter indices for the multiplier vector -----------------------------
CELLTYPE, GNA_M, GNAL_M, GTO_M, PCA_M, GKR_M, GKS_M, GK1_M, GNCX_M, PNAK_M, \
    GKB_M, PNAB_M, PCAB_M, GPCA_M, RYR_M, SERCA_M, STIM_AMP, STIM_DUR, STIM_T0 = range(19)
N_PARAMS = 19

PARAM_DEFAULT = np.zeros(N_PARAMS)
PARAM_DEFAULT[CELLTYPE] = 1.0     # epicardial
PARAM_DEFAULT[GNA_M:GKB_M + 1] = 1.0
PARAM_DEFAULT[PNAB_M:GPCA_M + 1] = 1.0
PARAM_DEFAULT[RYR_M] = 1.0
PARAM_DEFAULT[SERCA_M] = 1.0
PARAM_DEFAULT[STIM_AMP] = -80.0
PARAM_DEFAULT[STIM_DUR] = 0.5
PARAM_DEFAULT[STIM_T0] = 0.0


@njit(cache=True, fastmath=False)
def rhs(x, t, p):
    """Right-hand side of the ORd model."""
    v = x[0]; nai = x[1]; nass = x[2]; ki = x[3]; kss = x[4]
    cai = x[5]; cass = x[6]; cansr = x[7]; cajsr = x[8]
    m = x[9]; hf = x[10]; hs = x[11]; j = x[12]; hsp = x[13]; jp = x[14]
    mL = x[15]; hL = x[16]; hLp = x[17]
    a = x[18]; iF = x[19]; iS = x[20]; ap = x[21]; iFp = x[22]; iSp = x[23]
    d = x[24]; ff = x[25]; fs = x[26]; fcaf = x[27]; fcas = x[28]; jca = x[29]; nca = x[30]
    ffp = x[31]; fcafp = x[32]
    xrf = x[33]; xrs = x[34]; xs1 = x[35]; xs2 = x[36]; xk1 = x[37]
    Jrelnp = x[38]; Jrelp = x[39]; CaMKt = x[40]

    celltype = 0
    if p[CELLTYPE] >= 1.0 and p[CELLTYPE] <= 2.0:
        celltype = int(p[CELLTYPE] + 0.5)

    # physical constants
    R = 8314.0
    T = 310.0
    F = 96485.0
    nao = 140.0
    cao = 1.8
    ko = 5.4

    # cell geometry
    L = 0.01
    rad = 0.0011
    vcell = 1000.0 * 3.14 * rad * rad * L
    Ageo = 2.0 * 3.14 * rad * rad + 2.0 * 3.14 * rad * L
    Acap = 2.0 * Ageo
    vmyo = 0.68 * vcell
    vnsr = 0.0552 * vcell
    vjsr = 0.0048 * vcell
    vss = 0.02 * vcell

    # CaMK constants
    KmCaMK = 0.15
    aCaMK = 0.05
    bCaMK = 0.00068
    CaMKo = 0.05
    KmCaM = 0.0015

    # reversal potentials
    ENa = (R * T / F) * np.log(nao / nai)
    EK = (R * T / F) * np.log(ko / ki)
    PKNa = 0.01833
    EKs = (R * T / F) * np.log((ko + PKNa * nao) / (ki + PKNa * nai))

    vffrt = v * F * F / (R * T)
    vfrt = v * F / (R * T)

    # CaMK
    CaMKb = CaMKo * (1.0 - CaMKt) / (1.0 + KmCaM / cass)
    CaMKa = CaMKb + CaMKt
    dCaMKt = aCaMK * CaMKb * (CaMKb + CaMKt) - bCaMK * CaMKt

    # ---- INa
    mss = 1.0 / (1.0 + np.exp((-(v + 39.57)) / 9.871))
    tm = 1.0 / (6.765 * np.exp((v + 11.64) / 34.77) + 8.552 * np.exp(-(v + 77.42) / 5.955))
    dm = (mss - m) / tm
    hss = 1.0 / (1.0 + np.exp((v + 82.90001) / 6.086))
    thf = 1.0 / (1.432e-5 * np.exp(-(v + 1.196) / 6.285) + 6.149 * np.exp((v + 0.5096) / 20.27))
    ths = 1.0 / (0.009794 * np.exp(-(v + 17.95) / 28.05) + 0.3343 * np.exp((v + 5.730) / 56.66))
    Ahf = 0.99
    Ahs = 1.0 - Ahf
    dhf = (hss - hf) / thf
    dhs = (hss - hs) / ths
    h = Ahf * hf + Ahs * hs
    jss = hss
    tj = 2.038 + 1.0 / (0.02136 * np.exp(-(v + 100.6) / 8.281) + 0.3052 * np.exp((v + 0.9941) / 38.45))
    dj = (jss - j) / tj
    hssp = 1.0 / (1.0 + np.exp((v + 89.1) / 6.086))
    thsp = 3.0 * ths
    dhsp = (hssp - hsp) / thsp
    hp = Ahf * hf + Ahs * hsp
    tjp = 1.46 * tj
    djp = (jss - jp) / tjp
    GNa = 75.0 * p[GNA_M]
    fINap = 1.0 / (1.0 + KmCaMK / CaMKa)
    INa = GNa * (v - ENa) * m * m * m * ((1.0 - fINap) * h * j + fINap * hp * jp)

    # ---- INaL
    mLss = 1.0 / (1.0 + np.exp((-(v + 42.85)) / 5.264))
    tmL = tm
    dmL = (mLss - mL) / tmL
    hLss = 1.0 / (1.0 + np.exp((v + 87.61) / 7.488))
    thL = 200.0
    dhL = (hLss - hL) / thL
    hLssp = 1.0 / (1.0 + np.exp((v + 93.81) / 7.488))
    thLp = 3.0 * thL
    dhLp = (hLssp - hLp) / thLp
    GNaL = 0.0075 * p[GNAL_M]
    if celltype == 1:
        GNaL = GNaL * 0.6
    fINaLp = 1.0 / (1.0 + KmCaMK / CaMKa)
    INaL = GNaL * (v - ENa) * mL * ((1.0 - fINaLp) * hL + fINaLp * hLp)

    # ---- Ito
    ass = 1.0 / (1.0 + np.exp((-(v - 14.34)) / 14.82))
    ta = 1.0515 / (1.0 / (1.2089 * (1.0 + np.exp(-(v - 18.4099) / 29.3814))) + 3.5 / (1.0 + np.exp((v + 100.0) / 29.3814)))
    da = (ass - a) / ta
    iss = 1.0 / (1.0 + np.exp((v + 43.94) / 5.711))
    delta_epi = 1.0
    if celltype == 1:
        delta_epi = 1.0 - (0.95 / (1.0 + np.exp((v + 70.0) / 5.0)))
    tiF = 4.562 + 1.0 / (0.3933 * np.exp((-(v + 100.0)) / 100.0) + 0.08004 * np.exp((v + 50.0) / 16.59))
    tiS = 23.62 + 1.0 / (0.001416 * np.exp((-(v + 96.52)) / 59.05) + 1.78e-8 * np.exp((v + 114.1) / 8.079))
    tiF = tiF * delta_epi
    tiS = tiS * delta_epi
    AiF = 1.0 / (1.0 + np.exp((v - 213.6) / 151.2))
    AiS = 1.0 - AiF
    diF = (iss - iF) / tiF
    diS = (iss - iS) / tiS
    i_ = AiF * iF + AiS * iS
    assp = 1.0 / (1.0 + np.exp((-(v - 24.34)) / 14.82))
    dap = (assp - ap) / ta
    dti_develop = 1.354 + 1.0e-4 / (np.exp((v - 167.4) / 15.89) + np.exp(-(v - 12.23) / 0.2154))
    dti_recover = 1.0 - 0.5 / (1.0 + np.exp((v + 70.0) / 20.0))
    tiFp = dti_develop * dti_recover * tiF
    tiSp = dti_develop * dti_recover * tiS
    diFp = (iss - iFp) / tiFp
    diSp = (iss - iSp) / tiSp
    ip = AiF * iFp + AiS * iSp
    Gto = 0.02 * p[GTO_M]
    if celltype == 1:
        Gto = Gto * 4.0
    fItop = 1.0 / (1.0 + KmCaMK / CaMKa)
    Ito = Gto * (v - EK) * ((1.0 - fItop) * a * i_ + fItop * ap * ip)

    # ---- ICaL, ICaNa, ICaK
    dss = 1.0 / (1.0 + np.exp((-(v + 3.940)) / 4.230))
    td = 0.6 + 1.0 / (np.exp(-0.05 * (v + 6.0)) + np.exp(0.09 * (v + 14.0)))
    dd = (dss - d) / td
    fss = 1.0 / (1.0 + np.exp((v + 19.58) / 3.696))
    tff = 7.0 + 1.0 / (0.0045 * np.exp(-(v + 20.0) / 10.0) + 0.0045 * np.exp((v + 20.0) / 10.0))
    tfs = 1000.0 + 1.0 / (0.000035 * np.exp(-(v + 5.0) / 4.0) + 0.000035 * np.exp((v + 5.0) / 6.0))
    Aff = 0.6
    Afs = 1.0 - Aff
    dff = (fss - ff) / tff
    dfs = (fss - fs) / tfs
    f = Aff * ff + Afs * fs
    fcass = fss
    tfcaf = 7.0 + 1.0 / (0.04 * np.exp(-(v - 4.0) / 7.0) + 0.04 * np.exp((v - 4.0) / 7.0))
    tfcas = 100.0 + 1.0 / (0.00012 * np.exp(-v / 3.0) + 0.00012 * np.exp(v / 7.0))
    Afcaf = 0.3 + 0.6 / (1.0 + np.exp((v - 10.0) / 10.0))
    Afcas = 1.0 - Afcaf
    dfcaf = (fcass - fcaf) / tfcaf
    dfcas = (fcass - fcas) / tfcas
    fca = Afcaf * fcaf + Afcas * fcas
    tjca = 75.0
    djca = (fcass - jca) / tjca
    tffp = 2.5 * tff
    dffp = (fss - ffp) / tffp
    fp = Aff * ffp + Afs * fs
    tfcafp = 2.5 * tfcaf
    dfcafp = (fcass - fcafp) / tfcafp
    fcap = Afcaf * fcafp + Afcas * fcas
    Kmn = 0.002
    k2n = 1000.0
    km2n = jca * 1.0
    anca = 1.0 / (k2n / km2n + (1.0 + Kmn / cass) ** 4.0)
    dnca = anca * k2n - nca * km2n
    PhiCaL = 4.0 * vffrt * (cass * np.exp(2.0 * vfrt) - 0.341 * cao) / (np.exp(2.0 * vfrt) - 1.0)
    PhiCaNa = 1.0 * vffrt * (0.75 * nass * np.exp(1.0 * vfrt) - 0.75 * nao) / (np.exp(1.0 * vfrt) - 1.0)
    PhiCaK = 1.0 * vffrt * (0.75 * kss * np.exp(1.0 * vfrt) - 0.75 * ko) / (np.exp(1.0 * vfrt) - 1.0)
    zca = 2.0
    PCa = 0.0001 * p[PCA_M]
    if celltype == 1:
        PCa = PCa * 1.2
    elif celltype == 2:
        PCa = PCa * 2.5
    PCap = 1.1 * PCa
    PCaNa = 0.00125 * PCa
    PCaK = 3.574e-4 * PCa
    PCaNap = 0.00125 * PCap
    PCaKp = 3.574e-4 * PCap
    fICaLp = 1.0 / (1.0 + KmCaMK / CaMKa)
    ICaL = (1.0 - fICaLp) * PCa * PhiCaL * d * (f * (1.0 - nca) + jca * fca * nca) + fICaLp * PCap * PhiCaL * d * (fp * (1.0 - nca) + jca * fcap * nca)
    ICaNa = (1.0 - fICaLp) * PCaNa * PhiCaNa * d * (f * (1.0 - nca) + jca * fca * nca) + fICaLp * PCaNap * PhiCaNa * d * (fp * (1.0 - nca) + jca * fcap * nca)
    ICaK = (1.0 - fICaLp) * PCaK * PhiCaK * d * (f * (1.0 - nca) + jca * fca * nca) + fICaLp * PCaKp * PhiCaK * d * (fp * (1.0 - nca) + jca * fcap * nca)

    # ---- IKr
    xrss = 1.0 / (1.0 + np.exp((-(v + 8.337)) / 6.789))
    txrf = 12.98 + 1.0 / (0.3652 * np.exp((v - 31.66) / 3.869) + 4.123e-5 * np.exp((-(v - 47.78)) / 20.38))
    txrs = 1.865 + 1.0 / (0.06629 * np.exp((v - 34.70) / 7.355) + 1.128e-5 * np.exp((-(v - 29.74)) / 25.94))
    Axrf = 1.0 / (1.0 + np.exp((v + 54.81) / 38.21))
    Axrs = 1.0 - Axrf
    dxrf = (xrss - xrf) / txrf
    dxrs = (xrss - xrs) / txrs
    xr = Axrf * xrf + Axrs * xrs
    rkr = 1.0 / (1.0 + np.exp((v + 55.0) / 75.0)) * 1.0 / (1.0 + np.exp((v - 10.0) / 30.0))
    GKr = 0.046 * p[GKR_M]
    if celltype == 1:
        GKr = GKr * 1.3
    elif celltype == 2:
        GKr = GKr * 0.8
    IKr = GKr * np.sqrt(ko / 5.4) * xr * rkr * (v - EK)

    # ---- IKs
    xs1ss = 1.0 / (1.0 + np.exp((-(v + 11.60)) / 8.932))
    txs1 = 817.3 + 1.0 / (2.326e-4 * np.exp((v + 48.28) / 17.80) + 0.001292 * np.exp((-(v + 210.0)) / 230.0))
    dxs1 = (xs1ss - xs1) / txs1
    xs2ss = xs1ss
    txs2 = 1.0 / (0.01 * np.exp((v - 50.0) / 20.0) + 0.0193 * np.exp((-(v + 66.54)) / 31.0))
    dxs2 = (xs2ss - xs2) / txs2
    KsCa = 1.0 + 0.6 / (1.0 + (3.8e-5 / cai) ** 1.4)
    GKs = 0.0034 * p[GKS_M]
    if celltype == 1:
        GKs = GKs * 1.4
    IKs = GKs * KsCa * xs1 * xs2 * (v - EKs)

    # ---- IK1
    xk1ss = 1.0 / (1.0 + np.exp(-(v + 2.5538 * ko + 144.59) / (1.5692 * ko + 3.8115)))
    txk1 = 122.2 / (np.exp((-(v + 127.2)) / 20.36) + np.exp((v + 236.8) / 69.33))
    dxk1 = (xk1ss - xk1) / txk1
    rk1 = 1.0 / (1.0 + np.exp((v + 105.8 - 2.6 * ko) / 9.493))
    GK1 = 0.1908 * p[GK1_M]
    if celltype == 1:
        GK1 = GK1 * 1.2
    elif celltype == 2:
        GK1 = GK1 * 1.3
    IK1 = GK1 * np.sqrt(ko) * rk1 * xk1 * (v - EK)

    # ---- INaCa_i
    kna1 = 15.0; kna2 = 5.0; kna3 = 88.12; kasymm = 12.5
    wna = 6.0e4; wca = 6.0e4; wnaca = 5.0e3
    kcaon = 1.5e6; kcaoff = 5.0e3
    qna = 0.5224; qca = 0.1670
    hca = np.exp((qca * v * F) / (R * T))
    hna = np.exp((qna * v * F) / (R * T))
    h1 = 1.0 + nai / kna3 * (1.0 + hna)
    h2 = (nai * hna) / (kna3 * h1)
    h3 = 1.0 / h1
    h4 = 1.0 + nai / kna1 * (1.0 + nai / kna2)
    h5 = nai * nai / (h4 * kna1 * kna2)
    h6 = 1.0 / h4
    h7 = 1.0 + nao / kna3 * (1.0 + 1.0 / hna)
    h8 = nao / (kna3 * hna * h7)
    h9 = 1.0 / h7
    h10 = kasymm + 1.0 + nao / kna1 * (1.0 + nao / kna2)
    h11 = nao * nao / (h10 * kna1 * kna2)
    h12 = 1.0 / h10
    k1 = h12 * cao * kcaon
    k2 = kcaoff
    k3p = h9 * wca
    k3pp = h8 * wnaca
    k3 = k3p + k3pp
    k4p = h3 * wca / hca
    k4pp = h2 * wnaca
    k4 = k4p + k4pp
    k5 = kcaoff
    k6 = h6 * cai * kcaon
    k7 = h5 * h2 * wna
    k8 = h8 * h11 * wna
    x1 = k2 * k4 * (k7 + k6) + k5 * k7 * (k2 + k3)
    x2 = k1 * k7 * (k4 + k5) + k4 * k6 * (k1 + k8)
    x3 = k1 * k3 * (k7 + k6) + k8 * k6 * (k2 + k3)
    x4 = k2 * k8 * (k4 + k5) + k3 * k5 * (k1 + k8)
    E1 = x1 / (x1 + x2 + x3 + x4)
    E2 = x2 / (x1 + x2 + x3 + x4)
    E3 = x3 / (x1 + x2 + x3 + x4)
    E4 = x4 / (x1 + x2 + x3 + x4)
    KmCaAct = 150.0e-6
    allo = 1.0 / (1.0 + (KmCaAct / cai) ** 2.0)
    zna = 1.0
    JncxNa = 3.0 * (E4 * k7 - E1 * k8) + E3 * k4pp - E2 * k3pp
    JncxCa = E2 * k2 - E1 * k1
    Gncx = 0.0008 * p[GNCX_M]
    if celltype == 1:
        Gncx = Gncx * 1.1
    elif celltype == 2:
        Gncx = Gncx * 1.4
    INaCa_i = 0.8 * Gncx * allo * (zna * JncxNa + zca * JncxCa)

    # ---- INaCa_ss
    h1 = 1.0 + nass / kna3 * (1.0 + hna)
    h2 = (nass * hna) / (kna3 * h1)
    h3 = 1.0 / h1
    h4 = 1.0 + nass / kna1 * (1.0 + nass / kna2)
    h5 = nass * nass / (h4 * kna1 * kna2)
    h6 = 1.0 / h4
    h7 = 1.0 + nao / kna3 * (1.0 + 1.0 / hna)
    h8 = nao / (kna3 * hna * h7)
    h9 = 1.0 / h7
    h10 = kasymm + 1.0 + nao / kna1 * (1.0 + nao / kna2)
    h11 = nao * nao / (h10 * kna1 * kna2)
    h12 = 1.0 / h10
    k1 = h12 * cao * kcaon
    k2 = kcaoff
    k3p = h9 * wca
    k3pp = h8 * wnaca
    k3 = k3p + k3pp
    k4p = h3 * wca / hca
    k4pp = h2 * wnaca
    k4 = k4p + k4pp
    k5 = kcaoff
    k6 = h6 * cass * kcaon
    k7 = h5 * h2 * wna
    k8 = h8 * h11 * wna
    x1 = k2 * k4 * (k7 + k6) + k5 * k7 * (k2 + k3)
    x2 = k1 * k7 * (k4 + k5) + k4 * k6 * (k1 + k8)
    x3 = k1 * k3 * (k7 + k6) + k8 * k6 * (k2 + k3)
    x4 = k2 * k8 * (k4 + k5) + k3 * k5 * (k1 + k8)
    E1 = x1 / (x1 + x2 + x3 + x4)
    E2 = x2 / (x1 + x2 + x3 + x4)
    E3 = x3 / (x1 + x2 + x3 + x4)
    E4 = x4 / (x1 + x2 + x3 + x4)
    allo = 1.0 / (1.0 + (KmCaAct / cass) ** 2.0)
    JncxNa = 3.0 * (E4 * k7 - E1 * k8) + E3 * k4pp - E2 * k3pp
    JncxCa = E2 * k2 - E1 * k1
    INaCa_ss = 0.2 * Gncx * allo * (zna * JncxNa + zca * JncxCa)

    # ---- INaK
    k1p = 949.5; k1m = 182.4; k2p = 687.2; k2m = 39.4
    k3p_ = 1899.0; k3m = 79300.0; k4p_ = 639.0; k4m = 40.0
    Knai0 = 9.073; Knao0 = 27.78; delta = -0.1550
    Knai = Knai0 * np.exp((delta * v * F) / (3.0 * R * T))
    Knao = Knao0 * np.exp(((1.0 - delta) * v * F) / (3.0 * R * T))
    Kki = 0.5; Kko = 0.3582
    MgADP = 0.05; MgATP = 9.8; Kmgatp = 1.698e-7; H = 1.0e-7
    eP = 4.2; Khp = 1.698e-7; Knap = 224.0; Kxkur = 292.0
    P_ = eP / (1.0 + H / Khp + nai / Knap + ki / Kxkur)
    a1 = (k1p * (nai / Knai) ** 3.0) / ((1.0 + nai / Knai) ** 3.0 + (1.0 + ki / Kki) ** 2.0 - 1.0)
    b1 = k1m * MgADP
    a2 = k2p
    b2 = (k2m * (nao / Knao) ** 3.0) / ((1.0 + nao / Knao) ** 3.0 + (1.0 + ko / Kko) ** 2.0 - 1.0)
    a3 = (k3p_ * (ko / Kko) ** 2.0) / ((1.0 + nao / Knao) ** 3.0 + (1.0 + ko / Kko) ** 2.0 - 1.0)
    b3 = (k3m * P_ * H) / (1.0 + MgATP / Kmgatp)
    a4 = (k4p_ * MgATP / Kmgatp) / (1.0 + MgATP / Kmgatp)
    b4 = (k4m * (ki / Kki) ** 2.0) / ((1.0 + nai / Knai) ** 3.0 + (1.0 + ki / Kki) ** 2.0 - 1.0)
    x1 = a4 * a1 * a2 + b2 * b4 * b3 + a2 * b4 * b3 + b3 * a1 * a2
    x2 = b2 * b1 * b4 + a1 * a2 * a3 + a3 * b1 * b4 + a2 * a3 * b4
    x3 = a2 * a3 * a4 + b3 * b2 * b1 + b2 * b1 * a4 + a3 * a4 * b1
    x4 = b4 * b3 * b2 + a3 * a4 * a1 + b2 * a4 * a1 + b3 * b2 * a1
    E1 = x1 / (x1 + x2 + x3 + x4)
    E2 = x2 / (x1 + x2 + x3 + x4)
    E3 = x3 / (x1 + x2 + x3 + x4)
    E4 = x4 / (x1 + x2 + x3 + x4)
    zk = 1.0
    JnakNa = 3.0 * (E1 * a3 - E2 * b3)
    JnakK = 2.0 * (E4 * b1 - E3 * a1)
    Pnak = 30.0 * p[PNAK_M]
    if celltype == 1:
        Pnak = Pnak * 0.9
    elif celltype == 2:
        Pnak = Pnak * 0.7
    INaK = Pnak * (zna * JnakNa + zk * JnakK)

    # ---- IKb
    xkb = 1.0 / (1.0 + np.exp(-(v - 14.48) / 18.34))
    GKb = 0.003 * p[GKB_M]
    if celltype == 1:
        GKb = GKb * 0.6
    IKb = GKb * xkb * (v - EK)

    # ---- background currents
    PNab = 3.75e-10 * p[PNAB_M]
    INab = PNab * vffrt * (nai * np.exp(vfrt) - nao) / (np.exp(vfrt) - 1.0)
    PCab = 2.5e-8 * p[PCAB_M]
    ICab = PCab * 4.0 * vffrt * (cai * np.exp(2.0 * vfrt) - 0.341 * cao) / (np.exp(2.0 * vfrt) - 1.0)
    GpCa = 0.0005 * p[GPCA_M]
    IpCa = GpCa * cai / (0.0005 + cai)

    # ---- stimulus
    Istim = 0.0
    if t >= p[STIM_T0] and t <= p[STIM_T0] + p[STIM_DUR]:
        Istim = p[STIM_AMP]

    dv = -1.0 * (INa + INaL + Ito + ICaL + ICaNa + ICaK + IKr + IKs + IK1 + INaCa_i
                 + INaCa_ss + INaK + INab + IKb + IpCa + ICab + Istim)

    # ---- diffusion fluxes
    JdiffNa = (nass - nai) / 2.0
    JdiffK = (kss - ki) / 2.0
    Jdiff = (cass - cai) / 0.2

    # ---- RyR Ca release
    bt = 4.75
    a_rel = 0.5 * bt
    Jrel_inf = a_rel * (-ICaL) / (1.0 + (1.5 / cajsr) ** 8.0) * p[RYR_M]
    if celltype == 2:
        Jrel_inf = Jrel_inf * 1.7
    tau_rel = bt / (1.0 + 0.0123 / cajsr)
    if tau_rel < 0.001:
        tau_rel = 0.001
    dJrelnp = (Jrel_inf - Jrelnp) / tau_rel
    btp = 1.25 * bt
    a_relp = 0.5 * btp
    Jrel_infp = a_relp * (-ICaL) / (1.0 + (1.5 / cajsr) ** 8.0) * p[RYR_M]
    if celltype == 2:
        Jrel_infp = Jrel_infp * 1.7
    tau_relp = btp / (1.0 + 0.0123 / cajsr)
    if tau_relp < 0.001:
        tau_relp = 0.001
    dJrelp = (Jrel_infp - Jrelp) / tau_relp
    fJrelp = 1.0 / (1.0 + KmCaMK / CaMKa)
    Jrel = (1.0 - fJrelp) * Jrelnp + fJrelp * Jrelp

    # ---- SERCA
    Jupnp = 0.004375 * cai / (cai + 0.00092) * p[SERCA_M]
    Jupp = 2.75 * 0.004375 * cai / (cai + 0.00092 - 0.00017) * p[SERCA_M]
    if celltype == 1:
        Jupnp = Jupnp * 1.3
        Jupp = Jupp * 1.3
    fJupp = 1.0 / (1.0 + KmCaMK / CaMKa)
    Jleak = 0.0039375 * cansr / 15.0
    Jup = (1.0 - fJupp) * Jupnp + fJupp * Jupp - Jleak
    Jtr = (cansr - cajsr) / 100.0

    # ---- buffers
    cmdnmax = 0.05
    if celltype == 1:
        cmdnmax = cmdnmax * 1.3
    kmcmdn = 0.00238
    trpnmax = 0.07
    kmtrpn = 0.0005
    BSRmax = 0.047
    KmBSR = 0.00087
    BSLmax = 1.124
    KmBSL = 0.0087
    csqnmax = 10.0
    kmcsqn = 0.8

    dnai = -(INa + INaL + 3.0 * INaCa_i + 3.0 * INaK + INab) * Acap / (F * vmyo) + JdiffNa * vss / vmyo
    dnass = -(ICaNa + 3.0 * INaCa_ss) * Acap / (F * vss) - JdiffNa
    dki = -(Ito + IKr + IKs + IK1 + IKb + Istim - 2.0 * INaK) * Acap / (F * vmyo) + JdiffK * vss / vmyo
    dkss = -(ICaK) * Acap / (F * vss) - JdiffK
    Bcai = 1.0 / (1.0 + cmdnmax * kmcmdn / (kmcmdn + cai) ** 2.0 + trpnmax * kmtrpn / (kmtrpn + cai) ** 2.0)
    dcai = Bcai * (-(IpCa + ICab - 2.0 * INaCa_i) * Acap / (2.0 * F * vmyo) - Jup * vnsr / vmyo + Jdiff * vss / vmyo)
    Bcass = 1.0 / (1.0 + BSRmax * KmBSR / (KmBSR + cass) ** 2.0 + BSLmax * KmBSL / (KmBSL + cass) ** 2.0)
    dcass = Bcass * (-(ICaL - 2.0 * INaCa_ss) * Acap / (2.0 * F * vss) + Jrel * vjsr / vss - Jdiff)
    dcansr = Jup - Jtr * vjsr / vnsr
    Bcajsr = 1.0 / (1.0 + csqnmax * kmcsqn / (kmcsqn + cajsr) ** 2.0)
    dcajsr = Bcajsr * (Jtr - Jrel)

    out = np.empty(41)
    out[0] = dv; out[1] = dnai; out[2] = dnass; out[3] = dki; out[4] = dkss
    out[5] = dcai; out[6] = dcass; out[7] = dcansr; out[8] = dcajsr
    out[9] = dm; out[10] = dhf; out[11] = dhs; out[12] = dj; out[13] = dhsp; out[14] = djp
    out[15] = dmL; out[16] = dhL; out[17] = dhLp
    out[18] = da; out[19] = diF; out[20] = diS; out[21] = dap; out[22] = diFp; out[23] = diSp
    out[24] = dd; out[25] = dff; out[26] = dfs; out[27] = dfcaf; out[28] = dfcas
    out[29] = djca; out[30] = dnca; out[31] = dffp; out[32] = dfcafp
    out[33] = dxrf; out[34] = dxrs; out[35] = dxs1; out[36] = dxs2; out[37] = dxk1
    out[38] = dJrelnp; out[39] = dJrelp; out[40] = dCaMKt
    return out


@njit(cache=True)
def _sv_rhs(x, p):
    """State-variable RHS (mode 0)."""
    return rhs(x, 0.0, p)


def initial_state():
    return np.array([
        -87.0, 7.0, 7.0, 145.0, 145.0, 1.0e-4, 1.0e-4, 1.2, 1.2,
        0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 1.0, 1.0,
        0.0, 1.0, 1.0, 0.0, 1.0, 1.0,
        0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 1.0, 1.0,
        0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0,
    ], dtype=np.float64)


def make_params(celltype=1, **mult):
    """Build a parameter vector. `mult` keys: gna, gnal, gto, pca, gkr, gks, gk1, gncx,
    pnak, gkb, pnab, pcab, gpca, ryr, serca (all default 1.0)."""
    p = PARAM_DEFAULT.copy()
    p[CELLTYPE] = celltype
    keys = ["gna", "gnal", "gto", "pca", "gkr", "gks", "gk1", "gncx", "pnak", "gkb",
            "pnab", "pcab", "gpca", "ryr", "serca"]
    for i, k in enumerate(keys):
        if k in mult:
            p[1 + i] = mult[k]
    return p
