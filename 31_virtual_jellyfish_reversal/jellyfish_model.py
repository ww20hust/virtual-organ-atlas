"""Virtual Turritopsis dohrnii jellyfish: life-cycle reversal and organismal rejuvenation.

An expanded, multi-cell-type, multi-gene dynamical model of the medusa-to-polyp reversal
(medusa reverse development, MRD) and of polyp reverse remodelling (PRR) described by
Grigorenko et al., Cell 189, 7994-8015 (2026) ("Genome reprogramming drives life cycle
reversal and organismal rejuvenation").

CELL TYPES (single-nucleus RNA-seq clusters of the paper; relative nuclei, medusa = 1.0)
--------------------------------------------------------------------------------------------
  medusa somatic tissue:
    K7   muscle fibres            mus   (myofibres; marker MYH, Msx tdoh9_g5515)
    K12  epidermis                epi   (GATA tdoh9_g14018; secretes the perisarc)
    K20/K30/K33 gastrodermis      gas   (cNox4 tdoh9_g1197, Twist, TBX1)
    K14/K16/K23/K24 cnidocytes    cni   (GPRCR tdoh9_g22707; lost during MRD)
    neurons                       neu   (ELAV tdoh9_g20310)
    gland cells                   gla   (chitinase tdoh9_g3674)
    K2   i-cells (stem cells)     ic    (Nanos1 tdoh9_g20591, CnMyc-1 tdoh9_g7059; persist)
  MRD / PRR-specific states that appear after commitment:
    K1a  early reprogrammed state k1a   (arises from muscle K7, epidermis K12 and i-cells K2;
                                         NFI+, DLX1+, KLF+, CREB+, 4-leaf/bubble-specific)
    K1b  intermediate state       k1b   (K1a -> K1b; connects to the gastrodermal axis)
    K0   gastrodermal-derived     k0    (K20/K30/K33 -> K0; connects to K1b)
    K3   cyst-specific state A    k3    (tM4/aM3-enriched; K1a/K0 -> K3)
    K4   cyst-specific state B    k4    (K3 -> K4; late cyst, tM4/aM3 hub peaks, cyst with stolon)
    K8   stolon-progenitor state  k8    (K4 -> K8 -> stolon)
    stolon tissue                 sto
    juvenile polyp (hydranth)     poly  = the rejuvenated organism, the read-out G
  Polyp reverse remodelling starts from a dissected hydranth (hyd = 1) that converts through
  the same cyst states (K0, K3, K4, K8) back into a new hydranth.

MODULES
-------
1. Trigger and switch (the paper's chemical-genetics axis)
   E(t) is the exposure window (drug or heat shock, then exponential washout, tau_c = 2.5 h).
   RAS/PI3K/AKT activity A = 1 + (ras_pi3k - 1) E suppresses nuclear FoxO:
   F = foxo * K_F/(K_F + A) * (1 + 0.45 stress*E).  The single NFI ortholog (tdoh9_g14403)
   is auto-regulated and FoxO-gated, Nf = nfi * (0.25 + 0.35 Hill(F) + 0.40 Hill(c)) * (1 + 0.5 S);
   chromatin openness O = chromatin * (1 + g_h * hdac * E + 0.5 S) (HDAC inhibitors SAHA/TSA,
   CUDC-907); Wnt11 (tdoh9_g8568, of seven paralogs) enters as wnt11.
   Omega = c_R * F * Nf * O * wnt11 / (1 + 0.8 A);
   the reprogramming switch is cooperative and auto-activating,
   u' = (Hill(Omega (1 + beta u^1.5), K_u, n_u) - u)/tau_u,  commitment c = relu(u - u_th)/(1 - u_th).
   SAHA pushes Omega only just past the ignition fold (critical slowing, commits ~20 h);
   ADT-007/BAY-293/LY294002/ipatasertib and a 4-min 35 C heat shock push it far past
   (commit < 2 h); MAPK-branch inhibitors do not raise it.
2. Reprogramming transcription-factor module
   SoxF (tdoh9_g29705), Klf1/2/4 (tdoh9_g17337), Dlx1 (tdoh9_g9912), FoxC (tdoh9_g8781) and
   the late Myc genes (stolon growth) are induced by c.  SoxF * Klf * Dlx competence
   Q = Hill(Sox) Hill(Klf) Hill(Dlx) gates transdifferentiation; FoxC gates K1a -> K1b -> K0 and
   K3 -> K4; Myc gates stolon -> polyp.
3. Transdifferentiation network (the cell-state graph of Fig. 4 / Fig. 7B)
   mus  --c Q--> k1a        (K7 -> K1a, muscle transdifferentiation)
   epi  --c Q--> k1a        (K12 -> K1a, epidermal transdifferentiation)
   ic   --c Q--> k1a        (K2 -> K1a, i-cell differentiation)
   gas  --c FoxC-> k0       (K20/K30/K33 -> K0, gastrodermal axis)
   k1a  --c FoxC-> k1b --c--> k0 --c FoxC--> k3
   k1a  --c------> k3  --c (apop-assisted)-> k4
   k4   --grow---> k8  --grow--> stolon --grow Myc--> juvenile polyp
   with cell yields y_a3 = 0.56 and y_34 = 0.60 (autophagic loss on condensation).
4. Apoptosis / autophagy clearance
   An early-phase program (c, switched off as K4 accumulates) clears cnidocytes, neurons and
   gland cells, and trims muscle and gastrodermis; medusa tissue M = mus+epi+gas+cni+neu+gla.
   Cell number falls roughly 8-fold from medusa to cyst (paper) and is partly regained later.
5. Proliferation
   i-cells self-renew before commitment and resume a late proliferative wave together with
   K4 and K8 once a cyst exists (MKI67 in K2/K4, EdU-positive cells in cysts with stolons).
6. Growth, completion gate and withdrawal arrest
   Late-cyst phase Pl = Hill(k4, K_k4s, 2); proliferation for growth pf = prolif*(0.05+0.95 Pl).
   Completion requires the pathways that the paper's inhibitor panel shows are needed for the
   post-cyst steps: MAPK (PD98059), Notch (DAPT), FGFR (SU5402), RHO/ROCK (Y27632), JNK
   (SP600125), 5-LOX (zileuton) and canonical Wnt (XAV939).  Their normalised activities multiply
   into G_ax; growth_drive = Hill(pf) * G_ax * Hill(Nf) * wash_out * (1 - arrest block).
   Every chemical inducer must be washed out (15-28 h): persistent exposure builds the
   withdrawal-arrest state R, which blocks outgrowth leaving a cyst (C ~ 0.1-0.2, G < 0.05).
7. Closed-loop protocol replay (7 days)
   Stimulus -> switch -> TF module -> cell-state network -> stage read-out.
   PROTOCOLS: 28 medusa protocols (inducers, MAPK inhibitors, completion blockers with and
   without ADT-007, CAIP, single inhibitors, persistent exposure, spontaneous RD).
   PRR_PROTOCOLS: 8 polyp-remodelling protocols (control and Notch/FGFR/ROCK/JNK/NFI/5-LOX/Wnt
   inhibition on a dissected hydranth).
   Stage first-passage times: commit_4leaf (u > u_th), bubble (M < 0.5), cyst (cumulative cyst
   production > th_cyst), stolon (cumulative stolon production > th_stolon), juvenile_polyp
   (cumulative polyp production > th_poly).

Phenotype (target): log rejuvenated polyp tissue G = log(poly + 0.01) at 144 h; raw: poly.
"""
from __future__ import annotations

import numpy as np
from core.modelkit import hill, relu

SLUG = "jellyfish_reversal"
TITLE = "Virtual Turritopsis Jellyfish"
SLUG_ZH = "虚拟灯塔水母（生命周期逆转）"
TARGET_LABEL = "log rejuvenated polyp tissue"
RAW_LABEL = "juvenile polyp / stolon tissue (relative to medusa cell number)"

DIM = ["stress", "hdac", "ras_pi3k", "chromatin", "foxo", "nfi", "wnt11", "soxf", "klf", "dlx", "myc",
       "apop", "prolif", "plasticity", "mapk", "notch", "fgf", "rho", "jnk", "lox5", "wnt_can", "exposure"]
LABEL = {
    "stress": "reversal stress (heat shock / ageing cue)",
    "hdac": "HDAC-inhibitor dose (SAHA / TSA / CUDC-907; chromatin opening)",
    "ras_pi3k": "RAS/PI3K/AKT activity (1 = normal; < 1 inhibited: ADT-007, BAY-293, LY294002, ipatasertib)",
    "chromatin": "chromatin remodelling capacity",
    "foxo": "FoxO (tdoh9_g22750) abundance",
    "nfi": "NFI (tdoh9_g14403) master transcription factor activity",
    "wnt11": "Wnt11 (tdoh9_g8568) signalling",
    "soxf": "SoxF (tdoh9_g29705) reprogramming TF",
    "klf": "Klf1/2/4 (tdoh9_g17337) reprogramming TF",
    "dlx": "Dlx1 (tdoh9_g9912) reprogramming TF",
    "myc": "Myc (tdoh9_g7059 and paralogs) stolon-growth TF",
    "apop": "apoptosis / autophagy clearance capacity (CASP7 tdoh9_g4646, SQSTM1 tdoh9_g8408)",
    "prolif": "proliferation capacity (MKI67 tdoh9_g30111 in K2 / K4 / K8)",
    "plasticity": "somatic transdifferentiation plasticity",
    "mapk": "MAPK cascade activity (MEK PD98059; required for completion)",
    "notch": "Notch / gamma-secretase activity (DAPT; required for completion)",
    "fgf": "FGFR signalling (SU5402; required for completion)",
    "rho": "Rho / ROCK activity (Y27632; required for completion)",
    "jnk": "JNK activity (SP600125; required for completion)",
    "lox5": "5-lipoxygenase activity (zileuton; required for stolon growth)",
    "wnt_can": "canonical Wnt activity (tankyrase XAV939; required for completion)",
    "exposure": "trigger exposure before washout (h)",
}
SHORT = {
    "stress": "stress", "hdac": "HDACi", "ras_pi3k": "RAS/PI3K", "chromatin": "chromatin", "foxo": "FoxO",
    "nfi": "NFI", "wnt11": "Wnt11", "soxf": "SoxF", "klf": "Klf", "dlx": "Dlx1", "myc": "Myc",
    "apop": "apoptosis", "prolif": "proliferation", "plasticity": "plasticity", "mapk": "MAPK",
    "notch": "Notch", "fgf": "FGFR", "rho": "RHO", "jnk": "JNK", "lox5": "5-LOX", "wnt_can": "Wnt",
    "exposure": "exposure",
}
# prior direction on log rejuvenated polyp tissue (standardised main effects)
SIGN = {"stress": +0.20, "hdac": +0.10, "ras_pi3k": -0.22, "chromatin": +0.26, "foxo": +0.40,
        "nfi": +0.28, "wnt11": +0.24, "soxf": +0.15, "klf": +0.12, "dlx": +0.12, "myc": +0.10,
        "apop": -0.05, "prolif": +0.15, "plasticity": +0.13, "mapk": +0.10, "notch": +0.10,
        "fgf": +0.10, "rho": +0.10, "jnk": +0.10, "lox5": +0.10, "wnt_can": +0.10, "exposure": -0.10}
SAMPLE = {
    "stress": (0.05, 1.5, "lin"), "hdac": (0.0, 1.5, "lin"), "ras_pi3k": (0.05, 1.3, "lin"),
    "chromatin": (0.3, 1.8, "lin"), "foxo": (0.3, 1.8, "lin"), "nfi": (0.3, 1.8, "lin"),
    "wnt11": (0.3, 1.8, "lin"), "soxf": (0.3, 1.8, "lin"), "klf": (0.3, 1.8, "lin"), "dlx": (0.3, 1.8, "lin"),
    "myc": (0.3, 1.8, "lin"), "apop": (0.3, 1.8, "lin"), "prolif": (0.3, 1.8, "lin"),
    "plasticity": (0.3, 1.8, "lin"), "mapk": (0.2, 1.8, "lin"), "notch": (0.2, 1.8, "lin"),
    "fgf": (0.2, 1.8, "lin"), "rho": (0.2, 1.8, "lin"), "jnk": (0.2, 1.8, "lin"), "lox5": (0.2, 1.8, "lin"),
    "wnt_can": (0.2, 1.8, "lin"), "exposure": (2.0, 100.0, "lin"),
}
PAIR_DIMS = ["stress", "hdac", "ras_pi3k", "chromatin", "foxo", "nfi", "wnt11", "soxf", "klf", "dlx", "myc", "apop"]
N_SCENARIOS = 2400
PROFILE = ("exposure", "ras_pi3k", [0.08, 0.35, 1.0])

# relative nuclei of a young medusa (total = 1.0); snRNA-seq cell types of the paper
MEDUSA = dict(mus=0.20, epi=0.26, gas=0.26, cni=0.10, neu=0.05, gla=0.05, ic=0.08)

# rate constants and dimensionless parameters (hour units)
P0 = dict(
    # ---- trigger and switch ----
    tau_c=2.5,        # drug / stress washout time constant (h)
    c_R=2.31,         # strength of the FoxO-NFI-chromatin-Wnt11 activation parameter
    beta=30.0,        # auto-activation gain of the reprogramming switch
    K_u=1.05, n_u=3.0, tau_u=1.5,   # switch Hill threshold, cooperativity, relaxation (h)
    u_th=0.35,        # commitment threshold on u
    g_h=0.68,         # HDAC-inhibitor gain on chromatin (SAHA sits just above the ignition fold)
    K_F=0.6,          # RAS/PI3K-AKT half-saturation for FoxO nuclear exclusion
    kT=0.35,          # TF half-saturation for reprogramming competence Q
    # ---- transdifferentiation network (per h) ----
    k_ma=0.055,       # muscle K7 -> K1a
    k_ea=0.050,       # epidermis K12 -> K1a
    k_ia=0.020,       # i-cells K2 -> K1a (differentiation)
    k_g0=0.044,       # gastrodermis K20/K30/K33 -> K0
    k_ab=0.020,       # K1a -> K1b
    k_a3=0.13,        # K1a -> K3
    k_b0=0.015,       # K1b -> K0
    k_03=0.020,       # K0 -> K3
    k_34=0.25,        # K3 -> K4 (apop-assisted, FoxC-gated)
    y_a3=0.56,        # cell yield K1a -> K3
    y_34=0.60,        # cell yield K3 -> K4
    # ---- apoptosis / autophagy (early phase) ----
    k_dc=0.18, k_dn=0.18, k_dg=0.18,   # cnidocytes, neurons, gland cells
    k_de=0.008, k_dga=0.006, k_dmu=0.008,   # trims of epidermis, gastrodermis, muscle
    K_k4s=0.10,       # K4 level that switches the early apoptotic phase off
    # ---- proliferation ----
    k_self=0.0015,    # i-cell self-renewal before commitment
    k_pi=0.06,        # i-cell contribution to K8 (late proliferative wave)
    k_ip=0.12,        # i-cell contribution to juvenile polyp
    # ---- growth ----
    K_k4=0.10,        # K4 level for the late-cyst (proliferative) phase
    K_pg=0.45, K_ng=0.45,   # half-saturation of the growth drive (proliferation, NFI)
    K_s=0.35, n_s=3.0,      # half-saturation and Hill coefficient of the completion pathways
    k_4s=0.45,        # K4 -> K8
    k_s8=0.75,        # K8 -> stolon
    k_sp=0.90,        # stolon -> juvenile polyp
    # ---- withdrawal arrest ----
    k_arr=0.015, arr_th=0.35, arr_K=0.35,
    # ---- PRR: dissected hydranth -> K0 ----
    k_h3=0.050,
    # ---- stage read-out thresholds ----
    th_cyst=0.10, th_stolon=0.04, th_poly=0.12,
    dt=0.25, T=144.0, T_trace=168.0,
)
REJUVENATED_G = P0["th_poly"]   # polyp tissue at 7 d above which a protocol counts as rejuvenated

_CACHE = {}
_CACHE_ORDER = []


def _core(X, P=None):
    """Pure simulator with a small memo: the RSI verifier re-evaluates the same
    perturbation matrices thousands of times inside its CV sweeps."""
    import hashlib
    X = np.ascontiguousarray(X, dtype=np.float64)
    key = (X.shape, hashlib.blake2b(X.tobytes(), digest_size=16).digest(), None if not P else tuple(sorted(P.items())))
    hit = _CACHE.get(key)
    if hit is not None:
        return hit
    out = _simulate_core(X, P)
    if P is None:
        _CACHE[key] = out
        _CACHE_ORDER.append(key)
        if len(_CACHE_ORDER) > 24:
            _CACHE.pop(_CACHE_ORDER.pop(0), None)
    return out


def _simulate_core(X, P=None, T=None, dt=None, init=None, keep_trace=False):
    p = dict(P0)
    if P:
        p.update(P)
    cols = {d: X[:, i] for i, d in enumerate(DIM)}
    n = len(X)
    dt = p["dt"] if dt is None else dt
    T = p["T"] if T is None else T
    ns = int(round(T / dt))
    init = init or {}

    def z(val=0.0, key=None):
        if key is not None and key in init:
            return np.full(n, float(init[key]))
        return np.full(n, float(val))

    u = z(0.0, "u")
    mus = z(MEDUSA["mus"], "mus"); epi = z(MEDUSA["epi"], "epi"); gas = z(MEDUSA["gas"], "gas")
    cni = z(MEDUSA["cni"], "cni"); neu = z(MEDUSA["neu"], "neu"); gla = z(MEDUSA["gla"], "gla")
    ic = z(MEDUSA["ic"], "ic")
    k1a = z(0, "k1a"); k1b = z(0, "k1b"); k0 = z(0, "k0"); k3 = z(0, "k3"); k4 = z(0, "k4"); k8 = z(0, "k8")
    sto = z(0, "sto"); poly = z(0, "poly"); hyd = z(0, "hyd"); R = np.zeros(n)
    c = np.zeros(n)
    cyst_form = np.zeros(n); apop_cum = np.zeros(n); stolon_form = np.zeros(n); poly_form = np.zeros(n); conv_cum = np.zeros(n)
    upeak = np.zeros(n); u_exp = np.zeros(n); R_end = np.zeros(n); Om_peak = np.zeros(n)
    Om = np.zeros(n); F = np.zeros(n); Nf = np.zeros(n); O = np.zeros(n); Q = np.zeros(n); Sox = np.zeros(n)
    Klf = np.zeros(n); Dlx = np.zeros(n); Myc = np.zeros(n); FoxC = np.zeros(n); grow = np.zeros(n); G_ax = np.zeros(n)
    keys = ["u", "M", "I", "k1a", "k1b", "k0", "k3", "k4", "k8", "sto", "poly", "hyd", "R", "N",
            "cyst_cum", "stolon_cum", "poly_cum", "apop",
            "mus", "epi", "gas", "cni", "neu", "gla"]
    tr = {k: np.zeros((ns + 1, n)) for k in keys} if keep_trace else None

    for k in range(ns + 1):
        t = k * dt
        E = np.where(t <= cols["exposure"], 1.0, np.exp(-(t - cols["exposure"]) / p["tau_c"]))
        S = cols["stress"] * E
        A = 1.0 + (cols["ras_pi3k"] - 1.0) * E
        F = cols["foxo"] * (p["K_F"] / (p["K_F"] + A)) * (1.0 + 0.45 * S)
        O = cols["chromatin"] * (1.0 + p["g_h"] * cols["hdac"] * E + 0.5 * S)
        Nf = cols["nfi"] * (0.25 + 0.35 * hill(F, 0.6, 2.0) + 0.40 * hill(c, 0.35, 2.0)) * (1.0 + 0.5 * S)
        Om = p["c_R"] * F * Nf * O * cols["wnt11"] / (1.0 + 0.8 * A)
        Om_eff = Om * (1.0 + p["beta"] * np.power(u, 1.5))
        Om_peak = np.maximum(Om_peak, Om_eff)
        ueq = hill(Om_eff, p["K_u"], p["n_u"])
        u = np.clip(u + dt * (ueq - u) / p["tau_u"], 0.0, 1.0)
        c = np.clip((u - p["u_th"]) / (1.0 - p["u_th"]), 0.0, 1.0)
        before = t <= cols["exposure"]
        u_exp = np.where(before, u, u_exp)
        R_end = np.where(before, R, R_end)
        upeak = np.maximum(upeak, u)
        # ---- reprogramming transcription-factor module ----
        Sox = cols["soxf"] * (0.10 + 0.90 * hill(c, 0.30, 2.0)) * (1.0 + 0.25 * S)
        Klf = cols["klf"] * (0.10 + 0.90 * hill(c, 0.35, 2.0))
        Dlx = cols["dlx"] * (0.10 + 0.90 * hill(c, 0.35, 2.0))
        Q = hill(Sox, p["kT"], 2.0) * hill(Klf, p["kT"], 2.0) * hill(Dlx, p["kT"], 2.0)
        FoxC = 0.15 + 0.85 * hill(c, 0.50, 2.0)
        Myc = cols["myc"] * (0.12 + 0.20 * hill(c, 0.30, 2.0) + 0.68 * hill(c, 0.72, 3.0))
        # ---- phase ----
        Pl = hill(k4, p["K_k4s"], 2.0)
        Aph = c * (1.0 - Pl)
        # ---- transdifferentiation network ----
        j_ma = p["k_ma"] * cols["plasticity"] * mus * c * Q
        j_ea = p["k_ea"] * cols["plasticity"] * epi * c * Q
        j_ia = p["k_ia"] * cols["plasticity"] * ic * c * Q
        j_g0 = p["k_g0"] * cols["plasticity"] * gas * c * FoxC
        j_ab = p["k_ab"] * k1a * c * FoxC
        j_a3 = p["k_a3"] * k1a * c
        j_b0 = p["k_b0"] * k1b * c
        j_03 = p["k_03"] * k0 * c * FoxC
        j_34 = p["k_34"] * k3 * c * (0.25 + 0.75 * hill(cols["apop"], 0.55, 1.8)) * FoxC
        # ---- apoptosis / autophagy ----
        j_dc = p["k_dc"] * cols["apop"] * Aph * cni
        j_dn = p["k_dn"] * cols["apop"] * Aph * neu
        j_dg = p["k_dg"] * cols["apop"] * Aph * gla
        j_de = p["k_de"] * cols["apop"] * Aph * epi
        j_dga = p["k_dga"] * cols["apop"] * Aph * gas
        j_dmu = p["k_dmu"] * cols["apop"] * Aph * mus
        # ---- withdrawal arrest and washout gate ----
        trig = np.maximum.reduce([cols["hdac"] * E, (1.0 - cols["ras_pi3k"]) * E, 0.7 * cols["stress"] * E])
        R = np.clip(R + dt * p["k_arr"] * c * relu(trig - p["arr_th"]) * (1.0 - R), 0.0, 1.0)
        block = hill(R, p["arr_K"], 2.0)
        drug_tail = np.maximum(cols["hdac"] * E, (1.0 - cols["ras_pi3k"]) * E)
        wash = 1.0 - 0.95 * np.clip(drug_tail, 0.0, 1.0)
        # ---- completion gate (pathways required for stolon / polyp growth) ----
        G_ax = np.ones(n)
        for ax in ["mapk", "notch", "fgf", "rho", "jnk", "lox5", "wnt_can"]:
            G_ax = G_ax * np.minimum(1.0, hill(cols[ax], p["K_s"], p["n_s"]) / hill(1.0, p["K_s"], p["n_s"]))
        pf = cols["prolif"] * (0.05 + 0.95 * Pl)
        grow = hill(pf, p["K_pg"], 2.0) * G_ax * hill(Nf, p["K_ng"], 2.0) * wash * (1.0 - block)
        # ---- proliferation ----
        cyc = (1.0 - hill(c, 0.35, 2.0)) + 0.6 * Pl
        j_self = p["k_self"] * cols["prolif"] * ic * cyc
        # ---- growth ----
        j_4s = p["k_4s"] * k4 * grow
        j_s8 = p["k_s8"] * k8 * grow
        j_sp = p["k_sp"] * sto * grow * hill(Myc, 0.40, 2.0)
        j_pi = p["k_pi"] * pf * ic * G_ax * wash * (1.0 - block) * hill(c, 0.5, 2.0)
        j_ip = p["k_ip"] * pf * ic * G_ax * wash * (1.0 - block) * hill(Myc, 0.40, 2.0) * hill(c, 0.5, 2.0)
        # ---- PRR: hydranth -> K0 ----
        j_h3 = p["k_h3"] * hyd * c * FoxC
        # ---- integrate ----
        mus = np.maximum(mus + dt * (-j_ma - j_dmu), 0.0)
        epi = np.maximum(epi + dt * (-j_ea - j_de), 0.0)
        gas = np.maximum(gas + dt * (-j_g0 - j_dga), 0.0)
        cni = np.maximum(cni - dt * j_dc, 0.0)
        neu = np.maximum(neu - dt * j_dn, 0.0)
        gla = np.maximum(gla - dt * j_dg, 0.0)
        ic = np.maximum(ic + dt * (j_self - j_ia - j_pi - j_ip), 0.0)
        k1a = np.maximum(k1a + dt * (j_ma + j_ea + j_ia - j_ab - j_a3), 0.0)
        k1b = np.maximum(k1b + dt * (j_ab - j_b0), 0.0)
        k0 = np.maximum(k0 + dt * (j_g0 + j_b0 + j_h3 - j_03), 0.0)
        k3 = np.maximum(k3 + dt * (p["y_a3"] * j_a3 + j_03 - j_34), 0.0)
        k4 = np.maximum(k4 + dt * (p["y_34"] * j_34 - j_4s), 0.0)
        k8 = np.maximum(k8 + dt * (j_4s - j_s8 + j_pi), 0.0)
        sto = np.maximum(sto + dt * (j_s8 - j_sp), 0.0)
        poly = np.maximum(poly + dt * (j_sp + j_ip), 0.0)
        hyd = np.maximum(hyd - dt * j_h3, 0.0)
        cyst_form = cyst_form + dt * p["y_34"] * j_34
        apop_cum = apop_cum + dt * (j_dc + j_dn + j_dg + j_de + j_dga + j_dmu)
        stolon_form = stolon_form + dt * (j_4s + j_pi)
        poly_form = poly_form + dt * (j_sp + j_ip)
        conv_cum = conv_cum + dt * (j_ma + j_ea + j_ia + j_g0)
        if keep_trace:
            M_ = mus + epi + gas + cni + neu + gla
            vals = [u, M_, ic, k1a, k1b, k0, k3, k4, k8, sto, poly, hyd, R, M_ + ic + k1a + k1b + k0 + k3 + k4 + k8 + sto + poly + hyd,
                    cyst_form, stolon_form, poly_form, apop_cum, mus, epi, gas, cni, neu, gla]
            for kk, v in zip(keys, vals):
                tr[kk][k] = v
    out = dict(cols, p=p, u=u, c=c, upeak=upeak, u_exp=u_exp, R=R, R_end=R_end, Om=Om, Om_peak=Om_peak,
               F=F, Nf=Nf, O=O, Q=Q, Sox=Sox, Klf=Klf, Dlx=Dlx, Myc=Myc, FoxC=FoxC, grow=grow, G_ax=G_ax,
               mus=mus, epi=epi, gas=gas, cni=cni, neu=neu, gla=gla, ic=ic,
               k1a=k1a, k1b=k1b, k0=k0, k3=k3, k4=k4, k8=k8, sto=sto, poly=poly, hyd=hyd,
               cyst_form=cyst_form, apop_cum=apop_cum, poly_form=poly_form, conv_cum=conv_cum, stolon_form=stolon_form)
    out["M"] = out["mus"] + out["epi"] + out["gas"] + out["cni"] + out["neu"] + out["gla"]
    out["C"] = out["k3"] + out["k4"]
    out["S"] = out["sto"] + out["k8"]
    out["G"] = out["poly"]
    out["N"] = out["M"] + out["ic"] + out["k1a"] + out["k1b"] + out["k0"] + out["k3"] + out["k4"] + out["k8"] + out["sto"] + out["poly"] + out["hyd"]
    if keep_trace:
        out["trace"] = tr
    return out


def simulate(X):
    c = _core(X)
    G = c["poly"]
    return {"target": np.log(G + 0.01), "raw": G,
            "extra": {"u": c["u"], "M": c["M"], "I": c["ic"], "K1a": c["k1a"], "K3": c["k3"], "K4": c["k4"],
                      "C": c["C"], "S": c["S"], "N": c["N"], "R": c["R"],
                      "cysts_formed": c["cyst_form"], "apoptosis_cleared": c["apop_cum"]}}


def raw_from_target(p):
    return np.maximum(np.exp(np.clip(p, -10, 10)) - 0.01, 0.0)


def _prod(c, a, b):
    return c[a] * c[b]


# ----------------------------------------------------------------------------- closed-loop protocol replay
# Stimulus -> switch -> TF module -> cell-state network -> morphological stage, 7-day replay.
CTRL = {"stress": 0.05, "hdac": 0.0, "ras_pi3k": 1.0, "chromatin": 1.0, "foxo": 1.0, "nfi": 1.0, "wnt11": 1.0,
        "soxf": 1.0, "klf": 1.0, "dlx": 1.0, "myc": 1.0, "apop": 1.0, "prolif": 1.0, "plasticity": 1.0,
        "mapk": 1.0, "notch": 1.0, "fgf": 1.0, "rho": 1.0, "jnk": 1.0, "lox5": 1.0, "wnt_can": 1.0, "exposure": 4.0}

PROTOCOLS = {
    # --- the paper's chemical-genetics panel (medusa MRD) ---
    "control (DMSO / untreated)": dict(CTRL),
    "ADT-007 (pan-RAS) 18 h, washout": dict(CTRL, ras_pi3k=0.08, exposure=18.0),
    "ADT-007 (pan-RAS) 24 h, washout": dict(CTRL, ras_pi3k=0.08, exposure=24.0),
    "ADT-007, no washout (persistent)": dict(CTRL, ras_pi3k=0.08, exposure=168.0),
    "BAY-293 (SOS1) 24 h, washout": dict(CTRL, ras_pi3k=0.25, exposure=24.0),
    "LY294002 (PI3K) 24 h, washout": dict(CTRL, ras_pi3k=0.35, exposure=24.0),
    "ipatasertib (AKT) 24 h, washout": dict(CTRL, ras_pi3k=0.30, exposure=24.0),
    "SAHA (HDACi) 24 h, washout": dict(CTRL, hdac=1.0, exposure=24.0),
    "TSA (HDACi) 24 h, washout": dict(CTRL, hdac=1.15, exposure=24.0),
    "CUDC-907 (HDAC + PI3K) 24 h, washout": dict(CTRL, hdac=0.55, ras_pi3k=0.50, exposure=24.0),
    "SAHA, no washout (persistent)": dict(CTRL, hdac=1.0, exposure=168.0),
    "heat shock (35 C, 4 min)": dict(CTRL, stress=1.4, exposure=4.0 / 60.0),
    "heat shock (35 C, 24 h)": dict(CTRL, stress=1.4, exposure=24.0),
    "spontaneous RD (aged medusa)": dict(CTRL, stress=0.60, exposure=72.0),
    "PD98059 (MEK) 24 h, washout": dict(CTRL, mapk=0.12, exposure=24.0),
    "SB203580 (p38) 24 h, washout": dict(CTRL, mapk=0.15, exposure=24.0),
    "PD98059 + SAHA (completion block)": dict(CTRL, hdac=1.0, mapk=0.12, exposure=24.0),
    "DAPT (Notch) + ADT-007": dict(CTRL, ras_pi3k=0.08, notch=0.12, exposure=18.0),
    "SU5402 (FGFR) + ADT-007": dict(CTRL, ras_pi3k=0.08, fgf=0.12, exposure=18.0),
    "Y27632 (ROCK) + ADT-007": dict(CTRL, ras_pi3k=0.08, rho=0.12, exposure=18.0),
    "SP600125 (JNK) + ADT-007": dict(CTRL, ras_pi3k=0.08, jnk=0.12, exposure=18.0),
    "zileuton (5-LOX) + ADT-007": dict(CTRL, ras_pi3k=0.08, lox5=0.12, exposure=18.0),
    "XAV939 (tankyrase/Wnt) + ADT-007": dict(CTRL, ras_pi3k=0.08, wnt_can=0.12, exposure=18.0),
    "CAIP (NFI) + ADT-007": dict(CTRL, ras_pi3k=0.08, nfi=0.35, exposure=18.0),
    "CAIP alone": dict(CTRL, nfi=0.35, exposure=4.0),
    "DAPT alone": dict(CTRL, notch=0.12, exposure=24.0),
    "Y27632 alone": dict(CTRL, rho=0.12, exposure=24.0),
    "XAV939 alone": dict(CTRL, wnt_can=0.12, exposure=24.0),
}
# PRR (polyp reverse remodelling): a dissected hydranth with the program already committed
PRR_INIT = dict(u=0.95, hyd=1.0, mus=0.0, epi=0.0, gas=0.0, cni=0.0, neu=0.0, gla=0.0, ic=0.16)
PRR_PROTOCOLS = {
    "PRR control (dissected polyp)": dict(CTRL),
    "PRR + DAPT (Notch)": dict(CTRL, notch=0.12),
    "PRR + SU5402 (FGFR)": dict(CTRL, fgf=0.12),
    "PRR + Y27632 (ROCK)": dict(CTRL, rho=0.12),
    "PRR + SP600125 (JNK)": dict(CTRL, jnk=0.12),
    "PRR + CAIP (NFI)": dict(CTRL, nfi=0.35),
    "PRR + zileuton (5-LOX)": dict(CTRL, lox5=0.12),
    "PRR + XAV939 (Wnt)": dict(CTRL, wnt_can=0.12),
}
STAGES = ["medusa", "4-leaf", "bubble", "cyst", "stolon", "juvenile polyp"]


def replay(protocol, P=None, T=None, dt=0.5, tissue=None):
    """Integrate one protocol and return the trace plus stage first-passage times."""
    p = dict(P0)
    if P:
        p.update(P)
    T = p["T_trace"] if T is None else T
    name = protocol if isinstance(protocol, str) else None
    if tissue is None:
        tissue = "polyp" if (name or "").startswith("PRR") else "medusa"
    if tissue == "polyp":
        row = dict(CTRL); row.update(PRR_PROTOCOLS[protocol] if isinstance(protocol, str) else protocol)
        init = dict(PRR_INIT)
    else:
        row = dict(CTRL); row.update(PROTOCOLS[protocol] if isinstance(protocol, str) else protocol)
        init = None
    X = np.array([[float(row[d]) for d in DIM]])
    out = _simulate_core(X, P, T=T, dt=dt, init=init, keep_trace=True)
    raw = out["trace"]
    tr = {k: raw[k][:, 0] for k in raw}
    tr["K1a"] = tr["k1a"]; tr["C"] = tr["k3"] + tr["k4"]; tr["S"] = tr["sto"] + tr["k8"]; tr["G"] = tr["poly"]
    t = np.arange(len(tr["u"])) * dt

    def first(mask, after_t=-1.0):
        k0 = 0 if after_t < 0 else int(np.searchsorted(t, after_t))
        idx = np.where(mask[k0:])[0]
        return None if len(idx) == 0 else round(float(t[k0 + idx[0]]), 2)

    # stages are sequential: each can only start after the previous one is reached
    t4 = first(tr["u"] > p["u_th"])
    tb = None if t4 is None else first(tr["M"] < 0.5, t4)
    tc = None if tb is None else first(tr["cyst_cum"] > p["th_cyst"], tb)
    ts = None if tc is None else first(tr["stolon_cum"] > p["th_stolon"], tc)
    tp = None if ts is None else first(tr["poly_cum"] > p["th_poly"], ts)
    times = {"commit_4leaf": t4, "bubble": tb, "cyst": tc, "stolon": ts, "juvenile_polyp": tp}
    return {"t": t, "trace": tr, "times": times,
            "rejuvenated": bool(tp is not None and tr["G"][-1] > REJUVENATED_G),
            "G_end": round(float(tr["G"][-1]), 4), "C_end": round(float(tr["C"][-1]), 4),
            "u_max": round(float(tr["u"].max()), 3), "N_end": round(float(tr["N"][-1]), 3),
            "tissue": tissue, "row": row}


# ----------------------------------------------------------------------------- first-principles candidate terms
# Intermediates of the governing equations (cells, TF drives, fluxes, phases, gates);
# the target polyp tissue G itself is never a candidate term.
def _term_fluxes(c):
    return c


TERMS = {
    # --- trigger module: RAS/PI3K-AKT -> FoxO -> NFI -> chromatin -> Wnt11 ---
    "FoxO release ratio K_F/(K_F + A)": lambda c: c["p"]["K_F"] / (c["p"]["K_F"] + 1.0 + (c["ras_pi3k"] - 1.0)),
    "FoxO nuclear drive F (final)": lambda c: c["F"],
    "NFI master-TF activity (final)": lambda c: c["Nf"],
    "chromatin openness O (final)": lambda c: c["O"],
    "RAS/PI3K brake 1/(1 + 0.8 A)": lambda c: 1.0 / (1.0 + 0.8 * c["ras_pi3k"]),
    "activation parameter Omega (final)": lambda c: c["Om"],
    "log activation parameter log(1 + Omega)": lambda c: np.log1p(np.maximum(c["Om"], 0.0)),
    "peak activation Omega_eff (including auto-activation)": lambda c: c["Om_peak"],
    "log peak activation log(1 + Omega_eff)": lambda c: np.log1p(np.maximum(c["Om_peak"], 0.0)),
    "Omega x FoxO": lambda c: c["Om"] * c["F"],
    "Omega x NFI": lambda c: c["Om"] * c["Nf"],
    "Omega x chromatin": lambda c: c["Om"] * c["O"],
    "Omega x Wnt11": lambda c: c["Om"] * c["wnt11"],
    # --- the cooperative auto-activating switch ---
    "auto-activation gain 1 + beta u_peak^1.5": lambda c: 1.0 + c["p"]["beta"] * np.power(c["upeak"], 1.5),
    "peak reprogramming TF activity u_peak": lambda c: c["upeak"],
    "reprogramming TF activity u (final)": lambda c: c["u"],
    "log(1 + u) reprogramming activity": lambda c: np.log1p(c["u"]),
    "switch hinge[u > u_th] (above commitment threshold)": lambda c: relu(c["u"] - c["p"]["u_th"]),
    "commitment c = relu(u - u_th)/(1 - u_th)": lambda c: c["c"],
    "square[u] (Hill curvature of the switch)": lambda c: c["u"] ** 2,
    "u at trigger withdrawal": lambda c: c["u_exp"],
    # --- reprogramming transcription-factor module ---
    "SoxF (tdoh9_g29705) drive": lambda c: c["Sox"],
    "Klf1/2/4 (tdoh9_g17337) drive": lambda c: c["Klf"],
    "Dlx1 (tdoh9_g9912) drive": lambda c: c["Dlx"],
    "FoxC (tdoh9_g8781) drive": lambda c: c["FoxC"],
    "Myc stolon-growth drive": lambda c: c["Myc"],
    "reprogramming competence Q = Hill(SoxF) Hill(Klf) Hill(Dlx)": lambda c: c["Q"],
    "log(1 + Q) competence": lambda c: np.log1p(c["Q"]),
    "Q x commitment c": lambda c: c["Q"] * c["c"],
    "FoxC x commitment c": lambda c: c["FoxC"] * c["c"],
    # --- medusa cell types remaining ---
    "muscle K7 fibres remaining": lambda c: c["mus"],
    "epidermis K12 cells remaining": lambda c: c["epi"],
    "gastrodermis K20/K30/K33 cells remaining": lambda c: c["gas"],
    "cnidocytes remaining": lambda c: c["cni"],
    "neurons remaining": lambda c: c["neu"],
    "gland cells remaining": lambda c: c["gla"],
    "i-cells K2 remaining": lambda c: c["ic"],
    "medusa somatic tissue M (sum of six somatic types)": lambda c: c["M"],
    "log(1 + medusa somatic tissue M)": lambda c: np.log1p(c["M"]),
    "total cell number N": lambda c: c["N"],
    "cell-number fold change log(N)": lambda c: np.log(c["N"] + 1e-6),
    # --- MRD / PRR cell states ---
    "K1a early reprogrammed cells": lambda c: c["k1a"],
    "K1b intermediate cells": lambda c: c["k1b"],
    "K0 gastrodermal-derived cells": lambda c: c["k0"],
    "K3 cyst-specific cells (early)": lambda c: c["k3"],
    "K4 cyst-specific cells (late)": lambda c: c["k4"],
    "cyst tissue C = K3 + K4": lambda c: c["C"],
    "log(1 + cyst tissue C)": lambda c: np.log1p(c["C"]),
    "K8 stolon-progenitor cells": lambda c: c["k8"],
    "stolon tissue S = K8 + stolon": lambda c: c["S"],
    "log(1 + stolon tissue S)": lambda c: np.log1p(c["S"]),
    "K1a + K1b early remodelled cells (K1a + K1b)": lambda c: c["k1a"] + c["k1b"],
    "K3 + K4 cyst fraction of all cells C/N": lambda c: c["C"] / (c["N"] + 1e-3),
    "transdifferentiated state fraction (K1a+K1b+K0+C)/(N)": lambda c: (c["k1a"] + c["k1b"] + c["k0"] + c["C"]) / (c["N"] + 1e-3),
    "muscle fraction of somatic tissue mus/M": lambda c: c["mus"] / (c["M"] + 1e-3),
    "epidermal fraction of somatic tissue epi/M": lambda c: c["epi"] / (c["M"] + 1e-3),
    "i-cell fraction of all cells I/N": lambda c: c["ic"] / (c["N"] + 1e-3),
    # --- cumulative integrals of the execution module ---
    "cysts formed (cumulative production of K3 + K4)": lambda c: c["cyst_form"],
    "log(1 + cysts formed)": lambda c: np.log1p(c["cyst_form"]),
    "medusa tissue transdifferentiated (cumulative)": lambda c: c["conv_cum"],
    "log(1 + transdifferentiated tissue)": lambda c: np.log1p(c["conv_cum"]),
    "tissue cleared by apoptosis / autophagy (cumulative)": lambda c: c["apop_cum"],
    "cleared fraction of medusa tissue apop_cum / 1": lambda c: c["apop_cum"],
    "cyst retention fraction C / (cysts formed + 0.01)": lambda c: c["C"] / (c["cyst_form"] + 0.01),
    "cyst condensation fraction K4 / (K3 + K4)": lambda c: c["k4"] / (c["C"] + 0.01),
    "clearance-to-conversion ratio apop_cum / (conv_cum + 0.01)": lambda c: c["apop_cum"] / (c["conv_cum"] + 0.01),
    "conversion yield conv_cum / N0": lambda c: c["conv_cum"],
    # --- phase, completion gate, arrest and growth ---
    # (the products early-phase = c*(1 - Hill(K4)) and growth-drive x late-cyst phase are not offered as
    #  candidates: they restate the target's own build-up and would fail the leakage audit)
    "late-cyst phase Hill(K4) (switches apoptosis off, proliferation on)": lambda c: hill(c["k4"], c["p"]["K_k4s"], 2.0),
    "completion pathway gate G_ax (MAPK x Notch x FGFR x RHO x JNK x 5-LOX x Wnt)": lambda c: c["G_ax"],
    "log completion gate": lambda c: np.log(c["G_ax"] + 0.01),
    "withdrawal-arrest state R (persistent exposure)": lambda c: c["R"],
    "arrest at withdrawal R_end": lambda c: c["R_end"],
    "arrest block Hill(R)": lambda c: hill(c["R"], c["p"]["arr_K"], 2.0),
    "growth drive Hill(prolif x phase) x G_ax x NFI x wash x (1 - arrest)": lambda c: c["grow"],
    "log growth drive": lambda c: np.log(c["grow"] + 0.02),
    "growth gate x cyst C": lambda c: c["grow"] * c["C"],
    "completion gate x cyst C": lambda c: c["G_ax"] * c["C"],
    "washout x arrest (1 - block) x R": lambda c: (1.0 - hill(c["R"], c["p"]["arr_K"], 2.0)) * c["R"],
    "proliferation x late-cyst phase": lambda c: c["prolif"] * hill(c["k4"], c["p"]["K_k4s"], 2.0),
    "i-cell contribution to the stolon wave (I x phase)": lambda c: c["ic"] * hill(c["k4"], c["p"]["K_k4s"], 2.0),
    # --- exposure-duration couplings (exposure is not in PAIR_DIMS) ---
    "HDACi x exposure (chromatin-opening dose)": lambda c: _prod(c, "hdac", "exposure"),
    "RAS/PI3K inhibition x exposure ((1 - ras) x exposure)": lambda c: (1.0 - c["ras_pi3k"]) * c["exposure"],
    "stress x exposure": lambda c: _prod(c, "stress", "exposure"),
    "FoxO x exposure": lambda c: _prod(c, "foxo", "exposure"),
    "NFI x exposure": lambda c: _prod(c, "nfi", "exposure"),
    "Wnt11 x exposure": lambda c: _prod(c, "wnt11", "exposure"),
    "chromatin x exposure": lambda c: _prod(c, "chromatin", "exposure"),
    "SoxF x exposure": lambda c: _prod(c, "soxf", "exposure"),
    "Klf x exposure": lambda c: _prod(c, "klf", "exposure"),
    "Dlx1 x exposure": lambda c: _prod(c, "dlx", "exposure"),
    "Myc x exposure": lambda c: _prod(c, "myc", "exposure"),
    "apoptosis x exposure": lambda c: _prod(c, "apop", "exposure"),
    "proliferation x exposure": lambda c: _prod(c, "prolif", "exposure"),
    "plasticity x exposure": lambda c: _prod(c, "plasticity", "exposure"),
    # --- physiological hinges ---
    "stress hinge[stress > 0.5]": lambda c: relu(c["stress"] - 0.5),
    "exposure hinge[exposure > 28 h] (beyond the washout window)": lambda c: relu(c["exposure"] - 28.0),
    "FoxO hinge[FoxO > 1.0]": lambda c: relu(c["foxo"] - 1.0),
    "RAS/PI3K hinge[ras_pi3k < 0.5] (inhibited state)": lambda c: relu(0.5 - c["ras_pi3k"]),
    "HDACi hinge[hdac > 0.5]": lambda c: relu(c["hdac"] - 0.5),
    "MAPK hinge[mapk < 0.5] (pathway inhibited)": lambda c: relu(0.5 - c["mapk"]),
    "Notch hinge[notch < 0.5] (pathway inhibited)": lambda c: relu(0.5 - c["notch"]),
    "5-LOX hinge[lox5 < 0.5] (pathway inhibited)": lambda c: relu(0.5 - c["lox5"]),
}

TERMS_ORDER = list(TERMS.keys())


def TERMS_FN(X):
    c = _core(X)
    return {k: fn(c) for k, fn in TERMS.items()}
