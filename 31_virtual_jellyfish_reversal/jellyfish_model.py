"""Virtual Turritopsis dohrnii jellyfish: life-cycle reversal and organismal rejuvenation.

A first-principles dynamical model of the medusa-to-polyp reversal described by
Grigorenko et al., Cell 189, 7994-8015 (2026) ("Genome reprogramming drives life
cycle reversal and organismal rejuvenation").  The paper's mechanism is a
reprogramming switch:

* RAS/PI3K/AKT signalling phosphorylates FoxO and keeps it out of the nucleus.
  Inhibiting the axis (ADT-007 pan-RAS, BAY-293 SOS1, LY294002 PI3K, ipatasertib
  AKT) releases FoxO; heat shock / ageing stress adds to the same drive.
* FoxO and the single NFI ortholog (NFIC, tdoh9_g14403) are the master
  transcription factors; chromatin accessibility (raised by HDAC inhibitors
  SAHA/TSA/CUDC-907) gates their access to the genome; Wnt11 (tdoh9_g8568, one of
  seven paralogs) is the upstream signal.
* The activation parameter Omega = c_R * F * Nf * O * Wnt11 / (1 + 0.8 A) drives a
  cooperative auto-activating switch u' = (Hill(Omega (1 + beta u^1.5)) - u)/tau_u.
  That positive feedback turns a graded trigger into an all-or-none commitment:
  above a threshold u_th the reversible organismal trans-morphosis (ROT) runs.
* Committed state c drives (i) transdifferentiation of medusa somatic cells
  (muscle K7 -> K1a) and (ii) proliferation of i-cells (K2) into a plastic
  progenitor pool P; apoptosis/autophagy clears medusa tissue; P condenses into a
  cyst C; with the trigger washed out, stolon/polyp growth signalling converts
  the cyst into juvenile polyp tissue G (the rejuvenated organism).
* Every chemical inducer requires washout (15-28 h): persistent exposure builds a
  withdrawal-arrest state R that blocks stolon outgrowth, leaving the cyst
  arrested.  Washout gates growth as well.

Phenotype (target): log rejuvenated polyp tissue G = log(G + 0.01); raw: G.
"""
from __future__ import annotations

import numpy as np
from core.modelkit import hill, relu

SLUG = "jellyfish_reversal"
TITLE = "Virtual Turritopsis Jellyfish"
SLUG_ZH = "虚拟灯塔水母（生命周期逆转）"
TARGET_LABEL = "log rejuvenated polyp tissue"
RAW_LABEL = "rejuvenated polyp/stolon tissue (relative to medusa)"

DIM = ["stress", "hdac", "ras_pi3k", "foxo", "nfi", "wnt11", "chromatin", "apop",
       "prolif", "plasticity", "growth_sig", "exposure"]
LABEL = {
    "stress": "reversal stress (heat shock / ageing cue)",
    "hdac": "HDAC-inhibitor dose (SAHA/TSA; chromatin opening)",
    "ras_pi3k": "RAS/PI3K/AKT activity (1 = normal; < 1 inhibited)",
    "foxo": "FoxO abundance",
    "nfi": "NFI (NFIC, tdoh9_g14403) master transcription factor",
    "wnt11": "Wnt11 (tdoh9_g8568) signalling",
    "chromatin": "chromatin remodelling capacity",
    "apop": "apoptosis / autophagy clearance capacity",
    "prolif": "i-cell (K2) proliferation capacity",
    "plasticity": "somatic transdifferentiation plasticity",
    "growth_sig": "stolon / polyp growth signalling",
    "exposure": "trigger exposure before washout (h)",
}
SHORT = {
    "stress": "stress", "hdac": "HDACi", "ras_pi3k": "RAS/PI3K", "foxo": "FoxO",
    "nfi": "NFI", "wnt11": "Wnt11", "chromatin": "chromatin", "apop": "apoptosis",
    "prolif": "i-cell prolif", "plasticity": "plasticity", "growth_sig": "growth sig",
    "exposure": "exposure",
}
# prior direction on log rejuvenated polyp tissue (standardised main effects)
SIGN = {"stress": +0.20, "hdac": +0.10, "ras_pi3k": -0.22, "foxo": +0.40, "nfi": +0.28,
        "wnt11": +0.24, "chromatin": +0.26, "apop": -0.03, "prolif": +0.08, "plasticity": +0.13,
        "growth_sig": +0.07, "exposure": -0.03}
SAMPLE = {
    "stress": (0.05, 1.5, "lin"), "hdac": (0.0, 1.5, "lin"), "ras_pi3k": (0.05, 1.3, "lin"),
    "foxo": (0.3, 1.8, "lin"), "nfi": (0.3, 1.8, "lin"), "wnt11": (0.3, 1.8, "lin"),
    "chromatin": (0.3, 1.8, "lin"), "apop": (0.3, 1.8, "lin"), "prolif": (0.3, 1.8, "lin"),
    "plasticity": (0.3, 1.8, "lin"), "growth_sig": (0.2, 1.8, "lin"), "exposure": (2.0, 100.0, "lin"),
}
PAIR_DIMS = ["stress", "hdac", "ras_pi3k", "foxo", "nfi", "wnt11", "chromatin", "apop",
             "prolif", "plasticity", "growth_sig"]
N_SCENARIOS = 2400
PROFILE = ("exposure", "ras_pi3k", [0.08, 0.35, 1.0])

# rate constants and dimensionless parameters of the switch (hour units)
P0 = dict(tau_c=2.5,      # drug / stress washout time constant (h)
          c_R=1.5,        # strength of the FoxO-NFI-Wnt11 activation parameter
          beta=30.0,      # auto-activation gain of the reprogramming switch
          K_u=1.05, n_u=3.0, tau_u=1.5,   # switch Hill threshold, cooperativity, relaxation (h)
          u_th=0.35,      # commitment threshold on u
          g_h=1.6,        # HDAC-inhibitor gain on chromatin accessibility
          K_F=0.6,        # RAS/PI3K-AKT half-saturation for FoxO nuclear exclusion
          k_conv=0.085,   # transdifferentiation rate (medusa somatic -> plastic)
          k_i=0.004,      # i-cell proliferation influx
          k_death=0.09,   # medusa tissue clearance (apoptosis/autophagy)
          k_apopP=0.006,  # apoptosis of plastic progenitors
          k_cyst=0.05,    # cyst condensation from plastic progenitors
          f_P=0.8,        # yield of progenitors per transdifferentiated cell
          k_grow=0.10,    # stolon/polyp outgrowth from cyst
          K_g=0.45,       # half-saturation of growth drive
          k_arr=0.015,    # build-up of the withdrawal-arrest state under persistent exposure
          arr_th=0.35, arr_K=0.35,   # trigger threshold and Hill constant of arrest
          dt=0.25, T=144.0)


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


def _simulate_core(X, P=None):
    p = dict(P0)
    if P:
        p.update(P)
    cols = {d: X[:, i] for i, d in enumerate(DIM)}
    dt = p["dt"]
    n_steps = int(round(p["T"] / dt))
    n = len(X)
    u = np.zeros(n); M = np.ones(n); Pp = np.zeros(n); C = np.zeros(n); G = np.zeros(n); R = np.zeros(n)
    formed = np.zeros(n); conv = np.zeros(n); death = np.zeros(n)
    upeak = np.zeros(n); u_exp = np.zeros(n); Om_peak = np.zeros(n); R_end = np.zeros(n)
    E0 = np.ones(n); A0 = cols["ras_pi3k"].copy(); S0 = cols["stress"].copy()
    F = cols["foxo"] * (p["K_F"] / (p["K_F"] + A0)) * (1.0 + 0.45 * S0)
    Nf = cols["nfi"] * (0.35 + 0.65 * hill(F, 0.6, 2.0)) * (1.0 + 0.6 * S0)
    O = cols["chromatin"] * (1.0 + p["g_h"] * cols["hdac"] + 0.5 * S0)
    Om = p["c_R"] * F * Nf * O * cols["wnt11"] / (1.0 + 0.8 * A0)
    for k in range(n_steps + 1):
        t = k * dt
        E = np.where(t <= cols["exposure"], 1.0, np.exp(-(t - cols["exposure"]) / p["tau_c"]))
        S = cols["stress"] * E
        A = 1.0 + (cols["ras_pi3k"] - 1.0) * E
        F = cols["foxo"] * (p["K_F"] / (p["K_F"] + A)) * (1.0 + 0.45 * S)
        Nf = cols["nfi"] * (0.35 + 0.65 * hill(F, 0.6, 2.0)) * (1.0 + 0.6 * S)
        O = cols["chromatin"] * (1.0 + p["g_h"] * cols["hdac"] * E + 0.5 * S)
        Om = p["c_R"] * F * Nf * O * cols["wnt11"] / (1.0 + 0.8 * A)
        Om_eff = Om * (1.0 + p["beta"] * np.power(u, 1.5))
        Om_peak = np.maximum(Om_peak, Om_eff)
        u_eq = hill(Om_eff, p["K_u"], p["n_u"])
        u = np.clip(u + dt * (u_eq - u) / p["tau_u"], 0.0, 1.0)
        before = t <= cols["exposure"]
        u_exp = np.where(before, u, u_exp)
        R_end = np.where(before, R, R_end)
        upeak = np.maximum(upeak, u)
        c = np.clip((u - p["u_th"]) / (1.0 - p["u_th"]), 0.0, 1.0)
        j_conv = p["k_conv"] * cols["plasticity"] * c * M
        j_i = p["k_i"] * cols["plasticity"] * c * (0.5 + 0.5 * hill(cols["prolif"], 0.6, 1.5))
        j_death = p["k_death"] * cols["apop"] * M * hill(Pp + C, 0.25, 2.0)
        j_apopP = p["k_apopP"] * cols["apop"] * Pp * hill(M, 0.3, 2.0)
        j_cyst = p["k_cyst"] * c * Pp * (0.08 + 0.92 * hill(cols["apop"], 0.55, 1.8)) * (1.0 + 0.35 * C)
        trig = np.maximum.reduce([cols["hdac"] * E, (1.0 - cols["ras_pi3k"]) * E, 0.7 * cols["stress"] * E])
        R = np.clip(R + dt * p["k_arr"] * c * relu(trig - p["arr_th"]) * (1.0 - R), 0.0, 1.0)
        block = hill(R, p["arr_K"], 2.0)
        drug_tail = np.maximum(cols["hdac"] * E, (1.0 - cols["ras_pi3k"]) * E)
        wash_gate = 1.0 - 0.95 * np.clip(drug_tail, 0.0, 1.0)
        grow_drive = hill(cols["prolif"] * cols["growth_sig"], p["K_g"], 2.0) * wash_gate * (1.0 - block)
        j_grow = p["k_grow"] * C * grow_drive
        M = np.maximum(M + dt * (-j_conv - j_death), 0.0)
        Pp = np.maximum(Pp + dt * (p["f_P"] * j_conv + j_i - j_apopP - j_cyst), 0.0)
        C = np.maximum(C + dt * (j_cyst - j_grow), 0.0)
        G = np.maximum(G + dt * j_grow, 0.0)
        formed = formed + dt * j_cyst
        conv = conv + dt * j_conv
        death = death + dt * j_death
    c = np.clip((u - p["u_th"]) / (1.0 - p["u_th"]), 0.0, 1.0)
    block = hill(R, p["arr_K"], 2.0)
    E = np.where(p["T"] <= cols["exposure"], 1.0, np.exp(-(p["T"] - cols["exposure"]) / p["tau_c"]))
    drug_tail = np.maximum(cols["hdac"] * E, (1.0 - cols["ras_pi3k"]) * E)
    wash_gate = 1.0 - 0.95 * np.clip(drug_tail, 0.0, 1.0)
    grow_drive = hill(cols["prolif"] * cols["growth_sig"], p["K_g"], 2.0) * wash_gate * (1.0 - block)
    return dict(cols, p=p, u=u, upeak=upeak, u_exp=u_exp, c=c, M=M, P=Pp, C=C, G=G, R=R, R_end=R_end,
                formed=formed, conv=conv, death=death, block=block, wash_gate=wash_gate,
                grow_drive=grow_drive, Om0=Om, Om_peak=Om_peak, F0=F, Nf0=Nf, O0=O, A0=A0, S0=S0)


def simulate(X):
    c = _core(X)
    G = c["G"]
    return {"target": np.log(G + 0.01), "raw": G,
            "extra": {"u": c["u"], "M": c["M"], "P": c["P"], "C": c["C"], "G": G, "R": c["R"]}}


def raw_from_target(p):
    return np.maximum(np.exp(p) - 0.01, 0.0)


def _prod(c, a, b):
    return c[a] * c[b]


# ----------------------------------------------------------------------------- first-principles candidate terms
# Rates and dimensionless groups of the reprogramming switch (inputs and
# intermediates of the governing equations; the target G itself is never a term).
TERMS = {
    # --- trigger module: RAS/PI3K-AKT -> FoxO -> NFI -> chromatin -> Wnt11 ---
    "FoxO release ratio K_F/(K_F + A)": lambda c: c["p"]["K_F"] / (c["p"]["K_F"] + c["A0"]),
    "FoxO nuclear drive F (abundance x release x stress)": lambda c: c["F0"],
    "NFI master-TF drive (FoxO-gated, stress-boosted)": lambda c: c["Nf0"],
    "chromatin openness O (HDACi gain x remodelling x stress)": lambda c: c["O0"],
    "RAS/PI3K brake 1/(1 + 0.8 A)": lambda c: 1.0 / (1.0 + 0.8 * c["A0"]),
    "activation parameter Omega = c_R F Nf O Wnt11/(1 + 0.8 A)": lambda c: c["Om0"],
    "log activation parameter log(1 + Omega)": lambda c: np.log1p(c["Om0"]),
    "Omega x FoxO": lambda c: c["Om0"] * c["F0"],
    "Omega x chromatin": lambda c: c["Om0"] * c["O0"],
    "Omega x Wnt11": lambda c: c["Om0"] * c["wnt11"],
    # --- the cooperative auto-activating switch ---
    "auto-activation gain 1 + beta u_peak^1.5": lambda c: 1.0 + c["p"]["beta"] * np.power(c["upeak"], 1.5),
    "peak activation Omega_eff (including auto-activation)": lambda c: c["Om_peak"],
    "log peak activation log(1 + Omega_eff)": lambda c: np.log1p(c["Om_peak"]),
    "peak reprogramming TF activity u_peak": lambda c: c["upeak"],
    "reprogramming TF activity u (final)": lambda c: c["u"],
    "log(1 + u) reprogramming activity": lambda c: np.log1p(c["u"]),
    "switch hinge[u > u_th] (above commitment threshold)": lambda c: relu(c["u"] - c["p"]["u_th"]),
    "commitment c = relu(u - u_th)/(1 - u_th)": lambda c: c["c"],
    "square[u] (Hill curvature of the switch)": lambda c: c["u"] ** 2,
    "u at trigger withdrawal": lambda c: c["u_exp"],
    # --- execution module: transdifferentiation, i-cells, apoptosis, cyst ---
    "medusa tissue remaining M": lambda c: c["M"],
    "plastic progenitor pool P": lambda c: c["P"],
    "cyst intermediate C": lambda c: c["C"],
    "cysts formed (cumulative j_cyst integral)": lambda c: c["formed"],
    "log(1 + cysts formed)": lambda c: np.log1p(c["formed"]),
    "medusa tissue transdifferentiated (cumulative j_conv integral)": lambda c: c["conv"],
    "medusa tissue cleared by apoptosis (cumulative j_death integral)": lambda c: c["death"],
    "cyst retention fraction C / (cysts formed)": lambda c: c["C"] / (c["formed"] + 0.01),
    "progenitor-to-cyst conversion yield C / (P + C)": lambda c: c["C"] / (c["P"] + c["C"] + 0.01),
    "transdifferentiation flux k_conv x plasticity x c x M": lambda c: c["p"]["k_conv"] * c["plasticity"] * c["c"] * c["M"],
    "clearance-to-conversion ratio (k_death x apop x c)": lambda c: c["p"]["k_death"] * c["apop"] * c["c"],
    # --- washout / arrest / growth module ---
    "withdrawal-arrest state R (persistent exposure)": lambda c: c["R"],
    "arrest at withdrawal R_end": lambda c: c["R_end"],
    "arrest block Hill(R)": lambda c: c["block"],
    "post-washout growth gate (1 - 0.95 drug tail)": lambda c: c["wash_gate"],
    "growth drive Hill(prolif x growth_sig) x wash x (1 - arrest)": lambda c: c["grow_drive"],
    "log growth drive": lambda c: np.log(c["grow_drive"] + 0.02),
    "washout x arrest (1 - block) x R": lambda c: (1.0 - c["block"]) * c["R"],
    "growth gate x cyst C": lambda c: c["wash_gate"] * c["C"],
    # --- exposure-duration couplings (exposure is not in PAIR_DIMS) ---
    "HDACi x exposure (chromatin-opening dose)": lambda c: _prod(c, "hdac", "exposure"),
    "RAS/PI3K inhibition x exposure ((1 - ras) x exposure)": lambda c: (1.0 - c["ras_pi3k"]) * c["exposure"],
    "stress x exposure": lambda c: _prod(c, "stress", "exposure"),
    "FoxO x exposure": lambda c: _prod(c, "foxo", "exposure"),
    "NFI x exposure": lambda c: _prod(c, "nfi", "exposure"),
    "Wnt11 x exposure": lambda c: _prod(c, "wnt11", "exposure"),
    "chromatin x exposure": lambda c: _prod(c, "chromatin", "exposure"),
    "growth signalling x exposure": lambda c: _prod(c, "growth_sig", "exposure"),
    "clearance x exposure": lambda c: _prod(c, "apop", "exposure"),
    "plasticity x exposure": lambda c: _prod(c, "plasticity", "exposure"),
    "i-cell proliferation x exposure": lambda c: _prod(c, "prolif", "exposure"),
    # --- physiological hinges ---
    "stress hinge[stress > 0.5]": lambda c: relu(c["stress"] - 0.5),
    "exposure hinge[exposure > 28 h] (beyond the washout window)": lambda c: relu(c["exposure"] - 28.0),
    "FoxO hinge[FoxO > 1.0]": lambda c: relu(c["foxo"] - 1.0),
    "RAS/PI3K hinge[ras_pi3k < 0.5] (inhibited state)": lambda c: relu(0.5 - c["ras_pi3k"]),
}

TERMS_ORDER = list(TERMS.keys())


def TERMS_FN(X):
    c = _core(X)
    return {k: fn(c) for k, fn in TERMS.items()}
