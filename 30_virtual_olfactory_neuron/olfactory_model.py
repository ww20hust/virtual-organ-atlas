"""Virtual olfactory sensory neuron: odorant transduction and adaptation.

A steady-state model of the ciliary olfactory cascade.  Odorant binds odorant
receptors (OR) coupled to G_olf; adenylyl cyclase III (ACIII) makes cAMP;
cyclic-nucleotide-gated channels (CNGA2) admit Na⁺ and Ca²⁺, and Ca²⁺-gated
Cl⁻ channels (ANO2) amplify the depolarising current.  Ca²⁺-calmodulin
feedback desensitises CNG channels; PDE1C and GRK3/arrestin terminate the
signal; the sustentacular (supporting) cell maintains ionic homeostasis and is
the entry route for respiratory viruses (ACE2).  Phenotype: log receptor
current (odorant response).
"""
from __future__ import annotations

import numpy as np
from core.modelkit import hill, sigmoid, relu

SLUG = "olfactory_neuron"
TITLE = "Virtual Olfactory Sensory Neuron"
SLUG_ZH = "虚拟嗅感觉神经元"
TARGET_LABEL = "log odorant-evoked receptor current"
RAW_LABEL = "odorant-evoked current (relative units)"

DIM = ["odorant", "or_affinity", "g_olf", "aciii", "cnga2", "ano2", "ca_calmodulin",
       "pde1c", "grk3", "ciliary_camp", "support_cell", "mucus_flow"]
LABEL = {
    "odorant": "odorant concentration", "or_affinity": "odorant-receptor affinity",
    "g_olf": "G_olf coupling", "aciii": "adenylyl cyclase III", "cnga2": "CNGA2 channel density",
    "ano2": "ANO2 (TMEM16B) Cl⁻ channel", "ca_calmodulin": "Ca²⁺–calmodulin feedback",
    "pde1c": "PDE1C (Ca²⁺-activated PDE)", "grk3": "GRK3 / β-arrestin desensitisation",
    "ciliary_camp": "ciliary cAMP baseline", "support_cell": "sustentacular support cell function",
    "mucus_flow": "mucociliary mucus flow (odorant delivery)",
}
SHORT = {
    "odorant": "odorant", "or_affinity": "OR", "g_olf": "G_olf", "aciii": "ACIII",
    "cnga2": "CNGA2", "ano2": "ANO2", "ca_calmodulin": "CaM", "pde1c": "PDE1C",
    "grk3": "GRK3", "ciliary_camp": "cAMP", "support_cell": "support", "mucus_flow": "mucus",
}
# prior direction on odorant current
SIGN = {"odorant": +0.30, "or_affinity": +0.28, "g_olf": +0.28, "aciii": +0.32, "cnga2": +0.32,
        "ano2": +0.28, "ca_calmodulin": -0.22, "pde1c": -0.18, "grk3": -0.20,
        "ciliary_camp": +0.12, "support_cell": +0.18, "mucus_flow": +0.18}
SAMPLE = {
    "odorant": (0.05, 2.5, "lin"), "or_affinity": (0.25, 1.8, "lin"), "g_olf": (0.3, 1.8, "lin"),
    "aciii": (0.3, 1.8, "lin"), "cnga2": (0.3, 1.8, "lin"), "ano2": (0.3, 1.8, "lin"),
    "ca_calmodulin": (0.2, 2.0, "lin"), "pde1c": (0.2, 1.8, "lin"), "grk3": (0.2, 1.8, "lin"),
    "ciliary_camp": (0.2, 1.8, "lin"), "support_cell": (0.25, 1.8, "lin"), "mucus_flow": (0.25, 1.8, "lin"),
}
PAIR_DIMS = ["odorant", "or_affinity", "g_olf", "aciii", "cnga2", "ano2", "ca_calmodulin", "pde1c", "grk3", "support_cell"]
N_SCENARIOS = 2400
PROFILE = ("odorant", "grk3", [0.3, 0.9, 1.6])


def _core(X):
    c = {d: X[:, i] for i, d in enumerate(DIM)}
    OD, ORA, GOLF, AC, CNG, ANO, CAM, PDE, GRK, CAMP0, SUP, MUC = [c[d] for d in DIM]
    # effective odorant at the cilia: delivered by mucus flow, cleaned by support-cell homeostasis
    od_eff = hill(OD * ORA * MUC * (0.55 + 0.45 * hill(SUP, 0.6, 1.6)), 0.80, 1.7)
    # receptor activation with fast GRK3/arrestin desensitisation (state-dependent: active complex feeds GRK)
    active = hill(od_eff * GOLF * 1.25, 0.65, 1.9)
    desens = 1.0 / (1.0 + 0.95 * hill(GRK * active, 0.65, 1.7))
    # cAMP synthesis: G_olf-activated ACIII; hydrolysis by Ca-activated PDE1C; basal cAMP adds
    ca0 = hill(active, 0.5, 1.5)
    synth = (0.20 * CAMP0 + 1.55 * AC * active) * desens
    hydr = 0.35 + 0.85 * hill(PDE * (0.35 + 0.75 * ca0), 0.65, 1.7)
    camp = synth / hydr
    # CNG channel gating by cAMP (cooperative n=2.2), attenuated by Ca-calmodulin feedback
    feedback = 0.96 / (1.0 + 0.85 * hill(CAM * np.clip(ca0, 0.0, 1.0) + CAM * 0.05, 0.65, 1.6))
    cng_open = hill(camp * 1.25, 0.55, 2.2) * feedback
    ca_in = cng_open * CNG * (0.35 + 0.65 * hill(SUP, 0.6, 1.6))
    # secondary Cl- amplification through ANO2: Ca-gated, drives most of the inward current
    cl_open = hill(ca_in, 0.42, 1.9)
    ano = ANO * cl_open * hill(SUP, 0.6, 1.6)
    current = 0.55 * ca_in + 0.85 * ano
    return dict(c, od_eff=od_eff, active=active, desens=desens, ca0=ca0, synth=synth, hydr=hydr,
                camp=camp, cng_open=cng_open, ca_in=ca_in, cl_open=cl_open, ano=ano, current=current)


def simulate(X):
    c = _core(X)
    return {"target": np.log(c["current"] + 0.03), "raw": c["current"],
            "extra": {"camp": c["camp"], "cng": c["cng_open"], "current": c["current"]}}


def raw_from_target(p):
    return np.exp(p)


TERMS = {
    "CNG open fraction (cAMP Hill n=2.2 x CaM feedback)": lambda c: c["cng_open"],
    "logit CNG opening": lambda c: np.log((c["cng_open"] + 1e-3) / (1.0 - c["cng_open"] + 1e-3)),
    "ciliary cAMP level": lambda c: c["camp"],
    "log cAMP level": lambda c: np.log(c["camp"] + 0.02),
    "cAMP synthesis (ACIII x active complex x desens)": lambda c: c["synth"],
    "cAMP hydrolysis (PDE1C x Ca²⁺)": lambda c: c["hydr"],
    "log hydrolysis brake": lambda c: np.log(c["hydr"]),
    "receptor active complex (odorant x OR x G_olf Hill)": lambda c: c["active"],
    "log receptor activation": lambda c: np.log(c["active"] + 0.02),
    "effective odorant (OR affinity x mucus x support)": lambda c: c["od_eff"],
    "desensitisation factor (1 / (1 + 0.95 GRK x active))": lambda c: c["desens"],
    "log desensitisation factor": lambda c: np.log(c["desens"]),
    "CNG Ca²⁺ inward current": lambda c: c["ca_in"],
    "Ca²⁺-gated Cl⁻ opening (ANO2 Hill)": lambda c: c["cl_open"],
    "ANO2 Cl⁻ current": lambda c: c["ano"],
    "odorant x OR affinity": lambda c: c["odorant"] * c["or_affinity"],
    "odorant x G_olf": lambda c: c["odorant"] * c["g_olf"],
    "odorant x mucus flow": lambda c: c["odorant"] * c["mucus_flow"],
    "odorant x support cell": lambda c: c["odorant"] * c["support_cell"],
    "OR affinity x G_olf": lambda c: c["or_affinity"] * c["g_olf"],
    "G_olf x ACIII": lambda c: c["g_olf"] * c["aciii"],
    "ACIII x CNGA2": lambda c: c["aciii"] * c["cnga2"],
    "ACIII x PDE1C (synthesis vs hydrolysis)": lambda c: c["aciii"] * c["pde1c"],
    "ACIII x GRK3 (desensitisation)": lambda c: c["aciii"] * c["grk3"],
    "CNGA2 x ANO2 (dual conductance amplification)": lambda c: c["cnga2"] * c["ano2"],
    "CNGA2 x Ca-calmodulin (Ca feedback)": lambda c: c["cnga2"] * c["ca_calmodulin"],
    "ANO2 x Ca-calmodulin": lambda c: c["ano2"] * c["ca_calmodulin"],
    "ANO2 x GRK3": lambda c: c["ano2"] * c["grk3"],
    "Ca-calmodulin x PDE1C (Ca-driven hydrolysis)": lambda c: c["ca_calmodulin"] * c["pde1c"],
    "Ca-calmodulin x support cell": lambda c: c["ca_calmodulin"] * c["support_cell"],
    "PDE1C x GRK3 (dual termination)": lambda c: c["pde1c"] * c["grk3"],
    "GRK3 x odorant (desensitisation at high odorant)": lambda c: c["grk3"] * c["odorant"],
    "GRK3 hinge[GRK3 > 1.0]": lambda c: relu(c["grk3"] - 1.0),
    "Ca-calmodulin hinge[CaM > 1.1]": lambda c: relu(c["ca_calmodulin"] - 1.1),
    "PDE1C hinge[PDE1C > 1.1]": lambda c: relu(c["pde1c"] - 1.1),
    "support cell x mucus flow": lambda c: c["support_cell"] * c["mucus_flow"],
    "support cell x GRK3": lambda c: c["support_cell"] * c["grk3"],
    "support cell x PDE1C": lambda c: c["support_cell"] * c["pde1c"],
    "support cell x ANO2": lambda c: c["support_cell"] * c["ano2"],
    "mucus flow x CNGA2": lambda c: c["mucus_flow"] * c["cnga2"],
    "mucus flow x PDE1C": lambda c: c["mucus_flow"] * c["pde1c"],
    "basal cAMP x ACIII": lambda c: c["ciliary_camp"] * c["aciii"],
    "basal cAMP x Ca-calmodulin (noise suppression)": lambda c: c["ciliary_camp"] * c["ca_calmodulin"],
    "odorant hinge[odorant > 1.3]": lambda c: relu(c["odorant"] - 1.3),
    "square[active] (receptor Hill curvature)": lambda c: c["active"] ** 2,
    "log(1 + cAMP)": lambda c: np.log1p(c["camp"]),
    "od_eff x ANO2": lambda c: c["od_eff"] * c["ano2"],
    "CNGA2 x support cell": lambda c: c["cnga2"] * c["support_cell"],
    "G_olf x GRK3": lambda c: c["g_olf"] * c["grk3"],
}

TERMS_ORDER = list(TERMS.keys())


def TERMS_FN(X):
    c = _core(X)
    return {k: fn(c) for k, fn in TERMS.items()}
