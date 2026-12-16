"""Virtual neutrophil: chemotaxis, oxidative burst and NETosis at an infection site.

A steady-state model of bacterial clearance by a recruited neutrophil.  CXCL8
and complement (C5a) guide chemotaxis through CXCR2 and actin polarisation;
phagocytosis depends on integrin avidity; the NADPH-oxidase burst and MPO
produce hypochlorous acid; SOD dismutates superoxide; beyond a ROS threshold
PAD4-driven NETosis traps bacteria; glucocorticoids blunt recruitment and
killing.  Phenotype: log bacterial clearance rate.
"""
from __future__ import annotations

import numpy as np
from core.modelkit import hill, sigmoid, relu

SLUG = "neutrophil"
TITLE = "Virtual Neutrophil"
SLUG_ZH = "虚拟中性粒细胞"
TARGET_LABEL = "log bacterial clearance rate"
RAW_LABEL = "bacterial clearance rate (relative units)"

DIM = ["bacteria", "complement", "cxcl8", "cxcr2", "nadph", "mpo", "sod",
       "actin", "integrin", "glucocorticoid", "oxygen", "il10"]
LABEL = {
    "bacteria": "bacterial load", "complement": "complement (C5a) activation",
    "cxcl8": "CXCL8 (IL-8)", "cxcr2": "CXCR2 receptor density", "nadph": "NADPH oxidase (NOX2) activity",
    "mpo": "myeloperoxidase (MPO)", "sod": "superoxide dismutase (SOD)", "actin": "actin polarisation",
    "integrin": "integrin avidity (phagocytosis)", "glucocorticoid": "glucocorticoid exposure",
    "oxygen": "tissue oxygen tension", "il10": "IL-10 (anti-inflammatory)",
}
SHORT = {
    "bacteria": "bacteria", "complement": "C5a", "cxcl8": "CXCL8", "cxcr2": "CXCR2",
    "nadph": "NOX2", "mpo": "MPO", "sod": "SOD", "actin": "actin", "integrin": "integrin",
    "glucocorticoid": "GC", "oxygen": "O2", "il10": "IL10",
}
# prior direction on bacterial clearance
SIGN = {"bacteria": +0.15, "complement": +0.25, "cxcl8": +0.28, "cxcr2": +0.25, "nadph": +0.35,
        "mpo": +0.28, "sod": -0.08, "actin": +0.22, "integrin": +0.25, "glucocorticoid": -0.25,
        "oxygen": +0.22, "il10": -0.22}
SAMPLE = {
    "bacteria": (0.2, 2.5, "lin"), "complement": (0.1, 2.4, "lin"), "cxcl8": (0.1, 2.4, "lin"),
    "cxcr2": (0.3, 1.8, "lin"), "nadph": (0.25, 1.9, "lin"), "mpo": (0.25, 1.9, "lin"),
    "sod": (0.25, 2.2, "lin"), "actin": (0.3, 1.8, "lin"), "integrin": (0.3, 1.8, "lin"),
    "glucocorticoid": (0.0, 1.0, "lin"), "oxygen": (0.2, 1.6, "lin"), "il10": (0.2, 2.2, "lin"),
}
PAIR_DIMS = ["bacteria", "complement", "cxcl8", "cxcr2", "nadph", "mpo", "actin", "integrin", "glucocorticoid", "oxygen"]
N_SCENARIOS = 2400
PROFILE = ("bacteria", "nadph", [0.5, 1.0, 1.6])


def _core(X):
    c = {d: X[:, i] for i, d in enumerate(DIM)}
    BAC, C5A, CXCL8, CXCR2, NADPH, MPO, SOD, ACT, ITG, GC, O2, IL10 = [c[d] for d in DIM]
    gc_brake = 1.0 / (1.0 + 0.85 * GC)
    # chemotaxis: Hill of chemokine signal on CXCR2, requires actin polarisation
    chemo = hill((CXCL8 * 0.75 + C5A * 0.45) * CXCR2 / (1.0 + 0.3 * CXCR2), 0.85, 2.0)
    recruit = chemo * (0.35 + 0.75 * hill(ACT, 0.75, 2.0)) * gc_brake * (1.0 - 0.20 * hill(IL10, 1.0, 2.0))
    # phagocytosis: opsonised bacteria (complement) x integrin avidity
    opson = BAC * (0.45 + 0.75 * hill(C5A, 0.6, 1.6))
    phag = hill(opson * ITG * (0.4 + 0.6 * ACT), 1.0, 1.8)
    # respiratory burst: NOX2 needs oxygen; SOD converts O2- to H2O2; MPO converts H2O2 to HOCl
    o2_gate = hill(O2, 0.35, 2.0)
    superoxide = NADPH * o2_gate * gc_brake
    h2o2 = superoxide * (0.35 + 0.85 * hill(SOD, 0.6, 1.8)) * (1.0 - 0.30 * hill(SOD, 1.6, 3.0) * 0.5)
    hocl = hill(h2o2 * MPO, 0.55, 2.0) * (1.0 - 0.25 * hill(IL10, 1.0, 2.0))
    # NETosis: high ROS flips PAD4; nets trap bacteria with a cooperative threshold
    ros_load = superoxide * (1.0 + 0.55 * MPO)
    netosis = ros_load ** 3.0 / (1.0 + ros_load ** 3.0) * (0.55 + 0.45 * hill(BAC, 1.0, 1.5)) * gc_brake
    killing = (0.55 * phag + 0.65 * hocl + 0.50 * netosis)
    clearance = recruit * killing * (1.0 + 0.22 * BAC) / (0.35 + 0.45 * BAC)
    return dict(c, gc_brake=gc_brake, chemo=chemo, recruit=recruit, opson=opson, phag=phag,
                superoxide=superoxide, h2o2=h2o2, hocl=hocl, ros_load=ros_load, netosis=netosis,
                killing=killing, clearance=clearance)


def simulate(X):
    c = _core(X)
    return {"target": np.log(c["clearance"] + 0.03), "raw": c["clearance"],
            "extra": {"recruit": c["recruit"], "hocl": c["hocl"], "netosis": c["netosis"]}}


def raw_from_target(p):
    return np.exp(p)


TERMS = {
    "log killing (phagocytosis + HOCl + NETs)": lambda c: np.log(c["killing"] + 0.02),
    "log recruitment (chemotaxis x actin)": lambda c: np.log(c["recruit"] + 0.02),
    "chemotaxis Hill (CXCL8 + C5a on CXCR2)": lambda c: c["chemo"],
    "log chemotactic drive": lambda c: np.log(c["chemo"] + 0.02),
    "phagocytosis Hill (opsonised bacteria x integrin)": lambda c: c["phag"],
    "log phagocytosis": lambda c: np.log(c["phag"] + 0.02),
    "oxidative burst superoxide (NOX2 x O2)": lambda c: c["superoxide"],
    "log superoxide": lambda c: np.log(c["superoxide"] + 0.02),
    "H2O2 flux (superoxide x SOD)": lambda c: c["h2o2"],
    "HOCl production (MPO Hill)": lambda c: c["hocl"],
    "log HOCl": lambda c: np.log(c["hocl"] + 0.02),
    "logit HOCl Hill": lambda c: np.log((c["hocl"] + 1e-3) / (1.0 - c["hocl"] + 1e-3)),
    "ROS load (superoxide x (1 + 0.55 MPO))": lambda c: c["ros_load"],
    "NETosis switch (Hill n=3 of ROS load)": lambda c: c["netosis"],
    "logit NETosis": lambda c: np.log((c["netosis"] + 1e-3) / (1.0 - c["netosis"] + 1e-3)),
    "log ROS load": lambda c: np.log(c["ros_load"] + 0.02),
    "oxygen gate Hill": lambda c: hill(c["oxygen"], 0.35, 2.0),
    "glucocorticoid brake (1 / (1 + 0.85 GC))": lambda c: c["gc_brake"],
    "IL-10 brake": lambda c: 1.0 - 0.20 * hill(c["il10"], 1.0, 2.0),
    "SOD conversion drive (0.35 + 0.85 Hill SOD)": lambda c: 0.35 + 0.85 * hill(c["sod"], 0.6, 1.8),
    "opsonised bacterial load": lambda c: c["opson"],
    "CXCL8 x CXCR2 (chemokine receptor axis)": lambda c: c["cxcl8"] * c["cxcr2"],
    "C5a x CXCR2": lambda c: c["complement"] * c["cxcr2"],
    "CXCL8 x glucocorticoid": lambda c: c["cxcl8"] * c["glucocorticoid"],
    "C5a x glucocorticoid": lambda c: c["complement"] * c["glucocorticoid"],
    "NOX2 x oxygen (respiratory burst)": lambda c: c["nadph"] * c["oxygen"],
    "NOX2 x MPO (HOCl axis)": lambda c: c["nadph"] * c["mpo"],
    "MPO x SOD (H2O2 -> HOCl)": lambda c: c["mpo"] * c["sod"],
    "NOX2 x glucocorticoid": lambda c: c["nadph"] * c["glucocorticoid"],
    "bacteria x integrin": lambda c: c["bacteria"] * c["integrin"],
    "bacteria x complement": lambda c: c["bacteria"] * c["complement"],
    "bacteria x NOX2 (oxidative demand)": lambda c: c["bacteria"] * c["nadph"],
    "bacteria x oxygen": lambda c: c["bacteria"] * c["oxygen"],
    "bacteria hinge[bacteria > 1.5]": lambda c: relu(c["bacteria"] - 1.5),
    "ROS load hinge[ROS > 1.0] (NETosis threshold)": lambda c: relu(c["ros_load"] - 1.0),
    "square[ROS load] (PAD4 switch curvature)": lambda c: c["ros_load"] ** 2,
    "actin x CXCR2 (polarisation)": lambda c: c["actin"] * c["cxcr2"],
    "actin x integrin": lambda c: c["actin"] * c["integrin"],
    "SOD x superoxide (H2O2 yield)": lambda c: c["sod"] * c["superoxide"],
    "IL-10 x glucocorticoid (anti-inflammatory synergy)": lambda c: c["il10"] * c["glucocorticoid"],
    "IL-10 x NOX2": lambda c: c["il10"] * c["nadph"] * 1.0,
    "oxygen hinge[O2 < 0.5] (hypoxic killing defect)": lambda c: relu(0.5 - c["oxygen"]),
    "log(1 + bacteria)": lambda c: np.log1p(c["bacteria"]),
    "logit phagocytosis": lambda c: np.log((c["phag"] + 1e-3) / (1.0 - c["phag"] + 1e-3)),
    "log superoxide x log MPO": lambda c: np.log(c["superoxide"] + 0.02) * np.log(c["mpo"] + 0.1),
    "GC x oxygen": lambda c: c["glucocorticoid"] * c["oxygen"],
}

TERMS_ORDER = list(TERMS.keys())


def TERMS_FN(X):
    c = _core(X)
    return {k: fn(c) for k, fn in TERMS.items()}
