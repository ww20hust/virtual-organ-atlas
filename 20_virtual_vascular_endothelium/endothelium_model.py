"""Virtual vascular endothelium: eNOS/NO bioavailability and paracellular permeability.

A steady-state model of the microvascular endothelial barrier.  Laminar shear
and VEGF drive eNOS phosphorylation; ADMA competes with L-arginine and ROS
uncouples eNOS, so NO bioavailability is the balance of synthesis and
scavenging.  Junction disassembly (VEGF x Ang2/Tie2 signalling, histamine,
IL-6, ROS, glycocalyx shedding) raises albumin permeability.
Phenotype: log albumin permeability (lower permeability = tighter barrier).
"""
from __future__ import annotations

import numpy as np
from core.modelkit import hill, sigmoid, relu

SLUG = "vascular_endothelium"
TITLE = "Virtual Vascular Endothelium"
SLUG_ZH = "虚拟血管内皮"
TARGET_LABEL = "log albumin permeability"
RAW_LABEL = "albumin permeability (relative units)"

DIM = ["shear", "vegf", "ang2", "tie2", "eno_s", "adma", "arginine", "ros",
       "glycocalyx", "histamine", "il6", "albumin"]
LABEL = {
    "shear": "laminar shear stress", "vegf": "VEGF", "ang2": "angiopoietin-2", "tie2": "Tie2 receptor",
    "eno_s": "eNOS expression", "adma": "ADMA (eNOS inhibitor)", "arginine": "L-arginine",
    "ros": "oxidative stress (ROS)", "glycocalyx": "endothelial glycocalyx", "histamine": "histamine",
    "il6": "IL-6 (inflammatory activation)", "albumin": "plasma albumin (oncotic gradient)",
}
SHORT = {
    "shear": "shear", "vegf": "VEGF", "ang2": "Ang2", "tie2": "Tie2", "eno_s": "eNOS",
    "adma": "ADMA", "arginine": "Arg", "ros": "ROS", "glycocalyx": "glycocalyx",
    "histamine": "histamine", "il6": "IL6", "albumin": "albumin",
}
# prior direction on permeability (higher = leakier)
SIGN = {"shear": -0.15, "vegf": +0.35, "ang2": +0.25, "tie2": -0.25, "eno_s": -0.22,
        "adma": +0.18, "arginine": -0.12, "ros": +0.25, "glycocalyx": -0.30, "histamine": +0.28,
        "il6": +0.22, "albumin": -0.20}
SAMPLE = {
    "shear": (0.1, 2.4, "lin"), "vegf": (0.1, 2.4, "lin"), "ang2": (0.2, 2.4, "lin"),
    "tie2": (0.3, 2.0, "lin"), "eno_s": (0.3, 2.0, "lin"), "adma": (0.2, 2.2, "lin"),
    "arginine": (0.3, 2.0, "lin"), "ros": (0.1, 2.4, "lin"), "glycocalyx": (0.3, 2.0, "lin"),
    "histamine": (0.0, 2.4, "lin"), "il6": (0.1, 2.4, "lin"), "albumin": (0.5, 1.6, "lin"),
}
PAIR_DIMS = ["shear", "vegf", "ang2", "tie2", "eno_s", "adma", "ros", "glycocalyx", "histamine", "il6"]
N_SCENARIOS = 2400
PROFILE = ("vegf", "glycocalyx", [0.5, 1.0, 1.8])


def _core(X):
    c = {d: X[:, i] for i, d in enumerate(DIM)}
    SH, VEGF, ANG2, TIE2, ENOS, ADMA, ARG, ROS, GCX, HIS, IL6, ALB = [c[d] for d in DIM]
    # eNOS activity: shear + VEGF-Akt phosphorylation, substrate arginine vs ADMA, ROS uncoupling
    shear_drive = hill(SH, 0.55, 2.0)
    akt_drive = hill(VEGF, 0.75, 1.8)
    enos_act = ENOS * (0.35 + 0.65 * shear_drive) * (0.55 + 0.55 * akt_drive) * hill(ARG * 0.45, 0.55, 1.0) / (1.0 + 0.85 * hill(ADMA, 0.7, 1.8))
    uncoupling = 1.0 / (1.0 + 0.85 * hill(ROS, 0.8, 2.0))
    no_synth = enos_act * uncoupling
    no_bio = no_synth / (1.0 + 0.55 * hill(ROS, 0.6, 1.6))          # NO scavenged by superoxide
    # Ang2 antagonises Tie2: junction stabilisation is Tie2-dependent
    tie2_sig = TIE2 / (1.0 + 0.0 * ANG2 + 1.25 * hill(ANG2, 0.6, 1.8))
    junction = hill(tie2_sig, 0.75, 2.0)
    # glycocalyx shields the junction from VEGF; shedding exposes it
    gcx_shield = hill(GCX, 0.55, 2.0)
    # barrier resistance = junction x glycocalyx x NO brake x albumin oncotic gradient
    barrier = (0.22 + 0.95 * junction) * (0.35 + 0.75 * gcx_shield) * (0.55 + 0.45 * hill(no_bio, 0.35, 1.5)) * (0.65 + 0.35 * hill(ALB * 1.2, 0.9, 3.0))
    # leak load: VEGF x (1 - glycocalyx) + histamine + IL-6 + ROS + Ang2 excess
    leak = VEGF * (0.35 + 0.85 * (1.0 - gcx_shield)) * 0.9 + 0.45 * HIS * (0.5 + 0.5 * hill(IL6, 0.8, 1.6)) \
        + 0.35 * IL6 * hill(ROS, 0.7, 1.6) + 0.45 * hill(ANG2, 0.7, 1.8) * (1.0 - 0.5 * junction) + 0.25 * ROS
    perm = 0.10 + 1.3 * leak / (barrier * 0.9 + 0.15)
    return dict(c, shear_drive=shear_drive, akt_drive=akt_drive, enos_act=enos_act, uncoupling=uncoupling,
                no_synth=no_synth, no_bio=no_bio, tie2_sig=tie2_sig, junction=junction, gcx_shield=gcx_shield,
                barrier=barrier, leak=leak, perm=perm)


def simulate(X):
    c = _core(X)
    return {"target": np.log(c["perm"]), "raw": c["perm"],
            "extra": {"no_bio": c["no_bio"], "junction": c["junction"], "perm": c["perm"]}}


def raw_from_target(p):
    return np.exp(p)


TERMS = {
    "NO bioavailability (synthesis / scavenging)": lambda c: c["no_bio"],
    "log NO bioavailability": lambda c: np.log(c["no_bio"] + 0.02),
    "eNOS activity (shear x Akt x Arg/ADMA)": lambda c: c["enos_act"],
    "log eNOS activity": lambda c: np.log(c["enos_act"] + 0.02),
    "eNOS uncoupling (1 / (1 + 0.85 Hill ROS))": lambda c: c["uncoupling"],
    "shear mechanotransduction Hill": lambda c: c["shear_drive"],
    "VEGF-Akt phosphorylation drive Hill": lambda c: c["akt_drive"],
    "arginine : ADMA ratio": lambda c: c["arginine"] / (0.55 + 0.85 * hill(c["adma"], 0.7, 1.8) * 2.2),
    "log arginine / ADMA ratio": lambda c: np.log((c["arginine"] + 0.1) / (0.5 + c["adma"])),
    "Tie2 signalling with Ang2 antagonism": lambda c: c["tie2_sig"],
    "log Tie2 signalling": lambda c: np.log(c["tie2_sig"] + 0.02),
    "junction stability Hill(Tie2/Ang2)": lambda c: c["junction"],
    "log junction stability": lambda c: np.log(c["junction"] + 0.02),
    "shear x eNOS": lambda c: c["shear"] * c["eno_s"],
    "shear x ROS (disturbed flow oxidative stress)": lambda c: np.log(c["shear"] + 0.2) * c["ros"],
    "shear hinge[shear < 0.5] (low/oscillatory flow)": lambda c: relu(0.5 - c["shear"]),
    "VEGF x glycocalyx (shielded VEGF)": lambda c: c["vegf"] * c["glycocalyx"],
    "VEGF x histamine": lambda c: c["vegf"] * c["histamine"],
    "VEGF x IL-6": lambda c: c["vegf"] * c["il6"],
    "VEGF x ROS": lambda c: c["vegf"] * c["ros"],
    "Ang2 x Tie2 (antagonism)": lambda c: c["ang2"] * c["tie2"],
    "Ang2 : Tie2 ratio": lambda c: c["ang2"] / (c["tie2"] + 0.3),
    "log Ang2 / Tie2 ratio": lambda c: np.log((c["ang2"] + 0.1) / (c["tie2"] + 0.3)),
    "Ang2 x VEGF (destabilisation + leak)": lambda c: c["ang2"] * c["vegf"],
    "histamine x IL-6": lambda c: c["histamine"] * c["il6"],
    "histamine x ROS": lambda c: c["histamine"] * c["ros"],
    "IL-6 x ROS": lambda c: c["il6"] * c["ros"],
    "ADMA x ROS (eNOS inhibition + uncoupling)": lambda c: c["adma"] * c["ros"],
    "ADMA x arginine": lambda c: c["adma"] * c["arginine"],
    "arginine hinge[Arg < 0.6]": lambda c: relu(0.6 - c["arginine"]),
    "ROS x glycocalyx loss": lambda c: c["ros"] * (1.0 - c["gcx_shield"]),
    "ROS hinge[ROS > 1.2]": lambda c: relu(c["ros"] - 1.2),
    "albumin oncotic Hill": lambda c: hill(c["albumin"] * 1.2, 0.9, 3.0),
    "albumin x glycocalyx": lambda c: c["albumin"] * c["glycocalyx"],
    "albumin x leak": lambda c: c["albumin"] * c["leak"],
    "log(1 + histamine)": lambda c: np.log1p(c["histamine"]),
    "log(1 + IL-6)": lambda c: np.log1p(c["il6"]),
    "log(1 + ROS)": lambda c: np.log1p(c["ros"]),
    "glycocalyx x IL-6": lambda c: c["glycocalyx"] * c["il6"],
    "VEGF hinge[VEGF > 1.3]": lambda c: relu(c["vegf"] - 1.3),
    "junction x NO": lambda c: c["junction"] * c["no_bio"],
    "NO x ROS (peroxynitrite)": lambda c: c["no_synth"] * c["ros"],
    "1 / (0.55 + 0.85 ADMA) eNOS inhibition": lambda c: 1.0 / (0.55 + 0.85 * hill(c["adma"], 0.7, 1.8)),

}

TERMS_ORDER = list(TERMS.keys())


def TERMS_FN(X):
    c = _core(X)
    return {k: fn(c) for k, fn in TERMS.items()}
