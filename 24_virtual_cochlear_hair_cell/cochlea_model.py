"""Virtual cochlear outer hair cell: mechanoelectrical transduction and amplification.

A steady-state model of the organ of Corti's active amplifier.  Stereociliary
tip links gate MET channels; K⁺ from the endocochlear potential (stria
vascularis) drives the hair-cell receptor potential; prestin (SLC26A5)
converts voltage into somatic electromotility that amplifies the basilar-
membrane motion; NOX3/ROS, aminoglycoside/cisplatin uptake and noise damage
drive hair-cell injury.  Phenotype: log cochlear amplifier gain (dB-like).
"""
from __future__ import annotations

import numpy as np
from core.modelkit import hill, sigmoid, relu

SLUG = "cochlear_hair_cell"
TITLE = "Virtual Cochlear Hair Cell"
SLUG_ZH = "虚拟耳蜗毛细胞"
TARGET_LABEL = "log cochlear amplifier gain"
RAW_LABEL = "amplifier gain (relative units)"

DIM = ["stereocilia", "tip_link", "met_channel", "endocochlear_pot", "prestin",
       "connexin26", "noise", "aminoglycoside", "cisplatin", "ros", "calcium", "support_cell"]
LABEL = {
    "stereocilia": "stereocilia bundle stiffness", "tip_link": "tip-link integrity",
    "met_channel": "MET channel conductance", "endocochlear_pot": "endocochlear potential (stria vascularis)",
    "prestin": "prestin (SLC26A5) density", "connexin26": "connexin-26 (GJB2) K⁺ recycling",
    "noise": "noise exposure dose", "aminoglycoside": "aminoglycoside exposure",
    "cisplatin": "cisplatin exposure", "ros": "oxidative stress (ROS)",
    "calcium": "intracellular Ca²⁺ (MET influx)", "support_cell": "support-cell K⁺ buffering",
}
SHORT = {
    "stereocilia": "stereocilia", "tip_link": "tip_link", "met_channel": "MET",
    "endocochlear_pot": "EP", "prestin": "prestin", "connexin26": "Cx26", "noise": "noise",
    "aminoglycoside": "AG", "cisplatin": "cisplatin", "ros": "ROS", "calcium": "Ca",
    "support_cell": "support",
}
# prior direction on amplifier gain
SIGN = {"stereocilia": +0.25, "tip_link": +0.30, "met_channel": +0.28, "endocochlear_pot": +0.30,
        "prestin": +0.38, "connexin26": +0.22, "noise": -0.28, "aminoglycoside": -0.26,
        "cisplatin": -0.22, "ros": -0.25, "calcium": -0.08, "support_cell": +0.20}
SAMPLE = {
    "stereocilia": (0.25, 1.8, "lin"), "tip_link": (0.2, 1.8, "lin"), "met_channel": (0.25, 1.8, "lin"),
    "endocochlear_pot": (0.3, 1.6, "lin"), "prestin": (0.2, 1.9, "lin"), "connexin26": (0.25, 1.8, "lin"),
    "noise": (0.0, 2.4, "lin"), "aminoglycoside": (0.0, 2.0, "lin"), "cisplatin": (0.0, 2.0, "lin"),
    "ros": (0.1, 2.4, "lin"), "calcium": (0.3, 1.8, "lin"), "support_cell": (0.25, 1.8, "lin"),
}
PAIR_DIMS = ["stereocilia", "tip_link", "met_channel", "endocochlear_pot", "prestin", "noise", "aminoglycoside", "cisplatin", "ros", "calcium"]
N_SCENARIOS = 2400
PROFILE = ("prestin", "noise", [0.2, 0.9, 1.8])


def _core(X):
    c = {d: X[:, i] for i, d in enumerate(DIM)}
    SC, TL, MET, EP, PRE, CX, NOISE, AG, CIS, ROS, CA, SUP = [c[d] for d in DIM]
    # injury load: noise + ototoxic drugs, amplified by ROS and impaired support-cell buffering
    stress = 0.75 * NOISE + 0.65 * AG + 0.55 * CIS
    injury = stress * (0.45 + 0.75 * hill(ROS, 0.7, 1.8)) / (0.55 + 0.45 * SUP * CX)
    injury = hill(injury, 1.15, 2.0)                                     # fraction of transduction apparatus lost
    intact = 1.0 - injury
    # MET current: bundle gating (tip link x stereocilia stiffness) x driving force (EP) x channel conductance
    gating = hill(TL * SC * 1.35, 0.75, 2.4) * intact
    met = gating * MET * (0.35 + 0.65 * hill(EP * (0.5 + 0.5 * CX), 0.6, 1.5))
    # receptor potential opens prestin; motor gain is Boltzmann-like in voltage and saturates
    receptor = hill(met * (0.6 + 0.4 * SUP), 0.55, 1.8)
    motor = hill(receptor * (0.45 + 0.75 * PRE * intact), 0.48, 2.2)
    # Ca²⁺ influx through MET is cytotoxic at high levels (Ca x stress)
    ca_tox = 0.25 * hill(CA, 1.0, 2.0) * (0.5 + 0.5 * hill(ROS, 0.8, 2.0))
    gain = 2.2 * motor * (0.55 + 0.45 * hill(EP, 0.6, 1.5)) * (1.0 - 0.35 * ca_tox) / (1.0 + 0.35 * hill(ROS, 1.0, 2.0))
    return dict(c, stress=stress, injury=injury, intact=intact, gating=gating, met=met,
                receptor=receptor, motor=motor, ca_tox=ca_tox, gain=gain)


def simulate(X):
    c = _core(X)
    return {"target": np.log(c["gain"] + 0.03), "raw": c["gain"],
            "extra": {"met": c["met"], "motor": c["motor"], "injury": c["injury"]}}


def raw_from_target(p):
    return np.exp(p)


TERMS = {
    "prestin electromotility drive (receptor voltage Hill)": lambda c: c["motor"],
    "logit prestin motor": lambda c: np.log((c["motor"] + 1e-3) / (1.0 - c["motor"] + 1e-3)),
    "receptor potential (MET current Hill)": lambda c: c["receptor"],
    "MET current (gating x conductance x endocochlear potential)": lambda c: c["met"],
    "log MET current": lambda c: np.log(c["met"] + 0.02),
    "MET gating (tip link x bundle stiffness Hill, n=2.4)": lambda c: c["gating"],
    "log MET gating": lambda c: np.log(c["gating"] + 0.02),
    "transduction apparatus intact fraction (1 - injury)": lambda c: c["intact"],
    "log intact fraction": lambda c: np.log(c["intact"] + 0.03),
    "ototoxic injury (Hill: stress x ROS / buffering)": lambda c: c["injury"],
    "ototoxic / noise stress load": lambda c: c["stress"],
    "log stress load": lambda c: np.log(c["stress"] + 0.03),
    "Ca²⁺ cytotoxicity load": lambda c: c["ca_tox"],
    "log(1 + Ca²⁺ cytotoxicity)": lambda c: np.log1p(c["ca_tox"]),
    "tip link x stereocilia stiffness": lambda c: c["tip_link"] * c["stereocilia"],
    "tip link x MET channel": lambda c: c["tip_link"] * c["met_channel"],
    "stereocilia x MET channel": lambda c: c["stereocilia"] * c["met_channel"],
    "tip link x calcium (tip-link rupture by Ca)": lambda c: c["tip_link"] * c["calcium"],
    "tip link x noise (noise trauma)": lambda c: c["tip_link"] / (0.45 + 0.6 * hill(c["noise"], 0.8, 1.8)),
    "prestin x endocochlear potential": lambda c: c["prestin"] * c["endocochlear_pot"],
    "prestin x ROS": lambda c: c["prestin"] * c["ros"],
    "prestin x aminoglycoside": lambda c: c["prestin"] * c["aminoglycoside"],
    "prestin x noise": lambda c: c["prestin"] * c["noise"],
    "prestin x stereocilia": lambda c: c["prestin"] * c["stereocilia"],
    "prestin x intact": lambda c: c["prestin"] * hill(c["prestin"], 0.5, 1.0) * c["intact"],
    "endocochlear potential x connexin26 (K⁺ recycling)": lambda c: c["endocochlear_pot"] * c["connexin26"],
    "endocochlear potential x support cell": lambda c: c["endocochlear_pot"] * c["support_cell"],
    "connexin26 x support cell (K⁺ clearance)": lambda c: c["connexin26"] * c["support_cell"],
    "noise x ROS (noise-induced oxidative stress)": lambda c: c["noise"] * c["ros"],
    "noise x calcium": lambda c: c["noise"] * c["calcium"],
    "noise x cisplatin": lambda c: c["noise"] * c["cisplatin"],
    "aminoglycoside x ROS": lambda c: c["aminoglycoside"] * c["ros"],
    "aminoglycoside x cisplatin": lambda c: c["aminoglycoside"] * c["cisplatin"],
    "aminoglycoside x calcium (uptake through MET)": lambda c: c["aminoglycoside"] * c["calcium"],
    "cisplatin x ROS": lambda c: c["cisplatin"] * c["ros"],
    "ROS x calcium": lambda c: c["ros"] * c["calcium"],
    "ROS hinge[ROS > 1.2]": lambda c: relu(c["ros"] - 1.2),
    "noise hinge[noise > 1.2]": lambda c: relu(c["noise"] - 1.2),
    "aminoglycoside hinge[AG > 1.0]": lambda c: relu(c["aminoglycoside"] - 1.0),
    "endocochlear potential hinge[EP < 0.6] (strial failure)": lambda c: relu(0.6 - c["endocochlear_pot"]),
    "connexin26 x ROS": lambda c: c["connexin26"] * c["ros"],
    "support cell x ROS": lambda c: c["support_cell"] * c["ros"],
    "square[stress load] (two-hit injury curvature)": lambda c: c["stress"] ** 2,
    "log(1 + ROS)": lambda c: np.log1p(c["ros"]),
    "log(1 + noise)": lambda c: np.log1p(c["noise"]),
    "prestin x calcium": lambda c: c["prestin"] * c["calcium"],
    "endocochlear potential x ROS": lambda c: c["endocochlear_pot"] * c["ros"],
    "prestin Hill": lambda c: hill(c["prestin"], 0.55, 1.8),
}

TERMS_ORDER = list(TERMS.keys())


def TERMS_FN(X):
    c = _core(X)
    return {k: fn(c) for k, fn in TERMS.items()}
