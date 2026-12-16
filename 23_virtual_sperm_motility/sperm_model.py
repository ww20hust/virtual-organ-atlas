"""Virtual spermatozoon: progressive motility from flagellar energetics.

A steady-state model of progressive sperm motility.  CatSper (alkaline-
activated, progesterone-sensitive) and Slo3 set intracellular Ca²⁺ and K⁺,
which set flagellar bend frequency; dynein ATPase burns ATP from oxidative
phosphorylation (mitochondrial sheath) and glycolysis; seminal plasma viscosity
and pH of the female tract modulate progress; oxidative stress peroxidises
membrane lipids and fragments DNA.  Phenotype: log progressive motility (%).
"""
from __future__ import annotations

import numpy as np
from core.modelkit import hill, sigmoid, relu

SLUG = "sperm_motility"
TITLE = "Virtual Spermatozoon"
SLUG_ZH = "虚拟精子"
TARGET_LABEL = "log progressive motility"
RAW_LABEL = "progressive motility (%)"

DIM = ["ph", "progesterone", "catsper", "slo3", "atp", "mito", "glycolysis",
       "viscosity", "ros", "lipid_perox", "dna_frag", "zinc"]
LABEL = {
    "ph": "external pH", "progesterone": "progesterone (cumulus signal)", "catsper": "CatSper channel",
    "slo3": "Slo3 K⁺ channel", "atp": "ATP supply", "mito": "mitochondrial sheath activity",
    "glycolysis": "glycolytic ATP (fibrous sheath)", "viscosity": "seminal / cervical mucus viscosity",
    "ros": "oxidative stress (ROS)", "lipid_perox": "membrane lipid peroxidation",
    "dna_frag": "DNA fragmentation (SDF)", "zinc": "seminal zinc",
}
SHORT = {
    "ph": "pH", "progesterone": "P4", "catsper": "CatSper", "slo3": "Slo3", "atp": "ATP",
    "mito": "mito", "glycolysis": "glycolysis", "viscosity": "viscosity", "ros": "ROS",
    "lipid_perox": "LPO", "dna_frag": "SDF", "zinc": "Zn",
}
# prior direction on progressive motility
SIGN = {"ph": +0.25, "progesterone": +0.15, "catsper": +0.28, "slo3": +0.22, "atp": +0.35,
        "mito": +0.25, "glycolysis": +0.25, "viscosity": -0.30, "ros": -0.25, "lipid_perox": -0.22,
        "dna_frag": -0.18, "zinc": -0.10}
SAMPLE = {
    "ph": (6.6, 8.2, "lin"), "progesterone": (0.0, 2.0, "lin"), "catsper": (0.25, 1.8, "lin"),
    "slo3": (0.25, 1.8, "lin"), "atp": (0.15, 1.8, "lin"), "mito": (0.25, 1.8, "lin"),
    "glycolysis": (0.25, 1.8, "lin"), "viscosity": (0.3, 3.0, "lin"), "ros": (0.05, 2.4, "lin"),
    "lipid_perox": (0.05, 1.6, "lin"), "dna_frag": (0.02, 0.6, "lin"), "zinc": (0.2, 2.0, "lin"),
}
PAIR_DIMS = ["ph", "progesterone", "catsper", "slo3", "atp", "mito", "glycolysis", "viscosity", "ros", "lipid_perox", "zinc"]
N_SCENARIOS = 2400
PROFILE = ("viscosity", "atp", [0.5, 1.2, 2.4])


def _core(X):
    c = {d: X[:, i] for i, d in enumerate(DIM)}
    PH, P4, CAT, SLO3, ATP, MITO, GLY, VISC, ROS, LPO, SDF, ZN = [c[d] for d in DIM]
    alk = sigmoid((PH - 7.15) / 0.22)
    # CatSper opens with alkalinity and progesterone; Slo3 provides the K+ counter-current
    catsper_open = hill(CAT * (0.15 + 0.95 * alk) * (0.45 + 0.55 * hill(P4, 0.6, 1.6)) * (0.55 + 0.45 * hill(SLO3, 0.6, 1.6)), 0.55, 2.2)
    # zinc blocks CatSper
    ca_sig = catsper_open / (1.0 + 0.55 * hill(ZN, 0.8, 1.8))
    # flagellar beat frequency: Ca-driven asymmetry, limited by ATP supply
    atp_avail = 0.55 * hill(ATP * MITO, 0.55, 1.8) + 0.45 * hill(ATP * GLY, 0.65, 1.6)
    atp_avail = atp_avail * (1.0 - 0.40 * LPO) * (1.0 - 0.30 * hill(ROS, 1.0, 2.0))
    beat = hill(ca_sig * (0.35 + 0.85 * atp_avail), 0.38, 2.4)
    # forward progress: beat x (1 / (1 + viscosity)) with a nonlinear viscosity penalty
    visc_pen = 1.0 / (1.0 + 0.55 * VISC ** 1.35)
    # oxidative damage: ROS raises lipid peroxidation, peroxidation and DNA fragmentation cut motility
    lpo_eff = LPO * (1.0 + 0.45 * hill(ROS, 0.7, 1.8))
    membrane = 0.55 + 0.45 * np.exp(-1.0 * lpo_eff)
    integrity = 1.0 - 0.55 * hill(SDF, 0.18, 1.5)
    motil = 1.35 * beat * visc_pen * membrane * integrity / (0.40 + 0.60 * membrane)
    motil_pct = np.clip(100.0 * motil / (0.25 + motil), 0.0, 100.0)
    return dict(c, alk=alk, catsper_open=catsper_open, ca_sig=ca_sig, atp_avail=atp_avail,
                beat=beat, visc_pen=visc_pen, lpo_eff=lpo_eff, membrane=membrane,
                integrity=integrity, motil=motil, motil_pct=motil_pct)


def simulate(X):
    c = _core(X)
    return {"target": np.log(c["motil_pct"] + 1.0), "raw": c["motil_pct"],
            "extra": {"beat": c["beat"], "atp_avail": c["atp_avail"], "motil_pct": c["motil_pct"]}}


def raw_from_target(p):
    return np.exp(p) - 1.0


TERMS = {
    "flagellar beat drive (Ca x ATP Hill)": lambda c: c["beat"],
    "intracellular Ca²⁺ signal (CatSper open / Zn brake)": lambda c: c["ca_sig"],
    "CatSper open probability Hill": lambda c: c["catsper_open"],
    "alkaline pH activation sigmoid": lambda c: c["alk"],
    "ATP availability (mito + glycolysis, oxidative brake)": lambda c: c["atp_avail"],
    "log ATP availability": lambda c: np.log(c["atp_avail"] + 0.02),
    "mitochondrial ATP (ATP x mito Hill)": lambda c: hill(c["atp"] * c["mito"], 0.55, 1.8),
    "glycolytic ATP (ATP x glycolysis Hill)": lambda c: hill(c["atp"] * c["glycolysis"], 0.65, 1.6),
    "viscosity drag factor (1 / (1 + 0.55 visc^1.35))": lambda c: c["visc_pen"],
    "log viscosity drag": lambda c: np.log(c["visc_pen"]),
    "viscosity^1.35": lambda c: c["viscosity"] ** 1.35,
    "viscosity hinge[viscosity > 1.5]": lambda c: relu(c["viscosity"] - 1.5),
    "effective lipid peroxidation (LPO x (1 + ROS))": lambda c: c["lpo_eff"],
    "membrane integrity (exp(-LPO))": lambda c: c["membrane"],
    "DNA integrity (1 - 0.55 Hill SDF)": lambda c: c["integrity"],
    "log membrane integrity": lambda c: np.log(c["membrane"]),
    "log DNA integrity": lambda c: np.log(c["integrity"]),
    "pH x progesterone (cumulus activation)": lambda c: c["ph"] * c["progesterone"],
    "progesterone x CatSper": lambda c: c["progesterone"] * c["catsper"],
    "CatSper x Slo3 (Ca/K counter-current)": lambda c: c["catsper"] * c["slo3"],
    "CatSper x zinc (block)": lambda c: c["catsper"] * c["zinc"],
    "CatSper x ATP": lambda c: np.log(c["catsper"] + 0.1) * np.log(c["atp"] + 0.1),
    "pH x zinc": lambda c: c["ph"] * c["zinc"],
    "pH hinge[pH < 7.0] (acidic immobilisation)": lambda c: relu(7.0 - c["ph"]),
    "pH hinge[pH > 7.6] (alkaline)": lambda c: relu(c["ph"] - 7.6),
    "mito x glycolysis (dual ATP supply)": lambda c: c["mito"] * c["glycolysis"],
    "ATP x viscosity (energy demand with drag)": lambda c: c["atp"] * c["viscosity"],
    "viscosity x ROS (hindered + oxidative stress)": lambda c: c["viscosity"] * c["ros"],
    "ROS x lipid peroxidation": lambda c: c["ros"] * c["lipid_perox"],
    "ROS x DNA fragmentation": lambda c: c["ros"] * c["dna_frag"],
    "ROS hinge[ROS > 1.3]": lambda c: relu(c["ros"] - 1.3),
    "LPO x DNA fragmentation": lambda c: c["lipid_perox"] * c["dna_frag"],
    "zinc x ROS": lambda c: c["zinc"] * c["ros"],
    "zinc hinge[zinc > 1.2]": lambda c: relu(c["zinc"] - 1.2),
    "progesterone x viscosity": lambda c: c["progesterone"] * c["viscosity"],
    "mito x ROS (mitochondrial membrane peroxidation)": lambda c: c["mito"] * c["ros"],
    "Ca²⁺ signal x viscosity": lambda c: c["ca_sig"] * c["viscosity"],
    "log(1 + viscosity)": lambda c: np.log1p(c["viscosity"]),
    "square[log viscosity]": lambda c: np.log1p(c["viscosity"]) ** 2,
    "ATP x lipid peroxidation": lambda c: c["atp"] * c["lipid_perox"],
    "SDF hinge[SDF > 0.25]": lambda c: relu(c["dna_frag"] - 0.25) / 0.1,
    "alkaline pH x zinc": lambda c: c["alk"] * c["zinc"],
    "square[Ca²⁺ signal] (CatSper Hill curvature)": lambda c: c["ca_sig"] ** 2,
}

TERMS_ORDER = list(TERMS.keys())


def TERMS_FN(X):
    c = _core(X)
    return {k: fn(c) for k, fn in TERMS.items()}
