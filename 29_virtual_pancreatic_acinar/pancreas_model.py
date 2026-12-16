"""Virtual pancreatic acinar cell: digestive zymogen secretion and calcium injury.

A steady-state model of exocrine pancreatic acinar physiology.  CCK and
acetylcholine act on Gq-coupled receptors to raise IP3-mediated Ca²⁺
oscillations, which drive apical zymogen-granule exocytosis (amylase, lipase,
trypsinogen).  Secretin (cAMP) potentiates bicarbonate-rich ductal flow across
CFTR/Cl⁻-HCO₃⁻ exchange.  Supramaximal CCK converts oscillations into a
sustained Ca²⁺ plateau, activates trypsinogen prematurely, and NF-κB
inflammation plus lysosomal cathepsin-B and impaired autophagy drive
pancreatitis.  Phenotype: log digestive enzyme output.
"""
from __future__ import annotations

import numpy as np
from core.modelkit import hill, sigmoid, relu

SLUG = "pancreatic_acinar"
TITLE = "Virtual Pancreatic Acinar Cell"
SLUG_ZH = "虚拟胰腺腺泡细胞"
TARGET_LABEL = "log digestive enzyme output"
RAW_LABEL = "enzyme output (relative units)"

DIM = ["cck", "ach", "ip3r", "ca_osc", "secretin", "cftr", "bicarb",
       "zymogen", "trypsin_act", "cathepsin_b", "nfkb", "autophagy"]
LABEL = {
    "cck": "cholecystokinin (CCK)", "ach": "vagal acetylcholine", "ip3r": "IP₃ receptor (Ca²⁺ release)",
    "ca_osc": "apical Ca²⁺ oscillation amplitude", "secretin": "secretin", "cftr": "CFTR (ductal Cl⁻ channel)",
    "bicarb": "HCO₃⁻ secretion", "zymogen": "zymogen granule store", "trypsin_act": "intra-acinar trypsin activation",
    "cathepsin_b": "cathepsin B (lysosomal)", "nfkb": "NF-κB inflammation", "autophagy": "autophagy / lysosome clearance",
}
SHORT = {
    "cck": "CCK", "ach": "ACh", "ip3r": "IP3R", "ca_osc": "Ca_osc", "secretin": "secretin",
    "cftr": "CFTR", "bicarb": "HCO3", "zymogen": "zymogen", "trypsin_act": "trypsin",
    "cathepsin_b": "cathepsinB", "nfkb": "NFkB", "autophagy": "autophagy",
}
# prior direction on enzyme output
SIGN = {"cck": +0.20, "ach": +0.22, "ip3r": +0.20, "ca_osc": +0.35, "secretin": +0.15,
        "cftr": +0.15, "bicarb": +0.15, "zymogen": +0.32, "trypsin_act": -0.20,
        "cathepsin_b": -0.12, "nfkb": -0.25, "autophagy": +0.18}
SAMPLE = {
    "cck": (0.05, 2.6, "lin"), "ach": (0.1, 2.4, "lin"), "ip3r": (0.3, 1.8, "lin"),
    "ca_osc": (0.3, 1.8, "lin"), "secretin": (0.1, 2.2, "lin"), "cftr": (0.3, 1.8, "lin"),
    "bicarb": (0.3, 1.8, "lin"), "zymogen": (0.25, 1.9, "lin"), "trypsin_act": (0.05, 1.8, "lin"),
    "cathepsin_b": (0.2, 1.8, "lin"), "nfkb": (0.05, 2.4, "lin"), "autophagy": (0.25, 1.8, "lin"),
}
PAIR_DIMS = ["cck", "ach", "ip3r", "ca_osc", "secretin", "cftr", "zymogen", "trypsin_act", "cathepsin_b", "nfkb", "autophagy"]
N_SCENARIOS = 2400
PROFILE = ("cck", "ach", [0.1, 0.8, 1.8])


def _core(X):
    c = {d: X[:, i] for i, d in enumerate(DIM)}
    CCK, ACH, IP3R, CAOSC, SEC, CFTR, BIC, ZYM, TRY, CATB, NFKB, AUTO = [c[d] for d in DIM]
    # receptor drive: physiological CCK/ACh oscillations follow a bell-shaped dose-response;
    # supramaximal CCK produces a sustained plateau instead of oscillations (the pancreatitis trigger)
    gq = hill(0.65 * CCK + 0.55 * ACH, 0.75, 1.8)
    supra = relu(CCK - 1.45) ** 1.5
    osc = gq * (1.0 - 0.80 * sigmoid((CCK - 1.45) / 0.18))
    # Ca2+ oscillation amplitude (apical pole), IP3R release x store refill; plateau Ca2+ from supra
    ca_amp = (0.55 + 0.65 * hill(IP3R * CAOSC, 0.65, 1.8)) * osc + 0.50 * supra * hill(IP3R, 0.5, 1.4)
    # exocytosis: apical fusion of zymogen granules, Ca-dependent (Hill n=2.3)
    exo = hill(ca_amp * 1.5, 0.55, 2.3) * hill(ZYM, 0.55, 1.6)
    # ductal/bicarbonate flushing: secretin-cAMP x CFTR x HCO3 exchange; needed to wash enzymes out
    flush = hill(0.5 * SEC * CFTR + 0.45 * BIC, 0.7, 1.6)
    # premature trypsin activation: cathepsin B cleaves trypsinogen when Ca2+ is sustained (supra);
    # autophagic clearance removes damaged zymogens; loss of autophagy amplifies
    try_load = hill(TRY * CATB * (0.2 + 0.9 * supra) * (0.5 + 0.5 * ca_amp), 0.55, 1.8) / (0.55 + 0.45 * AUTO)
    # NF-κB inflammation is triggered by trypsin injury and cellular stress; it suppresses secretion
    inflam = hill(NFKB * (0.35 + 0.9 * try_load) * (0.6 + 0.4 * ca_amp), 0.8, 1.8)
    injury_brake = 1.0 / (1.0 + 0.75 * try_load + 0.45 * inflam)
    enzyme = 2.3 * exo * (0.55 + 0.65 * flush) * injury_brake * (0.75 + 0.25 * hill(AUTO, 0.6, 1.5))
    return dict(c, gq=gq, supra=supra, osc=osc, ca_amp=ca_amp, exo=exo, flush=flush,
                try_load=try_load, inflam=inflam, injury_brake=injury_brake, enzyme=enzyme)


def simulate(X):
    c = _core(X)
    return {"target": np.log(c["enzyme"] + 0.03), "raw": c["enzyme"],
            "extra": {"ca_amp": c["ca_amp"], "try_load": c["try_load"], "enzyme": c["enzyme"]}}


def raw_from_target(p):
    return np.exp(p)


TERMS = {
    "zymogen exocytosis (Ca x store Hill n=2.3)": lambda c: c["exo"],
    "Ca²⁺ secretory signal (oscillation amplitude + plateau)": lambda c: c["ca_amp"],
    "log Ca²⁺ signal": lambda c: np.log(c["ca_amp"] + 0.02),
    "Gq drive (CCK + ACh Hill)": lambda c: c["gq"],
    "supramaximal CCK excess hinge[CCK > 1.45]": lambda c: c["supra"],
    "oscillatory fraction (1 - 0.80 sigmoid(CCK - 1.45))": lambda c: c["osc"],
    "ductal flushing (secretin x CFTR + HCO₃⁻)": lambda c: c["flush"],
    "log ductal flush": lambda c: np.log(c["flush"] + 0.02),
    "premature trypsin activation load": lambda c: c["try_load"],
    "log trypsin load": lambda c: np.log(c["try_load"] + 0.02),
    "NF-κB inflammatory switch": lambda c: c["inflam"],
    "log inflammatory switch": lambda c: np.log(c["inflam"] + 0.02),
    "injury brake (1 / (1 + trypsin + inflammation))": lambda c: c["injury_brake"],
    "CCK x ACh (synergistic Gq activation)": lambda c: c["cck"] * c["ach"],
    "CCK x IP3R": lambda c: c["cck"] * c["ip3r"],
    "ACh x IP3R": lambda c: c["ach"] * c["ip3r"],
    "CCK hinge[CCK > 1.45] (supramaximal)": lambda c: relu(c["cck"] - 1.45),
    "square[CCK - 1.45] hinge (hyperstimulation)": lambda c: relu(c["cck"] - 1.45) ** 2,
    "CCK x zymogen": lambda c: c["cck"] * c["zymogen"],
    "ACh x zymogen": lambda c: c["ach"] * c["zymogen"],
    "CCK x cathepsin B (biliary/CCK injury)": lambda c: c["cck"] * c["cathepsin_b"],
    "cathepsin B x trypsin activation": lambda c: c["cathepsin_b"] * c["trypsin_act"],
    "trypsin activation x NF-κB (injury cascade)": lambda c: c["trypsin_act"] * c["nfkb"],
    "trypsin activation x autophagy (clearance)": lambda c: c["trypsin_act"] * c["autophagy"],
    "trypsin activation x CCK": lambda c: c["trypsin_act"] * c["cck"],
    "cathepsin B x autophagy": lambda c: c["cathepsin_b"] * c["autophagy"],
    "cathepsin B / autophagy ratio": lambda c: c["cathepsin_b"] / (0.4 + c["autophagy"]),
    "NF-κB x CCK": lambda c: c["nfkb"] * c["cck"],
    "NF-κB x ACh": lambda c: c["nfkb"] * c["ach"],
    "NF-κB x secretin": lambda c: c["nfkb"] * c["secretin"],
    "NF-κB x autophagy": lambda c: c["nfkb"] * c["autophagy"],
    "NF-κB x zymogen": lambda c: c["nfkb"] * c["zymogen"],
    "secretin x CFTR": lambda c: c["secretin"] * c["cftr"],
    "secretin x bicarb": lambda c: c["secretin"] * c["bicarb"],
    "CFTR x bicarb (ductal HCO₃⁻ secretion)": lambda c: c["cftr"] * c["bicarb"],
    "CFTR hinge[CFTR < 0.6]": lambda c: relu(0.6 - c["cftr"]),
    "secretin x CCK (potentiation)": lambda c: c["secretin"] * c["cck"],
    "secretin x ACh": lambda c: c["secretin"] * c["ach"],
    "zymogen x Ca²⁺ signal": lambda c: c["zymogen"] * c["ca_amp"],
    "Ca²⁺ signal x IP3R": lambda c: c["ca_amp"] * c["ip3r"],
    "Ca²⁺ signal x CCK": lambda c: c["ca_amp"] * c["cck"],
    "Ca²⁺ signal hinge[Ca > 1.2] (sustained plateau)": lambda c: relu(c["ca_amp"] - 1.2),
    "autophagy hinge[autophagy < 0.6] (impaired clearance)": lambda c: relu(0.6 - c["autophagy"]),
    "log(1 + NF-κB)": lambda c: np.log1p(c["nfkb"]),
    "log(1 + trypsin activation)": lambda c: np.log1p(c["trypsin_act"]),
    "exocytosis x flushing (washout)": lambda c: c["exo"] * c["flush"],
    "square[Gq drive] (bell-shaped dose-response decay)": lambda c: c["gq"] * relu(1.0 - c["gq"] * 0.6),
    "IP3R x Ca²⁺ oscillation amplitude": lambda c: c["ip3r"] * c["ca_osc"],
    "bicarb x zymogen": lambda c: c["bicarb"] * c["zymogen"],
    "CCK x secretin x CFTR": lambda c: c["cck"] * c["secretin"] * c["cftr"],
}

TERMS_ORDER = list(TERMS.keys())


def TERMS_FN(X):
    c = _core(X)
    return {k: fn(c) for k, fn in TERMS.items()}
