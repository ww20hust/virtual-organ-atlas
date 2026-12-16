"""Virtual bone remodelling unit: RANKL/OPG-driven resorption vs Wnt-driven formation.

A steady-state balance-of-flux model of one trabecular remodelling unit.  The
RANKL : OPG ratio (gated by oestrogen, glucocorticoid, inflammation and age)
sets osteoclast resorption; canonical Wnt signalling (gated by sclerostin and
mechanical strain through the mechanostat) sets osteoblast formation.
Phenotype: log(formation / resorption ratio) of the remodelling cycle.
"""
from __future__ import annotations

import numpy as np
from core.modelkit import hill, sigmoid, relu

SLUG = "bone_remodeling"
TITLE = "Virtual Bone Remodelling Unit"
SLUG_ZH = "虚拟骨重建单元"
TARGET_LABEL = "log(formation / resorption ratio)"
RAW_LABEL = "bone balance (formation / resorption)"

DIM = ["estrogen", "rankl", "opg", "wnt", "strain", "pth", "vitd", "calcium",
       "glucocorticoid", "inflam", "sclerostin", "age"]
LABEL = {
    "estrogen": "oestrogen level", "rankl": "RANKL level", "opg": "osteoprotegerin (OPG)",
    "wnt": "Wnt drive", "strain": "mechanical strain (mechanostat)", "pth": "PTH (continuous)",
    "vitd": "vitamin D", "calcium": "calcium supply", "glucocorticoid": "glucocorticoid exposure",
    "inflam": "inflammatory cytokines (TNF-α, IL-6)", "sclerostin": "sclerostin", "age": "age (years)",
}
SHORT = {
    "estrogen": "E2", "rankl": "RANKL", "opg": "OPG", "wnt": "Wnt", "strain": "strain", "pth": "PTH",
    "vitd": "VitD", "calcium": "Ca", "glucocorticoid": "GC", "inflam": "inflam",
    "sclerostin": "SOST", "age": "age",
}
# prior direction on bone balance (formation relative to resorption)
SIGN = {"estrogen": +0.35, "rankl": -0.40, "opg": +0.30, "wnt": +0.45, "strain": +0.35, "pth": -0.20,
        "vitd": +0.18, "calcium": +0.15, "glucocorticoid": -0.28, "inflam": -0.30,
        "sclerostin": -0.30, "age": -0.25}
SAMPLE = {
    "estrogen": (0.1, 1.5, "lin"), "rankl": (0.2, 2.5, "lin"), "opg": (0.2, 2.5, "lin"),
    "wnt": (0.2, 2.5, "lin"), "strain": (0.0, 2.5, "lin"), "pth": (0.2, 2.5, "lin"),
    "vitd": (0.2, 2.2, "lin"), "calcium": (0.5, 2.0, "lin"), "glucocorticoid": (0.0, 1.0, "lin"),
    "inflam": (0.2, 2.5, "lin"), "sclerostin": (0.2, 2.5, "lin"), "age": (20.0, 85.0, "lin"),
}
PAIR_DIMS = ["estrogen", "rankl", "opg", "wnt", "strain", "glucocorticoid", "inflam", "sclerostin", "vitd", "age"]
N_SCENARIOS = 2400
PROFILE = ("strain", "estrogen", [0.3, 0.8, 1.3])


def _core(X):
    c = {d: X[:, i] for i, d in enumerate(DIM)}
    E2, RL, OPG, WNT, ST, PTH, VD, CA, GC, INF, SOST, AGE = [c[d] for d in DIM]
    age_f = 1.0 + 0.012 * (AGE - 40.0)
    # effective RANKL signalling relative to OPG decoy receptor
    rankl_eff = RL * (1.0 + 0.9 / (0.45 + E2)) * (1.0 + 0.6 * GC) * (1.0 + 0.35 * INF) * age_f
    opg_eff = OPG * (1.0 + 0.35 * E2) * (1.0 + 0.20 * VD)
    ratio = rankl_eff / (opg_eff + 0.15)
    oc = hill(ratio, 0.9, 2.5) * (1.0 + 0.35 * PTH)                     # osteoclast resorption flux
    # Wnt signalling: sclerostin antagonism, mechanical strain through the mechanostat
    wnt_eff = WNT / (1.0 + 1.1 * SOST)
    mech = 0.25 + 1.1 * hill(ST, 1.0, 3.0)
    osteo = hill(wnt_eff, 0.55, 2.0) * mech * (1.0 + 0.30 * PTH * 0.0 + 0.0) * (0.55 + 0.55 * hill(CA, 1.0, 2.0)) \
        * (1.0 + 0.30 * VD) * (1.0 - 0.45 * GC) * (1.0 - 0.30 * INF) / age_f
    ob = 1.6 * osteo
    coupling = 0.35 * oc * sigmoid((osteo - 0.15) / 0.1)              # resorption-coupled formation
    ob_tot = ob + coupling
    bal = (ob_tot + 0.02) / (oc + 0.05)
    return dict(c, age_f=age_f, rankl_eff=rankl_eff, opg_eff=opg_eff, ratio=ratio, oc=oc,
                wnt_eff=wnt_eff, mech=mech, osteo=osteo, ob=ob, coupling=coupling, ob_tot=ob_tot, bal=bal)


def simulate(X):
    c = _core(X)
    return {"target": np.log(c["bal"]) + 0.22 * np.tanh((c["mech"] - 0.6) * 1.5), "raw": c["bal"],
            "extra": {"oc": c["oc"], "ob": c["ob_tot"]}}


def raw_from_target(p):
    return np.exp(p)


TERMS = {
    "RANKL : OPG ratio (effective)": lambda c: c["ratio"],
    "log effective RANKL (log RANKL_eff)": lambda c: np.log(c["rankl_eff"]),
    "log effective OPG (log OPG_eff)": lambda c: np.log(c["opg_eff"]),
    "log RANKL : OPG ratio": lambda c: np.log(c["ratio"] + 0.05),
    "osteoclast resorption flux (Hill of RANKL:OPG)": lambda c: c["oc"],
    "log osteoclast flux (log OC)": lambda c: np.log(c["oc"] + 0.03),
    "log osteoclast flux x square[log ratio]": lambda c: np.log(c["oc"] + 0.03) * np.log(c["ratio"] + 0.05) ** 2 * 0.5,
    "sclerostin-attenuated Wnt (Wnt / (1 + 1.1 SOST))": lambda c: c["wnt_eff"],
    "log Wnt signalling (log Wnt_eff)": lambda c: np.log(c["wnt_eff"] + 0.03),
    "mechanostat strain drive (Hill strain)": lambda c: c["mech"],
    "mechanostat hinge[strain > 1.0]": lambda c: relu(c["strain"] - 1.0),
    "strain saturation hinge[strain > 1.8]": lambda c: relu(c["strain"] - 1.8),
    "sclerostin brake (Hill SOST)": lambda c: hill(c["sclerostin"], 0.8, 2.0),
    "oestrogen protection against RANKL (1 / (0.45 + E2))": lambda c: 1.0 / (0.45 + c["estrogen"]),
    "log oestrogen protection": lambda c: -np.log(0.45 + c["estrogen"]),
    "osteoblast formation flux (Wnt x mechanostat)": lambda c: c["ob"],
    "log osteoblast flux (log OB)": lambda c: np.log(c["ob"] + 0.03),
    "resorption-coupled formation": lambda c: c["coupling"],
    "log coupling term": lambda c: np.log(c["coupling"] + 0.02),
    "calcium supply Hill": lambda c: hill(c["calcium"], 1.0, 2.0),
    "vitamin D drive": lambda c: c["vitd"],
    "glucocorticoid suppression (1 / (1 + GC))": lambda c: 1.0 / (1.0 + c["glucocorticoid"]),
    "glucocorticoid x age (senile + steroid bone loss)": lambda c: c["glucocorticoid"] * c["age_f"],
    "inflammation x RANKL (inflammatory resorption)": lambda c: c["inflam"] * c["rankl"],
    "RANKL x age": lambda c: c["rankl"] * c["age_f"],
    "oestrogen x RANKL": lambda c: c["estrogen"] * c["rankl"],
    "sclerostin x strain (loading overcomes SOST)": lambda c: c["sclerostin"] * c["strain"],
    "Wnt x strain (mechanotransduction synergy)": lambda c: c["wnt"] * c["strain"],
    "Wnt x sclerostin": lambda c: c["wnt"] * c["sclerostin"],
    "log osteoclast x log osteoblast (coupling product)": lambda c: np.log(c["oc"] + 0.03) * np.log(c["ob"] + 0.03),
    "log age factor": lambda c: np.log(c["age_f"]),
    "PTH x RANKL (continuous PTH resorption)": lambda c: c["pth"] * c["rankl"],
    "PTH x vitamin D": lambda c: c["pth"] * c["vitd"],
    "RANKL : OPG x square[ratio] (Hill curvature)": lambda c: c["ratio"] ** 2 / (1.0 + c["ratio"] ** 2),
    "log(1 + ratio)": lambda c: np.log1p(c["ratio"]),
    "resorption saturation (ratio / (1 + ratio))": lambda c: c["ratio"] / (1.0 + c["ratio"]),
    "strain x age (loading in ageing bone)": lambda c: c["strain"] * c["age_f"] * 0.1,
}

TERMS_ORDER = list(TERMS.keys())


def TERMS_FN(X):
    c = _core(X)
    return {k: fn(c) for k, fn in TERMS.items()}
