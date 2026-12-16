"""Virtual mast cell: FcεRI cross-linking, signalling and degranulation.

A steady-state model of an allergic mast cell.  Allergen cross-links
IgE–FcεRI complexes; Lyn/Syk signalling opens the calcium store and launches
three outputs: preformed granule release (histamine, tryptase), lipid-mediator
synthesis (COX-1 prostaglandin D2, 5-lipoxygenase cysteinyl leukotrienes) and
cytokine transcription (TNF-α).  Sphingosine-1-phosphate (S1P) and PI3K amplify
calcium influx; SHIP-1 and glucocorticoids restrain it.  Phenotype: log
degranulation output (histamine release).
"""
from __future__ import annotations

import numpy as np
from core.modelkit import hill, sigmoid, relu

SLUG = "mast_cell"
TITLE = "Virtual Mast Cell"
SLUG_ZH = "虚拟肥大细胞"
TARGET_LABEL = "log mast-cell mediator output"
RAW_LABEL = "degranulation output (relative units)"

DIM = ["allergen", "ige", "fceri", "syk", "btk", "ca_influx", "s1pr",
       "pi3k", "ship1", "glucocorticoid", "il33", "cromolyn"]
LABEL = {
    "allergen": "allergen load", "ige": "allergen-specific IgE", "fceri": "FcεRI density",
    "syk": "Syk kinase activity", "btk": "Btk activity", "ca_influx": "store-operated Ca²⁺ influx",
    "s1pr": "S1P receptor signalling", "pi3k": "PI3K activity", "ship1": "SHIP-1 phosphatase",
    "glucocorticoid": "glucocorticoid exposure", "il33": "IL-33 (epithelial alarmin)",
    "cromolyn": "cromolyn (mast-cell stabiliser)",
}
SHORT = {
    "allergen": "allergen", "ige": "IgE", "fceri": "FceRI", "syk": "Syk", "btk": "Btk",
    "ca_influx": "Ca_in", "s1pr": "S1PR", "pi3k": "PI3K", "ship1": "SHIP1", "glucocorticoid": "GC",
    "il33": "IL33", "cromolyn": "cromolyn",
}
# prior direction on mediator output
SIGN = {"allergen": +0.30, "ige": +0.30, "fceri": +0.25, "syk": +0.32, "btk": +0.25,
        "ca_influx": +0.35, "s1pr": +0.20, "pi3k": +0.22, "ship1": -0.25, "glucocorticoid": -0.18,
        "il33": +0.22, "cromolyn": -0.30}
SAMPLE = {
    "allergen": (0.1, 2.5, "lin"), "ige": (0.1, 2.4, "lin"), "fceri": (0.3, 1.8, "lin"),
    "syk": (0.25, 1.8, "lin"), "btk": (0.25, 1.8, "lin"), "ca_influx": (0.25, 1.8, "lin"),
    "s1pr": (0.2, 2.0, "lin"), "pi3k": (0.25, 1.8, "lin"), "ship1": (0.25, 2.0, "lin"),
    "glucocorticoid": (0.0, 1.0, "lin"), "il33": (0.1, 2.4, "lin"), "cromolyn": (0.0, 1.0, "lin"),
}
PAIR_DIMS = ["allergen", "ige", "fceri", "syk", "btk", "ca_influx", "pi3k", "ship1", "glucocorticoid", "il33", "cromolyn"]
N_SCENARIOS = 2400
PROFILE = ("allergen", "cromolyn", [0.0, 0.5, 1.0])


def _core(X):
    c = {d: X[:, i] for i, d in enumerate(DIM)}
    AG, IGE, FCE, SYK, BTK, CA, S1P, PI3K, SHIP, GC, IL33, CROM = [c[d] for d in DIM]
    # FcεRI cross-linking: multivalent allergen clusters receptor-bound IgE (cooperative in allergen)
    crosslink = hill(AG * IGE * FCE * 0.9, 1.05, 2.6)
    # Lyn/Syk phosphorylation: amplified by S1P and PI3K, restrained by SHIP-1 and cromolyn
    prox = crosslink * (0.45 + 0.65 * hill(SYK * (0.55 + 0.55 * BTK), 0.8, 1.9))
    prox = prox * (1.0 + 0.45 * hill(S1P * PI3K, 0.7, 1.6)) / (1.0 + 0.80 * hill(SHIP, 0.8, 1.7))
    prox = prox / (1.0 + 1.25 * CROM) * (1.0 + 0.35 * hill(IL33, 0.9, 1.6))
    prox = prox * (1.0 - 0.25 * GC)
    # Ca²⁺: store-operated influx (ORAI1) gated by the IP3 store-depletion signal; Btk amplifies
    ca_sig = hill(prox * (0.9 + 0.55 * BTK) * (0.45 + 0.85 * hill(CA, 0.55, 1.9)), 0.42, 2.4)
    # degranulation: Ca²⁺-dependent SNARE fusion of preformed granules (cooperative switch)
    degran = hill(ca_sig * 1.35 * (0.55 + 0.45 * hill(PI3K, 0.6, 1.6)), 0.55, 2.8)
    # de novo lipid mediators: cPLA2 needs Ca²⁺ and ERK (prox); COX-1 and 5-LO branch
    lipid = hill(prox * ca_sig, 0.45, 1.8)
    # cytokines: NF-κB / NFAT transcription, slower and saturated
    cyto = hill(prox ** 1.4, 0.65, 1.6) * (0.6 + 0.4 * hill(IL33, 0.8, 1.6))
    output = 2.2 * degran + 0.55 * lipid + 0.35 * cyto
    output = output * (1.0 - 0.20 * hill(GC, 0.5, 1.2))
    return dict(c, crosslink=crosslink, prox=prox, ca_sig=ca_sig, degran=degran, lipid=lipid,
                cyto=cyto, output=output)


def simulate(X):
    c = _core(X)
    return {"target": np.log(c["output"] + 0.03), "raw": c["output"],
            "extra": {"degran": c["degran"], "ca": c["ca_sig"], "output": c["output"]}}


def raw_from_target(p):
    return np.exp(p)


TERMS = {
    "degranulation switch (Ca²⁺ x PI3K Hill n=2.8)": lambda c: c["degran"],
    "Ca²⁺ signal (store-operated influx Hill)": lambda c: c["ca_sig"],
    "proximal signalling (Syk x Btk x S1P / SHIP)": lambda c: c["prox"],
    "log proximal signalling": lambda c: np.log(c["prox"] + 0.02),
    "FcεRI cross-linking (allergen x IgE x FcεRI Hill n=2.6)": lambda c: c["crosslink"],
    "log FcεRI cross-linking": lambda c: np.log(c["crosslink"] + 0.02),
    "de novo lipid mediators (prox x Ca²⁺)": lambda c: c["lipid"],
    "cytokine transcription (NF-κB/NFAT)": lambda c: c["cyto"],
    "log cytokine output": lambda c: np.log(c["cyto"] + 0.02),
    "allergen x IgE": lambda c: c["allergen"] * c["ige"],
    "allergen x FcεRI": lambda c: c["allergen"] * c["fceri"],
    "IgE x FcεRI (receptor loading)": lambda c: c["ige"] * c["fceri"],
    "Syk x Btk (tyrosine kinase relay)": lambda c: c["syk"] * c["btk"],
    "Syk x SHIP-1 (checkpoint)": lambda c: c["syk"] * c["ship1"],
    "Syk x cromolyn": lambda c: c["syk"] * c["cromolyn"],
    "Btk x Ca²⁺ influx": lambda c: c["btk"] * c["ca_influx"],
    "Btk x PI3K": lambda c: c["btk"] * c["pi3k"],
    "PI3K x Ca²⁺ influx": lambda c: c["pi3k"] * c["ca_influx"],
    "PI3K x SHIP-1 (lipid phosphatase opposition)": lambda c: c["pi3k"] * c["ship1"],
    "S1P x PI3K": lambda c: c["s1pr"] * c["pi3k"],
    "S1P x Ca²⁺ influx": lambda c: c["s1pr"] * c["ca_influx"],
    "S1P x glucocorticoid": lambda c: c["s1pr"] * c["glucocorticoid"],
    "Ca²⁺ influx x allergen": lambda c: c["ca_influx"] * hill(c["allergen"], 0.8, 1.6),
    "Ca²⁺ influx x SHIP-1": lambda c: c["ca_influx"] * c["ship1"],
    "cromolyn x Ca²⁺ influx": lambda c: c["cromolyn"] * c["ca_influx"],
    "cromolyn x allergen": lambda c: c["cromolyn"] * c["allergen"],
    "glucocorticoid x allergen": lambda c: c["glucocorticoid"] * c["allergen"],
    "glucocorticoid x IL-33": lambda c: c["glucocorticoid"] * c["il33"],
    "IL-33 x Syk (alarmin priming)": lambda c: c["il33"] * c["syk"],
    "IL-33 x IgE": lambda c: c["il33"] * c["ige"],
    "IL-33 hinge[IL33 > 1.3]": lambda c: relu(c["il33"] - 1.3),
    "allergen hinge[allergen > 1.3]": lambda c: relu(c["allergen"] - 1.3),
    "IgE hinge[IgE > 1.3]": lambda c: relu(c["ige"] - 1.3),
    "SHIP-1 hinge[SHIP < 0.6] (checkpoint loss)": lambda c: relu(0.6 - c["ship1"]),
    "cromolyn hinge[cromolyn > 0.5]": lambda c: relu(c["cromolyn"] - 0.5),
    "square[crosslink] (clustering curvature)": lambda c: c["crosslink"] ** 2,
    "square[Ca²⁺ signal] (SNARE switch curvature)": lambda c: c["ca_sig"] ** 2,
    "log(1 + FcεRI cross-linking)": lambda c: np.log1p(c["crosslink"]),
    "log(1 + IL-33)": lambda c: np.log1p(c["il33"]),
    "Syk x PI3K": lambda c: c["syk"] * c["pi3k"],
    "FcεRI x Syk": lambda c: c["fceri"] * c["syk"],
    "prox x Ca²⁺ (signalling-to-calcium product)": lambda c: c["prox"] * c["ca_sig"],
    "degranulation x 1 / (1 + GC)": lambda c: c["degran"] / (1.0 + c["glucocorticoid"]),
    "PI3K hinge[PI3K < 0.6]": lambda c: relu(0.6 - c["pi3k"]),
    "Btk hinge[Btk < 0.6]": lambda c: relu(0.6 - c["btk"]),
    "glucocorticoid x PI3K": lambda c: c["glucocorticoid"] * c["pi3k"],
    "IL-33 x Ca²⁺ influx": lambda c: c["il33"] * c["ca_influx"],
    "allergen x Ca²⁺ influx": lambda c: c["allergen"] * c["ca_influx"],
    "S1P x SHIP-1": lambda c: c["s1pr"] * c["ship1"],
}

TERMS_ORDER = list(TERMS.keys())


def TERMS_FN(X):
    c = _core(X)
    return {k: fn(c) for k, fn in TERMS.items()}
