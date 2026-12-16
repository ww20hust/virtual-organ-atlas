"""Virtual gastric parietal cell: acid secretion by the H⁺/K⁺-ATPase.

A steady-state model of gastric acid output.  Histamine (H2R -> cAMP), gastrin
(CCK2R -> Ca²⁺) and acetylcholine (M3 -> Ca²⁺) converge on the tubulovesicle-
to-canaliculus translocation that inserts H⁺/K⁺-ATPase into the apical
membrane; somatostatin (SSTR2, Gi) and prostaglandin E2 oppose it.  Proton
pump inhibitors covalently inactivate ATPase; Helicobacter pylori, atrophy and
K⁺/Cl⁻ supply limit output.  Phenotype: log acid secretion (mmol/h).
"""
from __future__ import annotations

import numpy as np
from core.modelkit import hill, sigmoid, relu

SLUG = "parietal_cell"
TITLE = "Virtual Gastric Parietal Cell"
SLUG_ZH = "虚拟胃壁细胞"
TARGET_LABEL = "log gastric acid secretion"
RAW_LABEL = "acid secretion (mmol/h)"

DIM = ["histamine", "gastrin", "cardiac_vagal", "somatostatin", "pge2", "hka",
       "ppi", "h_pylori", "atrophy", "potassium", "chloride", "calcium"]
LABEL = {
    "histamine": "histamine (ECL-cell tone)", "gastrin": "gastrin", "cardiac_vagal": "vagal acetylcholine",
    "somatostatin": "somatostatin (D-cell brake)", "pge2": "prostaglandin E₂", "hka": "H⁺/K⁺-ATPase (pump) density",
    "ppi": "proton-pump inhibitor exposure", "h_pylori": "H. pylori inflammation", "atrophy": "oxyntic gland atrophy",
    "potassium": "luminal K⁺ supply", "chloride": "Cl⁻ supply (chloride channel)", "calcium": "cytosolic Ca²⁺ signal",
}
SHORT = {
    "histamine": "histamine", "gastrin": "gastrin", "cardiac_vagal": "ACh", "somatostatin": "SST",
    "pge2": "PGE2", "hka": "HKA", "ppi": "PPI", "h_pylori": "Hp", "atrophy": "atrophy",
    "potassium": "K", "chloride": "Cl", "calcium": "Ca",
}
# prior direction on acid secretion
SIGN = {"histamine": +0.35, "gastrin": +0.25, "cardiac_vagal": +0.28, "somatostatin": -0.32,
        "pge2": -0.25, "hka": +0.40, "ppi": -0.38, "h_pylori": -0.20, "atrophy": -0.30,
        "potassium": +0.18, "chloride": +0.18, "calcium": +0.15}
SAMPLE = {
    "histamine": (0.1, 2.4, "lin"), "gastrin": (0.1, 2.4, "lin"), "cardiac_vagal": (0.1, 2.2, "lin"),
    "somatostatin": (0.1, 2.4, "lin"), "pge2": (0.1, 2.4, "lin"), "hka": (0.25, 1.8, "lin"),
    "ppi": (0.0, 1.0, "lin"), "h_pylori": (0.0, 2.4, "lin"), "atrophy": (0.0, 1.0, "lin"),
    "potassium": (0.25, 1.8, "lin"), "chloride": (0.25, 1.8, "lin"), "calcium": (0.2, 1.8, "lin"),
}
PAIR_DIMS = ["histamine", "gastrin", "cardiac_vagal", "somatostatin", "pge2", "ppi", "h_pylori", "atrophy", "potassium", "chloride", "calcium"]
N_SCENARIOS = 2400
PROFILE = ("histamine", "ppi", [0.0, 0.5, 0.9])


def _core(X):
    c = {d: X[:, i] for i, d in enumerate(DIM)}
    HIS, GAS, ACH, SST, PGE, HKA, PPI, HP, ATR, K, CL, CA = [c[d] for d in DIM]
    # secretagogue drive: histamine-cAMP and gastrin/ACh-Ca²⁺ converge with synergy (cAMP x Ca²⁺ potentiation)
    camp = hill(HIS, 0.7, 1.8) * (0.45 + 0.55 * hill(ACh_pair(c, 1), 0.8, 1.4))
    ca_drive = hill(0.55 * GAS + 0.65 * ACH, 0.85, 1.9) * (0.45 + 0.55 * hill(CA, 0.6, 1.5))
    stim = (0.42 * camp + 0.40 * ca_drive + 0.28 * camp * ca_drive)
    # brakes: somatostatin (Gi, lowers cAMP) and PGE2 (EP3, lowers cAMP)
    brake = 1.0 / (1.0 + 0.75 * hill(SST, 0.7, 1.8) + 0.55 * hill(PGE, 0.7, 1.8) * (0.6 + 0.4 * hill(HP, 0.8, 1.5)))
    drive = stim * brake
    # tubulovesicle translocation: cooperative (Hill n=2.4) switch from intracellular stores to canaliculus
    insertion = hill(drive * 1.35, 0.62, 2.4)
    # pump availability: HKA density reduced by atrophy, PPI covalent inactivation, H. pylori injury
    ppi_inact = 1.0 - 0.82 * hill(PPI, 0.35, 1.2)
    pump = HKA * (1.0 - 0.65 * ATR) * ppi_inact / (1.0 + 0.35 * hill(HP, 0.9, 1.8))
    # ion supply: K⁺ recycling through luminal K channels and Cl⁻ secretion
    ion = hill(K, 0.5, 1.6) * hill(CL, 0.5, 1.6)
    flux = 2.6 * pump * insertion * ion * (1.0 + 0.18 * drive)
    acid = 28.0 * flux / (0.65 + flux)
    return dict(c, camp=camp, ca_drive=ca_drive, stim=stim, brake=brake, drive=drive,
                insertion=insertion, ppi_inact=ppi_inact, pump=pump, ion=ion, flux=flux, acid=acid)


def ACh_pair(c, k):
    return c["cardiac_vagal"]


def simulate(X):
    c = _core(X)
    return {"target": np.log(c["acid"] + 0.3), "raw": c["acid"],
            "extra": {"insertion": c["insertion"], "pump": c["pump"], "acid": c["acid"]}}


def raw_from_target(p):
    return np.exp(p) - 0.3


TERMS = {
    "pump flux (pump x insertion x ion supply)": lambda c: c["flux"],
    "canalicular insertion switch (Hill n=2.4)": lambda c: c["insertion"],
    "secretagogue drive (cAMP + Ca²⁺ + synergy)": lambda c: c["stim"],
    "log secretagogue drive": lambda c: np.log(c["stim"] + 0.02),
    "paracrine brake (1 / (1 + SST + PGE2))": lambda c: c["brake"],
    "log paracrine brake": lambda c: np.log(c["brake"]),
    "cAMP arm (histamine-driven)": lambda c: c["camp"],
    "Ca²⁺ secretagogue arm (gastrin + ACh)": lambda c: c["ca_drive"],
    "effective pump density (HKA x (1 - atrophy) x PPI x Hp)": lambda c: c["pump"],
    "log effective pump density": lambda c: np.log(c["pump"] + 0.02),
    "PPI inactivation factor (1 - 0.82 Hill PPI)": lambda c: c["ppi_inact"],
    "ion supply (K Hill x Cl Hill)": lambda c: c["ion"],
    "log ion supply": lambda c: np.log(c["ion"] + 0.02),
    "histamine x gastrin": lambda c: c["histamine"] * c["gastrin"],
    "histamine x ACh (cAMP x Ca potentiation)": lambda c: c["histamine"] * c["cardiac_vagal"],
    "gastrin x ACh": lambda c: c["gastrin"] * c["cardiac_vagal"],
    "gastrin x calcium": lambda c: c["gastrin"] * c["calcium"],
    "ACh x calcium": lambda c: c["cardiac_vagal"] * c["calcium"],
    "histamine x somatostatin (brake)": lambda c: c["histamine"] * c["somatostatin"],
    "gastrin x somatostatin": lambda c: c["gastrin"] * c["somatostatin"],
    "histamine x PGE2": lambda c: c["histamine"] * c["pge2"],
    "somatostatin x PGE2 (dual brake)": lambda c: c["somatostatin"] * c["pge2"],
    "PPI x HKA": lambda c: c["ppi"] * c["hka"],
    "PPI x histamine (breakthrough acid)": lambda c: c["ppi"] * c["histamine"],
    "PPI x ACh": lambda c: c["ppi"] * c["cardiac_vagal"],
    "PPI x gastrin": lambda c: c["ppi"] * c["gastrin"],
    "H. pylori x atrophy": lambda c: c["h_pylori"] * c["atrophy"],
    "H. pylori x PGE2": lambda c: c["h_pylori"] * c["pge2"],
    "H. pylori x somatostatin": lambda c: c["h_pylori"] * c["somatostatin"],
    "atrophy x HKA": lambda c: c["atrophy"] * c["hka"],
    "potassium x pump (K⁺ recycling)": lambda c: c["potassium"] * c["hka"],
    "potassium x PPI (ion supply with blockade)": lambda c: c["potassium"] * c["ppi"],
    "potassium hinge[K < 0.6]": lambda c: relu(0.6 - c["potassium"]),
    "chloride x potassium": lambda c: c["chloride"] * c["potassium"],
    "chloride x ACh (stimulated Cl⁻ secretion)": lambda c: c["chloride"] * c["cardiac_vagal"],
    "calcium x histamine": lambda c: c["calcium"] * c["histamine"],
    "calcium x PPI": lambda c: c["calcium"] * c["ppi"],
    "histamine hinge[histamine > 1.3]": lambda c: relu(c["histamine"] - 1.3),
    "gastrin hinge[gastrin > 1.3]": lambda c: relu(c["gastrin"] - 1.3),
    "somatostatin hinge[SST > 1.0]": lambda c: relu(c["somatostatin"] - 1.0),
    "PPI hinge[PPI > 0.6]": lambda c: relu(c["ppi"] - 0.6),
    "square[cAMP arm] (histamine curvature)": lambda c: c["camp"] ** 2,
    "cAMP arm x Ca²⁺ arm (synergy)": lambda c: c["camp"] * c["ca_drive"],
    "log(1 + H. pylori)": lambda c: np.log1p(c["h_pylori"]),
    "insertion x pump": lambda c: c["insertion"] * c["pump"],
    "drive x brake": lambda c: c["drive"] * c["brake"],
}

TERMS_ORDER = list(TERMS.keys())


def TERMS_FN(X):
    c = _core(X)
    return {k: fn(c) for k, fn in TERMS.items()}
