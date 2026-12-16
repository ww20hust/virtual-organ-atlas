"""Virtual articular chondrocyte: cartilage matrix turnover.

A steady-state model of the cartilage extracellular matrix balance.  Anabolic
TGF-β/SOX9 signalling and IGF-1 build aggrecan and type-II collagen; catabolic
IL-1β/TNF-α (NF-κB) induces MMP-13 and ADAMTS-4/5, which degrade collagen and
aggrecan; mechanical load is beneficial in a physiological window and harmful
when excessive; hypertrophic RUNX2/COL10A1 signalling and senescence shift the
chondrocyte to a catabolic state.  Phenotype: log matrix balance (anabolic /
catabolic flux).
"""
from __future__ import annotations

import numpy as np
from core.modelkit import hill, sigmoid, relu

SLUG = "chondrocyte_cartilage"
TITLE = "Virtual Articular Chondrocyte"
SLUG_ZH = "虚拟关节软骨细胞"
TARGET_LABEL = "log cartilage matrix balance (anabolic / catabolic)"
RAW_LABEL = "matrix balance (synthesis / degradation)"

DIM = ["tgfb", "igf1", "sox9", "il1b", "tnfa", "mmp13", "adamts", "timp3",
       "load", "age", "senescence", "runx2"]
LABEL = {
    "tgfb": "TGF-β", "igf1": "IGF-1", "sox9": "SOX9 (chondrogenic TF)", "il1b": "IL-1β",
    "tnfa": "TNF-α", "mmp13": "MMP-13 (collagenase)", "adamts": "ADAMTS-4/5 (aggrecanase)",
    "timp3": "TIMP-3 (MMP inhibitor)", "load": "mechanical load (x body weight)",
    "age": "age (years)", "senescence": "chondrocyte senescence", "runx2": "RUNX2 (hypertrophy)",
}
SHORT = {
    "tgfb": "TGFb", "igf1": "IGF1", "sox9": "SOX9", "il1b": "IL1b", "tnfa": "TNFa",
    "mmp13": "MMP13", "adamts": "ADAMTS", "timp3": "TIMP3", "load": "load", "age": "age",
    "senescence": "senescence", "runx2": "RUNX2",
}
# prior direction on matrix balance
SIGN = {"tgfb": +0.35, "igf1": +0.28, "sox9": +0.38, "il1b": -0.32, "tnfa": -0.25,
        "mmp13": -0.32, "adamts": -0.28, "timp3": +0.28, "load": +0.12, "age": -0.20,
        "senescence": -0.22, "runx2": -0.15}
SAMPLE = {
    "tgfb": (0.1, 2.2, "lin"), "igf1": (0.1, 2.2, "lin"), "sox9": (0.25, 1.8, "lin"),
    "il1b": (0.05, 2.4, "lin"), "tnfa": (0.05, 2.2, "lin"), "mmp13": (0.2, 1.8, "lin"),
    "adamts": (0.2, 1.8, "lin"), "timp3": (0.2, 1.8, "lin"), "load": (0.0, 3.0, "lin"),
    "age": (18.0, 80.0, "lin"), "senescence": (0.0, 1.0, "lin"), "runx2": (0.2, 1.8, "lin"),
}
PAIR_DIMS = ["tgfb", "igf1", "sox9", "il1b", "tnfa", "mmp13", "adamts", "timp3", "load", "senescence", "runx2"]
N_SCENARIOS = 2400
PROFILE = ("load", "il1b", [0.2, 1.0, 2.0])


def _core(X):
    c = {d: X[:, i] for i, d in enumerate(DIM)}
    TGFB, IGF, SOX9, IL1B, TNFA, MMP, ADAM, TIMP, LOAD, AGE, SEN, RUNX = [c[d] for d in DIM]
    age_f = 1.0 + 0.010 * (AGE - 18.0)
    # inflammatory catabolic drive: IL-1β and TNF-α converge on NF-κB; senescent cells secrete more of it
    inflam = hill(0.65 * IL1B + 0.55 * TNFA, 0.8, 1.9) * (1.0 + 0.6 * SEN) * (0.7 + 0.3 * age_f * 0.7)
    # RUNX2 hypertrophy shifts chondrocytes towards MMP-13 and collagen X; opposes SOX9
    hypert = hill(RUNX * (0.45 + 0.55 * inflam), 0.9, 1.8)
    # anabolic drive: TGF-β and IGF-1 sustain SOX9 (TGF-β via ALK5, IGF via PI3K/Akt)
    anab_sig = hill(0.75 * TGFB, 0.7, 1.7) * (0.45 + 0.55 * hill(IGF, 0.7, 1.6)) * SOX9 * (1.0 - 0.40 * hypert) / age_f
    # mechanical load: physiological window (mechanotransduction) vs overload injury
    mech = sigmoid((LOAD - 0.45) / 0.30) * np.exp(-0.65 * relu(LOAD - 1.45) ** 1.3)
    synth = 0.35 + 2.1 * hill(anab_sig * (0.35 + 0.75 * mech) / (1.0 + 0.55 * inflam), 0.55, 2.0)
    # catabolic enzymes: MMP-13 x MMP, ADAMTS x ADAM, both induced by inflammation and inhibited by TIMP-3
    timp = 0.30 + 0.85 * TIMP
    mmp_act = MMP * (0.30 + 0.95 * inflam + 0.55 * hypert) / timp
    adam_act = ADAM * (0.30 + 0.95 * inflam) / timp
    catab = 0.20 + 1.15 * hill(mmp_act, 0.65, 1.7) + 0.95 * hill(adam_act, 0.65, 1.7)
    bal = synth / catab
    return dict(c, age_f=age_f, inflam=inflam, hypert=hypert, anab_sig=anab_sig, mech=mech,
                synth=synth, timp=timp, mmp_act=mmp_act, adam_act=adam_act, catab=catab, bal=bal)


def simulate(X):
    c = _core(X)
    return {"target": np.log(c["bal"]) + 0.10 * np.tanh((c["mech"] - 0.4) * 2.0), "raw": c["bal"],
            "extra": {"synth": c["synth"], "catab": c["catab"], "inflam": c["inflam"]}}


def raw_from_target(p):
    return np.exp(p)


TERMS = {
    "log anabolic flux (synthesis)": lambda c: np.log(c["synth"] + 0.03),
    "log catabolic flux (MMP + ADAMTS)": lambda c: np.log(c["catab"] + 0.03),
    "inflammatory drive (NF-κB Hill)": lambda c: c["inflam"],
    "log inflammatory drive": lambda c: np.log(c["inflam"] + 0.02),
    "anabolic signalling (TGF-β x IGF x SOX9)": lambda c: c["anab_sig"],
    "log anabolic signalling": lambda c: np.log(c["anab_sig"] + 0.02),
    "hypertrophic switch (RUNX2 x inflammation)": lambda c: c["hypert"],
    "mechanical load window (sigmoid x overload penalty)": lambda c: c["mech"],
    "log mechanical load window": lambda c: np.log(c["mech"] + 0.02),
    "active MMP-13 (inflammation / TIMP-3 balance)": lambda c: c["mmp_act"],
    "active ADAMTS (inflammation / TIMP-3 balance)": lambda c: c["adam_act"],
    "log active MMP-13": lambda c: np.log(c["mmp_act"] + 0.03),
    "log active ADAMTS": lambda c: np.log(c["adam_act"] + 0.03),
    "log TIMP-3 inhibition capacity": lambda c: np.log(c["timp"]),
    "MMP-13 : TIMP-3 ratio": lambda c: c["mmp13"] / c["timp"],
    "ADAMTS : TIMP-3 ratio": lambda c: c["adamts"] / c["timp"],
    "IL-1β x TNF-α (synergistic catabolism)": lambda c: c["il1b"] * c["tnfa"],
    "IL-1β x MMP-13": lambda c: c["il1b"] * c["mmp13"],
    "IL-1β x ADAMTS": lambda c: c["il1b"] * c["adamts"],
    "TNF-α x MMP-13": lambda c: c["tnfa"] * c["mmp13"],
    "TNF-α x SOX9 (suppression)": lambda c: c["tnfa"] * c["sox9"],
    "IL-1β x SOX9": lambda c: c["il1b"] * c["sox9"],
    "IL-1β x TGF-β": lambda c: c["il1b"] * c["tgfb"],
    "TGF-β x IGF-1 (anabolic synergy)": lambda c: c["tgfb"] * c["igf1"],
    "TGF-β x SOX9": lambda c: c["tgfb"] * c["sox9"],
    "IGF-1 x SOX9": lambda c: c["igf1"] * c["sox9"],
    "SOX9 x RUNX2 (lineage rivalry)": lambda c: c["sox9"] * c["runx2"],
    "RUNX2 x inflammation": lambda c: c["runx2"] * c["inflam"],
    "RUNX2 x MMP-13 (hypertrophic collagenase)": lambda c: c["runx2"] * c["mmp13"],
    "TIMP-3 x MMP-13": lambda c: c["timp3"] * c["mmp13"],
    "TIMP-3 x ADAMTS": lambda c: c["timp3"] * c["adamts"],
    "TIMP-3 x inflammation": lambda c: c["timp3"] * c["inflam"],
    "load hinge[load > 1.6] (overload)": lambda c: relu(c["load"] - 1.6),
    "load x inflammation (injury under inflammation)": lambda c: c["load"] * c["inflam"],
    "load x SOX9": lambda c: c["load"] * c["sox9"],
    "load hinge[load < 0.4] (immobilisation)": lambda c: relu(0.4 - c["load"]),
    "senescence x IL-1β (SASP)": lambda c: c["senescence"] * c["il1b"],
    "senescence x SOX9": lambda c: c["senescence"] * c["sox9"],
    "senescence hinge[senescence > 0.5]": lambda c: relu(c["senescence"] - 0.5),
    "age factor": lambda c: c["age_f"],
    "age x inflammation": lambda c: (c["age"] - 18.0) / 62.0 * c["inflam"],
    "log age factor": lambda c: np.log(c["age_f"]),
    "square[inflammation] (NF-κB curvature)": lambda c: c["inflam"] ** 2,
    "inflammation x inflammation-opposed anabolism": lambda c: c["inflam"] / (0.5 + c["anab_sig"]),
    "MMP-13 x ADAMTS (dual matrix attack)": lambda c: c["mmp13"] * c["adamts"],
    "log(1 + IL-1β)": lambda c: np.log1p(c["il1b"]),
    "log(1 + TNF-α)": lambda c: np.log1p(c["tnfa"]),
    "load window squared": lambda c: c["mech"] ** 2,
    "TIMP-3 hinge[TIMP < 0.6]": lambda c: relu(0.6 - c["timp3"]),
}

TERMS_ORDER = list(TERMS.keys())


def TERMS_FN(X):
    c = _core(X)
    return {k: fn(c) for k, fn in TERMS.items()}
