"""Virtual thyroid follicular cell: iodide uptake, organification and hormone output.

A steady-state model of thyroid hormone synthesis.  TSH through TSHR raises
NIS-mediated iodide uptake and DUOX-derived H2O2; TPO organifies iodide onto
thyroglobulin (Tg).  Excess iodide triggers the Wolff–Chaikoff autoregulatory
block; selenium-dependent deiodinases convert T4 to active T3; TRAbs stimulate
TSHR or block it, and TPO antibodies lower organification.
Phenotype: log(T4 + T3) hormone output.
"""
from __future__ import annotations

import numpy as np
from core.modelkit import hill, sigmoid, relu

SLUG = "thyroid_follicle"
TITLE = "Virtual Thyroid Follicular Cell"
SLUG_ZH = "虚拟甲状腺滤泡细胞"
TARGET_LABEL = "log thyroid hormone output"
RAW_LABEL = "T4 + T3 output (relative units)"

DIM = ["tsh", "tshr_sens", "nis", "iodine", "tpo", "tg", "duox", "deiodinase",
       "selenium", "tsi_antibody", "tpo_antibody", "goitrogen"]
LABEL = {
    "tsh": "TSH", "tshr_sens": "TSHR sensitivity", "nis": "sodium-iodide symporter (NIS)",
    "iodine": "plasma iodide supply", "tpo": "thyroid peroxidase (TPO)", "tg": "thyroglobulin (Tg)",
    "duox": "DUOX H₂O₂ supply", "deiodinase": "deiodinase activity", "selenium": "selenium status",
    "tsi_antibody": "TSH-receptor stimulating antibody (TSI)", "tpo_antibody": "TPO antibody",
    "goitrogen": "goitrogen (perchlorate / thiocyanate)",
}
SHORT = {
    "tsh": "TSH", "tshr_sens": "TSHR", "nis": "NIS", "iodine": "iodide", "tpo": "TPO", "tg": "Tg",
    "duox": "DUOX", "deiodinase": "DIO", "selenium": "Se", "tsi_antibody": "TSI",
    "tpo_antibody": "TPO_Ab", "goitrogen": "goitrogen",
}
# prior direction on hormone output
SIGN = {"tsh": +0.35, "tshr_sens": +0.25, "nis": +0.28, "iodine": +0.30, "tpo": +0.35,
        "tg": +0.25, "duox": +0.25, "deiodinase": +0.10, "selenium": +0.15, "tsi_antibody": +0.18,
        "tpo_antibody": -0.25, "goitrogen": -0.28}
SAMPLE = {
    "tsh": (0.1, 2.5, "lin"), "tshr_sens": (0.3, 1.8, "lin"), "nis": (0.3, 1.8, "lin"),
    "iodine": (0.15, 2.6, "lin"), "tpo": (0.3, 1.8, "lin"), "tg": (0.3, 1.8, "lin"),
    "duox": (0.3, 1.8, "lin"), "deiodinase": (0.3, 1.8, "lin"), "selenium": (0.2, 1.6, "lin"),
    "tsi_antibody": (0.0, 2.0, "lin"), "tpo_antibody": (0.0, 3.0, "lin"), "goitrogen": (0.0, 1.0, "lin"),
}
PAIR_DIMS = ["tsh", "tshr_sens", "nis", "iodine", "tpo", "tg", "duox", "selenium", "tsi_antibody", "tpo_antibody"]
N_SCENARIOS = 2400
PROFILE = ("iodine", "tpo", [0.5, 1.0, 1.8])


def _core(X):
    c = {d: X[:, i] for i, d in enumerate(DIM)}
    TSH, TSHR, NIS, IOD, TPO, TG, DUOX, DIO, SE, TSI, TPOAB, GOIT = [c[d] for d in DIM]
    # TSH-receptor stimulation: TSH x sensitivity plus stimulating autoantibody
    tsh_sig = hill(TSH * TSHR + 1.15 * TSI * TSHR, 0.85, 1.8)
    # NIS-mediated iodide uptake: TSH-driven, competitively blocked by goitrogen (perchlorate)
    nis_act = NIS * (0.30 + 0.85 * tsh_sig) / (1.0 + 1.8 * GOIT)
    uptake = nis_act * hill(IOD, 0.45, 1.4)
    # Wolff-Chaikoff: high intrathyroidal iodide transiently and then persistently blocks organification
    wc = hill(IOD / (0.55 + 0.45 * nis_act * 0.5), 1.75, 3.0)
    # organification: TPO + DUOX-derived H2O2, needs Tg substrate; TPO-antibody inhibits TPO
    tpo_eff = TPO * (1.0 - 0.65 * hill(TPOAB, 0.8, 1.6)) * (1.0 + 0.15 * SE)
    h2o2 = DUOX * (0.40 + 0.60 * tsh_sig)
    organ = hill(uptake * tpo_eff * h2o2, 0.32, 2.2) * hill(TG, 0.6, 1.8) * (1.0 - 0.85 * wc)
    # T4 secretion and peripheral conversion to T3: deiodinase needs selenium
    dio_eff = DIO * hill(SE, 0.5, 1.5)
    t4 = 1.35 * organ * (0.65 + 0.35 * tsh_sig)
    t3 = 0.45 * t4 * (0.35 + 0.65 * hill(dio_eff, 0.7, 1.8))
    output = t4 + t3
    return dict(c, tsh_sig=tsh_sig, nis_act=nis_act, uptake=uptake, wc=wc, tpo_eff=tpo_eff,
                h2o2=h2o2, organ=organ, dio_eff=dio_eff, t4=t4, t3=t3, output=output)


def simulate(X):
    c = _core(X)
    return {"target": np.log(c["output"] + 0.03), "raw": c["output"],
            "extra": {"organ": c["organ"], "wc": c["wc"], "output": c["output"]}}


def raw_from_target(p):
    return np.exp(p)


TERMS = {
    "log iodide uptake (NIS x iodide Hill)": lambda c: np.log(c["uptake"] + 0.02),
    "TSH-receptor signal (TSH + TSI Hill)": lambda c: c["tsh_sig"],
    "log TSH-receptor signal": lambda c: np.log(c["tsh_sig"] + 0.02),
    "NIS activity (TSH-driven, goitrogen-blocked)": lambda c: c["nis_act"],
    "log NIS activity": lambda c: np.log(c["nis_act"] + 0.02),
    "Wolff-Chaikoff block (Hill n=3 of iodide load)": lambda c: c["wc"],
    "logit Wolff-Chaikoff block": lambda c: np.log((c["wc"] + 1e-3) / (1.0 - c["wc"] + 1e-3)),
    "log(1 - Wolff-Chaikoff block)": lambda c: np.log(1.0 - c["wc"] + 0.02),
    "intrathyroidal iodide load (iodide / (0.55 + 0.225 NIS))": lambda c: c["iodine"] / (0.55 + 0.225 * c["nis_act"]),
    "log intrathyroidal iodide load": lambda c: np.log(c["iodine"] / (0.55 + 0.225 * c["nis_act"]) + 0.03),
    "TPO effective activity (x (1 - TPO antibody))": lambda c: c["tpo_eff"],
    "log TPO effective activity": lambda c: np.log(c["tpo_eff"] + 0.02),
    "DUOX H2O2 supply (TSH-driven)": lambda c: c["h2o2"],
    "log DUOX H2O2": lambda c: np.log(c["h2o2"] + 0.02),
    "TPO x DUOX (organification enzyme pair)": lambda c: c["tpo_eff"] * c["h2o2"],
    "TPO x iodide uptake": lambda c: c["tpo_eff"] * c["uptake"],
    "Tg substrate Hill": lambda c: hill(c["tg"], 0.6, 1.8),
    "deiodinase activity (x selenium Hill)": lambda c: c["dio_eff"],
    "T4 -> T3 conversion fraction": lambda c: 0.35 + 0.65 * hill(c["dio_eff"], 0.7, 1.8),
    "log deiodinase activity": lambda c: np.log(c["dio_eff"] + 0.02),
    "TSH x TSHR sensitivity": lambda c: c["tsh"] * c["tshr_sens"],
    "TSI x TSHR (Graves drive)": lambda c: c["tsi_antibody"] * c["tshr_sens"],
    "TSH x NIS": lambda c: c["tsh"] * c["nis"],
    "TSI x NIS": lambda c: c["tsi_antibody"] * c["nis"],
    "iodine x NIS (uptake saturation)": lambda c: c["iodine"] * c["nis"],
    "iodine x TPO (organification substrate)": lambda c: c["iodine"] * c["tpo"],
    "iodine hinge[iodine > 1.6] (excess iodide)": lambda c: relu(c["iodine"] - 1.6),
    "iodine hinge[iodine < 0.5] (iodine deficiency)": lambda c: relu(0.5 - c["iodine"]),
    "goitrogen x iodine (perchlorate block)": lambda c: c["goitrogen"] * c["iodine"],
    "goitrogen x NIS": lambda c: c["goitrogen"] * c["nis"],
    "TPO antibody x TPO": lambda c: c["tpo_antibody"] * c["tpo"],
    "TPO antibody x DUOX": lambda c: c["tpo_antibody"] * c["duox"],
    "TPO antibody hinge[TPO_Ab > 1.0]": lambda c: relu(c["tpo_antibody"] - 1.0),
    "TPO x DUOX x iodide (organification product)": lambda c: c["tpo"] * c["duox"] * c["iodine"],
    "log TPO x log DUOX": lambda c: np.log(c["tpo"] + 0.1) * np.log(c["duox"] + 0.1),
    "Tg x iodine": lambda c: c["tg"] * c["iodine"],
    "Tg x TSH": lambda c: c["tg"] * c["tsh"],
    "selenium x deiodinase": lambda c: c["selenium"] * c["deiodinase"],
    "selenium x TPO": lambda c: c["selenium"] * c["tpo"],
    "square[log uptake] (Hill curvature)": lambda c: np.log(c["uptake"] + 0.02) ** 2,
    "square[iodine / (0.55 + 0.225 NIS)]": lambda c: (c["iodine"] / (0.55 + 0.225 * c["nis_act"])) ** 2,
    "T4 x deiodinase fraction (T3 yield)": lambda c: c["t4"] * hill(c["dio_eff"], 0.7, 1.8),
    "TSH hinge[TSH > 1.5]": lambda c: relu(c["tsh"] - 1.5),
    "log(1 + TSH)": lambda c: np.log1p(c["tsh"]),
}

TERMS_ORDER = list(TERMS.keys())


def TERMS_FN(X):
    c = _core(X)
    return {k: fn(c) for k, fn in TERMS.items()}
