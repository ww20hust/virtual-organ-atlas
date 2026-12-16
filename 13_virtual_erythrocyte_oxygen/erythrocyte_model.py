"""Virtual erythrocyte: haemoglobin–oxygen binding and systemic oxygen delivery.

A steady-state gas-transport model.  The oxyhaemoglobin dissociation curve is a
Hill function whose P50 is shifted by protons (Bohr effect), CO2, temperature
and 2,3-BPG.  Carbon monoxide lowers effective haemoglobin; arterial O2 content
times cardiac output gives systemic oxygen delivery.
"""
from __future__ import annotations

import numpy as np
from core.modelkit import hill, sigmoid, relu

SLUG = "erythrocyte_oxygen"
TITLE = "Virtual Erythrocyte Oxygen Transport"
SLUG_ZH = "虚拟红细胞氧运输"
TARGET_LABEL = "log tissue oxygen consumption (VO₂)"
RAW_LABEL = "tissue O₂ consumption (mL O₂ / min)"

DIM = ["po2", "ph", "pco2", "temp", "bpg", "co", "hb", "mchc", "cardiac_output", "altitude", "2_3_dpg_synthase", "no"]
LABEL = {
    "po2": "arterial pO₂ (mmHg)", "ph": "blood pH", "pco2": "pCO₂ (mmHg)", "temp": "temperature (°C)",
    "bpg": "2,3-BPG sensitivity", "co": "carboxyhaemoglobin (CO exposure)", "hb": "haemoglobin (g/L)",
    "mchc": "corpuscular Hb concentration (MCHC)", "cardiac_output": "cardiac output (L/min)",
    "altitude": "altitude (1 = sea level)", "2_3_dpg_synthase": "2,3-BPG mutase activity",
    "no": "nitric oxide (vascular tone)",
}
SHORT = {
    "po2": "pO2", "ph": "pH", "pco2": "pCO2", "temp": "temp", "bpg": "BPG_sens", "co": "CO",
    "hb": "Hb", "mchc": "MCHC", "cardiac_output": "CO_out", "altitude": "altitude",
    "2_3_dpg_synthase": "BPG_mutase", "no": "NO",
}
# prior direction on tissue oxygen consumption
SIGN = {"po2": +0.45, "ph": -0.12, "pco2": +0.08, "temp": +0.05, "bpg": -0.15, "co": -0.40,
        "hb": +0.45, "mchc": +0.12, "cardiac_output": +0.40, "altitude": -0.15,
        "2_3_dpg_synthase": -0.12, "no": +0.08}
SAMPLE = {
    "po2": (25.0, 130.0, "lin"), "ph": (7.12, 7.52, "lin"), "pco2": (24.0, 62.0, "lin"),
    "temp": (33.0, 41.0, "lin"), "bpg": (0.2, 2.6, "lin"), "co": (0.0, 0.32, "lin"),
    "hb": (55.0, 180.0, "lin"), "mchc": (0.27, 0.38, "lin"), "cardiac_output": (2.0, 8.5, "lin"),
    "altitude": (0.6, 1.0, "lin"), "2_3_dpg_synthase": (0.3, 2.3, "lin"), "no": (0.2, 2.2, "lin"),
}
PAIR_DIMS = ["po2", "ph", "pco2", "temp", "bpg", "co", "hb", "cardiac_output", "altitude", "2_3_dpg_synthase"]
N_SCENARIOS = 2400
PROFILE = ("po2", "bpg", [0.4, 1.2, 2.2])


def _core(X):
    c = {d: X[:, i] for i, d in enumerate(DIM)}
    PO2, PH, PCO2, TEMP, BPG, CO, HB, MCHC, Q, ALT, MUT, NO = [c[d] for d in DIM]
    # 2,3-BPG level: mutase activity up-regulated by altitude (chronic hypoxia) and by pH
    bpg_lvl = MUT * (1.0 + 0.55 / ALT) * (1.0 + 0.25 * (PH - 7.4)) * (0.6 + 0.4 * hill(PCO2, 38.0, 2.0))
    # P50 shifts: Bohr (H+), CO2, temperature, 2,3-BPG (right shift -> lower affinity)
    bohr = -0.48 * (PH - 7.4) * 10.1                         # mmHg per pH unit (~ -4.85)
    co2_shift = 0.032 * (PCO2 - 40.0)
    temp_shift = 0.9 * (TEMP - 37.0)
    bpg_shift = 5.2 * BPG * (bpg_lvl - 1.0) + 1.5 * (bpg_lvl - 1.0)
    p50 = np.clip(26.8 + bohr + co2_shift + temp_shift + bpg_shift, 10.0, 60.0)
    # CO left-shifts the curve and occupies haem sites
    p50_co = p50 * (1.0 - 0.28 * CO)
    n_h = 2.7
    sat = PO2 ** n_h / (p50_co ** n_h + PO2 ** n_h + 1e-9)
    hb_eff = HB * (1.0 - 1.45 * CO) / (1.0 + 0.004 * (MCHC - 0.33) * 100.0 * 0.35)   # MCHC modulates cooperativity/saturation
    content = 1.34 * hb_eff * sat / 100.0 + 0.003 * PO2                     # mL O2 / dL
    # cardiac output modulation: NO vasodilates, altitude raises sympathetic tone
    q_eff = Q * (1.0 + 0.10 * hill(NO, 0.8, 1.5)) * (1.0 + 0.25 * (1.0 - ALT))
    do2 = (1.34 * hb_eff * sat / 100.0 + 0.003 * PO2) * q_eff * 10.0 * (1.0 + 0.18 * hill(bpg_lvl * BPG, 1.6, 3.0))   # mL O2 / min
    # tissue oxygen consumption is supply-dependent: saturating Michaelis-Menten uptake of
    # delivered O2, with an extraction limit (diffusion/ mitochondrial ceiling) that bites at low delivery
    vo2_max = 250.0 * (1.0 + 0.25 * hill(NO, 0.8, 1.5)) * (1.0 + 0.3 * (1.0 - ALT))
    supply = do2                                            # mL O2 / min
    vo2 = vo2_max * supply / (520.0 + supply) * sigmoid((supply - 240.0) / 55.0)
    o2er = np.clip(vo2 / (supply + 1e-6), 0.0, 0.95)           # oxygen extraction ratio
    return dict(c, bpg_lvl=bpg_lvl, p50=p50, p50_co=p50_co, sat=sat, hb_eff=hb_eff, content=content, q_eff=q_eff, do2=do2, vo2=vo2, o2er=o2er, vo2_max=vo2_max, supply=supply)


def simulate(X):
    c = _core(X)
    return {"target": np.log(c["vo2"]), "raw": c["vo2"],
            "extra": {"do2": c["do2"], "sat": c["sat"], "p50": c["p50"], "o2er": c["o2er"]}}


def raw_from_target(p):
    return np.exp(p)


TERMS = {
    "consumption ceiling hinge[supply > 500]": lambda c: relu(c["supply"] - 500.0) / 100.0,
    "log VO2_max (metabolic demand)": lambda c: np.log(c["vo2_max"]),
    "square[sigmoid gate]": lambda c: sigmoid((c["supply"] - 240.0) / 55.0) ** 2,
    "logit saturation (logit sat)": lambda c: np.log((c["sat"] + 1e-3) / (1.0 - c["sat"] + 1e-3)),
    "saturation hinge[sat > 0.9]": lambda c: relu(c["sat"] - 0.9),
    "P50 (mmHg)": lambda c: c["p50"],
    "log P50": lambda c: np.log(c["p50"]),
    "Bohr shift (-0.48 (pH - 7.4))": lambda c: -0.48 * (c["ph"] - 7.4),
    "CO2 Haldane shift (pCO2 - 40)": lambda c: 0.032 * (c["pco2"] - 40.0),
    "temperature shift (temp - 37)": lambda c: 0.9 * (c["temp"] - 37.0),
    "2,3-BPG level (mutase x altitude x pH x CO2)": lambda c: c["bpg_lvl"],
    "log 2,3-BPG level": lambda c: np.log(c["bpg_lvl"] + 0.05),
    "2,3-BPG shift of P50": lambda c: 5.2 * c["bpg"] * (c["bpg_lvl"] - 1.0) + 1.5 * (c["bpg_lvl"] - 1.0),
    "pH hinge[pH < 7.3] (acidosis)": lambda c: relu(7.3 - c["ph"]),
    "pH hinge[pH > 7.45] (alkalosis)": lambda c: relu(c["ph"] - 7.45),
    "log haemoglobin (log Hb)": lambda c: np.log(np.maximum(c["hb"], 5.0)),
    "carboxyhaemoglobin capacity loss (1 - 1.45 CO)": lambda c: 1.0 - 1.45 * c["co"],
    "effective haemoglobin (Hb x (1 - 1.45 CO))": lambda c: c["hb_eff"],
    "log effective haemoglobin": lambda c: np.log(np.maximum(c["hb_eff"], 5.0)),
    "log cardiac output": lambda c: np.log(c["q_eff"]),
    "NO vasodilation Hill": lambda c: hill(c["no"], 0.8, 1.5),
    "altitude sympathetic drive (1 - altitude)": lambda c: 1.0 - c["altitude"],
    "altitude x mutase (hypoxic BPG induction)": lambda c: (1.0 - c["altitude"]) * c["2_3_dpg_synthase"],
    "altitude x BPG sensitivity": lambda c: (1.0 - c["altitude"]) * c["bpg"],
    "log(PO2) (log partial pressure)": lambda c: np.log(c["po2"]),
    "PO2 x P50 (driving pressure / affinity)": lambda c: c["po2"] / c["p50"],
    "log(PO2 / P50)": lambda c: np.log(c["po2"] / c["p50"]),
    "square[log(PO2 / P50)] (Hill slope)": lambda c: np.log(c["po2"] / c["p50"]) ** 2,
    "CO x PO2 (CO poisoning at given pO2)": lambda c: c["co"] * c["po2"] / 100.0,
    "CO x HB (functional anaemia)": lambda c: c["co"] * c["hb"] / 100.0,
    "pH x 2,3-BPG (Bohr + BPG)": lambda c: (c["ph"] - 7.4) * c["bpg_lvl"],
    "temp x pH": lambda c: (c["temp"] - 37.0) * (c["ph"] - 7.4),
    "MCHC x saturation": lambda c: c["mchc"] * c["sat"],
    "BPG sensitivity x BPG level": lambda c: c["bpg"] * c["bpg_lvl"],
    "BPG mutase x altitude": lambda c: c["2_3_dpg_synthase"] / c["altitude"],
    "inverse altitude (1 / altitude)": lambda c: 1.0 / c["altitude"],
    "log(1 / altitude)": lambda c: -np.log(c["altitude"]),
    "log saturation deficit": lambda c: np.log(1.0 - c["sat"] + 0.01),
}

TERMS_ORDER = list(TERMS.keys())


def TERMS_FN(X):
    c = _core(X)
    return {k: fn(c) for k, fn in TERMS.items()}
