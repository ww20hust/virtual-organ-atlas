"""Virtual platelet plug: adhesion, amplification and fibrin occlusion time.

A steady-state model of primary and secondary haemostasis in flowing blood.
Shear-dependent von Willebrand factor and collagen adhesion recruit platelets;
ADP (P2Y12) and thromboxane A2 (COX-1) amplify activation; thrombin burst
converts fibrinogen to a fibrin mesh; prostacyclin, nitric oxide, tPA and
antiplatelet drugs oppose it.  Readout: time to occlusive plug (s).
"""
from __future__ import annotations

import numpy as np
from core.modelkit import hill, sigmoid, relu

SLUG = "platelet_hemostasis"
TITLE = "Virtual Platelet Plug"
SLUG_ZH = "虚拟血小板止血栓"
TARGET_LABEL = "log time to occlusive plug"
RAW_LABEL = "occlusion time (s)"

DIM = ["shear", "vwf", "collagen", "adp", "txa2", "thrombin", "fibrinogen", "p2y12_inhib",
       "aspirin", "pgi2", "tpa", "calcium"]
LABEL = {
    "shear": "wall shear rate (s⁻¹)", "vwf": "von Willebrand factor", "collagen": "collagen exposure",
    "adp": "ADP release", "txa2": "thromboxane A2", "thrombin": "thrombin generation",
    "fibrinogen": "fibrinogen (g/L)", "p2y12_inhib": "P2Y12 inhibitor (clopidogrel class)",
    "aspirin": "aspirin (COX-1 blockade)", "pgi2": "prostacyclin / NO (endothelial brake)",
    "tpa": "tPA fibrinolysis", "calcium": "ionised calcium",
}
SHORT = {
    "shear": "shear", "vwf": "vWF", "collagen": "collagen", "adp": "ADP", "txa2": "TXA2",
    "thrombin": "thrombin", "fibrinogen": "fibrinogen", "p2y12_inhib": "P2Y12i", "aspirin": "ASA",
    "pgi2": "PGI2", "tpa": "tPA", "calcium": "Ca",
}
# prior direction on occlusion time (higher = slower clotting / bleeding risk)
SIGN = {"shear": -0.15, "vwf": -0.28, "collagen": -0.25, "adp": -0.30, "txa2": -0.28,
        "thrombin": -0.40, "fibrinogen": -0.25, "p2y12_inhib": +0.35, "aspirin": +0.25,
        "pgi2": +0.35, "tpa": +0.35, "calcium": -0.15}
SAMPLE = {
    "shear": (200.0, 5000.0, "log"), "vwf": (0.2, 2.2, "lin"), "collagen": (0.2, 2.2, "lin"),
    "adp": (0.2, 2.2, "lin"), "txa2": (0.2, 2.2, "lin"), "thrombin": (0.05, 2.0, "lin"),
    "fibrinogen": (1.0, 6.5, "lin"), "p2y12_inhib": (0.0, 1.0, "lin"), "aspirin": (0.0, 1.0, "lin"),
    "pgi2": (0.2, 2.2, "lin"), "tpa": (0.1, 2.0, "lin"), "calcium": (0.5, 1.5, "lin"),
}
PAIR_DIMS = ["shear", "vwf", "collagen", "adp", "txa2", "fibrinogen", "p2y12_inhib", "aspirin", "pgi2", "tpa"]
N_SCENARIOS = 2400
PROFILE = ("adp", "p2y12_inhib", [0.0, 0.5, 1.0])


def _core(X):
    c = {d: X[:, i] for i, d in enumerate(DIM)}
    SH, VWF, COL, ADP, TXA2, THR, FIB, P2Y, ASA, PGI2, TPA, CA = [c[d] for d in DIM]
    # adhesion: vWF becomes catch-bond active at high shear; collagen exposed at injury
    vwf_adh = hill(SH, 900.0, 2.0) * hill(VWF, 0.55, 1.6)
    col_adh = hill(COL, 0.6, 1.6) * (0.45 + 0.55 * hill(SH, 600.0, 1.0))
    adh = vwf_adh * 0.75 + col_adh * 0.65
    # amplification: ADP (P2Y12) and TXA2 (COX-1) positive feedback
    adp_sig = ADP * (1.0 - 0.85 * P2Y)
    txa_sig = TXA2 * (1.0 - 0.85 * ASA)
    ampl = hill(0.55 * adp_sig + 0.55 * txa_sig, 0.75, 2.2)
    # thrombin burst on the activated platelet surface (tenase/prothrombinase), needs Ca and fibrinogen
    thr_surf = THR + 0.65 * ampl * (0.35 + 0.65 * hill(FIB, 2.0, 1.5)) * (0.4 + 0.6 * CA)
    thrombin = hill(thr_surf * (0.5 + 0.5 * ampl), 0.55, 2.4) * (1.0 + 0.35 * col_adh)
    # fibrin mesh, degraded by tPA
    fib_net = thrombin / (0.35 + thrombin) * (FIB / 4.0) ** 0.7 * (1.0 - 0.55 * hill(TPA, 0.55, 1.6))
    # prostacyclin / NO brake (also raises cAMP, dampening activation)
    brake = 1.0 / (1.0 + 0.9 * hill(PGI2, 0.6, 1.5))
    plug_rate = adh * ampl * fib_net * brake
    occl = 18.0 + 150.0 / (plug_rate + 0.02)
    return dict(c, vwf_adh=vwf_adh, col_adh=col_adh, adh=adh, adp_sig=adp_sig, txa_sig=txa_sig,
                ampl=ampl, thr_surf=thr_surf, thrombin=thrombin, fib_net=fib_net, brake=brake,
                plug_rate=plug_rate, occl=occl)


def simulate(X):
    c = _core(X)
    return {"target": np.log(c["occl"]), "raw": c["occl"], "extra": {"ampl": c["ampl"], "thrombin": c["thrombin"]}}


def raw_from_target(p):
    return np.exp(p)


TERMS = {
    "adhesion flux (vWF + collagen)": lambda c: c["adh"],
    "vWF catch-bond adhesion (Hill shear x vWF)": lambda c: c["vwf_adh"],
    "collagen adhesion": lambda c: c["col_adh"],
    "log adhesion (log adh)": lambda c: np.log(c["adh"] + 0.02),
    "activation amplification (ADP + TXA2 Hill)": lambda c: c["ampl"],
    "log amplification (log ampl)": lambda c: np.log(c["ampl"] + 0.02),
    "ADP signal x P2Y12 blockade": lambda c: c["adp_sig"],
    "TXA2 signal x aspirin": lambda c: c["txa_sig"],
    "thrombin burst (surface prothrombinase Hill)": lambda c: c["thrombin"],
    "log thrombin (log thrombin)": lambda c: np.log(c["thrombin"] + 0.02),
    "fibrin mesh fraction": lambda c: c["fib_net"],
    "log fibrin mesh (log fib_net)": lambda c: np.log(c["fib_net"] + 0.02),
    "fibrinolysis brake (1 + tPA Hill)": lambda c: 1.0 + 2.0 * hill(c["tpa"], 0.55, 1.6),
    "prostacyclin brake (1 / (1 + 0.9 PGI2))": lambda c: c["brake"],
    "log prostacyclin brake": lambda c: -np.log(1.0 + 0.9 * hill(c["pgi2"], 0.6, 1.5)),
    "ADP x P2Y12 inhibitor": lambda c: c["adp"] * c["p2y12_inhib"],
    "TXA2 x aspirin": lambda c: c["txa2"] * c["aspirin"],
    "P2Y12 inhibitor hinge[P2Y12i > 0.5]": lambda c: relu(c["p2y12_inhib"] - 0.5),
    "aspirin hinge[ASA > 0.5]": lambda c: relu(c["aspirin"] - 0.5),
    "shear threshold hinge[shear > 1500]": lambda c: relu(np.log(c["shear"]) - np.log(1500.0)),
    "log shear (log shear)": lambda c: np.log(c["shear"]),
    "vWF x shear (catch bond)": lambda c: c["vwf"] * np.log(c["shear"] / 200.0),
    "collagen x shear": lambda c: c["collagen"] * np.log(c["shear"] / 200.0),
    "fibrinogen Hill drive": lambda c: hill(c["fibrinogen"], 2.0, 1.5),
    "fibrinogen x thrombin (substrate x enzyme)": lambda c: c["fibrinogen"] * c["thrombin"],
    "thrombin x calcium": lambda c: c["thrombin"] * c["calcium"],
    "ADP x TXA2 (dual amplification)": lambda c: c["adp"] * c["txa2"],
    "ADP x TXA2 x (1 - P2Y12i) x (1 - ASA)": lambda c: c["adp"] * c["txa2"] * (1.0 - c["p2y12_inhib"]) * (1.0 - c["aspirin"]),
    "prostacyclin x ADP (cAMP antagonism)": lambda c: c["pgi2"] * c["adp"],
    "tPA x fibrin": lambda c: c["tpa"] * c["fibrinogen"],
    "thrombin x tPA (clot vs lysis)": lambda c: c["thrombin"] * c["tpa"],
    "adhesion x amplification": lambda c: c["adh"] * c["ampl"],
    "amplification x fibrin": lambda c: c["ampl"] * c["fib_net"],
    "adhesion x fibrin x amplification (plug drive)": lambda c: c["adh"] * c["ampl"] * c["fib_net"],
    "square[amplification] (threshold amplification)": lambda c: c["ampl"] ** 2,
    "square[plug rate] (saturation)": lambda c: c["plug_rate"] ** 2,
    "antiplatelet burden (P2Y12i + ASA + PGI2)": lambda c: c["p2y12_inhib"] + c["aspirin"] + hill(c["pgi2"], 0.6, 1.5),
    "fibrinogen / (thrombin + 0.35) ratio": lambda c: c["fibrinogen"] / (c["thrombin"] + 0.35),
    "calcium x amplification": lambda c: c["calcium"] * c["ampl"],
    "log shear x vWF_adh": lambda c: np.log(c["shear"] / 200.0) * c["vwf_adh"],
}

TERMS_ORDER = list(TERMS.keys())


def TERMS_FN(X):
    c = _core(X)
    return {k: fn(c) for k, fn in TERMS.items()}
