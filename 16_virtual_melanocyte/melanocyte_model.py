"""Virtual melanocyte: melanin synthesis in the epidermal melanin unit.

A steady-state model of melanogenesis.  UV radiation and α-MSH/MC1R signalling
induce MITF, which drives tyrosinase (TYR), TRP-1 and DCT; tyrosinase activity
is pH-sensitive, copper-dependent and inhibited by glutathione/ROS balance.
Melanin is transferred to keratinocytes; phenotype: log melanin output.
"""
from __future__ import annotations

import numpy as np
from core.modelkit import hill, sigmoid, relu

SLUG = "melanocyte"
TITLE = "Virtual Melanocyte"
SLUG_ZH = "虚拟黑素细胞"
TARGET_LABEL = "log melanin output"
RAW_LABEL = "melanin output (relative units)"

DIM = ["uv", "msh", "mc1r", "mitf", "tyrosinase", "ph", "copper", "gsh",
       "ros", "dct", "age", "vitd"]
LABEL = {
    "uv": "UV radiation dose", "msh": "α-MSH (melanocortin tone)", "mc1r": "MC1R signalling",
    "mitf": "MITF expression", "tyrosinase": "tyrosinase (TYR) level", "ph": "melanosomal pH",
    "copper": "copper availability (tyrosinase cofactor)", "gsh": "glutathione (redox buffer)",
    "ros": "oxidative stress (ROS)", "dct": "DCT / TRP-2 activity", "age": "age (years)",
    "vitd": "vitamin D synthesis",
}
SHORT = {
    "uv": "UV", "msh": "MSH", "mc1r": "MC1R", "mitf": "MITF", "tyrosinase": "TYR", "ph": "pH",
    "copper": "Cu", "gsh": "GSH", "ros": "ROS", "dct": "DCT", "age": "age", "vitd": "VitD",
}
# prior direction on melanin output
SIGN = {"uv": +0.40, "msh": +0.30, "mc1r": +0.25, "mitf": +0.40, "tyrosinase": +0.45,
        "ph": +0.15, "copper": +0.22, "gsh": -0.18, "ros": -0.15, "dct": +0.15,
        "age": -0.20, "vitd": -0.05}
SAMPLE = {
    "uv": (0.0, 2.5, "lin"), "msh": (0.1, 2.5, "lin"), "mc1r": (0.3, 2.0, "lin"),
    "mitf": (0.2, 2.2, "lin"), "tyrosinase": (0.2, 2.2, "lin"), "ph": (4.6, 6.6, "lin"),
    "copper": (0.2, 2.0, "lin"), "gsh": (0.2, 2.2, "lin"), "ros": (0.1, 2.5, "lin"),
    "dct": (0.2, 2.0, "lin"), "age": (18.0, 85.0, "lin"), "vitd": (0.2, 2.0, "lin"),
}
PAIR_DIMS = ["uv", "msh", "mc1r", "mitf", "tyrosinase", "ph", "copper", "gsh", "ros", "age"]
N_SCENARIOS = 2400
PROFILE = ("ph", "tyrosinase", [0.4, 1.1, 2.0])


def _core(X):
    c = {d: X[:, i] for i, d in enumerate(DIM)}
    UV, MSH, MC1R, MITF, TYR, PH, CU, GSH, ROS, DCT, AGE, VD = [c[d] for d in DIM]
    # cAMP-CREB axis: UV (through p53 -> POMC) and α-MSH/MC1R converge on MITF
    creb = hill(0.45 * UV + 0.65 * MSH * hill(MC1R, 0.7, 1.6), 0.9, 2.0)
    mitf_eff = MITF * (0.45 + 0.75 * creb) * (1.0 - 0.012 * (AGE - 18.0)) * (1.0 - 0.15 * hill(ROS, 1.2, 2.0))
    # tyrosinase: MITF-driven, copper cofactor, optimal at melanosomal pH ~5.4, inhibited by GSH
    ph_opt = np.exp(-((PH - 5.4) / 0.75) ** 2)
    cu_gate = hill(CU, 0.45, 1.8)
    tyr_act = hill(mitf_eff, 0.75, 2.0) * TYR * ph_opt * cu_gate / (1.0 + 0.75 * hill(GSH, 0.8, 1.6) + 0.35 * hill(ROS, 1.0, 2.0))
    # DCT / cysteinyldopa branching: eumelanin vs pheomelanin; redox favours eumelanin
    eum = 1.0 + 0.45 * hill(DCT, 0.7, 1.5)
    # GSH competes for dopaquinone -> pheomelanin: lower pigment yield (nonlinear)
    redox_yield = 1.0 / (1.0 + 0.55 * hill(GSH, 0.9, 2.0) * (1.0 - 0.4 * hill(UV, 1.0, 2.0)))
    melanin = 1.9 * hill(tyr_act, 0.55, 2.2) * eum * redox_yield * (0.55 + 0.45 * hill(0.6 * UV + 0.8 * MSH, 0.8, 1.5) ** 0.5)
    return dict(c, creb=creb, mitf_eff=mitf_eff, ph_opt=ph_opt, cu_gate=cu_gate, tyr_act=tyr_act,
                eum=eum, redox_yield=redox_yield, melanin=melanin)


def simulate(X):
    c = _core(X)
    return {"target": np.log(c["melanin"] + 0.05), "raw": c["melanin"],
            "extra": {"tyr_act": c["tyr_act"], "mitf": c["mitf_eff"]}}


def raw_from_target(p):
    return np.exp(p)


TERMS = {
    "log tyrosinase activity (log tyr_act)": lambda c: np.log(c["tyr_act"] + 0.02),
    "logit tyrosinase activation": lambda c: np.log((hill(c["tyr_act"], 0.55, 2.2) + 1e-3) / (1.0 - hill(c["tyr_act"], 0.55, 2.2) + 1e-3)),
    "effective MITF (x CREB x age x ROS)": lambda c: c["mitf_eff"],
    "log effective MITF": lambda c: np.log(c["mitf_eff"] + 0.02),
    "CREB drive (UV + α-MSH x MC1R Hill)": lambda c: c["creb"],
    "log CREB drive": lambda c: np.log(c["creb"] + 0.02),
    "pH optimum curve exp(-((pH - 5.4)/0.75)^2)": lambda c: c["ph_opt"],
    "melanosomal pH hinge[pH > 6.0]": lambda c: relu(c["ph"] - 6.0),
    "copper gate Hill": lambda c: c["cu_gate"],
    "ph optimum x copper gate": lambda c: c["ph_opt"] * c["cu_gate"],
    "glutathione brake (1 / (1 + 0.75 Hill GSH))": lambda c: 1.0 / (1.0 + 0.75 * hill(c["gsh"], 0.8, 1.6)),
    "GSH x ROS (redox load)": lambda c: hill(c["gsh"], 0.8, 1.6) + 0.5 * hill(c["ros"], 1.0, 2.0),
    "DCT eumelanin branch (1 + 0.45 Hill DCT)": lambda c: c["eum"],
    "redox yield (1 / (1 + 0.55 Hill GSH x (1 - 0.4 UV)))": lambda c: c["redox_yield"],
    "UV x MSH (dual melanogenic drive)": lambda c: c["uv"] * c["msh"],
    "UV x MC1R": lambda c: c["uv"] * c["mc1r"],
    "MSH x MC1R": lambda c: c["msh"] * c["mc1r"],
    "MSH x MC1R x (1 - GSH) (signalling vs redox)": lambda c: c["msh"] * c["mc1r"] / (0.5 + c["gsh"]),
    "UV hinge[UV > 1.2]": lambda c: relu(c["uv"] - 1.2),
    "UV x ROS (photo-oxidative stress)": lambda c: c["uv"] * c["ros"],
    "UV x age (photoageing)": lambda c: c["uv"] * (c["age"] - 18.0) / 67.0,
    "ROS x age (senescent melanocyte decline)": lambda c: c["ros"] * (c["age"] - 18.0) / 67.0,
    "age hinge[age > 50]": lambda c: relu(c["age"] - 50.0) / 10.0,
    "MITF x tyrosinase": lambda c: c["mitf"] * c["tyrosinase"],
    "MITF x CREB": lambda c: c["mitf"] * c["creb"],
    "tyrosinase x copper": lambda c: c["tyrosinase"] * c["copper"],
    "tyrosinase x pH optimum": lambda c: c["tyrosinase"] * c["ph_opt"],
    "tyrosinase x GSH": lambda c: c["tyrosinase"] * c["gsh"],
    "MITF x ph optimum": lambda c: c["mitf"] * c["ph_opt"],
    "GSH hinge[GSH > 1.0]": lambda c: relu(c["gsh"] - 1.0),
    "ROS hinge[ROS > 1.4]": lambda c: relu(c["ros"] - 1.4),
    "DCT x tyrosinase": lambda c: c["dct"] * c["tyrosinase"],
    "DCT x GSH (pheomelanin shunt)": lambda c: c["dct"] / (0.5 + c["gsh"]),
    "square[tyr_act] (Hill saturation)": lambda c: c["tyr_act"] ** 2,
    "log(1 + CREB) x tyrosinase": lambda c: np.log1p(c["creb"]) * c["tyrosinase"],
    "MC1R x MITF": lambda c: c["mc1r"] * c["mitf"],
    "MSH x tyrosinase": lambda c: c["msh"] * c["tyrosinase"],
    "copper x MITF": lambda c: c["copper"] * c["mitf"],
    "GSH x copper (chelation)": lambda c: c["gsh"] * c["copper"],
    "pH x GSH": lambda c: (c["ph"] - 5.4) * c["gsh"],
    "UV x tyrosinase": lambda c: c["uv"] * c["tyrosinase"],
    "log(age / 18) (chronological decline)": lambda c: np.log(c["age"] / 18.0),
    "1 / (1 + ROS)": lambda c: 1.0 / (1.0 + c["ros"]),
    "vitamin D x UV (photoprotective feedback)": lambda c: c["vitd"] * hill(c["uv"], 1.0, 2.0),
    "MSH hinge[MSH > 1.3]": lambda c: relu(c["msh"] - 1.3),
}

TERMS_ORDER = list(TERMS.keys())


def TERMS_FN(X):
    c = _core(X)
    return {k: fn(c) for k, fn in TERMS.items()}
