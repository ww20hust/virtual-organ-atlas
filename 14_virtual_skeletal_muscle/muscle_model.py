"""Virtual skeletal muscle fibre: excitation-contraction coupling and force.

A steady-state model of peak tetanic force in one motor unit.  Fibre cross-
section and fibre-type composition set the ceiling; the Ca2+ transient and
troponin C sensitivity set fractional activation; inorganic phosphate, acidosis,
extracellular K+, reactive oxygen and ATP supply limit cross-bridge force; ROS
further drives the fatigue cascade.  Phenotype: log peak tetanic force.
"""
from __future__ import annotations

import numpy as np
from core.modelkit import hill, sigmoid, relu

SLUG = "skeletal_muscle"
TITLE = "Virtual Skeletal Muscle Fibre"
SLUG_ZH = "虚拟骨骼肌纤维"
TARGET_LABEL = "log peak tetanic force"
RAW_LABEL = "peak tetanic force (relative units)"

DIM = ["area", "type1", "ca_release", "ca_sens", "atp", "ph", "pi", "lactate",
       "perfusion", "k_ext", "ros", "temperature"]
LABEL = {
    "area": "fibre cross-sectional area", "type1": "type-1 (slow-oxidative) fibre fraction",
    "ca_release": "SR Ca²⁺ release amplitude", "ca_sens": "troponin C Ca²⁺ sensitivity",
    "atp": "ATP / glycogen supply", "ph": "intracellular pH", "pi": "inorganic phosphate (mM)",
    "lactate": "lactate accumulation (mM)", "perfusion": "muscle perfusion / O₂ delivery",
    "k_ext": "extracellular K⁺ (mM)", "ros": "oxidative stress (ROS)", "temperature": "muscle temperature (°C)",
}
SHORT = {
    "area": "area", "type1": "type1", "ca_release": "Ca_rel", "ca_sens": "Ca_sens", "atp": "ATP",
    "ph": "pH", "pi": "Pi", "lactate": "lactate", "perfusion": "perfusion", "k_ext": "K_ext",
    "ros": "ROS", "temperature": "temp",
}
# prior direction on peak force
SIGN = {"area": +0.45, "type1": -0.12, "ca_release": +0.35, "ca_sens": +0.30, "atp": +0.30,
        "ph": +0.25, "pi": -0.30, "lactate": -0.12, "perfusion": +0.22, "k_ext": -0.25,
        "ros": -0.25, "temperature": +0.08}
SAMPLE = {
    "area": (0.45, 1.6, "lin"), "type1": (0.05, 0.95, "lin"), "ca_release": (0.4, 1.6, "lin"),
    "ca_sens": (0.5, 1.6, "lin"), "atp": (0.15, 1.5, "lin"), "ph": (6.55, 7.15, "lin"),
    "pi": (2.0, 38.0, "lin"), "lactate": (1.0, 22.0, "lin"), "perfusion": (0.25, 1.6, "lin"),
    "k_ext": (4.0, 11.0, "lin"), "ros": (0.1, 2.2, "lin"), "temperature": (33.0, 41.0, "lin"),
}
PAIR_DIMS = ["area", "type1", "ca_release", "ca_sens", "atp", "ph", "pi", "perfusion", "k_ext", "ros"]
N_SCENARIOS = 2400
PROFILE = ("ph", "pi", [4.0, 14.0, 30.0])


def _core(X):
    c = {d: X[:, i] for i, d in enumerate(DIM)}
    AREA, T1, CAR, CAS, ATP, PH, PI, LAC, PERF, KX, ROS, TEMP = [c[d] for d in DIM]
    # specific tension differs by fibre type; type 1 has lower peak power but higher fatigue resistance
    spec_cap = 1.0 - 0.30 * T1
    # Ca transient amplitude and troponin C sensitivity; acidosis and Pi reduce Ca sensitivity;
    # temperature increases release kinetics (Q10)
    q10 = 1.08 ** (TEMP - 37.0)
    ca_amp = CAR * q10 * (1.0 - 0.45 * relu(7.0 - PH)) * (0.55 + 0.45 * PERF / (0.4 + PERF))
    sens_eff = CAS * (10.0 ** (0.30 * (PH - 7.0))) / (1.0 + 0.035 * PI) * (1.0 - 0.12 * ROS)
    ca_act = hill(ca_amp, 1.0 / sens_eff, 2.6)                     # cooperative Ca-troponin activation
    # cross-bridge force: Pi and H+ compete with force-generating states; energy supply limits ATPase cycling
    pi_brake = 1.0 / (1.0 + PI / 22.0 + 0.35 * LAC / 15.0)
    atp_gate = 0.18 + 0.82 * hill(ATP, 0.35, 1.8)
    # excitability: elevated extracellular K+ depolarises and inactivates Na channels
    excit = 1.0 / (1.0 + np.exp((KX - 8.6) / 0.9))
    # oxidative stress: reduces force directly through myofibrillar oxidation
    ros_brake = 1.0 / (1.0 + 0.55 * hill(ROS, 0.8, 1.8))
    # blood flow: oxygen supply interacts with type-1 oxidative share under fatigue
    o2_brake = 0.72 + 0.28 * hill(PERF, 0.5, 1.4) * (0.75 + 0.25 * T1 + 0.15)
    force = AREA * spec_cap * ca_act * pi_brake * atp_gate * excit * ros_brake * o2_brake
    return dict(c, spec_cap=spec_cap, q10=q10, ca_amp=ca_amp, sens_eff=sens_eff, ca_act=ca_act,
                pi_brake=pi_brake, atp_gate=atp_gate, excit=excit, ros_brake=ros_brake,
                o2_brake=o2_brake, force=force)


def simulate(X):
    c = _core(X)
    return {"target": np.log(c["force"] + 0.05), "raw": c["force"],
            "extra": {"ca_act": c["ca_act"], "force": c["force"]}}


def raw_from_target(p):
    return np.exp(p)


TERMS = {
    "log Ca-troponin activation (log ca_act)": lambda c: np.log(c["ca_act"] + 0.03),
    "logit Ca activation": lambda c: np.log((c["ca_act"] + 1e-3) / (1.0 - c["ca_act"] + 1e-3)),
    "Ca-troponin activation Hill": lambda c: c["ca_act"],
    "log Ca transient amplitude (Ca_rel x Q10 x pH)": lambda c: np.log(c["ca_amp"] + 0.02),
    "effective Ca sensitivity (log)": lambda c: np.log(c["sens_eff"] + 1e-3),
    "square[log Ca activation] (Hill curvature)": lambda c: np.log(c["ca_act"] + 0.03) ** 2,
    "Pi force brake (1 / (1 + Pi / 22))": lambda c: c["pi_brake"],
    "log Pi brake": lambda c: np.log(c["pi_brake"]),
    "phosphate hinge[Pi > 15]": lambda c: relu(c["pi"] - 15.0) / 10.0,
    "Pi x square[1 - ca_act] (Pi effect amplified at submaximal Ca)": lambda c: c["pi"] / 10.0 * (1.0 - c["ca_act"]),
    "ATP supply gate (Hill ATP)": lambda c: c["atp_gate"],
    "log ATP supply gate": lambda c: np.log(c["atp_gate"]),
    "ATP hinge[ATP < 0.5] (energy failure)": lambda c: relu(0.5 - c["atp"]),
    "pH sigmoid excitability": lambda c: c["excit"],
    "log K+ excitability (Na inactivation)": lambda c: np.log(c["excit"]),
    "K_ext hinge[K_ext > 8]": lambda c: relu(c["k_ext"] - 8.0),
    "square[K_ext - 8] (depolarisation block)": lambda c: relu(c["k_ext"] - 8.0) ** 2,
    "ROS brake (1 / (1 + 0.55 Hill ROS))": lambda c: c["ros_brake"],
    "log ROS brake": lambda c: np.log(c["ros_brake"]),
    "oxygen delivery brake (perfusion Hill)": lambda c: c["o2_brake"],
    "log perfusion Hill": lambda c: np.log(hill(c["perfusion"], 0.5, 1.4) + 0.02),
    "perfusion hinge[perf < 0.5] (ischaemia)": lambda c: relu(0.5 - c["perfusion"]),
    "acidosis sigmoid (10^(0.30 (pH - 7.0)))": lambda c: 10.0 ** (0.30 * (c["ph"] - 7.0)),
    "pH hinge[pH < 6.85]": lambda c: relu(6.85 - c["ph"]),
    "lactate / Pi co-load (metabolic fatigue)": lambda c: (c["lactate"] / 15.0) * (c["pi"] / 22.0),
    "type-1 oxidative protection (type1 x perfusion)": lambda c: c["type1"] * hill(c["perfusion"], 0.5, 1.4),
    "type-1 x ROS (antioxidant capacity)": lambda c: c["type1"] * c["ros_brake"],
    "ROS x Pi (oxidative + phosphate myofibrillar load)": lambda c: c["ros"] * c["pi"] / 20.0,
    "log area x log ca_act": lambda c: np.log(c["area"]) * np.log(c["ca_act"] + 0.03),
    "Ca_sens x pH (troponin protonation)": lambda c: c["ca_sens"] * (c["ph"] - 7.0),
    "Ca_sens x Pi": lambda c: -c["ca_sens"] * c["pi"] / 20.0,
    "temperature Q10 factor": lambda c: c["q10"],
    "ATP x perfusion (oxidative ATP supply)": lambda c: c["atp"] * hill(c["perfusion"], 0.5, 1.4),
    "ATP x ROS gate": lambda c: c["atp_gate"] * c["ros_brake"],
    "excitability x ca_release (E-C coupling)": lambda c: c["excit"] * c["ca_release"] / (1.0 + 0.35 * c["k_ext"]),
    "K_ext x ca_act": lambda c: c["k_ext"] / 10.0 * c["ca_act"],
    "type1 x ATP (oxidative fatigue resistance)": lambda c: c["type1"] * c["atp_gate"],
    "spec_cap x area": lambda c: c["area"] * c["spec_cap"],
    "log(1 + Pi / 22)": lambda c: np.log1p(c["pi"] / 22.0),
    "log(1 + lactate / 15)": lambda c: np.log1p(c["lactate"] / 15.0),
    "lactate hinge[lactate > 12]": lambda c: relu(c["lactate"] - 12.0) / 10.0,
    "log pH": lambda c: np.log(c["ph"]),
    "square[pH - 7.0] x 100": lambda c: 100.0 * (c["ph"] - 7.0) ** 2,
    "log(1 + ROS)": lambda c: np.log1p(c["ros"]),
    "log(1 + K_ext - 4)": lambda c: np.log1p(c["k_ext"] - 4.0),
    "calcium release hinge[Ca_rel > 1.0]": lambda c: relu(c["ca_release"] - 1.0),
}

TERMS_ORDER = list(TERMS.keys())


def TERMS_FN(X):
    c = _core(X)
    return {k: fn(c) for k, fn in TERMS.items()}
