"""Virtual enteric neuron: the peristaltic reflex circuit.

A steady-state model of one myenteric reflex arc in the colon.  Stretch
activates intrinsic primary afferent neurons (IPANs); interneurons drive
ascending excitatory motor neurons (ACh via M3, substance P via NK1R) and
descending inhibitory motor neurons (NO via nNOS, VIP via VPAC).  Interstitial
cells of Cajal (ICC) set slow-wave pacing; myenteric glia sustain neurons;
opioid agonists (µ-receptor) presynaptically brake ACh release.
Phenotype: log propulsive force (ascending contraction minus descending tone).
"""
from __future__ import annotations

import numpy as np
from core.modelkit import hill, sigmoid, relu

SLUG = "enteric_neuron"
TITLE = "Virtual Enteric Neuron Circuit"
SLUG_ZH = "虚拟肠神经元回路"
TARGET_LABEL = "log propulsive colonic force"
RAW_LABEL = "propulsive force (relative units)"

DIM = ["stretch", "ipans", "ach_release", "m3_sens", "substance_p", "nk1r",
       "nno_s", "vip", "icc_pace", "glia", "opioid", "inflam"]
LABEL = {
    "stretch": "luminal stretch (distension)", "ipans": "IPAN mechanosensitivity",
    "ach_release": "excitatory ACh release", "m3_sens": "smooth-muscle M3 sensitivity",
    "substance_p": "substance P (tachykinin) tone", "nk1r": "NK1 receptor",
    "nno_s": "nNOS (nitrergic) activity", "vip": "VIP (inhibitory) tone",
    "icc_pace": "ICC slow-wave pacing", "glia": "myenteric glia support",
    "opioid": "opioid (µ-receptor) exposure", "inflam": "post-infectious inflammation",
}
SHORT = {
    "stretch": "stretch", "ipans": "IPAN", "ach_release": "ACh", "m3_sens": "M3",
    "substance_p": "SubP", "nk1r": "NK1R", "nno_s": "nNOS", "vip": "VIP", "icc_pace": "ICC",
    "glia": "glia", "opioid": "opioid", "inflam": "inflam",
}
# prior direction on propulsive force
SIGN = {"stretch": +0.32, "ipans": +0.22, "ach_release": +0.38, "m3_sens": +0.30,
        "substance_p": +0.22, "nk1r": +0.20, "nno_s": -0.32, "vip": -0.28, "icc_pace": +0.28,
        "glia": +0.15, "opioid": -0.32, "inflam": -0.18}
SAMPLE = {
    "stretch": (0.1, 2.5, "lin"), "ipans": (0.3, 1.8, "lin"), "ach_release": (0.2, 1.9, "lin"),
    "m3_sens": (0.3, 1.8, "lin"), "substance_p": (0.2, 2.0, "lin"), "nk1r": (0.3, 1.8, "lin"),
    "nno_s": (0.25, 1.8, "lin"), "vip": (0.25, 1.8, "lin"), "icc_pace": (0.3, 1.8, "lin"),
    "glia": (0.25, 1.8, "lin"), "opioid": (0.0, 2.4, "lin"), "inflam": (0.0, 2.4, "lin"),
}
PAIR_DIMS = ["stretch", "ipans", "ach_release", "m3_sens", "substance_p", "nno_s", "vip", "icc_pace", "opioid", "inflam"]
N_SCENARIOS = 2400
PROFILE = ("stretch", "opioid", [0.0, 0.8, 2.0])


def _core(X):
    c = {d: X[:, i] for i, d in enumerate(DIM)}
    ST, IPAN, ACH, M3, SUBP, NK1, NNOS, VIP, ICC, GLIA, OPI, INF = [c[d] for d in DIM]
    # IPAN activation by stretch; opioid and inflammation blunt synaptic transmission
    afferent = hill(ST * IPAN * (0.55 + 0.45 * hill(GLIA, 0.6, 1.6)), 0.85, 2.0)
    syn_brake = 1.0 / (1.0 + 0.85 * hill(OPI, 0.6, 1.7)) / (1.0 + 0.35 * hill(INF, 0.8, 1.6))
    # ascending excitatory drive: ACh + substance P, both gated by afferent activity (Hill switch)
    inter = hill(afferent * 1.4 * (0.45 + 0.55 * syn_brake), 0.55, 2.0)
    ach_eff = ACH * inter * syn_brake
    sp_eff = SUBP * inter * (0.5 + 0.5 * syn_brake)
    excit = hill(ach_eff * (0.55 + 0.85 * M3) + 0.55 * sp_eff * hill(NK1, 0.6, 1.6), 0.60, 2.2)
    # descending inhibition: NO (nNOS) and VIP, coupled to the same afferent burst (descending pathway)
    desc = hill(afferent * 1.2, 0.6, 2.0)
    inhib = 0.55 * hill(NNOS * desc, 0.55, 1.8) + 0.45 * hill(VIP * desc, 0.6, 1.8)
    # smooth-muscle excitability needs ICC slow-wave pacing; inflammation and nitrergic excess reduce it
    pace = 0.35 + 0.75 * hill(ICC, 0.55, 1.8)
    drive = excit * pace / (1.0 + 1.5 * inhib) / (1.0 + 0.30 * hill(INF, 0.9, 1.7))
    force = 2.4 * hill(drive * 1.6, 0.42, 2.4) * (0.65 + 0.35 * hill(ST, 0.6, 1.5))
    return dict(c, afferent=afferent, syn_brake=syn_brake, inter=inter, ach_eff=ach_eff,
                sp_eff=sp_eff, excit=excit, desc=desc, inhib=inhib, pace=pace, drive=drive, force=force)


def simulate(X):
    c = _core(X)
    return {"target": np.log(c["force"] + 0.03), "raw": c["force"],
            "extra": {"excit": c["excit"], "inhib": c["inhib"], "force": c["force"]}}


def raw_from_target(p):
    return np.exp(p)


TERMS = {
    "ascending excitatory drive (ACh x M3 + substance P)": lambda c: c["excit"],
    "logit excitatory drive": lambda c: np.log((c["excit"] + 1e-3) / (1.0 - c["excit"] + 1e-3)),
    "descending inhibitory tone (NO + VIP)": lambda c: c["inhib"],
    "log inhibitory tone": lambda c: np.log(c["inhib"] + 0.02),
    "IPAN afferent activation (stretch x mechanosensitivity)": lambda c: c["afferent"],
    "log afferent activation": lambda c: np.log(c["afferent"] + 0.02),
    "interneuron relay switch": lambda c: c["inter"],
    "synaptic brake (opioid x inflammation)": lambda c: c["syn_brake"],
    "log synaptic brake": lambda c: np.log(c["syn_brake"]),
    "effective ACh drive (release x relay x brake)": lambda c: c["ach_eff"],
    "effective substance P drive": lambda c: c["sp_eff"],
    "ICC slow-wave pacing (0.35 + 0.75 Hill ICC)": lambda c: c["pace"],
    "net propulsive drive (excitation / (1 + inhibition))": lambda c: c["drive"],
    "stretch x IPAN": lambda c: c["stretch"] * c["ipans"],
    "stretch x ACh": lambda c: c["stretch"] * c["ach_release"],
    "stretch x opioid": lambda c: c["stretch"] * c["opioid"],
    "stretch x ICC": lambda c: c["stretch"] * c["icc_pace"],
    "ACh x M3": lambda c: c["ach_release"] * c["m3_sens"],
    "ACh x opioid (presynaptic brake)": lambda c: c["ach_release"] * c["opioid"],
    "substance P x NK1R": lambda c: c["substance_p"] * c["nk1r"],
    "ACh x substance P (dual excitatory)": lambda c: c["ach_release"] * c["substance_p"],
    "nNOS x VIP (nitrergic inhibition)": lambda c: c["nno_s"] * c["vip"],
    "nNOS x ACh (excitation-inhibition balance)": lambda c: c["nno_s"] * c["ach_release"],
    "VIP x M3": lambda c: c["vip"] * c["m3_sens"],
    "opioid x M3": lambda c: c["opioid"] * c["m3_sens"],
    "opioid x nNOS": lambda c: c["opioid"] * c["nno_s"],
    "ICC x M3 (pacing x receptor excitability)": lambda c: c["icc_pace"] * c["m3_sens"],
    "ICC x ACh": lambda c: c["icc_pace"] * c["ach_release"],
    "glia x IPAN (enteric glia support)": lambda c : c["glia"] * c["ipans"],
    "inflammation x nNOS (post-infectious dysmotility)": lambda c: c["inflam"] * c["nno_s"],
    "inflammation x ACh": lambda c: c["inflam"] * c["ach_release"],
    "inflammation x ICC": lambda c: c["inflam"] * c["icc_pace"],
    "inflammation x opioid": lambda c: c["inflam"] * c["opioid"],
    "opioid hinge[opioid > 1.2]": lambda c: relu(c["opioid"] - 1.2),
    "stretch hinge[stretch > 1.4]": lambda c: relu(c["stretch"] - 1.4),
    "stretch hinge[stretch < 0.5]": lambda c: relu(0.5 - c["stretch"]),
    "nNOS hinge[nNOS > 1.2]": lambda c: relu(c["nno_s"] - 1.2),
    "excitation / inhibition ratio": lambda c: c["excit"] / (0.25 + c["inhib"]),
    "log excitation / inhibition ratio": lambda c: np.log((c["excit"] + 0.05) / (0.25 + c["inhib"])),
    "square[afferent] (IPAN threshold curvature)": lambda c: c["afferent"] ** 2,
    "square[opioid brake]": lambda c: c["opioid"] ** 2,
    "M3 x NK1R": lambda c: c["m3_sens"] * c["nk1r"],
    "pace x net drive": lambda c: c["pace"] * c["drive"],
    "log(1 + opioid)": lambda c: np.log1p(c["opioid"]),
    "log(1 + inflammation)": lambda c: np.log1p(c["inflam"]),
    "glia x ICC": lambda c: c["glia"] * c["icc_pace"],
    "VIP x substance P": lambda c: c["vip"] * c["substance_p"],
    "nNOS x stretch": lambda c: c["nno_s"] * np.log1p(c["stretch"]),
}

TERMS_ORDER = list(TERMS.keys())


def TERMS_FN(X):
    c = _core(X)
    return {k: fn(c) for k, fn in TERMS.items()}
