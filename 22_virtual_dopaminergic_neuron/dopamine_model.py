"""Virtual dopaminergic neuron: cytosolic dopamine, vesicular storage and α-synuclein.

A steady-state model of dopamine (DA) homeostasis at a substantia-nigra
presynaptic terminal.  Tyrosine hydroxylase (TH, rate-limited by tyrosine and
BH4) makes L-DOPA; aromatic L-amino-acid decarboxylase (AADC) gives DA;
VMAT2 packages DA into vesicles, DAT clears it from the cleft, MAO-B/COMT
break it down.  Cytosolic DA auto-oxidises into ROS/quinones; α-synuclein
aggregates under oxidative stress and impairs VMAT/TH, forming a loop with
proteasomal/mitochondrial dysfunction.  Phenotype: log synaptic dopamine
release (vesicular DA x exocytosis probability).
"""
from __future__ import annotations

import numpy as np
from core.modelkit import hill, sigmoid, relu

SLUG = "dopaminergic_neuron"
TITLE = "Virtual Dopaminergic Neuron"
SLUG_ZH = "虚拟多巴胺能神经元"
TARGET_LABEL = "log synaptic dopamine release"
RAW_LABEL = "synaptic DA release (relative units)"

DIM = ["tyrosine", "bh4", "th", "aadc", "vmat2", "dat", "mao_b", "comt",
       "alpha_syn", "proteasome", "mito_complex", "ros"]
LABEL = {
    "tyrosine": "tyrosine supply", "bh4": "BH4 cofactor", "th": "tyrosine hydroxylase (TH)",
    "aadc": "AADC activity", "vmat2": "VMAT2 vesicular transporter", "dat": "DAT reuptake",
    "mao_b": "MAO-B catabolism", "comt": "COMT catabolism", "alpha_syn": "α-synuclein burden",
    "proteasome": "proteasomal clearance", "mito_complex": "complex-I respiration",
    "ros": "oxidative stress (ROS)",
}
SHORT = {
    "tyrosine": "Tyr", "bh4": "BH4", "th": "TH", "aadc": "AADC", "vmat2": "VMAT2", "dat": "DAT",
    "mao_b": "MAO-B", "comt": "COMT", "alpha_syn": "aSyn", "proteasome": "proteasome",
    "mito_complex": "complex_I", "ros": "ROS",
}
# prior direction on synaptic DA release
SIGN = {"tyrosine": +0.25, "bh4": +0.28, "th": +0.38, "aadc": +0.30, "vmat2": +0.38, "dat": -0.15,
        "mao_b": -0.22, "comt": -0.15, "alpha_syn": -0.28, "proteasome": +0.18,
        "mito_complex": +0.18, "ros": -0.25}
SAMPLE = {
    "tyrosine": (0.2, 2.2, "lin"), "bh4": (0.2, 2.0, "lin"), "th": (0.25, 1.9, "lin"),
    "aadc": (0.25, 1.9, "lin"), "vmat2": (0.25, 1.9, "lin"), "dat": (0.35, 1.8, "lin"),
    "mao_b": (0.3, 2.0, "lin"), "comt": (0.3, 2.0, "lin"), "alpha_syn": (0.05, 2.4, "lin"),
    "proteasome": (0.25, 1.8, "lin"), "mito_complex": (0.25, 1.8, "lin"), "ros": (0.1, 2.4, "lin"),
}
PAIR_DIMS = ["tyrosine", "bh4", "th", "aadc", "vmat2", "dat", "mao_b", "comt", "alpha_syn", "proteasome", "ros"]
N_SCENARIOS = 2400
PROFILE = ("th", "vmat2", [0.5, 1.0, 1.7])


def _core(X):
    c = {d: X[:, i] for i, d in enumerate(DIM)}
    TYR, BH4, TH, AADC, VMAT, DAT, MAO, COMT, ASYN, PROT, MITO, ROS = [c[d] for d in DIM]
    # α-synuclein aggregation: oligomerises under oxidative stress and when proteasomal clearance is low
    asyn_agg = hill(ASYN * (0.45 + 0.9 * hill(ROS, 0.8, 2.0)) / (0.55 + 0.55 * PROT), 0.9, 2.2)
    # TH activity: tyrosine x BH4, inhibited by cytosolic DA end-product and by α-syn (14-3-3 sequestration)
    th_act = TH * hill(TYR, 0.55, 1.4) * hill(BH4, 0.5, 1.4) * (1.0 - 0.45 * asyn_agg) * (1.0 - 0.20 * ROS)
    l_dopa = 1.25 * th_act
    # AADC needs BH4 too (it is a pyridoxal/BH4-coupled enzyme)
    da_synth = AADC * hill(l_dopa, 0.45, 1.5) * (0.55 + 0.45 * hill(BH4, 0.5, 1.2))
    # VMAT2 loading: saturable Hill of cytosolic DA; α-syn oligomers and complex-I failure reduce vesicular loading
    vmat_cap = VMAT * (1.0 - 0.50 * asyn_agg) * (0.55 + 0.45 * hill(MITO, 0.6, 1.6))
    v_mat = hill(da_synth, 0.65, 1.8)
    ves_da = vmat_cap * v_mat * 1.6
    # cytosolic DA = free fraction not yet vesicularised; DAT adds back reuptaken DA (capped)
    cyto = da_synth * (1.0 - 0.72 * v_mat) / (0.45 + 0.55 * v_mat) + 0.18 * hill(DAT, 0.6, 1.5) * ves_da * 0.0
    # catabolism: MAO-B and COMT clear cytosolic DA
    catab = 0.40 + 0.55 * hill(MAO, 0.6, 1.6) + 0.35 * hill(COMT, 0.6, 1.6)
    cyto_free = cyto / catab
    # exocytosis probability: calcium-assisted fusion is reduced by α-syn and ROS; release scales with vesicular DA
    exo = 0.55 + 0.45 * hill(MITO, 0.5, 1.5) * (1.0 - 0.35 * asyn_agg) * (1.0 - 0.25 * hill(ROS, 0.9, 2.0))
    release = ves_da * exo / (0.45 + 0.55 * catab) * sigmoid(1.6 * (1.0 - cyto_free))
    return dict(c, asyn_agg=asyn_agg, th_act=th_act, l_dopa=l_dopa, da_synth=da_synth,
                vmat_cap=vmat_cap, v_mat=v_mat, ves_da=ves_da, cyto=cyto, catab=catab,
                cyto_free=cyto_free, exo=exo, release=release)


def simulate(X):
    c = _core(X)
    return {"target": np.log(c["release"] + 0.03), "raw": c["release"],
            "extra": {"ves_da": c["ves_da"], "asyn_agg": c["asyn_agg"], "release": c["release"]}}


def raw_from_target(p):
    return np.exp(p)


TERMS = {
    "vesicular DA load (VMAT2 capacity x Hill DA)": lambda c: c["ves_da"],
    "log VMAT2 capacity (x (1 - asyn) x mito)": lambda c: np.log(c["vmat_cap"] + 0.03),
    "VMAT2 loading Hill": lambda c: c["v_mat"],
    "TH activity (Tyr x BH4 x (1 - asyn))": lambda c: c["th_act"],
    "log TH activity": lambda c: np.log(c["th_act"] + 0.02),
    "L-DOPA flux": lambda c: c["l_dopa"],
    "α-synuclein aggregate fraction": lambda c: c["asyn_agg"],
    "log α-synuclein aggregates": lambda c: np.log(c["asyn_agg"] + 0.02),
    "logit α-synuclein aggregation": lambda c: np.log((c["asyn_agg"] + 1e-3) / (1.0 - c["asyn_agg"] + 1e-3)),
    "α-syn : proteasome clearance ratio": lambda c: c["alpha_syn"] / (0.55 + 0.55 * c["proteasome"]),
    "log α-syn x ROS load (aggregation drive)": lambda c: np.log(c["alpha_syn"] * (0.45 + 0.9 * hill(c["ros"], 0.8, 2.0)) + 0.02),
    "exocytosis probability factor": lambda c: c["exo"],
    "log exocytosis factor": lambda c: np.log(c["exo"]),
    "catabolic clearance (MAO-B + COMT)": lambda c: c["catab"],
    "log catabolic clearance": lambda c: np.log(c["catab"]),
    "cytosolic free DA (auto-oxidation load)": lambda c: c["cyto_free"],
    "log cytosolic free DA": lambda c: np.log(c["cyto_free"] + 0.02),
    "cytosolic DA auto-oxidation hinge[cyto > 0.6]": lambda c: relu(c["cyto_free"] - 0.6),
    "TH x BH4": lambda c: c["th"] * c["bh4"],
    "TH x tyrosine": lambda c: c["th"] * c["tyrosine"],
    "TH x α-synuclein": lambda c: c["th"] * c["alpha_syn"],
    "TH x ROS": lambda c: c["th"] * c["ros"],
    "AADC x TH (two-step synthesis)": lambda c: c["aadc"] * c["th"],
    "AADC x BH4": lambda c: c["aadc"] * c["bh4"],
    "VMAT2 x α-synuclein (loading defect)": lambda c: c["vmat2"] * c["alpha_syn"],
    "VMAT2 x ROS": lambda c: c["vmat2"] * c["ros"],
    "VMAT2 x mito complex-I": lambda c: c["vmat2"] * c["mito_complex"],
    "VMAT2 x MAO-B (storage vs catabolism)": lambda c: c["vmat2"] * c["mao_b"],
    "VMAT2 x DAT": lambda c: c["vmat2"] * c["dat"],
    "MAO-B x ROS (oxidative deamination)": lambda c: c["mao_b"] * c["ros"],
    "MAO-B x complex-I (mitochondrial stress)": lambda c: c["mao_b"] * c["mito_complex"],
    "α-synuclein x proteasome": lambda c: c["alpha_syn"] * c["proteasome"],
    "α-synuclein x complex-I": lambda c: c["alpha_syn"] * c["mito_complex"],
    "α-synuclein x ROS": lambda c: c["alpha_syn"] * c["ros"],
    "α-synuclein hinge[aSyn > 1.2]": lambda c: relu(c["alpha_syn"] - 1.2),
    "ROS x complex-I (mitochondrial oxidative stress)": lambda c: c["ros"] * c["mito_complex"],
    "ROS hinge[ROS > 1.2]": lambda c: relu(c["ros"] - 1.2),
    "proteasome x ROS": lambda c: c["proteasome"] * c["ros"],
    "BH4 x ROS (cofactor oxidation)": lambda c: c["bh4"] * c["ros"],
    "BH4 hinge[BH4 < 0.6]": lambda c: relu(0.6 - c["bh4"]),
    "mito complex-I Hill": lambda c: hill(c["mito_complex"], 0.6, 1.6),
    "square[cyto_free] (quinone toxicity curvature)": lambda c: c["cyto_free"] ** 2,
    "log(1 + α-synuclein)": lambda c: np.log1p(c["alpha_syn"]),
    "log(1 + ROS)": lambda c: np.log1p(c["ros"]),
    "DAT x MAO-B (reuptake then catabolism)": lambda c: c["dat"] * c["mao_b"],
    "COMT x MAO-B": lambda c: c["comt"] * c["mao_b"],
    "tyrosine x BH4": lambda c: c["tyrosine"] * c["bh4"],
    "vmat_cap x exo": lambda c: c["vmat_cap"] * c["exo"],
    "log(1 + vmat_cap) x exo": lambda c: np.log1p(c["vmat_cap"]) * c["exo"],
}

TERMS_ORDER = list(TERMS.keys())


def TERMS_FN(X):
    c = _core(X)
    return {k: fn(c) for k, fn in TERMS.items()}
