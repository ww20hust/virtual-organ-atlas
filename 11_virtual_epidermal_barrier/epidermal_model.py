"""Virtual epidermal barrier: stratum-corneum pH, proteases and lipid lamellae.

A steady-state model of the epidermal permeability barrier.  Filaggrin is
processed into natural moisturising factor (NMF, optimal at acidic pH);
kallikrein proteases degrade corneodesmosomes (more active at neutral pH and
under type-2 inflammation); ceramides form the lipid lamellae.  Transepidermal
water loss (TEWL) is the readout of barrier integrity.
"""
from __future__ import annotations

import numpy as np
from core.modelkit import hill, sigmoid, relu

SLUG = "epidermal_barrier"
TITLE = "Virtual Epidermal Barrier"
SLUG_ZH = "虚拟表皮屏障"
TARGET_LABEL = "log transepidermal water loss"
RAW_LABEL = "TEWL (g / m² / h)"

DIM = ["sc_ph", "calcium", "ceramide", "filaggrin", "il4", "humidity", "protease", "urea",
       "glycerol", "tsw", "turnover", "age"]
LABEL = {
    "sc_ph": "stratum corneum pH", "calcium": "epidermal calcium gradient", "ceramide": "ceramide synthesis",
    "filaggrin": "filaggrin expression", "il4": "type-2 inflammation (IL-4 / IL-13)",
    "humidity": "ambient humidity", "protease": "kallikrein protease activity", "urea": "urea (NMF osmolyte)",
    "glycerol": "glycerol (humectant)", "tsw": "tape-stripping damage", "turnover": "corneocyte turnover",
    "age": "age (years)",
}
SHORT = {
    "sc_ph": "SC_pH", "calcium": "Ca_grad", "ceramide": "ceramide", "filaggrin": "filaggrin", "il4": "IL4",
    "humidity": "RH", "protease": "KLK", "urea": "urea", "glycerol": "glycerol", "tsw": "tape_strip",
    "turnover": "turnover", "age": "age",
}
# prior direction on TEWL (higher = leakier barrier)
SIGN = {"sc_ph": +0.30, "calcium": -0.18, "ceramide": -0.35, "filaggrin": -0.35, "il4": +0.30,
        "humidity": -0.12, "protease": +0.30, "urea": -0.15, "glycerol": -0.15, "tsw": +0.28,
        "turnover": -0.10, "age": +0.20}
SAMPLE = {
    "sc_ph": (4.2, 6.6, "lin"), "calcium": (0.3, 2.0, "lin"), "ceramide": (0.2, 2.2, "lin"),
    "filaggrin": (0.2, 2.2, "lin"), "il4": (0.0, 2.5, "lin"), "humidity": (0.2, 1.0, "lin"),
    "protease": (0.3, 2.2, "lin"), "urea": (0.2, 2.0, "lin"), "glycerol": (0.2, 2.0, "lin"),
    "tsw": (0.0, 1.0, "lin"), "turnover": (0.5, 1.6, "lin"), "age": (18.0, 85.0, "lin"),
}
PAIR_DIMS = ["sc_ph", "calcium", "ceramide", "filaggrin", "il4", "humidity", "protease", "tsw", "age", "glycerol"]
N_SCENARIOS = 2400
PROFILE = ("sc_ph", "filaggrin", [0.4, 1.0, 1.8])


def _core(X):
    c = {d: X[:, i] for i, d in enumerate(DIM)}
    PH, CA, CER, FLG, IL4, RH, KLK, UREA, GLY, TSW, TO, AGE = [c[d] for d in DIM]
    # filaggrin processing to NMF: optimal at acidic pH, suppressed by IL-4/IL-13
    ph_opt = np.exp(-((PH - 4.9) / 0.85) ** 2)
    nmf = FLG / (1.0 + 0.9 * IL4) * ph_opt * (1.0 - 0.3 * TSW)
    # kallikrein protease activity: optimal at neutral pH, induced by IL-4 and tape stripping
    klk_act = KLK * (0.35 + 0.65 * sigmoid((PH - 5.0) / 0.35)) * (1.0 + 0.55 * IL4) * (1.0 + 0.5 * TSW)
    # lipid lamellae: ceramide, calcium-dependent lamellar body secretion, suppressed by IL-4
    lipid = CER * hill(CA, 0.7, 1.6) * (1.0 - 0.35 * IL4) * (1.0 + 0.15 * TO)
    # stratum-corneum hydration: NMF + humectants, dried by low ambient humidity
    hydr = (0.6 * nmf + 0.35 * UREA + 0.45 * GLY) * (1.25 - 0.45 * RH) * (1.0 - 0.2 * (AGE - 18.0) / 67.0)
    ageing = 1.0 + 0.009 * (AGE - 18.0)
    # seal strength (lipid lamellae x hydration x calcium-dependent secretion)
    seal = (lipid + 0.12) ** 1.15 * (hydr + 0.10) ** 0.70 * (0.22 + 1.35 * hill(CA, 0.6, 1.5)) ** 0.6
    # corneodesmosome breakdown is a cooperative switch: protease load versus seal capacity
    load = klk_act * (1.0 + 0.25 * (PH - 4.5)) * (1.0 + 0.25 * TSW) * ageing
    ratio = load / (0.30 + 0.95 * seal)
    cd_loss = ratio ** 3.2 / (1.0 + ratio ** 3.2)                      # fraction of corneodesmosomes cleaved
    leak = (0.22 + 1.15 * load) * (0.30 + 2.3 * cd_loss) / (0.35 + 0.65 * seal)
    tewl = 3.5 + 10.0 * leak
    return dict(c, nmf=nmf, klk_act=klk_act, lipid=lipid, hydr=hydr, ageing=ageing, seal=seal,
                load=load, ratio=ratio, cd_loss=cd_loss, leak=leak, barrier=seal, tewl=tewl)


def simulate(X):
    c = _core(X)
    return {"target": np.log(c["tewl"]), "raw": c["tewl"], "extra": {"klk": c["klk_act"], "tewl": c["tewl"]}}


def raw_from_target(p):
    return np.exp(p)


TERMS = {
    "log NMF (log NMF)": lambda c: np.log(c["nmf"] + 0.03),
    "log lipid lamellae (log lipid)": lambda c: np.log(c["lipid"] + 0.05),
    "log stratum-corneum hydration (log hydr)": lambda c: np.log(c["hydr"] + 0.05),
    "log seal strength (log seal)": lambda c: np.log(c["seal"] + 0.05),
    "pH optimum curve exp(-((pH - 4.9)/0.85)^2)": lambda c: np.exp(-((c["sc_ph"] - 4.9) / 0.85) ** 2),
    "pH sigmoid protease switch": lambda c: sigmoid((c["sc_ph"] - 5.0) / 0.35),
    "alkaline pH hinge[pH > 5.5]": lambda c: relu(c["sc_ph"] - 5.5),
    "acidic pH hinge[pH < 4.8]": lambda c: relu(4.8 - c["sc_ph"]),
    "filaggrin x pH optimum (NMF yield)": lambda c: c["filaggrin"] * np.exp(-((c["sc_ph"] - 4.9) / 0.85) ** 2),
    "filaggrin x IL-4 (type-2 barrier failure)": lambda c: c["filaggrin"] * c["il4"],
    "ceramide x calcium (lamellar body secretion)": lambda c: c["ceramide"] * hill(c["calcium"], 0.7, 1.6),
    "ceramide x IL-4": lambda c: c["ceramide"] * c["il4"],
    "calcium Hill drive": lambda c: hill(c["calcium"], 0.7, 1.6),
    "protease x alkaline pH": lambda c: c["protease"] * sigmoid((c["sc_ph"] - 5.0) / 0.35),
    "protease x IL-4 (type-2 protease induction)": lambda c: c["protease"] * c["il4"],
    "protease x tape stripping": lambda c: c["protease"] * c["tsw"],
    "IL-4 hinge[IL4 > 1.2]": lambda c: relu(c["il4"] - 1.2),
    "humectant load (0.6 NMF + 0.35 urea + 0.45 glycerol)": lambda c: 0.6 * c["nmf"] + 0.35 * c["urea"] + 0.45 * c["glycerol"],
    "NMF x low humidity (dehydration stress)": lambda c: c["nmf"] * (1.0 - c["humidity"]),
    "low humidity hinge[RH < 0.4]": lambda c: relu(0.4 - c["humidity"]),
    "glycerol x urea (osmolyte synergy)": lambda c: c["glycerol"] * c["urea"],
    "urea x NMF": lambda c: c["urea"] * c["nmf"],
    "glycerol x NMF": lambda c: c["glycerol"] * c["nmf"],
    "protease x ceramide (breakdown vs lipid repair)": lambda c: c["protease"] * c["ceramide"],
    "tape stripping x turnover (repair)": lambda c: c["tsw"] * c["turnover"],
    "ageing factor": lambda c: c["ageing"],
    "age x low humidity (dry aged skin)": lambda c: (c["age"] - 18.0) / 67.0 * (1.0 - c["humidity"]),
    "protease / (lipid + 0.15) ratio": lambda c: c["protease"] / (c["lipid"] + 0.15),
    "ceramide / (protease + 0.3) ratio": lambda c: c["ceramide"] / (c["protease"] + 0.3),
    "load / seal ratio (protease against sealing)": lambda c: c["load"] / (c["seal"] + 0.05),
    "protease load (log KLK_act x pH x TSW x ageing)": lambda c: c["load"],
    "pH switch x seal (protease-buffer balance)": lambda c: c["load"] * c["seal"],
    "square[ratio] (switch curvature)": lambda c: c["ratio"] ** 2,
    "Kallikrein activity (pH x IL-4 x TSW)": lambda c: c["klk_act"],
    "filaggrin x humidity": lambda c: c["filaggrin"] * c["humidity"],
    "seal x calcium Hill": lambda c: c["seal"] * hill(c["calcium"], 0.6, 1.5),
    "load x pH sigmoid": lambda c: c["load"] * sigmoid((c["sc_ph"] - 5.0) / 0.35),
}

TERMS_ORDER = list(TERMS.keys())


def TERMS_FN(X):
    c = _core(X)
    return {k: fn(c) for k, fn in TERMS.items()}
