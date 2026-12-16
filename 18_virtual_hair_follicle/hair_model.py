"""Virtual hair follicle: Wnt/BMP-driven anagen entry and androgen-driven catagen.

A steady-state model of the hair follicle cycle.  Dermal papilla Wnt signalling
opposes BMP tone to open the anagen gate; dihydrotestosterone (DHT) through the
androgen receptor induces TGF-β and DKK1 that shorten anagen and push catagen;
IGF/VEGF and FGF7 support follicular growth; oxidative stress and inflammation
shift the cycle towards telogen.  Phenotype: log anagen-to-telogen growth index.
"""
from __future__ import annotations

import numpy as np
from core.modelkit import hill, sigmoid, relu

SLUG = "hair_follicle"
TITLE = "Virtual Hair Follicle"
SLUG_ZH = "虚拟毛囊"
TARGET_LABEL = "log hair growth index (anagen / telogen)"
RAW_LABEL = "hair growth index"

DIM = ["wnt", "bmp", "dht", "androgen_rec", "tgf_b", "dkk1", "igf1", "vegf",
       "fgf7", "inflam", "ros", "age"]
LABEL = {
    "wnt": "Wnt/β-catenin signalling", "bmp": "BMP tone (dermal papilla)",
    "dht": "dihydrotestosterone (DHT)", "androgen_rec": "androgen receptor level",
    "tgf_b": "TGF-β", "dkk1": "DKK1 (Wnt antagonist)", "igf1": "IGF-1",
    "vegf": "VEGF (perifollicular blood supply)", "fgf7": "FGF7 (keratinocyte growth factor)",
    "inflam": "perifollicular inflammation", "ros": "oxidative stress (ROS)", "age": "age (years)",
}
SHORT = {
    "wnt": "Wnt", "bmp": "BMP", "dht": "DHT", "androgen_rec": "AR", "tgf_b": "TGFb",
    "dkk1": "DKK1", "igf1": "IGF1", "vegf": "VEGF", "fgf7": "FGF7", "inflam": "inflam",
    "ros": "ROS", "age": "age",
}
# prior direction on growth index
SIGN = {"wnt": +0.42, "bmp": -0.35, "dht": -0.30, "androgen_rec": -0.22, "tgf_b": -0.30,
        "dkk1": -0.30, "igf1": +0.30, "vegf": +0.22, "fgf7": +0.28, "inflam": -0.22,
        "ros": -0.18, "age": -0.20}
SAMPLE = {
    "wnt": (0.2, 2.4, "lin"), "bmp": (0.2, 2.4, "lin"), "dht": (0.1, 2.4, "lin"),
    "androgen_rec": (0.3, 2.0, "lin"), "tgf_b": (0.2, 2.2, "lin"), "dkk1": (0.2, 2.2, "lin"),
    "igf1": (0.2, 2.2, "lin"), "vegf": (0.2, 2.2, "lin"), "fgf7": (0.2, 2.2, "lin"),
    "inflam": (0.0, 2.4, "lin"), "ros": (0.1, 2.4, "lin"), "age": (18.0, 75.0, "lin"),
}
PAIR_DIMS = ["wnt", "bmp", "dht", "androgen_rec", "tgf_b", "dkk1", "igf1", "vegf", "inflam", "ros"]
N_SCENARIOS = 2400
PROFILE = ("wnt", "bmp", [0.5, 1.1, 2.0])


def _core(X):
    c = {d: X[:, i] for i, d in enumerate(DIM)}
    WNT, BMP, DHT, AR, TGFB, DKK, IGF, VEGF, FGF7, INF, ROS, AGE = [c[d] for d in DIM]
    age_f = 1.0 + 0.011 * (AGE - 18.0)
    # androgen signalling: DHT x AR induces TGF-β and DKK1 in susceptible dermal papilla
    ar_drive = hill(DHT * AR, 0.75, 2.0)
    tgfb_eff = TGFB * (0.55 + 1.1 * ar_drive) * (1.0 + 0.45 * INF) * (1.0 + 0.25 * ROS)
    dkk_eff = DKK * (0.55 + 1.1 * ar_drive) * (1.0 + 0.30 * INF)
    # BMP tone is restrained by noggin-like Wnt counter-signalling; DKK removes the Wnt brake on BMP
    bmp_eff = BMP * (0.55 + 0.75 * age_f * 0.8) / (0.45 + 0.55 * hill(WNT, 0.9, 1.5))
    # anagen gate: Wnt must exceed effective BMP and DKK; cooperative switch (n = 3)
    wnt_free = WNT / (1.0 + 1.2 * hill(dkk_eff, 0.8, 1.8))
    ratio = wnt_free / (0.55 + bmp_eff + 0.90 * hill(tgfb_eff, 0.7, 1.8))
    anagen = ratio ** 3.0 / (1.0 + ratio ** 3.0)
    # growth within anagen: IGF-1 + FGF7 support proliferation; VEGF supports supply; ROS/inflam blunt
    growth = hill(0.55 * IGF * (1.0 - 0.25 * ROS) + 0.45 * FGF7 * (1.0 - 0.20 * INF) + 0.18 * hill(VEGF, 0.7, 1.5), 0.85, 2.0)
    index = (0.15 + 2.6 * anagen * growth) / age_f
    return dict(c, age_f=age_f, ar_drive=ar_drive, tgfb_eff=tgfb_eff, dkk_eff=dkk_eff, bmp_eff=bmp_eff,
                wnt_free=wnt_free, ratio=ratio, anagen=anagen, growth=growth, index=index)


def simulate(X):
    c = _core(X)
    return {"target": np.log(c["index"] + 0.03), "raw": c["index"],
            "extra": {"anagen": c["anagen"], "growth": c["growth"]}}


def raw_from_target(p):
    return np.exp(p)


TERMS = {
    "logit anagen gate (n=3)": lambda c: np.log((c["anagen"] + 1e-3) / (1.0 - c["anagen"] + 1e-3)),
    "log anagen gate": lambda c: np.log(c["anagen"] + 0.02),
    "log growth factor drive (IGF/FGF7/VEGF Hill)": lambda c: np.log(c["growth"] + 0.02),
    "Wnt : (BMP + TGF-β) ratio": lambda c: c["ratio"],
    "log Wnt / (BMP + TGF-β) ratio": lambda c: np.log(c["ratio"] + 0.03),
    "log free Wnt (DKK1-attenuated)": lambda c: np.log(c["wnt_free"] + 0.03),
    "log effective BMP tone": lambda c: np.log(c["bmp_eff"] + 0.05),
    "log effective DKK1": lambda c: np.log(c["dkk_eff"] + 0.05),
    "log effective TGF-β": lambda c: np.log(c["tgfb_eff"] + 0.05),
    "androgen drive Hill(DHT x AR)": lambda c: c["ar_drive"],
    "log androgen drive": lambda c: np.log(c["ar_drive"] + 0.03),
    "DHT x androgen receptor": lambda c: c["dht"] * c["androgen_rec"],
    "androgen drive x TGF-β (catagen induction)": lambda c: c["ar_drive"] * c["tgf_b"],
    "androgen drive x DKK1": lambda c: c["ar_drive"] * c["dkk1"],
    "Wnt x BMP (anagen gate antagonism)": lambda c: c["wnt"] * c["bmp"],
    "Wnt x DKK1": lambda c: c["wnt"] * c["dkk1"],
    "Wnt x TGF-β": lambda c: c["wnt"] * c["tgf_b"],
    "DKK1 x BMP": lambda c: c["dkk1"] * c["bmp"],
    "TGF-β x BMP (dual catagen signal)": lambda c: c["tgf_b"] * c["bmp"],
    "TGF-β x inflammation": lambda c: c["tgf_b"] * c["inflam"],
    "inflammation x ROS (oxidative follicular stress)": lambda c: c["inflam"] * c["ros"],
    "ROS x androgen drive (oxidative catagen)": lambda c: c["ros"] * c["ar_drive"],
    "IGF-1 x FGF7 (growth synergy)": lambda c: c["igf1"] * c["fgf7"],
    "IGF-1 x ROS": lambda c: c["igf1"] * c["ros"],
    "FGF7 x inflammation": lambda c: c["fgf7"] * c["inflam"],
    "VEGF x FGF7 (perifollicular supply)": lambda c: c["vegf"] * c["fgf7"],
    "VEGF hinge[VEGF < 0.7]": lambda c: relu(0.7 - c["vegf"]),
    "Wnt hinge[Wnt > 1.4]": lambda c: relu(c["wnt"] - 1.4),
    "BMP hinge[BMP > 1.2]": lambda c: relu(c["bmp"] - 1.2),
    "TGF-β hinge[TGF-β > 1.2]": lambda c: relu(c["tgf_b"] - 1.2),
    "square[log ratio] (switch curvature)": lambda c: np.log(c["ratio"] + 0.03) ** 2,
    "age factor": lambda c: c["age_f"],
    "age x DHT (androgenetic progression)": lambda c: (c["age"] - 18.0) / 57.0 * c["dht"],
    "age x BMP": lambda c: (c["age"] - 18.0) / 57.0 * c["bmp"],
    "log age factor": lambda c: np.log(c["age_f"]),
    "log(1 + inflammation)": lambda c: np.log1p(c["inflam"]),
    "log(1 + ROS)": lambda c: np.log1p(c["ros"]),
    "log(0.55 + 1.1 androgen drive)": lambda c: np.log(0.55 + 1.1 * c["ar_drive"]),
    "androgen receptor hinge[AR > 1.2]": lambda c: relu(c["androgen_rec"] - 1.2),
    "DHT hinge[DHT > 1.2]": lambda c: relu(c["dht"] - 1.2),
}

TERMS_ORDER = list(TERMS.keys())


def TERMS_FN(X):
    c = _core(X)
    return {k: fn(c) for k, fn in TERMS.items()}
