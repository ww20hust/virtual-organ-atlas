"""Virtual white adipocyte: lipolysis–lipogenesis balance and insulin signalling.

A steady-state model of one adipocyte.  Insulin signalling (IR -> Akt ->
PDE3B, restraining cAMP; activating lipogenic SREBP and glucose uptake) opposes
catecholamine-driven cAMP/PKA/HSL lipolysis.  Lipolysis products (FFA) feed
back on JNK/IKK inflammation, which blunts Akt (lipolysis resistance); ATGL
and CGI-58 set basal lipolytic flux and perilipin gates access.  Phenotype:
log(FFA release / lipid storage) balance = log net lipolytic flux.
"""
from __future__ import annotations

import numpy as np
from core.modelkit import hill, sigmoid, relu

SLUG = "white_adipocyte"
TITLE = "Virtual White Adipocyte"
SLUG_ZH = "虚拟白色脂肪细胞"
TARGET_LABEL = "log net lipolytic flux (FFA release / esterification)"
RAW_LABEL = "net FFA release (relative units)"

DIM = ["insulin", "catecholamine", "atgl", "hsl", "perilipin", "glucose", "ffa_external",
       "inflam", "pde3b", "insulin_sens", "lipogenic", "tg_load"]
LABEL = {
    "insulin": "insulin", "catecholamine": "catecholamine (β-adrenergic) drive", "atgl": "ATGL (PNPLA2)",
    "hsl": "HSL (LIPE)", "perilipin": "perilipin-1 coating", "glucose": "glucose uptake",
    "ffa_external": "circulating FFA / fatty-acid flux", "inflam": "adipose inflammation (TNF-α / M1 macrophages)",
    "pde3b": "PDE3B activity", "insulin_sens": "insulin sensitivity (Akt signalling)",
    "lipogenic": "lipogenic drive (SREBP-1c / DNL)", "tg_load": "triglyceride droplet load",
}
SHORT = {
    "insulin": "insulin", "catecholamine": "catechol", "atgl": "ATGL", "hsl": "HSL",
    "perilipin": "perilipin", "glucose": "glucose", "ffa_external": "FFA_ext", "inflam": "inflam",
    "pde3b": "PDE3B", "insulin_sens": "ins_sens", "lipogenic": "lipogenic", "tg_load": "TG_load",
}
# prior direction on net lipolytic flux (FFA release relative to esterification)
SIGN = {"insulin": -0.35, "catecholamine": +0.40, "atgl": +0.30, "hsl": +0.25, "perilipin": -0.25,
        "glucose": -0.15, "ffa_external": -0.10, "inflam": +0.20, "pde3b": +0.15,
        "insulin_sens": -0.20, "lipogenic": -0.25, "tg_load": +0.10}
SAMPLE = {
    "insulin": (0.1, 2.5, "lin"), "catecholamine": (0.1, 2.5, "lin"), "atgl": (0.3, 2.0, "lin"),
    "hsl": (0.3, 2.0, "lin"), "perilipin": (0.4, 1.8, "lin"), "glucose": (0.3, 2.0, "lin"),
    "ffa_external": (0.2, 2.2, "lin"), "inflam": (0.0, 2.5, "lin"), "pde3b": (0.3, 2.0, "lin"),
    "insulin_sens": (0.25, 1.6, "lin"), "lipogenic": (0.3, 2.0, "lin"), "tg_load": (0.3, 2.0, "lin"),
}
PAIR_DIMS = ["insulin", "catecholamine", "atgl", "hsl", "perilipin", "glucose", "inflam", "insulin_sens", "lipogenic", "tg_load"]
N_SCENARIOS = 2400
PROFILE = ("catecholamine", "insulin", [0.2, 0.8, 2.0])


def _core(X):
    c = {d: X[:, i] for i, d in enumerate(DIM)}
    INS, CAT, ATGL, HSLv, PLIN, GLU, FFAE, INF, PDE, IS, LIPO, TG = [c[d] for d in DIM]
    # JNK/IKK inflammation blunts Akt; lipolysis resistance lowers insulin_sens
    jnk = 1.0 + 0.55 * INF + 0.30 * FFAE * hill(INF, 0.6, 2.0)
    akt = INS * IS / jnk
    pde = PDE * (1.0 + 0.6 * hill(akt, 0.8, 2.0))
    # cAMP: catecholamine production versus PDE3B degradation (insulin activates PDE3B)
    camp = CAT / (0.40 + 1.1 * pde + 0.25 * hill(akt, 0.8, 2.0))
    pka = hill(camp, 0.8, 2.2)
    # perilipin gates ATGL access; PKA phosphorylates perilipin and HSL
    access = 1.0 / (1.0 + 0.9 * PLIN * (1.0 - 0.45 * pka))
    hs = ATGL * (0.55 + 0.45 * hill(HSLv, 0.7, 2.0))
    lipolysis = hill(hs * access * (0.30 + 1.4 * pka), 0.85, 2.4) * (0.6 + 0.4 * hill(TG, 0.7, 1.5))
    # esterification: insulin + glucose + lipogenic drive incorporate FFA into TG
    uptake = GLU * (1.0 + 0.5 * hill(akt, 0.9, 2.0))
    ester = 1.35 * hill(0.55 * LIPO + 0.45 * uptake * (1.0 + 0.3 * hill(akt, 0.9, 2.0)), 0.9, 2.0)
    net = lipolysis / (ester + 0.12) * (1.0 + 0.22 * FFAE)
    return dict(c, jnk=jnk, akt=akt, pde=pde, camp=camp, pka=pka, access=access, hs=hs,
                lipolysis=lipolysis, uptake=uptake, ester=ester, net=net)


def simulate(X):
    c = _core(X)
    return {"target": np.log(c["net"] + 0.05), "raw": c["net"],
            "extra": {"lipolysis": c["lipolysis"], "ester": c["ester"], "pka": c["pka"]}}


def raw_from_target(p):
    return np.exp(p)


TERMS = {
    "log esterification (log ester)": lambda c: np.log(c["ester"] + 0.03),
    "PKA activity (cAMP Hill)": lambda c: c["pka"],
    "log PKA activity": lambda c: np.log(c["pka"] + 0.03),
    "cAMP level (catecholamine / PDE3B)": lambda c: c["camp"],
    "log cAMP": lambda c: np.log(c["camp"] + 0.03),
    "cAMP / (0.40 + 1.1 PDE3B) ratio": lambda c: c["catecholamine"] / (0.40 + 1.1 * c["pde"]),
    "Akt signalling (insulin x sensitivity / JNK)": lambda c: c["akt"],
    "log Akt signalling": lambda c: np.log(c["akt"] + 0.02),
    "JNK inflammatory load (1 + 0.55 inflam + ...)": lambda c: c["jnk"],
    "PDE3B activity (basal + Akt-activated)": lambda c: c["pde"],
    "perilipin access (1 / (1 + 0.9 PLIN (1 - 0.45 PKA)))": lambda c: c["access"],
    "ATGL x HSL lipase drive": lambda c: c["hs"],
    "lipase drive x access x PKA": lambda c: c["hs"] * c["access"] * c["pka"],
    "esterification drive (lipogenic + glucose x Akt)": lambda c: c["lipogenic"] + c["uptake"],
    "glucose uptake (x Akt)": lambda c: c["uptake"],
    "insulin x insulin sensitivity": lambda c: c["insulin"] * c["insulin_sens"],
    "inflammation x insulin (lipolysis resistance)": lambda c: c["inflam"] * c["insulin"],
    "inflammation x FFA (lipotoxic JNK)": lambda c: c["inflam"] * hill(c["ffa_external"], 0.6, 2.0),
    "FFA external hinge[FFA > 1.2]": lambda c: relu(c["ffa_external"] - 1.2),
    "catecholamine hinge[catechol > 1.2]": lambda c: relu(c["catecholamine"] - 1.2),
    "insulin hinge[insulin > 1.0] (antilipolytic ceiling)": lambda c: relu(c["insulin"] - 1.0),
    "catecholamine x insulin (antilipolytic counter-regulation)": lambda c: c["catecholamine"] * c["insulin"],
    "catecholamine x perilipin": lambda c: c["catecholamine"] * c["perilipin"],
    "PKA x perilipin (phosphorylation relieves coating)": lambda c: c["pka"] * c["perilipin"],
    "PDE3B x insulin (PDE activation)": lambda c: c["pde3b"] * c["insulin"],
    "lipogenic x glucose": lambda c: c["lipogenic"] * c["glucose"],
    "lipogenic x Akt": lambda c: c["lipogenic"] * hill(c["akt"], 0.9, 2.0),
    "ATGL x TG load (substrate access)": lambda c: c["atgl"] * c["tg_load"],
    "TG load hinge[TG > 1.2] (adipocyte hypertrophy)": lambda c: relu(c["tg_load"] - 1.2),
    "log lipolysis x log esterification": lambda c: np.log(c["lipolysis"] + 0.03) * np.log(c["ester"] + 0.03),
    "log(1 + inflam) (adipokine inflammation)": lambda c: np.log1p(c["inflam"]),
    "cAMP square (PKA switch curvature)": lambda c: c["camp"] ** 2,
    "PKA x lipase drive": lambda c: c["pka"] * c["hs"],
    "insulin sensitivity x esterification": lambda c: c["insulin_sens"] * c["ester"],
    "FFA external x TG load": lambda c: c["ffa_external"] * c["tg_load"],
    "logit PKA activation": lambda c: np.log((c["pka"] + 1e-3) / (1.0 - c["pka"] + 1e-3)),
    "PGC1/ATGL basal ratio (ATGL / HSL)": lambda c: c["atgl"] / (c["hsl"] + 0.3),
    "insulin / catecholamine ratio": lambda c: c["insulin"] / (c["catecholamine"] + 0.2),
    "log(insulin / catecholamine)": lambda c: np.log((c["insulin"] + 0.1) / (c["catecholamine"] + 0.2)),
    "log(1 + JNK)": lambda c: np.log(c["jnk"]),
    "square[log Akt]": lambda c: np.log(c["akt"] + 0.02) ** 2,
    "log esterification x inflammation": lambda c: np.log(c["ester"] + 0.03) * c["inflam"],
    "perilipin x TG load": lambda c: c["perilipin"] * c["tg_load"],
}

TERMS_ORDER = list(TERMS.keys())


def TERMS_FN(X):
    c = _core(X)
    return {k: fn(c) for k, fn in TERMS.items()}
