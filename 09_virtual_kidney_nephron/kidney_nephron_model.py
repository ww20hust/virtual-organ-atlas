"""Virtual renal nephron: glomerular haemodynamics and tubular sodium handling.

Steady-state model of one nephron population.  Glomerular capillary pressure
follows a two-resistor arteriolar divider (afferent x efferent tone); net
ultrafiltration pressure is the Starling balance of glomerular capillary
pressure against plasma oncotic pressure; filtration is Kf x net pressure
through a tubular-flow gate.  The filtered sodium load is reabsorbed by
proximal and distal transport (NCC / ENaC, driven by renin, aldosterone,
ANP and tubular injury).  The phenotype is daily urinary sodium excretion
(pressure natriuresis).
"""
from __future__ import annotations

import numpy as np
from core.modelkit import hill, sigmoid, relu

SLUG = "kidney_nephron"
TITLE = "Virtual Renal Nephron"
SLUG_ZH = "虚拟肾单位"
TARGET_LABEL = "log urinary sodium excretion"
RAW_LABEL = "urinary Na excretion (mmol/day)"

DIM = ["map", "afferent_tone", "efferent_tone", "nephron_mass", "kf", "plasma_protein",
       "renin", "aldosterone", "transporter", "tubule_injury", "anp", "nsaid"]
LABEL = {
    "map": "mean arterial pressure (mmHg)", "afferent_tone": "afferent arteriolar tone",
    "efferent_tone": "efferent arteriolar tone", "nephron_mass": "nephron mass",
    "kf": "ultrafiltration coefficient (Kf)", "plasma_protein": "plasma protein / oncotic load (g/dL)",
    "renin": "renin–angiotensin activity", "aldosterone": "aldosterone",
    "transporter": "distal NCC / ENaC transporter activity", "tubule_injury": "tubular injury / proteinuria",
    "anp": "atrial natriuretic peptide", "nsaid": "NSAID prostaglandin blockade",
}
SHORT = {
    "map": "MAP", "afferent_tone": "aff_tone", "efferent_tone": "eff_tone", "nephron_mass": "nephron_mass",
    "kf": "Kf", "plasma_protein": "protein", "renin": "renin", "aldosterone": "aldosterone",
    "transporter": "transporter", "tubule_injury": "tubule_injury", "anp": "ANP", "nsaid": "NSAID",
}
# prior direction on urinary sodium excretion (higher = more sodium excreted)
SIGN = {"map": +0.55, "afferent_tone": -0.45, "efferent_tone": +0.22, "nephron_mass": +0.50,
        "kf": +0.35, "plasma_protein": -0.30, "renin": -0.12, "aldosterone": -0.35,
        "transporter": -0.30, "tubule_injury": -0.20, "anp": +0.40, "nsaid": -0.35}
SAMPLE = {
    "map": (70.0, 160.0, "lin"), "afferent_tone": (0.5, 1.6, "lin"), "efferent_tone": (0.5, 1.6, "lin"),
    "nephron_mass": (0.4, 1.5, "lin"), "kf": (0.5, 1.5, "lin"), "plasma_protein": (3.5, 7.5, "lin"),
    "renin": (0.2, 2.2, "lin"), "aldosterone": (0.2, 2.2, "lin"), "transporter": (0.4, 1.8, "lin"),
    "tubule_injury": (0.0, 1.0, "lin"), "anp": (0.2, 2.2, "lin"), "nsaid": (0.0, 1.0, "lin"),
}
PAIR_DIMS = list(DIM)
N_SCENARIOS = 2400
PROFILE = ("map", "aldosterone", [0.3, 1.0, 2.0])


def _core(X):
    c = {d: X[:, i] for i, d in enumerate(DIM)}
    mo, ap, ep, nm, kf, pp, rn, ad, tr, ti, an, ns = [c[d] for d in DIM]
    # arteriolar tones: afferent myogenic response + NSAID constriction; Ang II efferent constriction
    aff = ap * (1.0 + 0.6 * ns) * (mo / 100.0) ** 0.6
    eff = ep * (1.0 + 0.5 * hill(rn, 0.6, 1.5))
    pgc = mo * eff / (eff + 0.62 * aff)                    # transmitted glomerular capillary pressure
    puf = relu(pgc - 20.0 - 2.2 * (pp - 4.0)) ** 1.25      # net Starling filtration pressure (flow-dependent exponent)
    rpf = (mo - 8.0) / (0.28 * aff + 0.22 * eff)           # renal plasma flow
    kfe = kf * nm * (1.0 - 0.5 * ti) * (1.0 + 0.12 * an)
    gfr = kfe * puf * sigmoid((puf - 5.0) / 2.0)           # single-nephron GFR (tubular-flow gate)
    filtered = gfr * 140.0                                 # filtered sodium load
    tr_drive = hill(tr, 0.9, 3.0)
    ad_drive = hill(ad, 0.7, 2.5)
    an_drive = hill(an, 0.8, 2.0)
    reabs = np.clip(0.58 + 0.24 * tr_drive + 0.16 * ad_drive + 0.08 * hill(rn, 0.7, 2.0)
                    - 0.12 * an_drive - 0.06 * ti, 0.08, 0.95)
    na_exc = filtered * (1.0 - reabs) + 3.0
    return dict(c, aff=aff, eff=eff, pgc=pgc, puf=puf, rpf=rpf, gfr=gfr, filtered=filtered,
                tr_drive=tr_drive, ad_drive=ad_drive, an_drive=an_drive, reabs=reabs, na_exc=na_exc)


def simulate(X):
    c = _core(X)
    na = c["na_exc"]
    return {"target": np.log(na + 4.0), "raw": na,
            "extra": {"gfr": c["gfr"], "reabs": c["reabs"]}}


def raw_from_target(p):
    """Map the twin's log-scale prediction back to urinary Na excretion (mmol/day)."""
    return np.exp(p) - 4.0


def _ff(x):
    return x


TERMS = {
    "glomerular capillary pressure (MAP x eff : aff divider)": lambda c: c["pgc"],
    "net filtration pressure (Starling hinge)": lambda c: c["puf"],
    "filtration pressure hinge[P_uf > 6]": lambda c: relu(c["puf"] - 6.0),
    "single-nephron GFR (Kf x P_uf x flow gate)": lambda c: c["gfr"],
    "renal plasma flow (MAP / arteriolar resistance)": lambda c: c["rpf"],
    "filtration fraction (GFR / plasma flow)": lambda c: c["gfr"] / (c["rpf"] + 1.0),
    "filtered sodium load (GFR x 140)": lambda c: c["filtered"],
    "tubular sodium reabsorption fraction": lambda c: c["reabs"],
    "reabsorbed sodium flux (filtered x fraction)": lambda c: c["filtered"] * c["reabs"],
    "rejected sodium fraction (1 - reabsorption)": lambda c: 1.0 - c["reabs"],
    "distal transporter drive (NCC/ENaC Hill)": lambda c: c["tr_drive"],
    "aldosterone drive (mineralocorticoid Hill)": lambda c: c["ad_drive"],
    "ANP drive (natriuretic Hill)": lambda c: c["an_drive"],
    "myogenic + NSAID afferent tone": lambda c: c["aff"],
    "Ang II efferent tone": lambda c: c["eff"],
    "MAP x afferent tone (myogenic constriction)": lambda c: c["map"] * c["afferent_tone"],
    "MAP x afferent tone (myogenic constriction)": lambda c: c["map"] * c["afferent_tone"],
    "MAP x effective afferent tone (pressure x tone)": lambda c: c["map"] * c["aff"],
    "MAP x aldosterone (pressure escapes reabsorption)": lambda c: c["map"] * c["aldosterone"],
    "MAP x transporter activity": lambda c: c["map"] * c["transporter"],
    "MAP x NSAID (constriction under pressure)": lambda c: c["map"] * c["nsaid"],
    "GFR x aldosterone": lambda c: c["gfr"] * c["aldosterone"],
    "GFR x transporter drive (filtered load x reabsorption)": lambda c: c["gfr"] * c["tr_drive"],
    "GFR x tubule injury": lambda c: c["gfr"] * c["tubule_injury"],
    "Kf x plasma protein (oncotic brake)": lambda c: c["kf"] * c["plasma_protein"],
    "nephron mass x plasma protein": lambda c: c["nephron_mass"] * c["plasma_protein"],
    "renin x aldosterone (RAAS axis)": lambda c: c["renin"] * c["aldosterone"],
    "aldosterone x transporter (distal Na reabsorption)": lambda c: c["ad_drive"] * c["tr_drive"],
    "ANP x aldosterone (antagonism)": lambda c: c["anp"] * c["aldosterone"],
    "NSAID x afferent tone (prostaglandin loss)": lambda c: c["nsaid"] * c["afferent_tone"],
    "MAP hinge[MAP > 120]": lambda c: relu(c["map"] - 120.0),
    "square[MAP - 100]": lambda c: ((c["map"] - 100.0) / 10.0) ** 2,
    "proximal delivery (filtered x (1 - injury))": lambda c: c["filtered"] * (1.0 - c["tubule_injury"]),
    "Kf x tubule injury": lambda c: c["kf"] * c["tubule_injury"],
    "ANP x filtered load": lambda c: c["anp"] * c["filtered"],
    "aldosterone saturation square[aldosterone]": lambda c: hill(c["aldosterone"], 0.8, 2.0),
    "MAP x nephron mass": lambda c: c["map"] * c["nephron_mass"],
    "NSAID x nephron mass": lambda c: c["nsaid"] * c["nephron_mass"],
    "efferent tone x renin (Ang II constriction)": lambda c: c["efferent_tone"] * c["renin"],
    "plasma protein x MAP (oncotic brake under pressure)": lambda c: c["plasma_protein"] * c["map"],
    "tubule injury x transporter (transport loss)": lambda c: c["tubule_injury"] * c["transporter"],
    # log-flux terms: urinary Na = filtered load x rejected fraction, so log excretion is additive in log fluxes
    "log reabsorption fraction (log reabs / (1 - reabs))": lambda c: np.log((c["reabs"] + 1e-3) / (1.0 - c["reabs"] + 1e-3)),
    "log Kf x nephron mass (log Kf_e)": lambda c: np.log(c["kf"] * c["nephron_mass"] * (1.0 - 0.5 * c["tubule_injury"]) + 1e-3),
    "log arteriolar resistance ratio (log eff / aff)": lambda c: np.log((c["eff"] + 1e-3) / (c["aff"] + 1e-3)),
    "log ANP antagonism (log(1 + ANP))": lambda c: np.log1p(c["anp"]),
    "log aldosterone x transporter reabsorption drive": lambda c: np.log(c["ad_drive"] * c["tr_drive"] + 0.02),
    "MAP ^ 0.6 (myogenic exponent)": lambda c: c["map"] ** 0.6,
    "log MAP (log-pressure)": lambda c: np.log(c["map"]),
    "log sigmoid flow gate": lambda c: np.log(sigmoid((c["puf"] - 5.0) / 2.0) + 1e-3),
    "log(Kf x nephron mass) x log(P_uf)": lambda c: np.log(c["kf"] * c["nephron_mass"] + 1e-3) * np.log(c["puf"] + 0.5),
    "log(GFR) x log(1 - reabsorption)": lambda c: np.log(c["gfr"] + 0.05) * np.log(1.0 - c["reabs"] + 1e-3),
}
TERMS_ORDER = list(TERMS.keys())


def TERMS_FN(X):
    c = _core(X)
    return {k: fn(c) for k, fn in TERMS.items()}
