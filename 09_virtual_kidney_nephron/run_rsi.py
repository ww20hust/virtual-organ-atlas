"""Virtual Renal Nephron -- verifier-gated RSI over the structured twin of kidney_nephron_model.py.

Run:  python 09_virtual_kidney_nephron/run_rsi.py  (add --quick for a 12-generation smoke run)
"""
from __future__ import annotations

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

from core import compact
import kidney_nephron_model as M

import numpy as np


def twin_spec():
    return compact.build_spec(M, notes='Steady-state glomerular haemodynamics + tubular sodium transport; hypothesis space adds Starling filtration pressure, tubular delivery/load flows, reabsorption fractions and RAAS/ANP couplings.')


def extra_metrics(res, X, y, raw, out, idx_te, pred_all):
    from core.metrics import spearman
    hm = {}
    try:
        hm["conformal_coverage"] = float(res["conformal"].get("coverage_test"))
    except Exception:
        pass
    return hm


def main(quick=False):
    return compact.run_compact(
        HERE, M, index=9, seed=20261223,
        headline='Pressure natriuresis emerges from a two-resistor glomerulus and tubular reabsorption',
        summary='A steady-state nephron model: afferent and efferent arteriolar tone set glomerular capillary pressure, the Starling balance sets single-nephron GFR, and the filtered sodium load is reabsorbed by proximal and distal transport under renin, aldosterone, ANP and tubular injury.',
        mechanism=['Two-resistor glomerulus: transmitted pressure = MAP x efferent / (efferent + 0.55 x afferent) with myogenic afferent tone and NSAID constriction', 'Starling ultrafiltration: net pressure = P_gc - 21 - 1.6 x (plasma protein - 4); GFR = Kf x nephron mass x net pressure x flow gate', 'Filtered sodium load = GFR x 140; distal reabsorption follows Hill drives of transporter, aldosterone, renin, ANP and injury', 'Readout: daily urinary sodium excretion (pressure natriuresis) across 2,400 virtual nephron populations'],
        data_source='Steady-state glomerular + tubular transport model (kidney_nephron_model.py); 2,400 virtual nephron populations',
        notes='Steady-state glomerular haemodynamics + tubular sodium transport; hypothesis space adds Starling filtration pressure, tubular delivery/load flows, reabsorption fractions and RAAS/ANP couplings.',
        extra_metrics=extra_metrics, complexity_penalty=0.003, quick=quick)


if __name__ == "__main__":
    main(quick="--quick" in sys.argv)
