"""Virtual Turritopsis Jellyfish -- verifier-gated RSI over the structured twin of jellyfish_model.py.

Run:  python 31_virtual_jellyfish_reversal/run_rsi.py  (add --quick for a 12-generation smoke run)
"""
from __future__ import annotations

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

import numpy as np

from core import compact
import jellyfish_model as M

NOTES = ('RAS/PI3K/AKT-FoxO-NFI-chromatin-Wnt11 reprogramming switch with cooperative auto-activation; '
         'transdifferentiation (K7->K1a), i-cell (K2) proliferation, apoptosis/autophagy clearance, cyst condensation, '
         'and washout-gated stolon/polyp outgrowth with withdrawal arrest under persistent drug exposure.')


def twin_spec():
    return compact.build_spec(M, notes=NOTES)


def extra_metrics(res, X, y, raw, out, idx_te, pred_all):
    hm = {"spearman_raw": float(compact.spearman(raw, np.maximum(np.exp(pred_all) - 0.01, 0.0))),
          "spearman_raw_test": float(compact.spearman(raw[idx_te], np.maximum(np.exp(pred_all[idx_te]) - 0.01, 0.0)))}
    conf = res.get("conformal") or {}
    if "coverage_test" in conf:
        hm["conformal_coverage"] = float(conf["coverage_test"])
    return hm


def main(quick=False):
    return compact.run_compact(
        HERE, M, index=31, seed=20261245,
        headline='A cooperative FoxO-NFI chromatin switch commits the medusa to transdifferentiate; washout releases stolon outgrowth',
        summary='A first-principles dynamical model of Turritopsis dohrnii life-cycle reversal (Grigorenko et al., Cell 2026): inhibition of RAS/PI3K/AKT releases FoxO, which with NFI and opened chromatin and Wnt11 drives an auto-activating reprogramming switch; committed medusa cells transdifferentiate (K7 to K1a) and i-cells proliferate into a plastic pool that condenses into a cyst, while apoptosis clears the old tissue; the cyst grows a stolon and juvenile polyp only after the trigger is washed out, and persistent exposure arrests it.',
        mechanism=[
            'Trigger: FoxO nuclear drive F = FoxO x K_F/(K_F + RAS/PI3K/AKT) x (1 + 0.45 stress); NFI = NFI x (0.35 + 0.65 Hill(F)) x (1 + 0.6 stress); chromatin openness O = chromatin x (1 + 0.68 HDACi + 0.5 stress)',
            'Switch: activation parameter Omega = 1.5 F NFI O Wnt11/(1 + 0.8 A); auto-activation u_eq = Hill(Omega x (1 + 30 u^1.5), K = 1.05, n = 3), relaxation tau = 1.5 h; commitment c = relu(u - 0.35)/0.65. SAHA pushes Omega only just past the ignition fold, so it commits slowly (~21 h); ADT-007 commits within the first hour',
            'Execution: transdifferentiation flux k_conv x plasticity x c x M feeds plastic progenitors P; i-cells feed P (prolif); apoptosis clears medusa tissue M and some P; P condenses into cyst C at k_cyst x apop Hill',
            'Rejuvenation: stolon/polyp outgrowth j_grow = k_grow x C x Hill(prolif x growth_sig) x washout gate x (1 - withdrawal arrest R); R builds only during persistent exposure above threshold; readout log(G + 0.01)',
            'Closed-loop protocol replay (model.PROTOCOLS): 13 named stimuli replayed for 168 h -> 4-leaf, bubble, cyst, stolon and juvenile polyp first-passage times; ADT-007 first polyp ~76 h, SAHA ~92 h, persistent exposure arrests at the cyst', 
        ],
        data_source='Dynamical model calibrated to Grigorenko et al., Cell 189, 7994-8015 (2026) and its supplementary tables; 2,400 virtual medusae with random perturbation profiles; 13 named stimulus protocols replayed over 7 days (jellyfish_model.PROTOCOLS)',
        notes=NOTES,
        extra_metrics=extra_metrics,
        complexity_penalty=0.003, quick=quick)


if __name__ == "__main__":
    main(quick="--quick" in sys.argv)
