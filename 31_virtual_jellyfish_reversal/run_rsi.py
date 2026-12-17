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

NOTES = ('Multi-cell-type, multi-gene model of Turritopsis dohrnii life-cycle reversal (Grigorenko et al., Cell 2026): '
         'RAS/PI3K/AKT-FoxO-NFI-chromatin-Wnt11 reprogramming switch with cooperative auto-activation; reprogramming TFs '
         'SoxF/Klf/Dlx1/FoxC/Myc; the snRNA-seq cell-state network (muscle K7, epidermis K12, gastrodermis K20/K30/K33, '
         'cnidocytes, neurons, gland cells, i-cells K2 -> K1a/K1b/K0 -> cyst states K3, K4 -> K8 -> stolon -> juvenile polyp); '
         'apoptosis/autophagy clearance, late-cyst proliferation, the MAPK/Notch/FGFR/RHO/JNK/5-LOX/Wnt completion gate, '
         'withdrawal arrest under persistent exposure, and polyp reverse remodelling (PRR).')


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
        headline='A FoxO-NFI chromatin switch turns medusa cells into a cyst, and a multi-pathway completion gate rebuilds a polyp from it',
        summary='A multi-cell-type, multi-gene dynamical model of Turritopsis dohrnii life-cycle reversal built from Grigorenko et al. (Cell 2026): inhibition of RAS/PI3K/AKT releases FoxO, which with NFI, opened chromatin and Wnt11 ignites an auto-activating reprogramming switch; the induced TFs SoxF, Klf1/2/4, Dlx1, FoxC and Myc then drive the snRNA-seq cell-state network — muscle K7 and epidermis K12 transdifferentiate and i-cells K2 differentiate into K1a, the gastrodermal K20/K30/K33 lineage moves through K0, and all converge on the cyst-specific K3/K4 states while apoptosis and autophagy clear the old medusa tissue. After washout, late-cyst proliferation and the MAPK, Notch, FGFR, RHO, JNK, 5-LOX and Wnt pathways complete the program through K8 and stolon to a juvenile polyp; persistent exposure arrests the cyst.',
        mechanism=[
            'Trigger and switch: E(t) is the exposure window (exponential washout, tau 2.5 h); FoxO nuclear drive F = foxo x K_F/(K_F + A) x (1 + 0.45 stress); NFI = nfi x (0.25 + 0.35 Hill(F) + 0.40 Hill(c)) x (1 + 0.5 stress); chromatin O = chromatin x (1 + 0.68 HDACi + 0.5 stress); Omega = 2.31 F NFI O Wnt11/(1 + 0.8 A); u_eq = Hill(Omega x (1 + 30 u^1.5), K = 1.05, n = 3); commitment c = relu(u - 0.35)/0.65. SAHA sits just above the ignition fold (commits ~20 h); ADT-007, BAY-293, LY294002, ipatasertib and a 4-min heat shock commit within 2 h; MAPK inhibitors do not',
            'Reprogramming TFs: SoxF, Klf1/2/4 and Dlx1 are induced by c and form the competence Q = Hill(SoxF) Hill(Klf) Hill(Dlx) that gates transdifferentiation; FoxC gates K1a -> K1b -> K0 and K3 -> K4; Myc gates stolon -> polyp',
            'Cell-state network (snRNA-seq clusters): muscle K7, epidermis K12 and i-cells K2 -> K1a; gastrodermis -> K0; K1a -> K1b -> K0 -> K3; K1a -> K3 -> K4 (with yields 0.56 and 0.60); K4 -> K8 -> stolon -> juvenile polyp; an early apoptotic/autophagic phase clears cnidocytes, neurons and gland cells and trims the somatic tissue (cell number falls ~8-fold), then switches off as K4 accumulates',
            'Growth, completion gate and arrest: late-cyst phase Hill(K4) licenses proliferation in K2/K4/K8; growth drive = Hill(prolif x phase) x G_ax x Hill(NFI) x washout x (1 - arrest), where G_ax is the product of normalised MAPK, Notch, FGFR, RHO, JNK, 5-LOX and canonical Wnt activities (each inhibitor blocks completion); persistent exposure builds the withdrawal-arrest state R and leaves a cyst; readout log(G + 0.01)',
            'Closed-loop protocol replay (model.PROTOCOLS, PRR_PROTOCOLS): 28 medusa protocols and 8 polyp-remodelling protocols replayed for 168 h -> 4-leaf, bubble, cyst, stolon and juvenile polyp first-passage times; ADT-007 commits at 0.75 h, cyst ~39 h, first polyp ~75 h; SAHA commits at ~20 h, cyst ~59 h, first polyp ~91 h; heat shock first polyp ~71 h; persistent exposure arrests at the cyst; Notch/FGFR/RHO/JNK/5-LOX/Wnt inhibition blocks polyp growth; CAIP delays and blunts',
        ],
        data_source='Dynamical model built from Grigorenko et al., Cell 189, 7994-8015 (2026) and its supplementary data (snRNA-seq clusters and markers, chemical-genetics panel, inhibitor experiments); 2,400 virtual medusae with random perturbation profiles over 22 axes; 28 named medusa protocols and 8 polyp-remodelling protocols replayed over 7 days (jellyfish_model.PROTOCOLS, PRR_PROTOCOLS)',
        notes=NOTES,
        extra_metrics=extra_metrics,
        complexity_penalty=0.003, quick=quick)


if __name__ == "__main__":
    main(quick="--quick" in sys.argv)
