"""Virtual Bone Remodelling Unit -- verifier-gated RSI over the structured twin of bone_model.py.

Run:  python 10_virtual_bone_remodeling/run_rsi.py  (add --quick for a 12-generation smoke run)
"""
from __future__ import annotations

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

from core import compact
import bone_model as M

import numpy as np


def twin_spec():
    return compact.build_spec(M, notes='RANKL/OPG resorption versus Wnt/mechanostat formation; hypothesis space adds log-flux terms, Hill switches and coupling terms between resorption and formation.')


def extra_metrics(res, X, y, raw, out, idx_te, pred_all):
    from core.metrics import spearman
    hm = {}
    try:
        raw_pred = np.exp(pred_all)
        hm["spearman_raw"] = float(spearman(raw[idx_te], raw_pred[idx_te]))
    except Exception:
        pass
    try:
        hm["conformal_coverage"] = float(res["conformal"].get("coverage_test"))
    except Exception:
        pass
    return hm


def main(quick=False):
    return compact.run_compact(
        HERE, M, index=10, seed=20261224,
        headline='Bone balance is the ratio of two fluxes: RANKL-driven resorption against Wnt and strain-driven formation',
        summary='A balance-of-flux model of one trabecular remodelling unit: effective RANKL relative to OPG decoy receptor drives osteoclast resorption, while sclerostin-attenuated Wnt signalling under mechanical strain drives osteoblast formation; resorption recruits coupled formation.',
        mechanism=['Effective RANKL = RANKL x oestrogen protection x glucocorticoid x inflammation x age, opposed by OPG (supported by oestrogen and vitamin D)', 'Osteoclast resorption flux = Hill(RANKL : OPG ratio) x PTH drive', 'Osteoblast formation flux = Hill(Wnt / (1 + sclerostin)) x mechanostat(strain) x calcium/vitamin D supply, suppressed by glucocorticoid and inflammation', 'Resorption-coupled formation; readout: log(formation / resorption) across 2,400 virtual remodelling units'],
        data_source='Balance-of-flux remodelling model (bone_model.py); 2,400 virtual remodelling units',
        notes='RANKL/OPG resorption versus Wnt/mechanostat formation; hypothesis space adds log-flux terms, Hill switches and coupling terms between resorption and formation.',
        extra_metrics=extra_metrics, complexity_penalty=0.003, quick=quick)


if __name__ == "__main__":
    main(quick="--quick" in sys.argv)
