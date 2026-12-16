"""Virtual Epidermal Barrier -- verifier-gated RSI over the structured twin of epidermal_model.py.

Run:  python 11_virtual_epidermal_barrier/run_rsi.py  (add --quick for a 12-generation smoke run)
"""
from __future__ import annotations

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

from core import compact
import epidermal_model as M

import numpy as np


def twin_spec():
    return compact.build_spec(M, notes='Stratum-corneum pH, filaggrin/NMF, kallikrein proteases, ceramide lamellae and hydration; hypothesis space adds pH-optimum curves, cooperative corneodesmosome cleavage and load-versus-seal ratios.')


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
        HERE, M, index=11, seed=20261225,
        headline='The skin barrier fails when protease load outruns lipid and hydration sealing',
        summary='A steady-state model of the stratum corneum: filaggrin is processed to NMF optimally at acidic pH, kallikrein proteases cleave corneodesmosomes as pH rises and type-2 inflammation grows, and ceramide lamellae plus hydration seal the barrier; TEWL is the readout.',
        mechanism=['Filaggrin -> NMF processing peaked at pH 4.9 and suppressed by IL-4/IL-13', 'Kallikrein activity switches on with neutral pH and is induced by IL-4 and tape stripping', 'Ceramide lamellae depend on the epidermal calcium gradient and vitamin D/turnover, reduced by IL-4', 'Corneodesmosome cleavage is a cooperative (Hill n=3.2) switch of protease load against seal; readout: log TEWL'],
        data_source='Steady-state corneum barrier model (epidermal_model.py); 2,400 virtual skin-barrier states',
        notes='Stratum-corneum pH, filaggrin/NMF, kallikrein proteases, ceramide lamellae and hydration; hypothesis space adds pH-optimum curves, cooperative corneodesmosome cleavage and load-versus-seal ratios.',
        extra_metrics=extra_metrics, complexity_penalty=0.003, quick=quick)


if __name__ == "__main__":
    main(quick="--quick" in sys.argv)
