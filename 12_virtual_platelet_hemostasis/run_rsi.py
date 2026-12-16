"""Virtual Platelet Plug -- verifier-gated RSI over the structured twin of platelet_model.py.

Run:  python 12_virtual_platelet_hemostasis/run_rsi.py  (add --quick for a 12-generation smoke run)
"""
from __future__ import annotations

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

from core import compact
import platelet_model as M

import numpy as np


def twin_spec():
    return compact.build_spec(M, notes='Adhesion, ADP/TXA2 amplification and thrombin-fibrin occlusion; hypothesis space adds shear catch-bond thresholds, antiplatelet interaction terms and plug-rate ratios.')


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
        HERE, M, index=12, seed=20261226,
        headline='Occlusion time is set by adhesion under shear, amplification, and the thrombin–fibrin burst',
        summary='A steady-state haemostasis model: von Willebrand factor catch-bond adhesion and collagen recruit platelets at the shear rate of the vessel, ADP and thromboxane A2 amplify activation, the thrombin burst builds a fibrin mesh, and prostacyclin, tPA and antiplatelet drugs slow or dissolve it.',
        mechanism=['Adhesion = vWF catch-bond (Hill in shear) + collagen exposure, both shear-dependent', 'Amplification = Hill of ADP (P2Y12-sensitive) + TXA2 (COX-1-sensitive)', 'Thrombin burst on the activated surface needs fibrinogen and calcium; fibrin mesh is degraded by tPA', 'Prostacyclin/NO brake raises cAMP tone; readout: log time to occlusive plug'],
        data_source='Steady-state haemostasis model (platelet_model.py); 2,400 virtual clotting scenarios',
        notes='Adhesion, ADP/TXA2 amplification and thrombin-fibrin occlusion; hypothesis space adds shear catch-bond thresholds, antiplatelet interaction terms and plug-rate ratios.',
        extra_metrics=extra_metrics, complexity_penalty=0.003, quick=quick)


if __name__ == "__main__":
    main(quick="--quick" in sys.argv)
