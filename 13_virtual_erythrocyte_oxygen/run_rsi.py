"""Virtual Erythrocyte Oxygen Transport -- verifier-gated RSI over the structured twin of erythrocyte_model.py.

Run:  python 13_virtual_erythrocyte_oxygen/run_rsi.py  (add --quick for a 12-generation smoke run)
"""
from __future__ import annotations

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

from core import compact
import erythrocyte_model as M

import numpy as np


def twin_spec():
    return compact.build_spec(M, notes='Haemoglobin-oxygen Hill curve with Bohr, CO2, temperature and 2,3-BPG P50 shifts, CO poisoning and supply-dependent tissue consumption; hypothesis space adds P50 compositions, saturation logits and critical-delivery gates.')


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
        HERE, M, index=13, seed=20261227,
        headline='Oxygen delivery and consumption separate at the critical-delivery point',
        summary='A gas-transport model: the oxyhaemoglobin dissociation curve is shifted by protons (Bohr effect), CO2, temperature and 2,3-BPG (which altitude up-regulates), CO lowers effective haemoglobin, and tissue oxygen consumption saturates with supply behind a critical-delivery gate.',
        mechanism=['P50 = 26.8 + Bohr(-0.48 x (pH - 7.4)) + CO2 + temperature + 2,3-BPG shifts; CO left-shifts the curve and occupies haem', 'Saturation = Hill(PO2, n = 2.7) at the effective P50; O2 content = 1.34 x effective Hb x saturation', 'Cardiac output modulated by NO vasodilation and altitude sympathetic tone', 'Tissue VO2 = VO2_max x supply / (520 + supply) x sigmoid((supply - 240)/55); readout: log VO2'],
        data_source='Steady-state gas-transport model (erythrocyte_model.py); 2,400 virtual blood-gas states',
        notes='Haemoglobin-oxygen Hill curve with Bohr, CO2, temperature and 2,3-BPG P50 shifts, CO poisoning and supply-dependent tissue consumption; hypothesis space adds P50 compositions, saturation logits and critical-delivery gates.',
        extra_metrics=extra_metrics, complexity_penalty=0.003, quick=quick)


if __name__ == "__main__":
    main(quick="--quick" in sys.argv)
