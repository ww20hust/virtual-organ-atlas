"""Virtual Thyroid Follicular Cell -- verifier-gated RSI over the structured twin of thyroid_model.py.

Run:  python 21_virtual_thyroid_follicle/run_rsi.py  (add --quick for a 12-generation smoke run)
"""
from __future__ import annotations

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

from core import compact
import thyroid_model as M


def twin_spec():
    return compact.build_spec(M, notes='TSH/TSI-TSHR, NIS iodide uptake with goitrogen block, DUOX H2O2 and TPO organification, Wolff-Chaikoff autoregulation, deiodinase T4-to-T3 conversion; hypothesis space adds Wolff-Chaikoff Hill switches and intrathyroidal iodide ratios.')


def main(quick=False):
    return compact.run_compact(
        HERE, M, index=21, seed=20261235,
        headline='Hormone output is iodide uptake times organification, gated by the Wolff–Chaikoff block',
        summary='A steady-state model of a thyroid follicle: TSH and stimulating autoantibody signal through TSHR to raise NIS iodide uptake and DUOX H₂O₂; TPO organifies iodide onto thyroglobulin subject to the Wolff–Chaikoff autoregulatory block; selenium-dependent deiodinases convert T4 to T3.',
        mechanism=['TSH signal = Hill(TSH + 1.15 TSI) x TSHR; NIS activity is goitrogen-blocked and iodide uptake saturates', 'Wolff-Chaikoff block = Hill(n = 3) of intrathyroidal iodide load relative to NIS', 'Organification = Hill(uptake x TPO_eff x H2O2, n = 2.2) x Tg Hill x (1 - 0.85 WC)', 'T3 = T4 x deiodinase-selenium Hill; readout: log(T4 + T3)'],
        data_source='Steady-state thyroid hormone synthesis model (thyroid_model.py); 2,400 virtual follicles',
        notes='TSH/TSI-TSHR, NIS iodide uptake with goitrogen block, DUOX H2O2 and TPO organification, Wolff-Chaikoff autoregulation, deiodinase T4-to-T3 conversion; hypothesis space adds Wolff-Chaikoff Hill switches and intrathyroidal iodide ratios.',
        complexity_penalty=0.003, quick=quick)


if __name__ == "__main__":
    main(quick="--quick" in sys.argv)
