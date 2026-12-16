"""Virtual Melanocyte -- verifier-gated RSI over the structured twin of melanocyte_model.py.

Run:  python 16_virtual_melanocyte/run_rsi.py  (add --quick for a 12-generation smoke run)
"""
from __future__ import annotations

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

from core import compact
import melanocyte_model as M


def twin_spec():
    return compact.build_spec(M, notes='UV/MSH-MC1R-CREB-MITF-melanogenesis with pH-optimal tyrosinase, copper, GSH/ROS redox branching and DCT eumelanin shifting; hypothesis space adds redox yields, melanosomal pH curves and age couplings.')


def main(quick=False):
    return compact.run_compact(
        HERE, M, index=16, seed=20261230,
        headline='Melanin output is tyrosinase activity gated by pH, copper and the glutathione redox switch',
        summary='A steady-state model of the epidermal melanin unit: UV and α-MSH/MC1R signalling converge on CREB to induce MITF, which drives tyrosinase, TRP and DCT; melanosomal pH, copper and the glutathione/ROS redox balance set tyrosinase activity and the eumelanin/pheomelanin shunt.',
        mechanism=['CREB = Hill(0.45 UV + 0.65 MSH x MC1R, n = 2.0); MITF_eff = MITF x (0.45 + 0.75 CREB) x age decline x ROS', 'Tyrosinase activity = Hill(MITF_eff) x TYR x pH optimum (pH 5.4) x copper Hill / (1 + GSH + ROS brakes)', 'Eumelanin branch from DCT; GSH competes via a redox yield; UV/MSH both add a Hill step', 'Readout: log melanin output across 2,400 virtual melanocytes'],
        data_source='Steady-state melanogenesis model (melanocyte_model.py); 2,400 virtual melanocytes',
        notes='UV/MSH-MC1R-CREB-MITF-melanogenesis with pH-optimal tyrosinase, copper, GSH/ROS redox branching and DCT eumelanin shifting; hypothesis space adds redox yields, melanosomal pH curves and age couplings.',
        complexity_penalty=0.003, quick=quick)


if __name__ == "__main__":
    main(quick="--quick" in sys.argv)
