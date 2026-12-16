"""Virtual Cochlear Hair Cell -- verifier-gated RSI over the structured twin of cochlea_model.py.

Run:  python 24_virtual_cochlear_hair_cell/run_rsi.py  (add --quick for a 12-generation smoke run)
"""
from __future__ import annotations

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

from core import compact
import cochlea_model as M


def twin_spec():
    return compact.build_spec(M, notes='MET gating by tip link and bundle stiffness, endocochlear potential, prestin electromotility, noise and ototoxic injury with ROS and Ca; hypothesis space adds two-hit injury curvature and prestin/motor couplings.')


def main(quick=False):
    return compact.run_compact(
        HERE, M, index=24, seed=20261238,
        headline='Cochlear amplification is prestin electromotility gated by MET current and lost through ototoxic injury',
        summary='A steady-state model of the outer hair cell: tip-link gating and bundle stiffness with the endocochlear potential set MET current, which drives the prestin motor; noise, aminoglycosides and cisplatin cause oxidative and Ca-dependent transduction injury; support-cell K⁺ buffering restrains it.',
        mechanism=['Injury = Hill((0.75 noise + 0.65 aminoglycoside + 0.55 cisplatin) x ROS / (support x connexin26), n = 2.0)', 'MET gating = Hill(tip link x stiffness, n = 2.4) x (1 - injury); MET = gating x conductance x EP Hill', 'Receptor potential = Hill(MET); prestin motor = Hill(receptor x (0.45 + 0.75 prestin x intact), n = 2.2)', 'Ca cytotoxicity and ROS brake the gain; readout: log amplifier gain'],
        data_source='Steady-state cochlear amplifier model (cochlea_model.py); 2,400 virtual hair cells',
        notes='MET gating by tip link and bundle stiffness, endocochlear potential, prestin electromotility, noise and ototoxic injury with ROS and Ca; hypothesis space adds two-hit injury curvature and prestin/motor couplings.',
        complexity_penalty=0.003, quick=quick)


if __name__ == "__main__":
    main(quick="--quick" in sys.argv)
