"""Virtual White Adipocyte -- verifier-gated RSI over the structured twin of adipocyte_model.py.

Run:  python 15_virtual_white_adipocyte/run_rsi.py  (add --quick for a 12-generation smoke run)
"""
from __future__ import annotations

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

from core import compact
import adipocyte_model as M


def twin_spec():
    return compact.build_spec(M, notes='cAMP/PKA/HSL lipolysis against insulin-Akt-PDE3B esterification; hypothesis space adds cAMP ratios, PKA/logit switches, perilipin access and JNK inflammatory couplings.')


def main(quick=False):
    return compact.run_compact(
        HERE, M, index=15, seed=20261229,
        headline='Lipolysis is a cAMP–PKA switch that insulin restrains through PDE3B and Akt',
        summary='A steady-state model of one adipocyte: catecholamine-driven cAMP activates PKA, which relieves perilipin coating and activates ATGL/HSL lipolysis, while insulin-Akt signalling activates PDE3B, lowers cAMP and drives glucose-and-lipogenic esterification; inflammation blunts Akt.',
        mechanism=['JNK inflammatory load = 1 + 0.55 inflam + FFA-driven lipotoxic term; Akt = insulin x sensitivity / JNK', 'cAMP = catecholamine / (0.40 + 1.1 PDE3B + 0.25 Akt Hill); PKA = Hill(cAMP, n = 2.2)', 'Lipolysis = Hill(ATGL x HSL x perilipin access x PKA, n = 2.4); esterification = Hill(lipogenic + glucose uptake x Akt)', 'Readout: log net lipolytic flux (lipolysis / esterification) x external FFA'],
        data_source='Steady-state lipolysis-lipogenesis model (adipocyte_model.py); 2,400 virtual adipocytes',
        notes='cAMP/PKA/HSL lipolysis against insulin-Akt-PDE3B esterification; hypothesis space adds cAMP ratios, PKA/logit switches, perilipin access and JNK inflammatory couplings.',
        complexity_penalty=0.003, quick=quick)


if __name__ == "__main__":
    main(quick="--quick" in sys.argv)
