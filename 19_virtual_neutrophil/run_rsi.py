"""Virtual Neutrophil -- verifier-gated RSI over the structured twin of neutrophil_model.py.

Run:  python 19_virtual_neutrophil/run_rsi.py  (add --quick for a 12-generation smoke run)
"""
from __future__ import annotations

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

from core import compact
import neutrophil_model as M


def twin_spec():
    return compact.build_spec(M, notes='Chemotaxis on CXCR2, integrin-mediated phagocytosis, NOX2/MPO oxidative burst, SOD conversion and PAD4 NETosis; hypothesis space adds cooperative NETosis switches, drug couplings and oxygen gates.')


def main(quick=False):
    return compact.run_compact(
        HERE, M, index=19, seed=20261233,
        headline='Bacterial killing combines phagocytosis, HOCl burst and a cooperative NETosis switch',
        summary='A steady-state model of a recruited neutrophil: CXCL8 and complement guide CXCR2 chemotaxis with actin polarisation; complement-opsonised bacteria are phagocytosed; NOX2 produces superoxide, SOD converts it to H₂O₂ and MPO to HOCl; beyond a ROS threshold a cooperative PAD4 NETosis switch traps bacteria.',
        mechanism=['Recruitment = Hill((0.75 CXCL8 + 0.45 C5a) x CXCR2) x actin polarisation x glucocorticoid brake x IL-10 brake', 'Phagocytosis = Hill(opsonised bacteria x integrin avidity, n = 1.8)', 'Superoxide = NOX2 x O2 gate; H2O2 = superoxide x (0.35 + 0.85 SOD Hill); HOCl = Hill(H2O2 x MPO)', 'NETosis = Hill(n = 3) of ROS load, with bacterial and glucocorticoid modulation; readout: log clearance'],
        data_source='Steady-state neutrophil effector model (neutrophil_model.py); 2,400 virtual infection scenarios',
        notes='Chemotaxis on CXCR2, integrin-mediated phagocytosis, NOX2/MPO oxidative burst, SOD conversion and PAD4 NETosis; hypothesis space adds cooperative NETosis switches, drug couplings and oxygen gates.',
        complexity_penalty=0.003, quick=quick)


if __name__ == "__main__":
    main(quick="--quick" in sys.argv)
