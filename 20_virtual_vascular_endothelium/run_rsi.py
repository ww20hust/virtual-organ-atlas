"""Virtual Vascular Endothelium -- verifier-gated RSI over the structured twin of endothelium_model.py.

Run:  python 20_virtual_vascular_endothelium/run_rsi.py  (add --quick for a 12-generation smoke run)
"""
from __future__ import annotations

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

from core import compact
import endothelium_model as M


def twin_spec():
    return compact.build_spec(M, notes='eNOS/NO bioavailability, Ang2-Tie2 junction stability, glycocalyx shield and histamine/IL-6/ROS leak; hypothesis space adds arginine:ADMA ratios, Ang2:Tie2 ratios and glycocalyx-VEGF couplings.')


def main(quick=False):
    return compact.run_compact(
        HERE, M, index=20, seed=20261234,
        headline='Endothelial leak is a balance between junction resistance and inflammatory leak load',
        summary='A steady-state model of the microvascular barrier: shear and VEGF drive eNOS, ADMA and ROS oppose NO bioavailability, Ang2 antagonises Tie2 junction stabilisation, the glycocalyx shields the junction from VEGF, and histamine, IL-6 and ROS open the paracellular route.',
        mechanism=['eNOS activity = eNOS x shear Hill x Akt Hill x arginine : ADMA; NO bioavailability falls with ROS uncoupling', 'Tie2 signalling = Tie2 / (1 + 1.25 Ang2 Hill); junction = Hill(Tie2 signal, n = 2.0)', 'Barrier resistance = junction x glycocalyx shield x NO brake x albumin oncotic Hill', 'Leak load = VEGF x glycocalyx loss + histamine, IL-6, Ang2, ROS terms; readout: log permeability'],
        data_source='Steady-state endothelial barrier model (endothelium_model.py); 2,400 virtual microvessels',
        notes='eNOS/NO bioavailability, Ang2-Tie2 junction stability, glycocalyx shield and histamine/IL-6/ROS leak; hypothesis space adds arginine:ADMA ratios, Ang2:Tie2 ratios and glycocalyx-VEGF couplings.',
        complexity_penalty=0.003, quick=quick)


if __name__ == "__main__":
    main(quick="--quick" in sys.argv)
