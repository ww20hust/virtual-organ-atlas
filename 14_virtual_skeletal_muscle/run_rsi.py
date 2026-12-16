"""Virtual Skeletal Muscle Fibre -- verifier-gated RSI over the structured twin of muscle_model.py.

Run:  python 14_virtual_skeletal_muscle/run_rsi.py  (add --quick for a 12-generation smoke run)
"""
from __future__ import annotations

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

from core import compact
import muscle_model as M


def twin_spec():
    return compact.build_spec(M, notes='Excitation-contraction coupling: Ca transient x troponin sensitivity with Pi, acidosis, ATP, K-extracellular, ROS and perfusion brakes; hypothesis space adds Hill activations, excitability sigmoids and metabolic-load couplings.')


def main(quick=False):
    return compact.run_compact(
        HERE, M, index=14, seed=20261228,
        headline='Peak force is set by Ca-troponin activation against fatigue brakes that act multiplicatively',
        summary='A steady-state model of one motor-unit fibre: SR Ca²⁺ release and troponin C sensitivity set cooperative activation, while inorganic phosphate, acidosis, extracellular K⁺ excitability block, ATP depletion, ROS and perfusion limit cross-bridge force.',
        mechanism=['Ca transient amplitude = release x Q10 x pH suppression x perfusion-dependent store refill; effective sensitivity shifts with pH, Pi and ROS', 'Ca-troponin activation = Hill(n = 2.6) of amplitude over sensitivity', 'Fatigue brakes multiply: Pi/lactate brake, ATP supply gate, K⁺ excitability sigmoid (Na-channel inactivation), ROS brake, oxygen delivery', 'Readout: log peak tetanic force across 2,400 virtual motor-unit states'],
        data_source='Steady-state excitation-contraction model (muscle_model.py); 2,400 virtual motor-unit states',
        notes='Excitation-contraction coupling: Ca transient x troponin sensitivity with Pi, acidosis, ATP, K-extracellular, ROS and perfusion brakes; hypothesis space adds Hill activations, excitability sigmoids and metabolic-load couplings.',
        complexity_penalty=0.003, quick=quick)


if __name__ == "__main__":
    main(quick="--quick" in sys.argv)
