"""Virtual Spermatozoon -- verifier-gated RSI over the structured twin of sperm_model.py.

Run:  python 23_virtual_sperm_motility/run_rsi.py  (add --quick for a 12-generation smoke run)
"""
from __future__ import annotations

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

from core import compact
import sperm_model as M


def twin_spec():
    return compact.build_spec(M, notes='CatSper/Slo3 calcium signalling, mitochondrial and glycolytic ATP, viscosity drag, ROS/lipid peroxidation and DNA fragmentation; hypothesis space adds pH sigmoids, viscosity power laws and zinc/CatSper couplings.')


def main(quick=False):
    return compact.run_compact(
        HERE, M, index=23, seed=20261237,
        headline='Progressive motility is flagellar beat drive shaped by ATP supply, viscosity and oxidative membrane damage',
        summary='A steady-state model of a spermatozoon: alkaline pH and progesterone open CatSper with Slo3 counter-current and zinc block, Ca²⁺ and ATP set flagellar beat frequency, viscosity drag and oxidative lipid peroxidation with DNA fragmentation reduce forward progress.',
        mechanism=['CatSper opening = Hill(CatSper x alkaline sigmoid x progesterone Hill x Slo3 Hill, n = 2.2), zinc-blocked', 'ATP availability = 0.55 mito Hill + 0.45 glycolysis Hill, reduced by lipid peroxidation and ROS', 'Beat = Hill(Ca signal x (0.35 + 0.85 ATP), n = 2.4); drag = 1 / (1 + 0.55 viscosity^1.35)', 'Membrane = exp(-LPO_eff); integrity = 1 - 0.55 Hill(SDF); readout: log(progressive motility % + 1)'],
        data_source='Steady-state sperm motility model (sperm_model.py); 2,400 virtual spermatozoa',
        notes='CatSper/Slo3 calcium signalling, mitochondrial and glycolytic ATP, viscosity drag, ROS/lipid peroxidation and DNA fragmentation; hypothesis space adds pH sigmoids, viscosity power laws and zinc/CatSper couplings.',
        complexity_penalty=0.003, quick=quick)


if __name__ == "__main__":
    main(quick="--quick" in sys.argv)
