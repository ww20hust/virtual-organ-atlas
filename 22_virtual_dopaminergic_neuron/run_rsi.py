"""Virtual Dopaminergic Neuron -- verifier-gated RSI over the structured twin of dopamine_model.py.

Run:  python 22_virtual_dopaminergic_neuron/run_rsi.py  (add --quick for a 12-generation smoke run)
"""
from __future__ import annotations

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

from core import compact
import dopamine_model as M


def twin_spec():
    return compact.build_spec(M, notes='TH/AADC synthesis, VMAT2 vesicular loading, MAO-B/COMT catabolism, α-synuclein aggregation with proteasome and complex-I, ROS; hypothesis space adds α-synuclein logit switches, VMAT2 capacity and auto-oxidation hinges.')


def main(quick=False):
    return compact.run_compact(
        HERE, M, index=22, seed=20261236,
        headline='Synaptic dopamine release balances vesicular loading against α-synuclein and oxidative injury',
        summary='A steady-state model of a dopaminergic terminal: tyrosine and BH4 set TH flux, AADC makes dopamine, VMAT2 packages it into vesicles, MAO-B and COMT clear cytosolic DA, and α-synuclein aggregates under oxidative stress and low proteasomal clearance, impairing TH, VMAT2 and exocytosis.',
        mechanism=['α-synuclein aggregation = Hill(α-syn x (0.45 + 0.9 ROS) / (0.55 + 0.55 proteasome), n = 2.2)', 'TH = TH x tyrosine Hill x BH4 Hill x (1 - 0.45 aSyn) x (1 - 0.2 ROS); DA synthesis = AADC Hill(L-DOPA)', 'VMAT2 capacity = VMAT2 x (1 - 0.5 aSyn) x mitochondrial support; loading = Hill(DA synthesis)', 'Release = vesicular DA x exocytosis factor x catabolic balance; readout: log synaptic DA release'],
        data_source='Steady-state dopamine homeostasis model (dopamine_model.py); 2,400 virtual terminals',
        notes='TH/AADC synthesis, VMAT2 vesicular loading, MAO-B/COMT catabolism, α-synuclein aggregation with proteasome and complex-I, ROS; hypothesis space adds α-synuclein logit switches, VMAT2 capacity and auto-oxidation hinges.',
        complexity_penalty=0.003, quick=quick)


if __name__ == "__main__":
    main(quick="--quick" in sys.argv)
