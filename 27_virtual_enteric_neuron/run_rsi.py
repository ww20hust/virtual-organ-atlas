"""Virtual Enteric Neuron Circuit -- verifier-gated RSI over the structured twin of enteric_model.py.

Run:  python 27_virtual_enteric_neuron/run_rsi.py  (add --quick for a 12-generation smoke run)
"""
from __future__ import annotations

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

from core import compact
import enteric_model as M


def twin_spec():
    return compact.build_spec(M, notes='Peristaltic reflex: stretch-IPAN afferents, ascending ACh/substance P excitation, descending NO/VIP inhibition, ICC pacing, glia, opioid brake and inflammation; hypothesis space adds excitation:inhibition ratios, opioid logit switches and ICC couplings.')


def main(quick=False):
    return compact.run_compact(
        HERE, M, index=27, seed=20261241,
        headline='Colonic propulsion balances ascending cholinergic excitation against descending nitrergic inhibition',
        summary='A steady-state model of a myenteric reflex arc: stretch activates IPAN afferents, interneurons drive ascending ACh/M3 and substance P/NK1R excitation and descending NO/nNOS and VIP inhibition, ICC slow waves pace smooth-muscle excitability, and opioids and inflammation brake the relay.',
        mechanism=['Afferent = Hill(stretch x IPAN x glia support, n = 2.0); synaptic brake = opioid Hill x inflammation', 'Interneuron relay = Hill(afferent x 1.4 x brake, n = 2.0); excit = Hill(ACh x M3 + 0.55 substance P x NK1R, n = 2.2)', 'Inhibition = 0.55 Hill(nNOS x descending) + 0.45 Hill(VIP x descending); pace = 0.35 + 0.75 Hill(ICC)', 'Drive = excit x pace / (1 + 1.5 inhib); force = Hill(drive x 1.6, n = 2.4); readout: log force'],
        data_source='Steady-state enteric reflex model (enteric_model.py); 2,400 virtual reflex arcs',
        notes='Peristaltic reflex: stretch-IPAN afferents, ascending ACh/substance P excitation, descending NO/VIP inhibition, ICC pacing, glia, opioid brake and inflammation; hypothesis space adds excitation:inhibition ratios, opioid logit switches and ICC couplings.',
        complexity_penalty=0.003, quick=quick)


if __name__ == "__main__":
    main(quick="--quick" in sys.argv)
