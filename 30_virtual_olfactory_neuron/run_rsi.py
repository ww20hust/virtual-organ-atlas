"""Virtual Olfactory Sensory Neuron -- verifier-gated RSI over the structured twin of olfactory_model.py.

Run:  python 30_virtual_olfactory_neuron/run_rsi.py  (add --quick for a 12-generation smoke run)
"""
from __future__ import annotations

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

from core import compact
import olfactory_model as M


def twin_spec():
    return compact.build_spec(M, notes='Odorant-OR-G_olf-ACIII-cAMP-CNGA2-ANO2 cascade with GRK3 desensitisation, Ca-calmodulin and PDE1C termination, sustentacular support and mucus delivery; hypothesis space adds dual-conductance amplification and termination couplings.')


def main(quick=False):
    return compact.run_compact(
        HERE, M, index=30, seed=20261244,
        headline='Odorant current combines CNG Ca²⁺ influx with ANO2 Cl⁻ amplification under fast desensitisation',
        summary='A steady-state model of a ciliary olfactory neuron: odorant delivered by mucus flow binds OR and G_olf to activate ACIII, cAMP opens CNGA2 channels whose Ca²⁺ influx gates ANO2 Cl⁻ channels for most of the inward current, while GRK3/arrestin, Ca-calmodulin and PDE1C terminate and support cells maintain the ionic environment.',
        mechanism=['Odorant drive = Hill(odorant x OR affinity x mucus x support, n = 1.7); active complex with GRK3 desensitisation', 'cAMP = (0.20 baseline + 1.55 ACIII x active) x desens / (0.35 + 0.85 PDE1C x Ca Hill)', 'CNG open = Hill(cAMP x 1.25, n = 2.2) x Ca-calmodulin feedback; Ca current = CNG x CNGA2 x support', 'ANO2 = ANO2 x Hill(Ca current, n = 1.9) x support; current = 0.55 CNG + 0.85 ANO2; readout: log current'],
        data_source='Steady-state olfactory transduction model (olfactory_model.py); 2,400 virtual sensory neurons',
        notes='Odorant-OR-G_olf-ACIII-cAMP-CNGA2-ANO2 cascade with GRK3 desensitisation, Ca-calmodulin and PDE1C termination, sustentacular support and mucus delivery; hypothesis space adds dual-conductance amplification and termination couplings.',
        complexity_penalty=0.003, quick=quick)


if __name__ == "__main__":
    main(quick="--quick" in sys.argv)
