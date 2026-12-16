"""Virtual Gastric Parietal Cell -- verifier-gated RSI over the structured twin of parietal_model.py.

Run:  python 25_virtual_gastric_parietal_cell/run_rsi.py  (add --quick for a 12-generation smoke run)
"""
from __future__ import annotations

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

from core import compact
import parietal_model as M


def twin_spec():
    return compact.build_spec(M, notes='Histamine cAMP and gastrin/ACh Ca-secretagogue arms with potentiation, somatostatin/PGE2 brakes, H+/K+-ATPase insertion switch, PPI inactivation, H. pylori and atrophy; hypothesis space adds synergistic cAMP x Ca, ion-supply and breakthrough terms.')


def main(quick=False):
    return compact.run_compact(
        HERE, M, index=25, seed=20261239,
        headline='Acid secretion follows a cooperative canalicular insertion switch and the PPI-inactivated pump',
        summary='A steady-state model of the gastric parietal cell: histamine (cAMP) and gastrin/acetylcholine (Ca²⁺) secretagogue arms converge with potentiation on the tubulovesicle insertion switch that places H⁺/K⁺-ATPase in the canaliculus, opposed by somatostatin and PGE₂ and limited by proton-pump inhibitors, H. pylori, atrophy and K⁺/Cl⁻ supply.',
        mechanism=['Histamine-cAMP and gastrin/ACh-Ca²⁺ arms combine as 0.42 cAMP + 0.40 Ca + 0.28 cAMP·Ca', 'Brakes: somatostatin and PGE₂ (PGE₂ amplified by H. pylori); insertion = Hill(drive x 1.35, n = 2.4)', 'Pump = HKA x (1 - 0.65 atrophy) x (1 - 0.82 PPI Hill) / H. pylori; ion = K Hill x Cl Hill', 'Flux = 2.6 pump x insertion x ion; acid saturates as 28 flux / (0.65 + flux); readout: log acid'],
        data_source='Steady-state acid-secretion model (parietal_model.py); 2,400 virtual parietal cells',
        notes='Histamine cAMP and gastrin/ACh Ca-secretagogue arms with potentiation, somatostatin/PGE2 brakes, H+/K+-ATPase insertion switch, PPI inactivation, H. pylori and atrophy; hypothesis space adds synergistic cAMP x Ca, ion-supply and breakthrough terms.',
        complexity_penalty=0.003, quick=quick)


if __name__ == "__main__":
    main(quick="--quick" in sys.argv)
