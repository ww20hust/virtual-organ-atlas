"""Virtual Pancreatic Acinar Cell -- verifier-gated RSI over the structured twin of pancreas_model.py.

Run:  python 29_virtual_pancreatic_acinar/run_rsi.py  (add --quick for a 12-generation smoke run)
"""
from __future__ import annotations

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

from core import compact
import pancreas_model as M


def twin_spec():
    return compact.build_spec(M, notes='CCK/ACh Gq-Ca oscillations, supramaximal CCK plateau, zymogen exocytosis, secretin/CFTR ductal flush, premature trypsin activation with cathepsin B, NF-kB inflammation and autophagy; hypothesis space adds hinge-squared hyperstimulation and injury cascades.')


def main(quick=False):
    return compact.run_compact(
        HERE, M, index=29, seed=20261243,
        headline='Digestive enzyme output depends on oscillatory Ca²⁺ signalling; supramaximal CCK converts it to trypsin injury',
        summary='A steady-state model of a pancreatic acinar cell: physiological CCK and ACh drive apical Ca²⁺ oscillations and zymogen exocytosis, ductal secretin/CFTR flow washes enzymes out, while supramaximal CCK creates a sustained Ca²⁺ plateau that activates trypsinogen with cathepsin B, triggers NF-κB inflammation and is cleared by autophagy.',
        mechanism=['Gq drive = Hill(0.65 CCK + 0.55 ACh, n = 1.8); supramaximal excess = relu(CCK - 1.45)^1.5 suppresses oscillations into a plateau', 'Ca signal = IP3R x oscillation amplitude x (1 - 0.8 sigmoid(CCK - 1.45)) + plateau term', 'Exocytosis = Hill(Ca signal x 1.5, n = 2.3) x zymogen Hill; flush = Hill(0.5 secretin x CFTR + 0.45 HCO₃⁻)', 'Trypsin load = Hill(trypsin x cathepsin B x plateau) / autophagy; NF-κB from trypsin injury; readout: log enzyme'],
        data_source='Steady-state acinar secretion model (pancreas_model.py); 2,400 virtual acinar cells',
        notes='CCK/ACh Gq-Ca oscillations, supramaximal CCK plateau, zymogen exocytosis, secretin/CFTR ductal flush, premature trypsin activation with cathepsin B, NF-kB inflammation and autophagy; hypothesis space adds hinge-squared hyperstimulation and injury cascades.',
        complexity_penalty=0.003, quick=quick)


if __name__ == "__main__":
    main(quick="--quick" in sys.argv)
