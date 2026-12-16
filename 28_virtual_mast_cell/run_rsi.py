"""Virtual Mast Cell -- verifier-gated RSI over the structured twin of mast_model.py.

Run:  python 28_virtual_mast_cell/run_rsi.py  (add --quick for a 12-generation smoke run)
"""
from __future__ import annotations

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

from core import compact
import mast_model as M


def twin_spec():
    return compact.build_spec(M, notes='FceRI cross-linking, Syk/Btk-PI3K-S1P proximal signalling, store-operated Ca influx, cooperative degranulation, lipid mediators and cytokines, SHIP-1/glucocorticoid/cromolyn brakes; hypothesis space adds clustering and SNARE switch curvature.')


def main(quick=False):
    return compact.run_compact(
        HERE, M, index=28, seed=20261242,
        headline='Degranulation is a cooperative Ca²⁺ switch downstream of allergen-clustered FcεRI',
        summary='A steady-state model of an allergic mast cell: multivalent allergen cross-links IgE–FcεRI, Lyn/Syk with Btk, PI3K and S1P amplify calcium entry, SHIP-1, glucocorticoids and cromolyn restrain it, and Ca²⁺ drives cooperative granule fusion plus de novo lipid mediators and cytokines.',
        mechanism=['Cross-linking = Hill(allergen x IgE x FcεRI, n = 2.6); proximal signal amplified by S1P/PI3K and Btk, braked by SHIP-1, cromolyn, glucocorticoid', 'Ca²⁺ signal = Hill(proximal x (0.9 + 0.55 Btk) x Ca-influx Hill, n = 2.4)', 'Degranulation = Hill(Ca²⁺ x (0.55 + 0.45 PI3K), n = 2.8); lipid mediators and cytokines follow proximal signal', 'Readout: log(2.2 degranulation + 0.55 lipid + 0.35 cytokine), attenuated by glucocorticoid'],
        data_source='Steady-state mast-cell activation model (mast_model.py); 2,400 virtual mast cells',
        notes='FceRI cross-linking, Syk/Btk-PI3K-S1P proximal signalling, store-operated Ca influx, cooperative degranulation, lipid mediators and cytokines, SHIP-1/glucocorticoid/cromolyn brakes; hypothesis space adds clustering and SNARE switch curvature.',
        complexity_penalty=0.003, quick=quick)


if __name__ == "__main__":
    main(quick="--quick" in sys.argv)
