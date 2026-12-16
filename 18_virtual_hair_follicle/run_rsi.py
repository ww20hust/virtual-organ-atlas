"""Virtual Hair Follicle -- verifier-gated RSI over the structured twin of hair_model.py.

Run:  python 18_virtual_hair_follicle/run_rsi.py  (add --quick for a 12-generation smoke run)
"""
from __future__ import annotations

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

from core import compact
import hair_model as M


def twin_spec():
    return compact.build_spec(M, notes='Anagen/telogen switch: Wnt versus BMP + TGF-β with DHT-AR induction of TGF-β/DKK1, IGF-1/FGF7/VEGF growth support, inflammation and ROS; hypothesis space adds Hill(n=3) ratios, androgen couplings and telogen terms.')


def main(quick=False):
    return compact.run_compact(
        HERE, M, index=18, seed=20261232,
        headline='The hair cycle is a cooperative switch: Wnt must outrun BMP and androgen-induced TGF-β and DKK1',
        summary='A steady-state model of a hair follicle: dermal-papilla Wnt signalling opposes BMP tone to open a cooperative (n = 3) anagen gate, while DHT through the androgen receptor induces TGF-β and DKK1 that push catagen; IGF-1, FGF7 and VEGF support growth, and inflammation and ROS drive telogen.',
        mechanism=['Androgen drive = Hill(DHT x AR); it scales TGF-β and DKK1; BMP tone rises with age and falls with Wnt', 'Anagen gate = Hill(n = 3) of free Wnt / (0.55 + BMP_eff + 0.9 TGF-β_eff)', 'Growth inside anagen = Hill(IGF-1 + FGF7 + VEGF) with ROS and inflammation penalties', 'Readout: log hair growth index (anagen x growth) / age factor'],
        data_source='Steady-state hair-cycle switch model (hair_model.py); 2,400 virtual follicles',
        notes='Anagen/telogen switch: Wnt versus BMP + TGF-β with DHT-AR induction of TGF-β/DKK1, IGF-1/FGF7/VEGF growth support, inflammation and ROS; hypothesis space adds Hill(n=3) ratios, androgen couplings and telogen terms.',
        complexity_penalty=0.003, quick=quick)


if __name__ == "__main__":
    main(quick="--quick" in sys.argv)
