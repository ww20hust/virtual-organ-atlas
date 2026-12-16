"""Virtual Articular Chondrocyte -- verifier-gated RSI over the structured twin of chondrocyte_model.py.

Run:  python 26_virtual_chondrocyte/run_rsi.py  (add --quick for a 12-generation smoke run)
"""
from __future__ import annotations

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

from core import compact
import chondrocyte_model as M


def twin_spec():
    return compact.build_spec(M, notes='TGF-β/IGF-1-SOX9 anabolism against IL-1β/TNF-α-induced MMP-13 and ADAMTS with TIMP-3 inhibition, load window, RUNX2 hypertrophy and senescence; hypothesis space adds load-window penalties, enzyme:TIMP ratios and SASP couplings.')


def main(quick=False):
    return compact.run_compact(
        HERE, M, index=26, seed=20261240,
        headline='Cartilage matrix balance is anabolic SOX9 signalling against MMP-13 and ADAMTS catabolism',
        summary='A steady-state model of an articular chondrocyte: TGF-β and IGF-1 sustain SOX9-driven matrix synthesis inside a physiological load window, while IL-1β/TNF-α-induced MMP-13 and ADAMTS-4/5 degrade collagen and aggrecan under TIMP-3 restraint; RUNX2 hypertrophy, senescence and overload shift the balance catabolic.',
        mechanism=['Inflammation = Hill(0.65 IL-1β + 0.55 TNF-α, n = 1.9) x senescence x age; hypertrophy = Hill(RUNX2 x (0.45 + 0.55 inflam))', 'Anabolic signal = TGF-β Hill x IGF Hill x SOX9 x (1 - 0.4 hypertrophy) / age', 'Load window = sigmoid((load - 0.45)/0.30) x exp(-0.65 relu(load - 1.45)^1.3)', 'Catabolism = Hill(MMP_act) + Hill(ADAMTS_act) with TIMP-3 = 0.30 + 0.85 TIMP; readout: log synthesis / degradation'],
        data_source='Steady-state cartilage matrix-turnover model (chondrocyte_model.py); 2,400 virtual chondrocytes',
        notes='TGF-β/IGF-1-SOX9 anabolism against IL-1β/TNF-α-induced MMP-13 and ADAMTS with TIMP-3 inhibition, load window, RUNX2 hypertrophy and senescence; hypothesis space adds load-window penalties, enzyme:TIMP ratios and SASP couplings.',
        complexity_penalty=0.003, quick=quick)


if __name__ == "__main__":
    main(quick="--quick" in sys.argv)
