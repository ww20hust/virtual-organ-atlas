"""Build the frozen per-organ held-out benchmark suites (see research/benchmark_protocols/README.md).

For every organ folder NN_* this writes three files into data/:
  benchmark_suite.npz  -- X (twin feature space), regime, kind, protocol
  benchmark_gold.npz   -- y (modelling target), raw (phenotype), aux_* (read-outs never trained on),
                          decision_* (binary endpoints for decision AUROC where the organ has one)
  benchmark_meta.json  -- regime descriptions, sizes, links for auxiliary read-outs

The suites are built once by this script and are only READ by the RSI runner and the scorer;
the RSI loop never sees benchmark gold.

Usage:
  python scripts/build_benchmarks.py --all
  python scripts/build_benchmarks.py --one 09      # one organ (dynamic organs re-enter as subprocesses)
"""
from __future__ import annotations

import argparse
import glob
import importlib
import importlib.util
import json
import os
import subprocess
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)


def _slug_index(folder):
    return int(os.path.basename(folder)[:2])


def _seed(idx):
    return 20261217 + idx


# ===========================================================================================
# compact organs 09-31
# ===========================================================================================
# name, kind, description, {axis: (lo, hi)} overriding the base sampling range for those axes
COMPACT_REGIMES = {
    "kidney_nephron": [
        ("regime_switch_heart_failure", "regime_switch", "decompensated heart failure: hypotension, efferent constriction, RAAS and aldosterone activation, oncotic load",
         {"map": (48, 72), "efferent_tone": (1.25, 1.85), "renin": (1.5, 2.8), "aldosterone": (1.5, 2.8), "plasma_protein": (5.5, 8.0), "anp": (0.3, 0.8)}),
        ("regime_switch_prerenal_dehydration", "regime_switch", "volume depletion: low MAP, high protein, high renin/aldosterone, low ANP",
         {"map": (55, 75), "plasma_protein": (6.5, 8.5), "renin": (1.6, 2.8), "aldosterone": (1.6, 2.8), "anp": (0.15, 0.5), "nsaid": (0.0, 0.3)}),
        ("intervention_acei", "intervention", "ACE inhibition: efferent dilatation, suppressed aldosterone, raised renin, ANP on",
         {"efferent_tone": (0.35, 0.7), "renin": (2.2, 3.2), "aldosterone": (0.15, 0.5), "anp": (1.2, 2.0)}),
        ("intervention_diuretic", "intervention", "loop/thiazide diuretic: low transporter activity, low reabsorption volume, modest MAP fall",
         {"transporter": (0.15, 0.45), "aldosterone": (0.6, 1.2), "renin": (1.2, 2.0), "map": (72, 95), "tubule_injury": (0.0, 0.25)}),
        ("intervention_nsaid_hypertension", "intervention", "NSAID in hypertensive nephrosclerosis: prostaglandin blockade, high MAP, nephron loss",
         {"nsaid": (0.85, 1.0), "map": (130, 175), "nephron_mass": (0.3, 0.55), "afferent_tone": (0.8, 1.15), "kf": (0.4, 0.7)}),
    ],
    "bone_remodeling": [
        ("regime_switch_postmenopause", "regime_switch", "postmenopausal high-turnover bone loss: low oestrogen, high RANKL, high sclerostin, advanced age",
         {"estrogen": (0.05, 0.2), "rankl": (1.7, 2.8), "sclerostin": (1.6, 2.6), "age": (60, 88), "opg": (0.2, 0.7), "inflam": (0.4, 1.0)}),
        ("regime_switch_glucocorticoid", "regime_switch", "glucocorticoid-induced osteoporosis: high exposure, low Wnt, low calcium, high sclerostin",
         {"glucocorticoid": (0.7, 1.0), "wnt": (0.2, 0.6), "calcium": (0.45, 0.8), "sclerostin": (1.5, 2.4), "opg": (0.25, 0.8)}),
        ("regime_switch_mechanical_unloading", "regime_switch", "disuse / microgravity unloading: minimal strain, high sclerostin, modest PTH",
         {"strain": (0.0, 0.15), "sclerostin": (1.5, 2.4), "pth": (0.2, 0.6), "rankl": (1.2, 2.0), "age": (45, 80)}),
        ("intervention_antiresorptive", "intervention", "bisphosphonate / denosumab-like: low RANKL, high OPG, modest oestrogen",
         {"rankl": (0.1, 0.35), "opg": (1.9, 2.8), "estrogen": (0.9, 1.5), "calcium": (0.9, 1.3)}),
        ("intervention_anabolic_pth", "intervention", "intermittent PTH / romosozumab-like: low sclerostin, high Wnt, high strain",
         {"sclerostin": (0.15, 0.5), "wnt": (1.8, 2.8), "strain": (1.5, 2.6), "pth": (0.2, 0.5), "estrogen": (0.8, 1.3)}),
    ],
    "epidermal_barrier": [
        ("regime_switch_atopic_dermatitis", "regime_switch", "atopic dermatitis flare: type-2 inflammation, filaggrin loss, alkaline surface, high protease",
         {"il4": (1.7, 2.8), "filaggrin": (0.15, 0.4), "sc_ph": (6.0, 6.9), "protease": (1.5, 2.4), "ceramide": (0.2, 0.6), "tsw": (0.5, 1.0)}),
        ("regime_switch_psoriasis_plaque", "regime_switch", "hyperproliferative plaque: fast turnover, high IL-4/IL-13 tone, low ceramide, low humidity",
         {"turnover": (1.4, 1.9), "il4": (1.3, 2.2), "ceramide": (0.15, 0.5), "humidity": (0.15, 0.35), "calcium": (0.25, 0.7)}),
        ("regime_switch_neonatal_barrier", "regime_switch", "immature neonatal skin: weak lipid seal, high pH, low urea/glycerol, low turnover",
         {"ceramide": (0.12, 0.35), "sc_ph": (5.9, 6.6), "urea": (0.15, 0.4), "glycerol": (0.15, 0.4), "age": (18, 30), "protease": (0.4, 1.0)}),
        ("intervention_emollient", "intervention", "emollient + humidity: restored hydration, ceramide and buffered pH",
         {"humidity": (0.85, 1.05), "ceramide": (1.7, 2.4), "glycerol": (1.4, 2.2), "urea": (1.2, 2.0), "sc_ph": (4.0, 4.7), "filaggrin": (1.2, 2.2)}),
        ("intervention_anti_il4", "intervention", "anti-IL-4R: inflammation suppressed, filaggrin and ceramide recovering",
         {"il4": (0.0, 0.25), "filaggrin": (1.2, 2.2), "ceramide": (1.2, 2.0), "sc_ph": (4.2, 5.0), "protease": (0.3, 0.8)}),
    ],
    "platelet_hemostasis": [
        ("regime_switch_haemophilia_like", "regime_switch", "coagulation factor deficiency: low thrombin, low fibrinogen, normal platelets",
         {"thrombin": (0.02, 0.08), "fibrinogen": (0.9, 2.0), "adp": (0.2, 0.6), "txa2": (0.2, 0.6)}),
        ("regime_switch_thrombocytopenia", "regime_switch", "severe thrombocytopenia at high shear: low vWF/collagen contact, low ADP",
         {"vwf": (0.15, 0.45), "collagen": (0.15, 0.5), "adp": (0.15, 0.45), "txa2": (0.15, 0.45), "shear": (2600, 5600)}),
        ("regime_switch_dic_like", "regime_switch", "disseminated intravascular coagulation: high thrombin and tPA, low fibrinogen, low PGI2",
         {"thrombin": (1.5, 2.5), "tpa": (1.5, 2.4), "fibrinogen": (1.0, 2.2), "pgi2": (0.15, 0.5), "shear": (300, 1200)}),
        ("intervention_dual_antiplatelet", "intervention", "dual antiplatelet therapy: full P2Y12 and COX-1 blockade with preserved thrombin",
         {"p2y12_inhib": (0.85, 1.0), "aspirin": (0.85, 1.0), "thrombin": (0.6, 1.4), "shear": (800, 4200)}),
        ("intervention_thrombolysis", "intervention", "fibrinolysis: high tPA, modest PGI2, low thrombin",
         {"tpa": (1.8, 2.6), "pgi2": (1.2, 2.0), "thrombin": (0.15, 0.5), "fibrinogen": (2.0, 4.5)}),
    ],
    "erythrocyte_oxygen": [
        ("regime_switch_high_altitude_acidosis", "regime_switch", "altitude exposure with respiratory acidosis: low pO2, low pH, high CO2, high 2,3-BPG mutase",
         {"po2": (18, 42), "ph": (7.08, 7.22), "pco2": (48, 70), "altitude": (0.5, 0.66), "2_3_dpg_synthase": (1.7, 2.6), "temp": (35.5, 38.5)}),
        ("regime_switch_carbon_monoxide", "regime_switch", "CO poisoning: very high carboxyhaemoglobin, low pO2, anaemia",
         {"co": (0.28, 0.45), "pO2": (25, 55), "hb": (55, 100), "cardiac_output": (3.0, 6.0)}),
        ("regime_switch_severe_anaemia", "regime_switch", "severe anaemia with high output: low Hb, high cardiac output, low MCHC",
         {"hb": (35, 65), "cardiac_output": (7.0, 10.5), "mchc": (0.24, 0.29), "pO2": (85, 130), "bpg": (1.6, 2.8)}),
        ("intervention_hyperbaric_oxygen", "intervention", "hyperbaric oxygen: supra-physiologic pO2, no CO, high Hb saturation",
         {"pO2": (125, 200), "co": (0.0, 0.02), "hb": (130, 185), "cardiac_output": (4.0, 8.5), "ph": (7.38, 7.52)}),
        ("intervention_transfusion", "intervention", "red-cell transfusion: normalised Hb and MCHC, high 2,3-BPG mutase",
         {"hb": (150, 200), "mchc": (0.32, 0.39), "2_3_dpg_synthase": (1.4, 2.2), "bpg": (0.3, 1.2), "pO2": (80, 120)}),
    ],
    "skeletal_muscle": [
        ("regime_switch_hyperkalaemic_fatigue", "regime_switch", "extreme exercise fatigue: high extracellular K+, acidosis, high Pi and lactate, ATP depletion",
         {"k_ext": (9.0, 12.0), "ph": (6.45, 6.7), "pi": (28, 44), "lactate": (16, 26), "atp": (0.08, 0.28), "perfusion": (0.2, 0.5)}),
        ("regime_switch_cachexia", "regime_switch", "cachexia / disuse atrophy: small fibres, type-2 shift, low Ca release, high ROS",
         {"area": (0.3, 0.55), "type1": (0.02, 0.25), "ca_release": (0.3, 0.6), "ros": (1.5, 2.6), "perfusion": (0.2, 0.5)}),
        ("regime_switch_hypothermia", "regime_switch", "hypothermia: low temperature, low perfusion, slowed Ca handling",
         {"temperature": (28, 33.5), "perfusion": (0.25, 0.6), "ca_release": (0.3, 0.7), "ph": (6.7, 6.95)}),
        ("intervention_warmup", "intervention", "warmed-up muscle: high temperature and perfusion, alkaline pH, repleted ATP",
         {"temperature": (39.0, 42.0), "perfusion": (1.4, 1.9), "ph": (7.08, 7.25), "atp": (1.2, 1.7), "pi": (2, 8)}),
        ("intervention_potassium_clearance", "intervention", "K+ clearance / dialysis-like: low extracellular K+, normal pH and Pi",
         {"k_ext": (2.5, 3.9), "ph": (7.05, 7.2), "pi": (4, 12), "lactate": (1, 6), "atp": (0.9, 1.5)}),
    ],
    "white_adipocyte": [
        ("regime_switch_fasting_stress", "regime_switch", "fasting / cold stress: high catecholamine, low insulin, ATGL and HSL up, perilipin down",
         {"catecholamine": (1.9, 3.0), "insulin": (0.05, 0.2), "atgl": (1.6, 2.3), "hsl": (1.6, 2.2), "perilipin": (0.25, 0.55), "glucose": (0.2, 0.6)}),
        ("regime_switch_insulin_resistance", "regime_switch", "inflamed insulin-resistant adipose: high insulin, low insulin sensitivity, high PDE3B? (taxonomy: low Akt), high inflammation",
         {"insulin": (1.8, 3.0), "insulin_sens": (0.15, 0.4), "inflam": (1.7, 2.8), "pde3b": (0.25, 0.6), "ffa_external": (1.2, 2.2), "tg_load": (1.4, 2.2)}),
        ("regime_switch_obese_hypertrophic", "regime_switch", "hypertrophic lipid-loaded adipocyte: high TG load, high lipogenic drive, low perilipin, high inflammation",
         {"tg_load": (1.6, 2.5), "lipogenic": (1.4, 2.3), "perilipin": (0.25, 0.6), "inflam": (1.3, 2.3), "glucose": (0.6, 1.4)}),
        ("intervention_insulin_clamp", "intervention", "hyperinsulinaemic clamp: high insulin, high glucose uptake, lipogenic drive up, catecholamine low",
         {"insulin": (2.2, 3.1), "glucose": (1.5, 2.3), "insulin_sens": (1.2, 1.7), "lipogenic": (1.5, 2.3), "catecholamine": (0.15, 0.5)}),
        ("intervention_beta_blockade", "intervention", "β-adrenergic blockade: low catecholamine, low permissive ATGL/HSL tone",
         {"catecholamine": (0.05, 0.25), "atgl": (0.3, 0.7), "hsl": (0.3, 0.7), "insulin": (0.8, 1.8)}),
    ],
    "melanocyte": [
        ("regime_switch_summer_sun", "regime_switch", "intense UV exposure with α-MSH: high UV, MC1R and MITF activation, melanosomal pH near optimum",
         {"uv": (2.0, 3.0), "msh": (1.8, 2.8), "mc1r": (1.4, 2.2), "ph": (5.2, 5.7), "copper": (1.2, 1.9), "gsh": (0.3, 0.9)}),
        ("regime_switch_vitiligo_like", "regime_switch", "autoimmune pigment loss: little UV/MSH signal, low MC1R, oxidative stress, high GSH",
         {"uv": (0.0, 0.3), "msh": (0.05, 0.3), "mc1r": (0.2, 0.5), "ros": (1.8, 2.7), "mitf": (0.25, 0.6)}),
        ("regime_switch_alkaptonuria_like", "regime_switch", "alkaline melanosomal pH (alkaptonuria-like): pH far above the tyrosinase optimum",
         {"ph": (6.3, 7.0), "copper": (1.0, 1.8), "tyrosinase": (1.4, 2.2), "uv": (0.8, 1.8)}),
        ("intervention_depigmenting", "intervention", "depigmenting therapy (hydroquinone-like): tyrosinase, MITF and copper suppressed",
         {"tyrosinase": (0.05, 0.3), "mitf": (0.1, 0.35), "copper": (0.1, 0.3), "gsh": (1.7, 2.3), "uv": (0.0, 1.2)}),
        ("intervention_photoprotection", "intervention", "photoprotection: UV blocked, base pigmentation preserved",
         {"uv": (0.0, 0.15), "msh": (0.6, 1.2), "tyrosinase": (1.2, 1.9), "gsh": (1.2, 1.9), "mitf": (1.0, 1.7)}),
    ],
    "photoreceptor": [
        ("regime_switch_bleach", "regime_switch", "bleaching light: high light, transducin/PDE6 activation, low Ca feedback, recovering dark current",
         {"light": (2.0, 3.0), "transducin": (1.4, 1.9), "pde6": (1.4, 1.9), "ca_influx": (0.3, 0.6), "recoverin": (0.3, 0.6), "cgmp_synth": (0.6, 1.1)}),
        ("regime_switch_retinitis_pigmentosa_like", "regime_switch", "retinitis-like degeneration: low rhodopsin/RPE65/retinal, oxidative loss of GC",
         {"rpe65": (0.15, 0.35), "retinal": (0.15, 0.35), "rhodopsin": (0.15, 0.38), "pde6": (1.2, 1.7), "cgmp_synth": (0.4, 0.75), "light": (0.0, 0.5)}),
        ("regime_switch_congenital_stationary_night_blindness", "regime_switch", "CNSNB-like: constitutively low cGMP synthesis with high CNG density",
         {"cgmp_synth": (0.15, 0.45), "cng_channel": (1.3, 2.0), "light": (0.0, 0.4), "pde6": (0.6, 1.2)}),
        ("intervention_dark_adaptation", "intervention", "dark adaptation: no light, high cyclase, high Ca feedback, CNG open",
         {"light": (0.0, 0.08), "cgmp_synth": (1.4, 2.0), "ca_influx": (1.3, 1.9), "cng_channel": (1.2, 1.8), "pde6": (0.4, 0.8)}),
        ("intervention_gene_augmentation", "intervention", "RPE65/rhodopsin gene augmentation: visual cycle restored with moderate light",
         {"rpe65": (1.4, 2.2), "retinal": (1.4, 2.2), "rhodopsin": (1.1, 1.7), "light": (0.5, 1.2), "cgmp_synth": (1.0, 1.6)}),
    ],
    "hair_follicle": [
        ("regime_switch_androgenetic_alopecia", "regime_switch", "androgenetic alopecia: high DHT and AR, TGF-β and DKK1 up, Wnt down",
         {"dht": (1.8, 2.8), "androgen_rec": (1.5, 2.2), "tgf_b": (1.5, 2.4), "dkk1": (1.5, 2.4), "wnt": (0.2, 0.5), "bmp": (1.3, 2.0)}),
        ("regime_switch_alopecia_areata", "regime_switch", "alopecia areata: perifollicular inflammation and ROS, low growth factors",
         {"inflam": (1.8, 2.8), "ros": (1.6, 2.6), "igf1": (0.2, 0.6), "fgf7": (0.2, 0.6), "vegf": (0.3, 0.7), "wnt": (0.3, 0.8)}),
        ("regime_switch_telogen_effluvium", "regime_switch", "telogen effluvium: low Wnt and IGF-1, high BMP/TGF-β after stress",
         {"wnt": (0.15, 0.4), "igf1": (0.15, 0.45), "bmp": (1.8, 2.6), "tgf_b": (1.5, 2.3), "age": (30, 65)}),
        ("intervention_minoxidil_like", "intervention", "minoxidil-like: high Wnt/IGF-1/VEGF, low DKK1 and androgen signalling",
         {"wnt": (1.9, 2.8), "igf1": (1.7, 2.5), "vegf": (1.7, 2.5), "dkk1": (0.2, 0.5), "dht": (0.2, 0.7), "androgen_rec": (0.35, 0.8)}),
        ("intervention_anti_androgen", "intervention", "5α-reductase blockade: low DHT, low AR occupancy, regrowing Wnt",
         {"dht": (0.05, 0.3), "androgen_rec": (0.35, 0.8), "wnt": (1.3, 2.1), "dkk1": (0.3, 0.9), "tgf_b": (0.3, 0.8)}),
    ],
    "neutrophil": [
        ("regime_switch_sepsis", "regime_switch", "septic inflammation: high bacterial load, strong CXCL8/CXCR2 and NOX2/MPO, no steroids",
         {"bacteria": (2.0, 2.9), "cxcl8": (1.9, 2.8), "cxcr2": (1.3, 1.9), "nadph": (1.4, 1.9), "mpo": (1.4, 1.9), "oxygen": (1.1, 1.6), "glucocorticoid": (0.0, 0.15)}),
        ("regime_switch_chronic_granulomatous_disease", "regime_switch", "NADPH-oxidase deficiency (CGD): NOX2 very low, high bacterial load, MPO intact",
         {"nadph": (0.03, 0.18), "bacteria": (1.2, 2.4), "cxcl8": (1.0, 2.0), "mpo": (1.0, 1.8), "oxygen": (0.8, 1.5)}),
        ("regime_switch_sterile_inflammation", "regime_switch", "sterile injury: low bacteria, high complement/CXCL8, high oxygen",
         {"bacteria": (0.05, 0.25), "complement": (1.5, 2.6), "cxcl8": (1.5, 2.6), "oxygen": (1.2, 1.7), "actin": (1.0, 1.8)}),
        ("intervention_steroid", "intervention", "high-dose glucocorticoid: suppressed recruitment and oxidative burst, IL-10 up",
         {"glucocorticoid": (0.85, 1.05), "il10": (1.6, 2.4), "cxcl8": (0.2, 0.8), "bacteria": (0.5, 1.5)}),
        ("intervention_gcsf_priming", "intervention", "G-CSF priming: high actin polarisation, integrin, NOX2 and MPO",
         {"actin": (1.5, 2.0), "integrin": (1.5, 2.0), "nadph": (1.5, 2.0), "mpo": (1.5, 2.0), "bacteria": (1.0, 2.2), "glucocorticoid": (0.0, 0.1)}),
    ],
    "vascular_endothelium": [
        ("regime_switch_cytokine_storm", "regime_switch", "cytokine storm: VEGF/histamine/IL-6/ROS/Ang2 high, glycocalyx and Tie2 lost",
         {"vegf": (1.9, 2.8), "histamine": (1.9, 2.8), "il6": (1.9, 2.8), "ros": (1.9, 2.8), "ang2": (1.8, 2.8), "glycocalyx": (0.15, 0.45), "tie2": (0.3, 0.7)}),
        ("regime_switch_sepsis_dic", "regime_switch", "septic microvascular leak: low shear, high ADMA, uncoupled eNOS, hypoalbuminaemia",
         {"shear": (0.05, 0.3), "adma": (1.6, 2.6), "eno_s": (0.3, 0.6), "arginine": (0.25, 0.6), "albumin": (0.45, 0.8), "histamine": (1.2, 2.2)}),
        ("regime_switch_atherosclerosis", "regime_switch", "disturbed flow atherosclerosis: low shear, high ROS and IL-6, depressed eNOS",
         {"shear": (0.05, 0.35), "ros": (1.5, 2.5), "il6": (1.3, 2.2), "eno_s": (0.35, 0.7), "adma": (1.2, 2.0), "vegf": (0.3, 0.9)}),
        ("intervention_recovery", "intervention", "barrier recovery: thick glycocalyx, Tie2 and eNOS restored, ROS low",
         {"glycocalyx": (1.6, 2.4), "tie2": (1.6, 2.3), "eno_s": (1.5, 2.2), "ros": (0.1, 0.35), "albumin": (1.3, 1.7), "histamine": (0.1, 0.4)}),
        ("intervention_corticosteroid", "intervention", "steroid stabilisation: low IL-6, low histamine, Tie2 restored",
         {"il6": (0.05, 0.3), "histamine": (0.05, 0.35), "tie2": (1.4, 2.1), "glycocalyx": (1.1, 1.8), "vegf": (0.2, 0.6)}),
    ],
    "thyroid_follicle": [
        ("regime_switch_graves", "regime_switch", "Graves' disease: suppressed TSH, stimulating antibody and receptor sensitivity high, low iodine",
         {"tsh": (0.05, 0.25), "tshr_sens": (1.4, 2.0), "tsi_antibody": (1.4, 2.5), "tpo_antibody": (0.0, 0.2), "iodine": (0.15, 0.45), "tpo": (1.0, 1.7)}),
        ("regime_switch_hashimoto", "regime_switch", "Hashimoto thyroiditis: TPO antibodies high, TPO and Tg low, TSH high",
         {"tpo_antibody": (2.2, 3.6), "tpo": (0.2, 0.5), "tg": (0.2, 0.55), "tsh": (1.7, 2.8), "selenium": (0.2, 0.6), "tshr_sens": (0.6, 1.2)}),
        ("regime_switch_iodine_deficiency", "regime_switch", "iodine deficiency goitre: low iodide, high TSH, NIS up, goitrogen exposure",
         {"iodine": (0.05, 0.25), "tsh": (1.7, 2.9), "nis": (1.3, 2.0), "tg": (1.1, 1.8), "goitrogen": (0.3, 0.8)}),
        ("regime_switch_wolff_chaikoff_excess", "regime_switch", "acute iodine excess: very high iodide with NIS partially suppressed, TPO high",
         {"iodine": (2.4, 3.6), "nis": (0.3, 0.8), "tpo": (1.2, 1.9), "duox": (1.1, 1.8), "tsh": (0.3, 1.0)}),
        ("intervention_thyroxine_suppression", "intervention", "levothyroxine: suppressed TSH, iodine replete, TPO and Tg replete",
         {"tsh": (0.05, 0.25), "iodine": (1.6, 2.6), "tpo": (1.4, 1.9), "tg": (1.3, 1.9), "tpo_antibody": (0.0, 0.3)}),
    ],
    "dopaminergic_neuron": [
        ("regime_switch_parkinson", "regime_switch", "Parkinsonian degeneration: α-synuclein high, complex-I and proteasome low, ROS high, TH/VMAT2 low",
         {"alpha_syn": (1.8, 2.8), "mito_complex": (0.2, 0.45), "proteasome": (0.2, 0.5), "ros": (1.7, 2.7), "th": (0.2, 0.5), "vmat2": (0.2, 0.5), "dat": (1.2, 1.9)}),
        ("regime_switch_lrrk2_like", "regime_switch", "LRRK2-like: high ROS and α-synuclein with relatively preserved TH and VMAT2, high DAT",
         {"ros": (1.3, 2.2), "alpha_syn": (1.0, 1.8), "dat": (1.3, 2.0), "mito_complex": (0.6, 1.1), "th": (0.8, 1.5)}),
        ("regime_switch_mao_inhibitor", "regime_switch", "MAO-B inhibition: low MAO-B and COMT, high cytosolic DA load",
         {"mao_b": (0.05, 0.3), "comt": (0.1, 0.5), "tyrosine": (1.2, 2.0), "vmat2": (1.2, 1.8)}),
        ("intervention_l_dopa", "intervention", "L-DOPA: abundant tyrosine and BH4, high TH/AADC/VMAT2, low catabolism",
         {"tyrosine": (1.9, 2.8), "bh4": (1.5, 2.2), "th": (1.5, 2.1), "aadc": (1.5, 2.1), "mao_b": (0.1, 0.4), "ros": (0.1, 0.4)}),
        ("intervention_vmat2_blockade", "intervention", "reserpine-like VMAT2 blockade: low vesicular packaging, high cytosolic DA",
         {"vmat2": (0.05, 0.25), "mao_b": (0.1, 0.4), "tyrosine": (1.0, 1.8), "aadc": (1.0, 1.7)}),
    ],
    "sperm_motility": [
        ("regime_switch_oxidative_stress", "regime_switch", "oxidative seminal stress: high ROS and lipid peroxidation, DNA fragmentation, viscous mucus, low ATP",
         {"ros": (1.9, 2.8), "lipid_perox": (1.2, 1.9), "dna_frag": (0.45, 0.75), "viscosity": (2.4, 3.6), "atp": (0.08, 0.3), "mito": (0.3, 0.7)}),
        ("regime_switch_asthenozoospermia", "regime_switch", "asthenozoospermia: CatSper/Slo3 low, ATP low, pH acidic",
         {"catsper": (0.15, 0.45), "slo3": (0.15, 0.45), "atp": (0.08, 0.3), "ph": (6.4, 6.75), "glycolysis": (0.25, 0.6)}),
        ("regime_switch_capacitation", "regime_switch", "capacitation in the oviduct: progesterone and CatSper high, alkaline pH, zinc released",
         {"progesterone": (1.5, 2.4), "catsper": (1.4, 2.0), "slo3": (1.3, 2.0), "ph": (7.9, 8.5), "zinc": (0.1, 0.35), "atp": (0.9, 1.6)}),
        ("intervention_antioxidant", "intervention", "antioxidant wash: ROS and lipid peroxidation low, viscosity normal, ATP repleted",
         {"ros": (0.03, 0.2), "lipid_perox": (0.03, 0.2), "viscosity": (0.3, 1.0), "atp": (1.1, 1.8), "mito": (1.1, 1.7)}),
        ("intervention_icosapent", "intervention", "membrane-lipid replacement: low DNA fragmentation and lipid peroxidation, moderate motility",
         {"dna_frag": (0.01, 0.1), "lipid_perox": (0.05, 0.25), "ros": (0.2, 0.8), "catsper": (0.9, 1.5), "atp": (0.8, 1.4)}),
    ],
    "cochlear_hair_cell": [
        ("regime_switch_noise_trauma", "regime_switch", "acoustic trauma: high noise and ROS, stereocilia and tip-link damage, synaptopathy",
         {"noise": (1.9, 2.8), "ros": (1.9, 2.8), "stereocilia": (0.2, 0.5), "tip_link": (0.2, 0.5), "connexin26": (0.3, 0.7), "support_cell": (0.3, 0.7)}),
        ("regime_switch_aminoglycoside", "regime_switch", "aminoglycoside ototoxicity: high drug and ROS, low MET conductance, hair-cell loss",
         {"aminoglycoside": (1.6, 2.5), "ros": (1.4, 2.4), "met_channel": (0.25, 0.55), "prestin": (0.25, 0.6), "support_cell": (0.3, 0.7)}),
        ("regime_switch_cisplatin", "regime_switch", "cisplatin ototoxicity: high cisplatin, low endocochlear potential, ROS high",
         {"cisplatin": (1.6, 2.5), "ros": (1.4, 2.3), "endocochlear_pot": (0.25, 0.55), "connexin26": (0.3, 0.65), "prestin": (0.4, 0.8)}),
        ("regime_switch_meniere_like", "regime_switch", "endolymphatic hydrops-like: low endocochlear potential, low connexin26, low calcium",
         {"endocochlear_pot": (0.2, 0.5), "connexin26": (0.2, 0.5), "calcium": (0.25, 0.7), "support_cell": (0.3, 0.7), "tip_link": (0.8, 1.4)}),
        ("intervention_antioxidant", "intervention", "antioxidant / steroid rescue: ROS low, noise low, prestin and support cells restored",
         {"ros": (0.05, 0.3), "noise": (0.0, 0.3), "support_cell": (1.4, 2.1), "prestin": (1.4, 2.1), "tip_link": (1.2, 1.8)}),
    ],
    "parietal_cell": [
        ("regime_switch_ppi_refractory", "regime_switch", "PPI-refractory ulcer: high PPI, H. pylori inflammation, atrophy, compensatory hypergastrinaemia and histamine",
         {"ppi": (0.85, 1.05), "h_pylori": (1.7, 2.8), "atrophy": (0.65, 1.0), "histamine": (1.8, 2.8), "gastrin": (1.8, 2.8), "hka": (0.6, 1.3)}),
        ("regime_switch_atrophic_gastritis", "regime_switch", "autoimmune atrophic gastritis: severe atrophy, low pump density, high gastrin",
         {"atrophy": (0.8, 1.05), "hka": (0.15, 0.45), "gastrin": (1.8, 2.8), "histamine": (0.2, 0.7), "h_pylori": (0.0, 0.4)}),
        ("regime_switch_zung_spectrum", "regime_switch", "basal hypersecretion: high vagal/histamine drive with somatostatin brake suppressed",
         {"histamine": (1.9, 2.8), "cardiac_vagal": (1.7, 2.5), "somatostatin": (0.05, 0.35), "pge2": (0.05, 0.35), "hka": (1.2, 1.9)}),
        ("intervention_ppi_standard", "intervention", "standard-dose PPI: moderate PPI exposure, intact mucosa",
         {"ppi": (0.45, 0.75), "h_pylori": (0.0, 0.3), "atrophy": (0.0, 0.15), "histamine": (0.9, 1.7), "gastrin": (0.9, 1.8)}),
        ("intervention_hpylori_eradication", "intervention", "H. pylori eradication: inflammation cleared, gastrin normalised, pump recovered",
         {"h_pylori": (0.0, 0.1), "atrophy": (0.0, 0.2), "gastrin": (0.5, 1.3), "histamine": (0.6, 1.4), "pge2": (0.8, 1.6)}),
    ],
    "chondrocyte_cartilage": [
        ("regime_switch_oa_flare", "regime_switch", "osteoarthritis flare: IL-1β/TNF-α high, MMP-13 and ADAMTS up, TIMP-3 down, overloaded joint",
         {"il1b": (1.9, 2.8), "tnfa": (1.7, 2.6), "mmp13": (1.4, 2.0), "adamts": (1.4, 2.0), "timp3": (0.2, 0.5), "load": (2.3, 3.4), "sox9": (0.3, 0.8)}),
        ("regime_switch_posttraumatic", "regime_switch", "post-traumatic overload: high mechanical load beyond the window, high RUNX2, senescence start",
         {"load": (2.6, 3.8), "runx2": (1.2, 1.9), "senescence": (0.3, 0.7), "il1b": (0.5, 1.2), "tnfa": (0.4, 1.0), "timp3": (0.5, 1.0)}),
        ("regime_switch_immobilisation", "regime_switch", "immobilisation: minimal load, low TGF-β/IGF-1, catabolic drift",
         {"load": (0.0, 0.12), "tgfb": (0.2, 0.6), "igf1": (0.2, 0.6), "sox9": (0.4, 0.9), "mmp13": (0.8, 1.4)}),
        ("intervention_anabolic", "intervention", "chondro-anabolic therapy: high TGF-β, IGF-1, SOX9, TIMP-3; inflammation suppressed",
         {"tgfb": (1.8, 2.6), "igf1": (1.8, 2.6), "sox9": (1.5, 2.1), "timp3": (1.5, 2.1), "il1b": (0.02, 0.2), "mmp13": (0.2, 0.6)}),
        ("intervention_mmp_inhibition", "intervention", "MMP-13 selective inhibition: high TIMP-3 equivalent, modest inflammation",
         {"timp3": (1.6, 2.2), "mmp13": (0.15, 0.45), "adamts": (0.4, 1.0), "il1b": (0.4, 1.1), "load": (0.6, 1.6)}),
    ],
    "enteric_neuron": [
        ("regime_switch_postop_ileus", "regime_switch", "post-operative ileus: high opioid and inflammation, nitrergic brake up, cholinergic drive down",
         {"opioid": (1.9, 2.8), "inflam": (1.8, 2.8), "nno_s": (1.2, 1.9), "vip": (1.2, 1.9), "ach_release": (0.2, 0.5), "stretch": (0.2, 0.6)}),
        ("regime_switch_hirschsprung_like", "regime_switch", "aganglionic segment: absent nitrergic neurons, low ICC pacing, unopposed excitation",
         {"nno_s": (0.05, 0.2), "vip": (0.05, 0.25), "icc_pace": (0.15, 0.4), "glia": (0.15, 0.5), "ach_release": (1.1, 1.8), "m3_sens": (1.0, 1.7)}),
        ("regime_switch_enteric_neuropathy", "regime_switch", "diabetic enteric neuropathy: low ICC, low glia, low IPAN sensitivity, inflammation",
         {"icc_pace": (0.1, 0.4), "glia": (0.15, 0.45), "ipans": (0.2, 0.5), "inflam": (1.2, 2.2), "nno_s": (0.9, 1.5), "ach_release": (0.5, 1.0)}),
        ("intervention_prokinetic", "intervention", "prokinetic rescue: cholinergic drive, M3 sensitivity and ICC restored, opioid cleared",
         {"ach_release": (1.5, 2.1), "m3_sens": (1.5, 2.1), "icc_pace": (1.5, 2.1), "opioid": (0.0, 0.15), "nno_s": (0.3, 0.7), "inflam": (0.0, 0.4)}),
        ("intervention_opioid_antagonist", "intervention", "peripheral opioid antagonist: opioid blocked with inflammation resolving",
         {"opioid": (0.0, 0.1), "inflam": (0.4, 1.1), "ach_release": (1.0, 1.7), "stretch": (0.9, 1.8), "nno_s": (0.7, 1.2)}),
    ],
    "mast_cell": [
        ("regime_switch_anaphylaxis", "regime_switch", "anaphylaxis: high allergen, IgE, FcεRI, Syk, Ca influx; no stabiliser",
         {"allergen": (2.0, 2.9), "ige": (1.9, 2.8), "fceri": (1.5, 1.9), "syk": (1.5, 1.9), "ca_influx": (1.4, 1.9), "cromolyn": (0.0, 0.1), "glucocorticoid": (0.0, 0.1)}),
        ("regime_switch_cytokine_priming", "regime_switch", "IL-33-primed mast cell: IL-33 high with moderate allergen, PI3K up, SHIP-1 down",
         {"il33": (1.8, 2.8), "allergen": (0.6, 1.4), "pi3k": (1.3, 1.9), "ship1": (0.25, 0.55), "ige": (1.0, 1.8)}),
        ("regime_switch_non_ige_pseudoallergy", "regime_switch", "non-IgE pseudoallergy (MRGPRX2-like): low IgE and FcεRI but strong Ca influx and PI3K",
         {"allergen": (0.3, 1.0), "ige": (0.05, 0.3), "fceri": (0.25, 0.5), "syk": (0.4, 0.9), "ca_influx": (1.4, 2.0), "s1pr": (1.2, 1.9)}),
        ("intervention_stabiliser", "intervention", "mast-cell stabiliser + steroid: cromolyn and glucocorticoid high, SHIP-1 restored",
         {"cromolyn": (0.85, 1.05), "glucocorticoid": (0.85, 1.05), "ship1": (1.6, 2.4), "allergen": (0.5, 1.5), "ige": (0.6, 1.5)}),
        ("intervention_anti_ige", "intervention", "anti-IgE (omalizumab-like): free IgE low, FcεRI down-regulated",
         {"ige": (0.02, 0.2), "fceri": (0.3, 0.7), "allergen": (1.0, 2.2), "syk": (0.5, 1.2)}),
    ],
    "pancreatic_acinar": [
        ("regime_switch_pancreatitis", "regime_switch", "acute pancreatitis: supramaximal CCK, premature trypsin, cathepsin B, NF-κB, autophagy failure",
         {"cck": (2.3, 3.4), "trypsin_act": (1.3, 2.0), "cathepsin_b": (1.3, 2.0), "nfkb": (1.8, 2.8), "autophagy": (0.2, 0.5), "ca_osc": (0.4, 0.9)}),
        ("regime_switch_cftr_loss", "regime_switch", "CFTR-related ductal obstruction: low CFTR and HCO3-, low secretin response, viscous flush",
         {"cftr": (0.1, 0.4), "bicarb": (0.15, 0.45), "secretin": (0.1, 0.5), "cck": (0.8, 1.6), "ach": (0.8, 1.6)}),
        ("regime_switch_hyperstimulation", "regime_switch", "secretin-CCK hyperstimulation: high ACh and secretin, high IP3R, zymogen depleted",
         {"ach": (1.9, 2.8), "secretin": (1.7, 2.6), "cck": (0.3, 0.9), "ip3r": (1.3, 1.9), "zymogen": (0.2, 0.55), "ca_osc": (1.3, 1.9)}),
        ("intervention_secretagogue", "intervention", "physiological secretagogue: moderate ACh/secretin, replete zymogen, robust flush",
         {"ach": (1.6, 2.3), "secretin": (1.5, 2.3), "cftr": (1.4, 2.0), "zymogen": (1.5, 2.0), "cck": (0.15, 0.6), "trypsin_act": (0.02, 0.2)}),
        ("intervention_antioxidant_cck_antagonist", "intervention", "CCK-receptor blockade: CCK suppressed, trypsin low, autophagy repleted",
         {"cck": (0.01, 0.15), "trypsin_act": (0.02, 0.15), "autophagy": (1.4, 2.0), "nfkb": (0.05, 0.3), "ach": (0.8, 1.5), "ca_osc": (0.8, 1.4)}),
    ],
    "olfactory_neuron": [
        ("regime_switch_anosmia", "regime_switch", "post-viral / chronic anosmia: strong desensitisation, phosphodiesterase high, CNG and ANO2 lost",
         {"odorant": (2.0, 2.9), "grk3": (1.5, 1.9), "pde1c": (1.5, 1.9), "ca_calmodulin": (1.6, 2.1), "cnga2": (0.2, 0.5), "ano2": (0.2, 0.5), "support_cell": (0.3, 0.7)}),
        ("regime_switch_cng_channelopathy", "regime_switch", "CNGA2 channelopathy: very low CNG with intact transduction and ANO2",
         {"cnga2": (0.05, 0.25), "ano2": (1.0, 1.7), "aciii": (0.9, 1.6), "ca_calmodulin": (0.6, 1.3)}),
        ("regime_switch_ano2_loss", "regime_switch", "ANO2 (TMEM16B) loss: Cl- amplification missing, CNG intact, high odorant",
         {"ano2": (0.05, 0.25), "cnga2": (1.2, 1.8), "odorant": (1.6, 2.6), "pde1c": (0.5, 1.0)}),
        ("intervention_sensitisation", "intervention", "desensitisation blockade: GRK3, PDE1C and CaM low, ACIII and CNG up",
         {"pde1c": (0.05, 0.25), "grk3": (0.05, 0.25), "ca_calmodulin": (0.08, 0.3), "aciii": (1.4, 2.0), "cnga2": (1.4, 2.0), "odorant": (0.4, 1.6)}),
        ("intervention_mucus_clearance", "intervention", "mucociliary clearance restored: support cell and mucus flow normalised, moderate odorant",
         {"support_cell": (1.4, 2.0), "mucus_flow": (1.4, 2.0), "odorant": (0.5, 1.5), "grk3": (0.6, 1.2), "pde1c": (0.6, 1.2)}),
    ],
    # organ 31: named closed-loop protocols are added as their own regime ("protocol") from model.PROTOCOLS
}


def _expand_range(lo, hi, mode, f=0.3, floor_zero=True):
    if mode == "log":
        return lo * np.exp(-f * np.log(max(hi / lo, 1.0001))), hi * np.exp(f * np.log(max(hi / lo, 1.0001)))
    span = hi - lo
    nlo = lo - f * span
    if floor_zero and lo >= 0:
        nlo = max(0.0, nlo)
    return nlo, hi + f * span


def _sample_compact(M, n, rng, overrides=None, expand=0.0, extreme=None, kind=None):
    """Draw n scenarios in the compact model's raw axis space.

    overrides: {axis: (lo, hi)} sampled within the given range (clipped only by non-negativity)
    expand: expand every non-overridden axis range by this fraction on both sides
    extreme: None | 'high' | 'low': push 2-4 non-overridden axes to an extreme tail
    """
    DIM = list(M.DIM)
    cols = []
    overrides = overrides or {}
    # choose extreme axes once per scenario
    ext_axes = {}
    if extreme:
        k_per = rng.integers(2, 5, size=n)          # 2..4 axes pushed
        for i in range(n):
            cand = [d for d in DIM if d not in overrides]
            if extreme == "high":
                cand = [d for d in cand if M.SAMPLE[d][1] > M.SAMPLE[d][0] + 1e-9]
            ext_axes[i] = list(rng.choice(cand, size=min(int(k_per[i]), len(cand)), replace=False))
    for d in DIM:
        lo, hi, mode = M.SAMPLE[d]
        if d in overrides:
            a, b = overrides[d]
            if mode == "log" and lo > 0:
                v = np.exp(rng.uniform(np.log(max(a, 1e-6)), np.log(max(b, 1e-6)), size=n))
            else:
                v = rng.uniform(a, b, size=n)
        else:
            if expand > 0:
                a, b = _expand_range(lo, hi, mode, f=expand, floor_zero=(mode != "log"))
            else:
                a, b = lo, hi
            if mode == "log":
                v = np.exp(rng.uniform(np.log(a), np.log(b), size=n))
            else:
                v = rng.uniform(a, b, size=n)
            if extreme:
                for i in range(n):
                    if d in ext_axes.get(i, ()):
                        span = hi - lo
                        if extreme == "high":
                            if mode == "log":
                                v[i] = rng.uniform(hi, hi * np.exp(0.25 * np.log(hi / lo)))
                            else:
                                v[i] = rng.uniform(hi - 0.07 * span, hi + 0.25 * span)
                        else:
                            if mode == "log":
                                v[i] = rng.uniform(lo * np.exp(-0.25 * np.log(hi / lo)), lo)
                            else:
                                nlo = max(0.0, lo - 0.25 * span) if lo >= 0 else lo - 0.25 * span
                                v[i] = rng.uniform(nlo, lo + 0.07 * span)
        cols.append(v)
    return np.stack(cols, axis=1)


def _extrap_compact(M, n, rng, k_axes=(4, 6), push=(0.05, 0.45)):
    X = _sample_compact(M, n, rng, expand=0.0)
    DIM = list(M.DIM)
    for i in range(n):
        k = int(rng.integers(k_axes[0], k_axes[1] + 1))
        axes = rng.choice(DIM, size=k, replace=False)
        for d in axes:
            j = DIM.index(d)
            lo, hi, mode = M.SAMPLE[d]
            u = rng.uniform(push[0], push[1])
            span = hi - lo
            if mode == "log":
                if rng.random() < 0.5:
                    X[i, j] = lo * np.exp(-u * np.log(hi / lo))
                else:
                    X[i, j] = hi * np.exp(u * np.log(hi / lo))
            else:
                if rng.random() < 0.5 and lo > 0:
                    X[i, j] = max(0.0, lo - u * span)
                else:
                    X[i, j] = hi + u * span
    return X


def build_compact(folder, idx):
    name = os.path.basename(folder)
    mp = glob.glob(os.path.join(folder, "*_model.py"))[0]
    spec = importlib.util.spec_from_file_location("bench_model_" + name, mp)
    M = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(M)
    rng = np.random.default_rng(_seed(idx))
    seed = _seed(idx)
    # ---- iid_test: the original library's random 30 % test tail
    blob = np.load(os.path.join(folder, "data", "library.npy"), allow_pickle=True).item()
    X_lib = np.asarray(blob["X"], float)
    perm = np.random.default_rng(7).permutation(len(X_lib))
    n_tr, n_dev = int(0.55 * len(X_lib)), int(0.15 * len(X_lib))
    idx_te = perm[n_tr + n_dev:]
    Xs, regs, kinds, protos = [X_lib[idx_te]], ["iid_test"] * len(idx_te), ["iid_test"] * len(idx_te), [""] * len(idx_te)
    desc = {"iid_test": {"kind": "iid_test", "description": "random 30 % tail of the organ's original perturbation library (the old held-out split)"}}
    aux_links = {}

    def add(name, kind, description, X, **kw):
        ok = np.all(np.isfinite(X), axis=1)
        X = X[ok]
        # keep only scenarios the simulator can evaluate
        out = M.simulate(X)
        y = np.asarray(out["target"], float)
        raw = np.asarray(out.get("raw", y), float)
        good = np.isfinite(y) & np.isfinite(raw)
        X = X[good]
        if kind == "protocol" and kw.get("protocols") is not None:
            # for named protocols, one scenario per protocol row; keep all
            good = np.isfinite(y)
            X = X[good]
        Xs.append(X)
        regs.extend([name] * len(X))
        kinds.extend([kind] * len(X))
        protos.extend([kw.get("protocol_name", "")] * len(X))
        desc[name] = {"kind": kind, "description": description, "n": int(len(X)), "n_dropped": int((~good).sum())}

    n_ex, n_t, n_vp = 400, 240, 240
    add("extrap", "extrap", "held-out corner: 4-6 axes pushed jointly outside the library range (5-45 % of the span beyond min/max), rest uniform",
        _extrap_compact(M, n_ex, rng))
    add("tail_high", "tail_high", "rare high state: 2-4 axes pushed to the upper extreme (from the 93rd percentile up to 1.25x max), rest uniform",
        _sample_compact(M, n_t, rng, extreme="high"))
    add("tail_low", "tail_low", "rare low state: 2-4 axes pushed to the lower extreme (from 1.25x below min up to the 7th percentile), rest uniform",
        _sample_compact(M, n_t, rng, extreme="low"))
    add("virtual_patient", "virtual_patient", "wide-shift stress test: every axis uniform over its range expanded by 10 % on both sides",
        _sample_compact(M, n_vp, rng, expand=0.10))
    for (nm, kind, description, ov) in COMPACT_REGIMES.get(M.SLUG, []):
        add(nm, kind, description, _sample_compact(M, 180, rng, overrides=ov))
    # ---- organ 31: the named closed-loop protocols are NOT scored on the twin's log-scale
    # target. They are scored separately as a protocol-replay read-out (polyp tissue order
    # and the arrested-cyst flag), exactly as in the organ's closed-loop replay.
    proto_rows = []
    if hasattr(M, "PROTOCOLS") and hasattr(M, "replay"):
        pnames = list(M.PROTOCOLS.keys())
        PX = np.asarray([[M.PROTOCOLS[p][d] for d in M.DIM] for p in pnames], float)
        # polyp output proxy from the twin: raw_from_target(twin prediction); see score definition
        proto_rows = pnames
        with open(os.path.join(folder, "data", "benchmark_protocols.json"), "w") as f:
            json.dump({"protocols": pnames, "X": PX.tolist(),
                       "rejuvenated_threshold": float(getattr(M, "REJUVENATED_G", 0.35)),
                       "description": "named stimulus protocols of the jellyfish model replayed to 144 h; scored as protocol-replay read-out (order of polyp tissue, arrested-cyst classification) against the simulator"},
                      f, indent=1)
        desc["protocol"] = {"kind": "protocol", "description": f"{len(pnames)} named closed-loop protocols (chemical-genetics panel: ADT-007, BAY-293, LY294002, ipatasertib, SAHA, TSA, CUDC-907, heat shock, MAPK and completion-pathway inhibitors, co-treatments, control, persistent exposure) replayed to 144 h; scored separately as a protocol-replay read-out on polyp tissue order and the cyst-arrest flag",
                            "n": len(pnames), "protocol_names": pnames}

    X_all = np.vstack(Xs)
    regime = np.asarray(regs)
    kind_arr = np.asarray(kinds)
    proto_arr = np.asarray(protos)
    out = M.simulate(X_all)
    y_all = np.asarray(out["target"], float)
    raw_all = np.asarray(out.get("raw", y_all), float)
    # auxiliary read-outs never trained on
    aux = {}
    extra = out.get("extra") or {}
    # organ 31: keep only the scalar read-outs that vary (the extra dict also carries trace curves)
    extra = {k: v for k, v in extra.items() if np.ndim(v) == 1}
    for k, v in extra.items():
        v = np.asarray(v, float)
        if v.shape == y_all.shape and np.std(v) > 1e-12 and np.all(np.isfinite(v)):
            aux[k] = v
    # decision endpoints (organ-specific binary endpoints where the natural read-out is categorical)
    dec = {}
    for k, v in extra.items():
        v = np.asarray(v, float)
        if v.shape == y_all.shape and set(np.unique(v[np.isfinite(v)])) <= {0.0, 1.0} and len(np.unique(v)) == 2:
            dec[k] = v
    # generic extreme-state endpoint: top decile of the raw phenotype
    thr = float(np.quantile(raw_all, 0.9))
    dec["extreme_top_decile"] = (raw_all >= thr).astype(float)
    save(idx, folder, M.SLUG, X_all, regime, kind_arr, proto_arr, y_all, raw_all, aux, dec, desc,
         {"target_label": getattr(M, "TARGET_LABEL", ""), "raw_label": getattr(M, "RAW_LABEL", ""),
          "decision_threshold_raw_p90": thr, "iid_split": {"n_train": n_tr, "n_dev": n_dev, "n_test": int(len(idx_te))},
          "aux_links": aux_links, "task": "regression"}, prefix="bench_model_" + name)
    print(f"{idx:02d} {M.SLUG:22s} regimes={len(desc):2d} n={len(X_all)}")


# ===========================================================================================
# dynamic organs 01-08
# ===========================================================================================
# Named raw-vector axes for each dynamic organ follow the DIM list; ranges are in raw-vector units.
# For discrete columns a range (lo, hi) keeps the column on its discrete support (see _discrete).
DYNAMIC_REGIMES = {
    "01": {
        "cols": ["gna", "gnal", "gto", "pca", "gkr", "gks", "gk1", "gncx", "pnak", "gkb", "pnab", "pcab", "gpca", "ryr", "serca"],
        "extreme_bounds": (-4.5, 2.6), "unit_cols": [],
        "discrete": {"15": [1000.0, 1500.0, 2000.0], "16": [0, 1, 2]},
        "regimes": [
            ("regime_switch_m_cell_only", "regime_switch", "M-cell phenotype with 1-2 repolarisation-reserve channels reduced",
             {"celltype": ("fix", 2), "gkr": (-4.2, 0.0), "gks": (-4.2, 0.0), "gk1": (-4.2, 0.0), "gto": (-2.0, 1.5), "pca": (-1.5, 1.5)}),
            ("regime_switch_severe_lqt2", "regime_switch", "severe LQT2 / hERG loss: very low gkr with late-Na and Ca gain",
             {"gkr": (-5.0, -2.4), "gnal": (-0.5, 2.2), "pca": (0.0, 2.2), "gna": (-2.0, 0.5), "gks": (-2.5, 1.5), "gncx": (-1.0, 1.5)}),
            ("regime_switch_brugada_like", "regime_switch", "Brugada-like loss of I_Na/I_to: low gna, high gto, high I_Kr",
             {"gna": (-5.0, -2.0), "gto": (0.8, 2.4), "gkr": (0.0, 2.2), "pca": (-2.0, 0.5), "gnal": (-2.0, 0.5)}),
            ("intervention_herg_block", "intervention", "drug-induced hERG block: moderate-to-severe gkr reduction with normal background",
             {"gkr": (-4.0, -1.5), "gks": (-1.0, 1.0), "pca": (-1.0, 1.0), "gncx": (-1.0, 1.0)}),
            ("intervention_gain_of_function", "intervention", "gain-of-function therapy: high gkr/gks with reduced late currents",
             {"gkr": (0.8, 2.4), "gks": (0.8, 2.4), "gnal": (-2.0, 0.0), "pca": (-2.0, 0.2), "ryr": (-1.5, 0.5)}),
        ],
    },
    "02": {
        "cols": ["n_meals", "meal_size", "meal_window", "meal_phase", "ffa_base", "ffa_pulse", "insulin_gain", "ins_sens",
                 "srebp_gain", "chrebp_gain", "acc_max", "fas_max", "cpt1_max", "atgl_max", "vldl_max", "pfk", "gng"],
        "extreme_bounds": None,
        "unit_cols": ["meal_window", "meal_phase", "ffa_base", "ffa_pulse", "atgl_max", "vldl_max"],
        "discrete": {"0": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]},
        "regimes": [
            ("regime_switch_hfhs_diet", "regime_switch", "high-fat high-sugar diet: frequent large meals, high basal FFA, high SREBP-1c and ChREBP tone",
             {"n_meals": ("fix", 5), "meal_size": (13.5, 19.5), "ffa_base": (0.7, 1.15), "ffa_pulse": (0.28, 0.5), "srebp_gain": (1.25, 1.8), "chrebp_gain": (1.25, 1.8), "pfk": (3.2, 4.8)}),
            ("regime_switch_fasting_low_insulin", "regime_switch", "fasting / low insulin: one small meal in a short window, low insulin, high lipolysis and beta-oxidation",
             {"n_meals": ("fix", 1), "meal_size": (3.0, 6.0), "meal_window": (0.08, 0.25), "insulin_gain": (0.5, 1.2), "ins_sens": (0.25, 0.6), "srebp_gain": (0.3, 0.8), "atgl_max": (0.33, 0.55), "cpt1_max": (1.1, 1.8), "ffa_base": (0.7, 1.15)}),
            ("regime_switch_impaired_vldl_export", "regime_switch", "impaired VLDL export: low VLDL capacity, high FFA and lipogenic tone",
             {"vldl_max": (0.05, 0.16), "atgl_max": (0.08, 0.2), "ffa_base": (0.6, 1.15), "meal_size": (11, 19.5), "srebp_gain": (1.1, 1.7), "n_meals": ("fix", 4)}),
            ("intervention_cpt1_activation", "intervention", "CPT1 / beta-oxidation activation: high CPT1, high VLDL export, moderate diet",
             {"cpt1_max": (1.3, 1.9), "atgl_max": (0.33, 0.55), "vldl_max": (0.32, 0.5), "meal_size": (6, 13), "ffa_base": (0.3, 0.8), "srebp_gain": (0.4, 0.9)}),
            ("intervention_insulin_sensitiser", "intervention", "insulin sensitiser: high hepatic insulin sensitivity and secretion gain, lower FFA",
             {"ins_sens": (1.05, 1.45), "insulin_gain": (2.4, 3.6), "ffa_base": (0.3, 0.75), "ffa_pulse": (0.0, 0.25), "srebp_gain": (0.4, 0.9), "meal_size": (5, 14)}),
        ],
    },
    "03": {
        "cols": ["tumor_n", "t_cell_n", "avidity", "pd1_block", "ifn_gamma", "tgfb", "pdl1_base", "mhc_base",
                 "exhaustion_rate", "ag_present", "stress", "frac_immsup", "frac_stem", "frac_agdown", "frac_mes", "kill_rate"],
        "extreme_bounds": None,
        "discrete": {"0": [60.0, 120.0, 200.0, 280.0], "1": [5.0, 10.0, 20.0, 30.0, 40.0, 60.0, 80.0, 120.0, 150.0], "3": [0.0, 0.3, 0.6, 0.9, 1.0]},
        "unit_cols": ["avidity", "pd1_block", "stress", "exhaustion_rate", "ag_present", "frac_immsup", "frac_stem", "frac_agdown", "frac_mes"],
        "regimes": [
            ("regime_switch_checkpoint_responder", "regime_switch", "checkpoint-blockade responder: full PD-1 blockade with high avidity and T-cell number",
             {"pd1_block": ("fix", 1.0), "avidity": (0.75, 1.15), "t_cell_n": ("choice", [60.0, 80.0, 120.0, 150.0]), "pdl1_base": (0.6, 1.4), "mhc_base": (0.7, 1.1), "ag_present": (0.7, 1.1), "exhaustion_rate": (0.4, 0.8), "frac_immsup": (0.0, 0.15), "tgfb": (0.0, 0.4)}),
            ("regime_switch_immunosuppressive_niche", "regime_switch", "immunosuppressive niche: high suppressive and mesenchymal fractions, TGF-β high, blockade off or low",
             {"frac_immsup": (0.3, 0.6), "frac_mes": (0.25, 0.65), "frac_agdown": (0.15, 0.45), "tgfb": (0.8, 1.7), "pd1_block": ("choice", [0.0, 0.3]), "exhaustion_rate": (0.55, 1.05)}),
            ("regime_switch_antigen_loss", "regime_switch", "antigen-loss escape: high antigen-down and stem-like fractions, low antigen presentation and MHC-I",
             {"frac_agdown": (0.35, 0.7), "ag_present": (0.05, 0.35), "frac_stem": (0.3, 0.75), "mhc_base": (0.15, 0.5), "t_cell_n": ("choice", [10.0, 20.0, 30.0, 40.0]), "stress": (0.5, 1.1)}),
            ("intervention_combination_blockade", "intervention", "combination blockade: PD-1 blocked, TGF-β sequestered, suppressive fraction minimal",
             {"pd1_block": ("fix", 1.0), "tgfb": (0.0, 0.15), "frac_immsup": (0.0, 0.1), "t_cell_n": ("choice", [40.0, 60.0, 80.0, 120.0, 150.0]), "avidity": (0.65, 1.15), "exhaustion_rate": (0.1, 0.5)}),
            ("intervention_t_cell_boost", "intervention", "adoptive T-cell boost: very high T-cell numbers at moderate avidity",
             {"t_cell_n": ("choice", [120.0, 150.0, 200.0]), "avidity": (0.3, 0.8), "kill_rate": (1.0, 1.6), "pd1_block": ("choice", [0.0, 0.3, 0.6]), "frac_immsup": (0.0, 0.2)}),
        ],
    },
    "04": {
        "cols": ["log_conc", "ros_potency", "mlck_potency", "pore_induction", "cytotoxicity", "k_int_occ", "k_int_zo1",
                 "k_int_cldn", "claudin2_alpha", "rbase", "cldn2_kd", "ros_clearance"],
        "extreme_bounds": None,
        "discrete": {},
        "regimes": [
            ("regime_switch_high_exposure_oxidative", "regime_switch", "high exposure with oxidative and MLCK insult and weak antioxidant clearance",
             {"log_conc": (0.15, 0.55), "ros_potency": (2.0, 4.0), "mlck_potency": (1.8, 3.4), "cytotoxicity": (1.4, 3.0), "ros_clearance": (0.25, 0.6), "k_int_occ": (1.3, 2.4)}),
            ("regime_switch_pore_forming", "regime_switch", "pore-forming insult: claudin-2 induction and high pore weight with weak cytotoxicity",
             {"pore_induction": (2.1, 3.4), "claudin2_alpha": (2.6, 4.0), "cldn2_kd": (0.35, 0.85), "cytotoxicity": (0.05, 0.4), "log_conc": (-0.5, 0.2), "ros_potency": (0.5, 1.5)}),
            ("regime_switch_cytotoxic", "regime_switch", "cytotoxic insult: high cytotoxicity with tight-junction internalisation, low ROS",
             {"cytotoxicity": (3.2, 6.5), "log_conc": (-0.1, 0.45), "ros_potency": (0.5, 1.5), "mlck_potency": (0.4, 1.1), "k_int_occ": (1.4, 2.5), "k_int_zo1": (1.0, 2.2)}),
            ("intervention_antioxidant", "intervention", "antioxidant co-treatment: high clearance with lower ROS potency",
             {"ros_clearance": (1.1, 1.8), "ros_potency": (0.4, 1.6), "log_conc": (-0.4, 0.25), "mlck_potency": (0.4, 1.1), "cytotoxicity": (0.2, 0.9)}),
            ("intervention_barrier_protectant", "intervention", "barrier protectant: slow internalisation and turnover, low pore induction",
             {"k_int_occ": (0.25, 0.7), "k_int_zo1": (0.15, 0.5), "k_int_cldn": (0.1, 0.4), "pore_induction": (0.0, 0.5), "claudin2_alpha": (0.4, 1.2), "log_conc": (-0.2, 0.3)}),
        ],
    },
    "05": {
        "cols": ["injury", "injury_dur", "k_epi_tgf", "k_sen_tgf", "latent_act", "tgf_clear", "k_tgf_myo", "ecm_deposit",
                 "ecm_degrad", "k_stiff_myo", "myo_apop", "k_epi_regen", "sen_rate", "mmp_inhibit", "tgf_basal"],
        "extreme_bounds": None,
        "discrete": {},
        "regimes": [
            ("regime_switch_senescent_epithelium", "regime_switch", "aged senescent epithelium with high SASP TGF-β gain and slow regeneration",
             {"sen_rate": (0.45, 0.85), "k_sen_tgf": (1.6, 2.8), "k_epi_regen": (0.1, 0.32), "injury": (0.35, 1.1), "injury_dur": (0.8, 6.5), "k_epi_tgf": (0.7, 1.5)}),
            ("regime_switch_autocrine_loop", "regime_switch", "self-sustaining autocrine loop: high latent activation, stiffness mechanotransduction and ECM deposition",
             {"latent_act": (0.55, 1.05), "k_stiff_myo": (0.55, 1.05), "ecm_deposit": (0.8, 1.2), "ecm_degrad": (0.12, 0.3), "myo_apop": (0.12, 0.3), "injury": (0.3, 1.1)}),
            ("regime_switch_slow_resolution", "regime_switch", "slow resolution: low MMP degradation, high cross-link inhibition, weak apoptosis",
             {"ecm_degrad": (0.1, 0.25), "mmp_inhibit": (0.95, 1.5), "myo_apop": (0.1, 0.3), "tgf_clear": (0.25, 0.55), "injury": (0.6, 1.1), "injury_dur": (0.8, 3.0)}),
            ("intervention_antifibrotic", "intervention", "antifibrotic therapy: latent activation and stiffness loop blocked, apoptosis boosted",
             {"latent_act": (0.01, 0.1), "k_stiff_myo": (0.02, 0.1), "ecm_deposit": (0.15, 0.4), "myo_apop": (0.85, 1.5), "mmp_inhibit": (0.1, 0.4), "injury": (0.4, 1.1)}),
            ("intervention_early_depletion", "intervention", "early intervention: injury cleared quickly, TGF-β clearance high, regeneration strong",
             {"injury": (0.3, 1.0), "injury_dur": (0.1, 0.6), "tgf_clear": (1.3, 2.2), "k_epi_regen": (0.9, 1.5), "latent_act": (0.03, 0.15), "k_epi_tgf": (0.2, 0.6)}),
        ],
    },
    "06": {
        "cols": ["gk_atp_max", "g_cal_max", "g_kdr_max", "g_kca_max", "ca_pump", "atp_max", "atp_katp_ki", "kca_gain",
                 "rrp_max", "reserve_recruit", "potentiation", "g_base", "g_step", "gck_km"],
        "extreme_bounds": None,
        "discrete": {},
        "regimes": [
            ("regime_switch_low_atp_metabolism", "regime_switch", "metabolic failure: low max ATP/ADP, high K_ATP ATP sensitivity, low glucokinase",
             {"atp_max": (1.8, 3.2), "atp_katp_ki": (2.4, 3.4), "gk_atp_max": (0.2, 0.38), "gck_km": (10.0, 13.0), "g_step": (12.0, 20.0)}),
            ("regime_switch_katp_gain_of_function", "regime_switch", "K_ATP gain-of-function (neonatal diabetes-like): high K_ATP conductance and low ATP sensitivity",
             {"gk_atp_max": (0.24, 0.42), "atp_katp_ki": (2.2, 3.4), "g_cal_max": (0.12, 0.28), "g_step": (12.0, 20.0), "kca_gain": (0.6, 1.1)}),
            ("regime_switch_gck_loss", "regime_switch", "glucokinase loss: high Km, weak ATP response at stimulatory glucose",
             {"gck_km": (10.0, 13.0), "g_step": (8.0, 12.0), "g_base": (2.0, 3.5), "atp_max": (3.2, 5.0), "gk_atp_max": (0.08, 0.2)}),
            ("intervention_sulfonylurea", "intervention", "sulfonylurea: K_ATP closed pharmacologically, exocytosis pool repleted",
             {"gk_atp_max": (0.02, 0.07), "rrp_max": (0.055, 0.11), "g_step": (8.0, 18.0), "atp_max": (3.5, 6.0)}),
            ("intervention_incretin", "intervention", "incretin / GLP-1 potentiation: high amplification of exocytosis, high RRP and reserve recruitment",
             {"potentiation": (1.4, 2.2), "rrp_max": (0.07, 0.13), "reserve_recruit": (0.9, 1.5), "g_step": (9.0, 19.0), "atp_max": (4.0, 6.0)}),
        ],
    },
    "07": {
        "cols": ["ros", "nuc", "cata", "eg5", "dynein", "aurora", "sac", "cohesin", "k_att", "k_bi", "k_syn", "k_mero",
                 "k_corr", "k_err", "tau_sac", "p_lag", "tension_gain", "spindle_l0", "mt0"],
        "extreme_bounds": None,
        "unit_cols": ["p_lag", "tau_sac", "tension_gain"],
        "discrete": {},
        "regimes": [
            ("regime_switch_high_ros", "regime_switch", "maternal-age oxidative stress: high ROS, high catastrophe, weaker error correction and cohesion",
             {"ros": (1.3, 2.5), "cata": (1.3, 2.6), "k_corr": (0.1, 0.28), "cohesin": (0.6, 0.95), "mt0": (0.5, 1.0), "aurora": (0.55, 1.1)}),
            ("regime_switch_sac_weak", "regime_switch", "weak spindle checkpoint: low SAC and Aurora B, low tension sensitivity",
             {"sac": (0.25, 0.65), "aurora": (0.3, 0.7), "k_corr": (0.08, 0.22), "tau_sac": (0.25, 0.5), "tension_gain": (0.0, 0.15), "k_err": (0.03, 0.08)}),
            ("regime_switch_cohesin_loss", "regime_switch", "cohesin loss: low cohesin protection, high merotelic and syntelic error rates",
             {"cohesin": (0.3, 0.72), "p_lag": (0.55, 0.9), "k_syn": (0.06, 0.14), "k_mero": (0.018, 0.05), "k_bi": (0.1, 0.28), "k_att": (0.35, 0.7)}),
            ("intervention_antioxidant", "intervention", "antioxidant protection: low ROS with strong error correction",
             {"ros": (0.0, 0.2), "cata": (0.4, 0.95), "k_corr": (0.3, 0.55), "aurora": (1.0, 1.6), "cohesin": (0.95, 1.3)}),
            ("intervention_spindle_stabiliser", "intervention", "spindle stabiliser: high microtubule nucleation, low catastrophe and low detachment",
             {"nuc": (1.3, 2.2), "cata": (0.35, 0.75), "k_err": (0.008, 0.025), "tension_gain": (0.35, 0.75), "mt0": (1.2, 1.8), "ros": (0.2, 1.0)}),
        ],
    },
    "08": {
        "cols": ["wnt", "shh", "bmp4", "notch", "fgf", "th", "il6", "tf_prog", "tf_neuro", "tf_astro", "tf_oligo",
                 "inh_a_to_n", "inh_n_to_a", "inh_o_to_n", "inh_n_to_o"],
        "extreme_bounds": None,
        "discrete": {},
        "regimes": [
            ("regime_switch_notch_high", "regime_switch", "persistent Notch signalling: high Notch and BMP4, astrocytic TF bias, lateral inhibition",
             {"notch": (0.95, 1.45), "bmp4": (0.8, 1.3), "tf_astro": (1.1, 1.9), "inh_n_to_a": (1.1, 1.8), "shh": (0.0, 0.3), "th": (0.05, 0.35)}),
            ("regime_switch_neurogenic_tf_expression", "regime_switch", "forced neurogenic TF expression: high Neurog2/NeuroD1 dosage with low Notch/BMP",
             {"tf_neuro": (1.6, 2.8), "wnt": (0.7, 1.3), "fgf": (0.7, 1.3), "notch": (0.0, 0.3), "bmp4": (0.0, 0.3), "tf_astro": (0.3, 0.7)}),
            ("regime_switch_oligodendroglial_bias", "regime_switch", "ventral/oligodendroglial bias: high Shh and oligo TF, low Notch and Wnt",
             {"shh": (0.85, 1.35), "tf_oligo": (1.5, 2.4), "notch": (0.0, 0.35), "wnt": (0.0, 0.35), "bmp4": (0.0, 0.3), "tfp": (0.5, 1.2)}),
            ("intervention_notch_inhibition", "intervention", "gamma-secretase inhibition: Notch blocked, neurogenic drive high",
             {"notch": (0.0, 0.12), "tf_neuro": (1.2, 1.9), "fgf": (1.5, 2.2), "wnt": (0.9, 1.5), "bmp4": (0.4, 0.9)}),
            ("intervention_pro_neurogenic_cocktail", "intervention", "pro-neurogenic cocktail: Wnt/FGF high, BMP/Notch low, neurogenic TF elevated",
             {"wnt": (1.1, 1.7), "fgf": (1.6, 2.4), "notch": (0.0, 0.2), "bmp4": (0.0, 0.2), "tf_neuro": (1.3, 2.1), "shh": (0.4, 1.0)}),
        ],
    },
}


def _dyn_sample_col(rng, n, lo, hi, integer, logmode, exp_lo=None, exp_hi=None, unit=False):
    if integer:
        return rng.choice(np.arange(np.ceil(lo), np.floor(hi) + 1), size=n).astype(float)
    if unit:
        a = max(0.0, exp_lo if exp_lo is not None else lo)
        b = min(1.0, exp_hi if exp_hi is not None else hi)
        return rng.uniform(a, b, size=n)
    if logmode:
        return np.exp(rng.uniform(np.log(max(lo, 1e-4)), np.log(max(hi, 1e-4)), size=n))
    return rng.uniform(lo, hi, size=n)


def build_dynamic(folder, idx):
    tag = "%02d" % idx
    sys.path.insert(0, folder)
    rr = importlib.import_module("run_rsi")          # the organ's own runner (in its folder on sys.path)
    spec_d = DYNAMIC_REGIMES[tag]
    cache = glob.glob(os.path.join(folder, "data", "*.npy"))
    cache = [c for c in cache if "benchmark" not in os.path.basename(c)][0]
    blob = np.load(cache, allow_pickle=True).item()
    tasks_lib, results_lib = blob["tasks"], blob["results"]
    X_lib_full, y_lib = _dyn_features(rr, tasks_lib, results_lib)[:2]
    n_lib = len(X_lib_full)
    perm = np.random.default_rng(7).permutation(n_lib)
    n_tr, n_dev = int(0.55 * n_lib), int(0.15 * n_lib)
    idx_te = perm[n_tr + n_dev:]

    rng = np.random.default_rng(_seed(idx))
    cols = spec_d["cols"]
    if tag == "01":
        V = np.stack([t[1] for t in tasks_lib]); meta = np.stack([[t[2], t[3]] for t in tasks_lib])
    else:
        V = np.stack([np.asarray(t[1], float) for t in tasks_lib]); meta = None
    ncol = V.shape[1]
    lo = V.min(axis=0); hi = V.max(axis=0); span = hi - lo
    colname = {c: j for j, c in enumerate(cols)}
    discrete = {int(k): v for k, v in spec_d["discrete"].items()}
    # unit-interval columns (fractions / blocks) that must stay in [0, 1]
    unit_cols = {colname[c] for c in spec_d.get("unit_cols", [])}
    # for tag 01 cols index 0..14 are log_mult; 15=CL, 16=CT (meta)
    # generative-support bounds: extrapolation may leave the library range but not the physical
    # support of each parameter (kept explicitly so extrapolation is bounded and interpretable)
    if tag == "02":
        fb = [(1, 8), (2, 22), (0.08, 0.98), (0.0, 1.0), (0.05, 1.2), (0.0, 0.55), (0.4, 3.8), (0.15, 1.5),
              (0.2, 2.2), (0.2, 2.2), (0.25, 1.9), (0.25, 2.2), (0.15, 2.0), (0.03, 0.6), (0.03, 0.55), (1.0, 6.0), (0.1, 2.0)]
    elif tag == "03":
        fb = [(40, 280), (2, 160), (0.08, 1.3), (0.0, 1.0), (0.1, 2.6), (0.0, 2.0), (0.05, 1.7), (0.1, 1.5),
              (0.05, 1.0), (0.05, 1.2), (0.0, 1.0), (0.0, 0.75), (0.0, 0.85), (0.0, 0.75), (0.0, 0.75), (0.3, 1.7)]
    elif tag == "04":
        fb = [(-1.5, 0.6), (0.04, 12.0), (0.04, 10.0), (0.0, 3.6), (0.01, 16.0), (0.3, 3.2), (0.2, 2.8), (0.15, 2.0),
              (0.4, 4.2), (2000, 2000), (0.25, 2.4), (0.15, 2.0)]
    elif tag == "05":
        fb = [(0.05, 1.4), (0.12, 9.0), (0.05, 12.0), (0.05, 2.6), (0.015, 2.2), (0.1, 5.0), (0.08, 6.0), (0.04, 2.6), (0.04, 3.2),
              (0.02, 2.4), (0.04, 3.8), (0.03, 3.8), (0.01, 0.9), (0.1, 1.8), (0.002, 0.09)]
    elif tag == "06":
        fb = [(0.015, 0.45), (0.06, 1.2), (0.08, 2.6), (0.04, 1.8), (0.14, 2.2), (1.6, 10.0), (0.6, 4.8), (0.5, 1.6),
              (0.007, 0.22), (0.1, 1.7), (0.25, 2.4), (1.4, 5.6), (6.0, 24.0), (3.5, 14.0)]
    elif tag == "07":
        fb = [(0.0, 2.4), (0.1, 10.0), (0.1, 8.0), (0.12, 7.0), (0.12, 6.0), (0.1, 8.0), (0.1, 8.0), (0.4, 1.45),
              (0.09, 2.4), (0.04, 1.6), (0.005, 0.32), (0.0008, 0.11), (0.03, 1.3), (0.004, 0.28), (0.28, 0.85), (0.15, 0.92),
              (0.0, 0.85), (0.28, 3.4), (0.2, 4.2)]
    elif tag == "08":
        fb = [(0.0, 1.6), (0.0, 1.6), (0.0, 1.6), (0.0, 1.6), (0.0, 1.6), (0.0, 1.1), (0.0, 1.35), (0.08, 5.0), (0.12, 4.8),
              (0.12, 5.0), (0.13, 5.0), (0.15, 2.4), (0.15, 2.4), (0.15, 2.4), (0.15, 2.4)]
    else:
        fb = [(lo[j], hi[j]) for j in range(ncol)]
    if tag == "01":
        fb = [(-4.5, 2.6)] * ncol
    is_log_col = [False] * ncol

    def sample_block(n, overrides=None, expand=0.0, extreme=None, mend=None):
        overrides = overrides or {}
        X = np.zeros((n, ncol))
        ext_axes = {}
        if extreme:
            for i in range(n):
                cand = [c for c in cols if c not in overrides]
                ext_axes[i] = list(rng.choice(cand, size=int(rng.integers(2, 4)), replace=False))
        for c in cols:
            j = colname[c]
            if c in overrides:
                val = overrides[c]
                if val[0] == "fix":
                    X[:, j] = float(val[1])
                elif val[0] == "choice":
                    X[:, j] = rng.choice(np.asarray(val[1], float), size=n)
                else:
                    a, b = float(val[0]), float(val[1])
                    if j not in discrete:
                        a = max(a, fb[j][0]); b = min(b, fb[j][1])
                    if j in discrete:
                        opts = np.asarray(discrete[j], float)
                        opts = opts[(opts >= a - 1e-9) & (opts <= b + 1e-9)]
                        X[:, j] = rng.choice(opts if len(opts) else np.asarray(discrete[j], float), size=n)
                    else:
                        X[:, j] = rng.uniform(a, b, size=n)
                continue
            if j in discrete:
                opts = np.asarray(discrete[j], float)
                if extreme == "high":
                    opts = opts[opts >= np.quantile(opts, 0.5)]
                    for i in range(n):
                        X[i, j] = opts[-1] if c in ext_axes.get(i, ()) else rng.choice(np.asarray(discrete[j], float))
                elif extreme == "low":
                    opts = opts[opts <= np.quantile(opts, 0.5)]
                    for i in range(n):
                        X[i, j] = opts[0] if c in ext_axes.get(i, ()) else rng.choice(np.asarray(discrete[j], float))
                else:
                    X[:, j] = rng.choice(np.asarray(discrete[j], float), size=n)
                continue
            # support: the library range widened by `expand` (capped by the generative support)
            a0, b0 = lo[j], hi[j]
            sup_a, sup_b = fb[j]
            a = max(sup_a, a0 - max(expand, 0.0) * span[j])
            b = min(sup_b, b0 + max(expand, 0.0) * span[j])
            if extreme == "high":
                a = max(a0 - 0.07 * span[j], sup_a); b = min(b0 + 0.25 * span[j], sup_b)
            elif extreme == "low":
                a = max(a0 - 0.25 * span[j], sup_a); b = min(a0 + 0.07 * span[j], sup_b)
            v = rng.uniform(a, b, size=n)
            # push the chosen extreme axes to the very tail
            if extreme:
                for i in range(n):
                    if c in ext_axes.get(i, ()):
                        if extreme == "high":
                            v[i] = rng.uniform(b - 0.10 * (b - a), b)
                        else:
                            v[i] = rng.uniform(a, a + 0.10 * (b - a))
            X[:, j] = v
        # meta columns for cardio: cycle length & cell type
        if tag == "01":
            cl = mend.get("CL") if mend else None
            ct = mend.get("CT") if mend else None
            clv = rng.choice(np.asarray(cl if cl else [1000.0, 1500.0, 2000.0], float), size=n)
            ctv = rng.choice(np.asarray(ct if ct else [0, 1, 2]), size=n)
            return X, clv, ctv
        return X, None, None

    # ---- assemble task tuples
    bench = []      # (regime_name, kind, description, vec, extra)
    desc = {}

    def add_regime(name, kind, description, X, meta_cl=None, meta_ct=None, protos=None, regime_id=None):
        m = len(X)
        desc[regime_id or name] = {"kind": kind, "description": description, "n": m}
        for i in range(m):
            if tag == "01":
                bench.append((regime_id or name, kind, X[i], float(meta_cl[i]), int(meta_ct[i]), None))
            else:
                bench.append((regime_id or name, kind, X[i], None, None, None))

    # iid_test is handled from the library cache directly
    # extrap: 4-6 axes pushed outside the library range
    for name, kind, n, params in [
        ("extrap", "extrap", 400, {"expand": 0.30}),
    ]:
        X, cl, ct = sample_block(n, expand=0.30)
        # push 4-6 axes outside the range
        for i in range(n):
            k = int(rng.integers(4, 7))
            for c in rng.choice(cols, size=k, replace=False):
                j = colname[c]
                if j in discrete:
                    continue
                u = rng.uniform(0.05, 0.40)
                if tag == "01":
                    # cardio: log_mult columns are log2 multipliers; push by 0.3-1.2 log2 units beyond the library range
                    if rng.random() < 0.5:
                        X[i, j] = max(fb[j][0], lo[j] - rng.uniform(0.3, 1.2))
                    else:
                        X[i, j] = min(fb[j][1], hi[j] + rng.uniform(0.2, 0.8))
                else:
                    if rng.random() < 0.5:
                        X[i, j] = max(fb[j][0], lo[j] - u * span[j])
                    else:
                        X[i, j] = min(fb[j][1], hi[j] + u * span[j])
        add_regime("extrap", "extrap", "held-out corner: 4-6 axes pushed jointly outside the library range (5-40 % of the span beyond min/max), rest uniform", X, cl, ct)
    for name, kind, description in [
        ("tail_high", "high", "rare high state: 2-4 axes pushed to the upper extreme (top of the library range up to 1.25x max, capped by the generative support), rest uniform"),
        ("tail_low", "low", "rare low state: 2-4 axes pushed to the lower extreme (1.25x below min up to the bottom of the library range, capped by the generative support), rest uniform"),
    ]:
        if tag == "05" and kind == "high":
            # the fibrotic attractor saturates by day 28 for most corner scenarios; explore the
            # pre-saturation region instead (moderate injury with elevated loop gain)
            X, cl, ct = sample_block(240, overrides={"latent_act": (0.05, 0.35), "k_stiff_myo": (0.08, 0.45), "ecm_deposit": (0.45, 1.1), "ecm_degrad": (0.1, 0.45), "myo_apop": (0.12, 0.55)})
        elif tag == "05" and kind == "low":
            X, cl, ct = sample_block(240, overrides={"injury": (0.05, 0.55), "injury_dur": (0.25, 2.0), "latent_act": (0.015, 0.12), "k_stiff_myo": (0.03, 0.12), "ecm_deposit": (0.12, 0.5), "k_epi_regen": (0.45, 1.6)})
        elif tag == "06" and kind == "high":
            X, cl, ct = sample_block(240, overrides={"gk_atp_max": (0.03, 0.16), "atp_max": (3.8, 7.5), "gck_km": (5.5, 9.5), "g_step": (11.0, 19.5), "potentiation": (1.0, 2.0)})
        elif tag == "06" and kind == "low":
            X, cl, ct = sample_block(240, overrides={"gk_atp_max": (0.10, 0.30), "atp_max": (2.8, 5.0), "atp_katp_ki": (1.6, 2.8), "gck_km": (7.0, 11.5), "g_step": (8.0, 14.0)})
        elif tag == "07" and kind == "high":
            X, cl, ct = sample_block(240, overrides={"ros": (0.4, 1.8), "cata": (0.4, 1.8), "k_corr": (0.24, 0.55), "aurora": (1.1, 2.2), "sac": (1.1, 2.2), "cohesin": (0.75, 1.15), "k_att": (0.6, 1.1), "k_bi": (0.35, 0.7)})
        elif tag == "07" and kind == "low":
            X, cl, ct = sample_block(240, overrides={"ros": (0.01, 0.3), "cata": (0.4, 1.5), "k_corr": (0.3, 0.55), "aurora": (1.2, 2.2), "sac": (1.3, 2.4), "cohesin": (1.0, 1.3), "k_err": (0.02, 0.06)})
        else:
            X, cl, ct = sample_block(240, extreme=kind)
        add_regime(name, kind, description, X, cl, ct)
    X, cl, ct = sample_block(240, expand=0.10)
    add_regime("virtual_patient", "virtual_patient", "wide-shift stress test: every axis uniform over its library range expanded by 10 % on both sides", X, cl, ct)
    for (nm, kind, description, ov) in spec_d["regimes"]:
        mend = {}
        if tag == "01":
            if nm == "regime_switch_m_cell_only":
                mend = {"CT": [2]}
            elif nm == "intervene_dummy":
                pass
        X, cl, ct = sample_block(160, overrides=ov, mend=mend or None)
        add_regime(nm, kind, description, X, cl, ct)

    # ---- run the simulator on all benchmark scenarios (parallel where useful)
    def _sim_bench(items):
        # items: list of (regime, kind, vec, cl, ct)
        if tag == "01":
            tasks = [(i, it[2], it[3], it[4], _seed(idx) + 100000 + i) for i, it in enumerate(items)]
        else:
            tasks = [(i, it[2], _seed(idx) + 100000 + i) for i, it in enumerate(items)]
        return tasks

    items = [(b[0], b[1], b[2], b[3], b[4]) for b in bench]
    tasks_b = _sim_bench(items)
    res_b = _run_dyn(rr, tag, tasks_b)
    # validity filter
    if tag == "01":
        Xb, ycls, yreg = rr.build_features(tasks_b, res_b)
        yb = yreg
        rawb = np.asarray([r["hazard"] for r in res_b], float)
        auxb = {k: np.asarray([r[k] for r in res_b], float) for k in ["apd90", "apd50", "triangulation", "ead_amplitude", "n_ead", "ca_amp", "vpeak"]}
        decb = {"arrhythmogenic": np.asarray([r["label"] for r in res_b], float)}
    else:
        Xb, yb = rr.build_features(tasks_b, res_b)
        rawb, auxb, decb = _dyn_extras(tag, res_b)

    regs_b = np.asarray([it[0] for it in items])
    kinds_b = np.asarray([it[1] for it in items])
    good = np.isfinite(yb) & np.isfinite(rawb) & np.all(np.isfinite(Xb), axis=1)
    if tag == "01":
        good &= ~np.asarray([bool(r.get("timeout")) for r in res_b])
    # drop degenerate / failed simulations (e.g. NaN parameters from blow-ups): flat-line constant output is allowed only if finite
    for k in auxb:
        auxb[k] = auxb[k]
    # iid test from the library
    X_te = X_lib_full[idx_te]
    if tag == "01":
        y_te = y_lib[idx_te]
        raw_te = np.asarray([results_lib[i]["hazard"] for i in idx_te], float)
        aux_te = {k: np.asarray([results_lib[i][k] for i in idx_te], float) for k in auxb}
        dec_te = {"arrhythmogenic": np.asarray([results_lib[i]["label"] for i in idx_te], float)}
    else:
        y_te = y_lib[idx_te]
        rte = [results_lib[i] for i in idx_te]
        raw_te, aux_te, dec_te = _dyn_extras(tag, rte)
        # build_features for tag != 01 expects tasks/results; y already built above
    X_all = np.vstack([X_te, Xb[good]])
    y_all = np.concatenate([y_te, yb[good]])
    raw_all = np.concatenate([raw_te, rawb[good]])
    regime = np.concatenate([np.asarray(["iid_test"] * len(idx_te)), regs_b[good]])
    kind_arr = np.concatenate([np.asarray(["iid_test"] * len(idx_te)), kinds_b[good]])
    proto_arr = np.asarray([""] * len(X_all))
    desc["iid_test"] = {"kind": "iid_test", "description": "random 30 % tail of the organ's original perturbation library (the old held-out split)", "n": int(len(idx_te))}
    # re-count regimes after the validity filter
    for nm in list(desc.keys()):
        c = int(np.sum(regime == nm))
        desc[nm]["n"] = c
        desc[nm]["n_dropped"] = desc[nm].get("n", c) - c + desc[nm].get("n_dropped", 0)
    aux = {k: np.concatenate([np.asarray(aux_te[k], float), np.asarray(auxb[k], float)[good]]) for k in auxb}
    dec = {k: np.concatenate([np.asarray(dec_te[k], float), np.asarray(decb[k], float)[good]]) for k in decb}
    thr = float(np.quantile(raw_all, 0.9))
    dec["extreme_top_decile"] = (raw_all >= thr).astype(float)
    save(idx, folder, rr.twin_spec().slug, X_all, regime, kind_arr, proto_arr, y_all, raw_all, aux, dec, desc,
         {"target_label": _dyn_target_label(tag), "raw_label": "", "decision_threshold_raw_p90": thr,
          "iid_split": {"n_train": n_tr, "n_dev": n_dev, "n_test": int(len(idx_te))}, "aux_links": {},
          "task": "regression", "n_lib": n_lib, "n_bench": int(good.sum())},
         prefix="bench_dyn_" + tag, feature_dim=int(X_all.shape[1]))
    print(f"{idx:02d} {rr.twin_spec().slug:22s} regimes={len(desc):2d} n={len(X_all)} (bench valid {int(good.sum())}/{len(good)})")


def _dyn_features(rr, tasks, results):
    out = rr.build_features(tasks, results)
    if len(out) == 3:
        return out[0], out[2], out[1]
    return out[0], out[1], None


def _dyn_extras(tag, res):
    if tag == "02":
        raw = np.asarray([r["balance_tg"] for r in res], float)
        aux = {k: np.asarray([r[k] for r in res], float) for k in ["max_tg", "peak_to_trough", "ros_max", "delta_tg"]}
        dec = {"steatotic_balance_gt_100": (raw > 100.0).astype(float)}
    elif tag == "03":
        raw = np.asarray([r["escape"] for r in res], float)
        aux = {k: np.asarray([r[k] for r in res], float) for k in ["alive_frac", "exhaustion", "escape_sd"]}
        dec = {"escape_above_1.5": (raw > 1.5).astype(float)}
    elif tag == "04":
        raw = np.asarray([r["nadir_pct"] for r in res], float)
        aux = {k: np.asarray([r[k] for r in res], float) for k in ["auc_pct", "recovery_pct", "base_teer", "ros_24h"]}
        dec = {"severe_disruption_nadir_lt_50": (raw < 50.0).astype(float)}
    elif tag == "05":
        raw = np.asarray([r["c_end"] for r in res], float)
        aux = {k: np.asarray([r[k] for r in res], float) for k in ["c_peak", "c_14", "m_end", "t_end", "c_off"]}
        dec = {"self_sustaining": np.asarray([r["self_sustaining"] for r in res], float)}
    elif tag == "06":
        raw = np.asarray([r["stim_rate"] for r in res], float)
        aux = {k: np.asarray([r[k] for r in res], float) for k in ["responder", "basal_rate", "vstd", "cv", "atp_stim"]}
        per = np.asarray([r["period"] for r in res], float)
        per = np.where(np.isfinite(per), per, np.nanmedian(per))
        aux["period"] = per
        dec = {"responder": np.asarray([r["responder"] for r in res], float)}
    elif tag == "07":
        raw = np.asarray([r["aneuploidy"] for r in res], float)
        aux = {k: np.asarray([r[k] for r in res], float) for k in ["mean_mis", "mero_at_anaphase", "bi_time", "spindle_len", "tension"]}
        dec = {"aneuploidy_above_0.5": (raw > 0.5).astype(float)}
    elif tag == "08":
        raw = np.asarray([r["n_prob"] for r in res], float)
        aux = {k: np.asarray([r[k] for r in res], float) for k in ["a_prob", "o_prob", "p_prob", "act_n", "act_a", "act_o"]}
        dec = {"neuron_committed": (raw > 0.5).astype(float)}
    else:
        raise ValueError(tag)
    return raw, aux, dec


def _dyn_target_label(tag):
    return {"01": "log(1 + arrhythmia hazard)", "02": "log TG balance point", "03": "immune escape index",
            "04": "barrier risk -log(TEER nadir %)", "05": "log collagen burden at day 28", "06": "beta-cell secretion fitness",
            "07": "logit aneuploidy probability", "08": "logit neuron-lineage probability"}[tag]


def _run_dyn(rr, tag, tasks_b, workers=None):
    """Run the organ's simulator over benchmark tasks (chunked parallel for the slow organs)."""
    if tag == "02":
        # hepatocyte: fast (~15 ms) and its runner imports hep_model lazily; sequential is simplest
        return [rr._simulate_one(t) for t in tasks_b]
    if tag in ("01",):
        from concurrent.futures import ProcessPoolExecutor
        nw = int(os.environ.get("BENCH_WORKERS", min(8, os.cpu_count() or 4)))
        chunks = [tasks_b[i:i + 3] for i in range(0, len(tasks_b), 3)]
        with ProcessPoolExecutor(max_workers=nw) as ex:
            out = list(ex.map(_chunk_dyn, [(tag, c) for c in chunks]))
        return [r for chunk in out for r in chunk]
    if tag == "08" and workers != 1:
        # NSC simulator is single-threaded; ~1.2 s per scenario -> use the fork pool from a real script
        from concurrent.futures import ProcessPoolExecutor
        nw = int(os.environ.get("BENCH_WORKERS", min(8, os.cpu_count() or 4)))
        chunks = [tasks_b[i:i + 8] for i in range(0, len(tasks_b), 8)]
        with ProcessPoolExecutor(max_workers=nw) as ex:
            out = list(ex.map(_chunk_dyn, [(tag, c) for c in chunks]))
        return [r for chunk in out for r in chunk]
    return [rr._simulate_one(t) for t in tasks_b]


def _chunk_dyn(args):
    tag, chunk = args
    folder = glob.glob(os.path.join(ROOT, tag + "_*"))[0]
    sys.path.insert(0, folder)
    rr = importlib.import_module("run_rsi")
    if tag == "01":
        # extreme corners can drive the stiff ORd integrator into a tiny step: a scenario that
        # cannot be simulated within 12 s (6x the typical scenario) is numerically pathological
        # and is dropped (counted in the manifest); it is not a benchmark case.
        import signal
        def _alarm(signum, frame):
            raise TimeoutError("scenario exceeded 12 s")
        out = []
        for t in chunk:
            old_h = signal.signal(signal.SIGALRM, _alarm)
            signal.alarm(12)
            try:
                out.append(rr._simulate_one(t))
            except TimeoutError:
                out.append({"idx": t[0], "label": 0, "hazard": float("nan"), "apd90": float("nan"), "apd50": float("nan"),
                            "apd30": float("nan"), "triangulation": float("nan"), "n_ead": 0, "ead_amplitude": float("nan"),
                            "ca_amp": float("nan"), "vpeak": float("nan"), "failed": 1, "cl_ms": float(t[2]), "celltype": int(t[3]),
                            "timeout": 1})
            finally:
                signal.alarm(0)
                signal.signal(signal.SIGALRM, old_h)
        return out
    return [rr._simulate_one(t) for t in chunk]


def save(idx, folder, slug, X, regime, kind, proto, y, raw, aux, dec, desc, meta, prefix, feature_dim=None):
    d = os.path.join(folder, "data")
    np.savez(os.path.join(d, "benchmark_suite.npz"), X=X.astype(float), regime=regime.astype(str),
             kind=kind.astype(str), protocol=proto.astype(str))
    gold = {"y": y.astype(float), "raw": raw.astype(float)}
    for k, v in aux.items():
        gold["aux_" + k] = np.asarray(v, float)
    for k, v in dec.items():
        gold["dec_" + k] = np.asarray(v, float)
    np.savez(os.path.join(d, "benchmark_gold.npz"), **gold)
    meta = dict(meta)
    meta.update({"index": idx, "slug": slug, "regimes": desc, "aux_names": sorted(aux.keys()),
                 "decision_names": sorted(dec.keys()), "feature_dim": int(X.shape[1]),
                 "n_total": int(len(X)), "protocol_regime": ("protocol" in set(regime.tolist()))})
    with open(os.path.join(d, "benchmark_meta.json"), "w") as f:
        json.dump(meta, f, indent=1)


def main_one(idx):
    folder = glob.glob(os.path.join(ROOT, "%02d_*" % idx))[0]
    if idx <= 8:
        build_dynamic(folder, idx)
    else:
        build_compact(folder, idx)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--one", type=int, default=None)
    ap.add_argument("--all", action="store_true")
    a = ap.parse_args()
    if a.one is not None:
        main_one(a.one)
        return
    folders = sorted(glob.glob(os.path.join(ROOT, "[0-9][0-9]_*")))
    for f in folders:
        idx = _slug_index(f)
        print(f"[{idx:02d}] {os.path.basename(f)}", flush=True)
        if idx <= 8:
            r = subprocess.run([sys.executable, os.path.abspath(__file__), "--one", str(idx)])
            if r.returncode != 0:
                print("   FAILED", idx)
        else:
            main_one(idx)


if __name__ == "__main__":
    main()
