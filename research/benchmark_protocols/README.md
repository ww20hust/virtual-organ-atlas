# Held-out benchmark protocol — pre-registration (2026-12-17)

Written before any benchmark candidate was simulated or scored. Sections 1–7 are the
pre-registration as written on the morning the suites were built; the closing section
("What changed during implementation") records every rule that was revised afterwards
and why, so the document stays an honest record rather than a retro-fitted one.

The old validation protocol had one weakness: each organ's only held-out test was the random 30 % tail
of its *own* perturbation library, scored with one number (held-out R² on one
target). A twin can score well on that tail by interpolating inside the same
distribution that produced its training data. The benchmark below asks the harder
questions a surrogate of an organ should pass, and every number reported on the
site comes from it.

## What is frozen

For every organ the following files are frozen and written by
`scripts/build_benchmarks.py` (not by the RSI runners):

- `data/benchmark_suite.npz` — inputs `X` (raw axes, organ-native units) and
  `regime` (label per scenario);
- `data/benchmark_gold.npz` — simulator read-outs for every benchmark scenario:
  the modelling target, the raw phenotype, the auxiliary read-outs that are NOT
  training targets (so "train on one read-out, test on another" is genuine
  multi-output OOD) and the decision endpoints;
- `data/benchmark_meta.json` — regime list, descriptions and sizes, split sizes,
  target / raw labels, auxiliary links and the decision threshold. The original
  i.i.d. 30 % tail is the `iid_test` regime and is generated with the same fixed
  permutation (`seed 7`) the runners use, so it is the old test split exactly;
- `data/benchmark_protocols.json` (organ 31 only) — the 13 named closed-loop
  protocols as an input matrix `X` (13 × 12).

The black-box baselines are not stored in the suite: they are refit inside
`core.benchmark.evaluate` on the calibration pool (train + dev) at scoring time, so
there is one implementation of the baseline and it can never drift from the suite.

Regimes (`regime` array, one per scenario):

| regime | what it is |
|---|---|
| `iid_test` | random 30 % tail of the organ's original library (the old test split) |
| `extrap` | held-out corner (400 scenarios): 4–6 axes pushed jointly outside the library range, 5–45 % of the axis span beyond min/max (compact organs; log-sampled axes pushed in log space), rest uniform; dynamic organs push 5–40 % inside the simulator's physical support |
| `tail_high` | rare extreme states (240): 2–4 axes pushed to the upper extreme — from the 93rd percentile (compact) / top of the library range (dynamic) up to 1.25× max, capped by the simulator's support; rest uniform |
| `tail_low` | same at the lower extreme (from 1.25× below min up to the 7th percentile), clipped at physical bounds / support |
| `regime_switch_*` | organ-specific biological regimes the library rarely or never samples (severe disease / antagonist / low-perfusion states), 2–3 per organ: 160 (dynamic) or 180 (compact) scenarios, ranges listed per organ in `scripts/build_benchmarks.py` (`DYNAMIC_REGIMES`, `COMPACT_REGIMES`) |
| `intervention_*` | organ-specific intervention states held out of training (drug / knockout / chronic perturbation), 2 per organ: 160 or 180 scenarios |
| `virtual_patient` | wide-shift stress test (240): every axis uniform over its library range expanded by 10 % on both sides (dynamic: expanded, clipped at support) |
| `protocol` (organ 31 only) | the 13 named closed-loop protocols of the jellyfish model, replayed for 144 h; scored as a separate protocol-replay read-out, not pooled into the R² regimes |

Every organ therefore has 10 scored regimes (5 generic + 5 organ-specific), except
organ 31 which has 5 generic regimes plus the protocol-replay read-out. The names,
sizes and one-line descriptions actually stored are in each organ's
`data/benchmark_meta.json` (and mirrored in `benchmarks/manifest.json`).

Regime construction always uses a fixed seed (`20261217 + organ index`) so the
suite is reproducible; a regime that a simulator cannot produce (e.g. a
non-physiological parameter combination that fails numerically) is dropped and the
drop is listed in `benchmarks/manifest.json`.

## Scored quantities (all computed by `core/benchmark.py`)

For every organ and every regime:

- regression: R² (on the modelling target), RMSE, MAE, Spearman ρ, the same
  Spearman ρ on the raw phenotype scale, and 90 % coverage of the cross-conformal
  interval `ŷ ± q̂` (q̂ from the calibration pool only);
- **bulk-scale skill** `r2_bulk = 1 − MSE / var(y_iid)` for every regime: R² against
  a regime's own variance blows up when a regime's gold collapses onto a floor or
  ceiling, so the bulk-scale number is reported beside it;
- **multi-output OOD**: each twin (trained on the organ's modelling target only)
  is scored on auxiliary simulator read-outs it was never trained on by Spearman ρ
  over the whole suite and over non-iid regimes, plus R² after a single isotonic
  link fitted on the calibration pool only (`r2_iso_all`);
- **calibration / uncertainty**: mean interval width, 90 % coverage per regime;
- **robustness**: worst-regime R² (over non-saturated regimes), extrapolation R²,
  mean R² over all non-iid regimes, and the drop ΔR² = R²(iid_test) − R²(extrap);
- **decision benchmarks** where the organ has a natural decision: AUROC of the
  raw-scale prediction at the simulator's own threshold (all scenarios and iid
  only) and the prevalence of that endpoint.

### Headline benchmark score

`B = 0.5 · R²_iid + 0.5 · mean R² over the other (non-saturated) regimes` for every
organ (the oocyte and NSC targets are modelled on the logit scale, so their R² is a
logit-scale R² and the probability-space Brier/ECE are reported alongside). `B` is
computed identically for the evolved twin, its sign-constrained prior and every
black-box baseline.

Tier is decided on the frozen benchmark:

- **Tier A** — paired-bootstrap gate significant with positive mean loss reduction
  and Δ > 0.01; probes clear; headline B ≥ 0.60; worst scored regime R² ≥ 0 (no
  regime below the mean predictor); extrapolation R² ≥ 0.60; at least one auxiliary
  read-out at Spearman ρ ≥ 0.60.
- **Tier B** — gate improved and probes clear, but one of the absolute bars above is
  not met.
- **Tier C** — positive mean loss reduction but the gate is not significant.
- **Tier D** — the gate fails, a probe fires, or the headline B is negative (the
  twin is worse than predicting the mean across regimes, whatever its relative gain
  over the prior). "Gate improved" means the paired-bootstrap gate is significant
  with positive mean loss reduction and Δ > 0.01 in R²-equivalent.

For a classification organ the worst-regime and extrapolation bars are replaced by
"at least one auxiliary read-out at Spearman ρ ≥ 0.60".

The old library-split tier is kept beside it as `library_tier` for continuity.

## RSI upgrades that the benchmark forces (implemented in `core/rsi.py`)

1. **Regime-aware verifier (block-grouped CV).** The old verifier was random
   5-fold CV on train+dev, so every fold contained near-duplicates of every other
   fold. The upgraded verifier cuts the calibration pool into **12 distribution
   blocks**: the scenarios are projected on their first two principal components and
   a 2 × 5 quantile grid is cut, alternating halves so each block spans a coherent
   region of perturbation space; a second orientation swaps the components. Each
   block is held out once per repeat (2 repeats), so a term must help on regions
   it was not fitted on.
2. **Synthetic corner folds + worst-fold (CVaR) objective.** Two further folds
   validate on synthetic corner scenarios drawn outside the library range from the
   public simulator (fixed seed; 240 compact / 200 dynamic per organ; cached as
   `data/verifier_corners.npz` for the dynamic organs). Every calibration fold
   trains with **all** corner rows appended, weighted 1.0, so the twin is fitted on
   a wider support than the raw library while the frozen benchmark is untouched.
   The fitness is `(1 − 0.25)·mean(10 block folds) + 0.25·mean(2 corner folds)`,
   then `0.5·fitness + 0.5·CVaR₂₀(12 folds) − penalty · genes`: half the weight sits
   on the worst fifth of folds. Ridge strength is chosen by the same folds. After
   evolution the shipped weights are refit on the training split plus the synthetic
   corner rows, and the cross-conformal quantile q̂ is the pooled absolute residual
   of the same block folds (fitted with the same corner-augmented recipe), so the
   interval describes the model that is actually shipped.
3. **Feature transforms.** The twin stays the same interpretable
   `η = b + Σ w z + Σ g v u`; candidate terms added by RSI are unchanged, with
   two new proposal families appended after the existing ones: `hinge_tail`
   (one-sided hinges `relu(x − q90)` and `relu(q10 − x)` on every axis — linear in
   the bulk, saturating outside) and `ratio_power` (clipped log-ratios
   `log(xᵢ/xⱼ)` of the strongest prior axes). Extended terms are sanitised to 0 in
   normalised space when a corner leaves the simulator's domain.
4. **Benchmark gate and probes run on the frozen suite only.** After evolution the
   twin's weights (architecture + training split + synthetic corner rows) are
   applied unchanged to the frozen suite; it never sees benchmark gold during
   evolution or when the gate is computed.
5. **Gate and probes on the suite.** The paired-bootstrap gate compares per-scenario
   losses of evolved twin vs prior pooled over all non-saturated benchmark rows.
   The label-permutation probe refits the candidate architecture on permuted
   calibration labels and asks whether the gate would still fire against the prior
   on the real labels (100 permutations, ≤ 10 %). The leakage probe refits the
   architecture on permuted training labels and checks it does not beat the prior
   on the real benchmark. A third fact is recorded before either probe: the
   architecture's complexity is the number of active genes kept by the verifier.

## Baselines (refit on train only, never on benchmark gold)

- `prior`: sign-constrained linear twin (the existing prior).
- `ridge_linear`: unconstrained ridge linear model (α = 1) on standardised axes.
- `hist_gb`: scikit-learn `HistGradientBoostingRegressor` on the same axes
  (a strong black-box reference for tabular targets).
- `mlp`: scikit-learn multilayer perceptron (two hidden layers, 64 and 32) on
  standardised axes.

A twin is only worth shipping if it beats the black-box baselines on the
regimes that matter (extrapolation and tail), not just in-distribution.

## Per-organ regime definitions (frozen)

The 22 compact organs (09–30) and organ 31 share one builder: ranges come from
each model's `SAMPLE`; `extrap`, `tail_high`, `tail_low`, `virtual_patient` are
generic. Organ-specific regimes use the axes and ranges listed in
`scripts/build_benchmarks.py` (`COMPACT_REGIMES`); the authoritative list of every
organ's regime names, sizes and one-line descriptions is each organ's
`data/benchmark_meta.json`. Examples:

- nephron: `regime_switch_heart_failure` (low MAP 55–70 mmHg, high efferent tone,
  high aldosterone, high renin, high protein); `intervention_acei` (low efferent
  tone, high renin); `intervention_nsaid` (NSAID 1, low afferent tone).
- bone: `regime_switch_postmenopause` (oestrogen ≤ 0.15, high RANKL, high
  sclerostin, high age); `intervention_antiresorptive` (RANKL ≤ 0.25, OPG ≥ 2.0).
- epidermis: `regime_switch_atopic` (IL-4 ≥ 2.0, filaggrin ≤ 0.35, pH ≥ 6.3,
  protease ≥ 1.7); `intervention_emollient` (humidity 0.95–1.0, ceramide ≥ 1.9,
  glycerol ≥ 1.8).
- platelets: `regime_switch_thrombocytopenia` (fibrinogen ≥ 5.5, low ADP, low
  thrombin, low collagen); `intervention_dual_antiplatelet` (P2Y12i ≥ 0.85,
  aspirin ≥ 0.85).
- erythrocyte: `regime_switch_altitude_acidosis` (pO₂ 25–40, pH 7.12–7.25, high
  pCO₂, 2,3-BPG mutase ≥ 1.9, altitude ≤ 0.65); `intervention_hyperoxia` (pO₂ ≥ 118,
  CO 0, Hb ≥ 165).
- skeletal muscle: `regime_switch_hyperkalaemic_fatigue` (K⁺ 9.5–11, pH 6.55–6.7,
  Pi ≥ 30, lactate ≥ 17, ATP ≤ 0.25); `intervention_warmup` (temperature ≥ 39,
  perfusion ≥ 1.4, pH ≥ 7.05).
- adipocyte: `regime_switch_fasting_stress` (catecholamine ≥ 2.1, insulin ≤ 0.2,
  ATGL ≥ 1.7, HSL ≥ 1.7, perilipin ≤ 0.5); `intervention_insulin_clamp`
  (insulin ≥ 2.2, glucose ≥ 1.7, lipogenic ≥ 1.7).
- melanocyte: `regime_switch_summer_sun` (UV ≥ 2.1, α-MSH ≥ 2.0, MC1R ≥ 1.7,
  pH 5.2–5.6, copper ≥ 1.6); `intervention_depigmenting` (tyrosinase ≤ 0.3,
  MITF ≤ 0.3, copper ≤ 0.35, GSH ≥ 1.9); `regime_switch_vitiligo_like`
  (UV 0–0.3, MSH 0.1–0.3, MC1R 0.3–0.5, ROS ≥ 2.0).
- photoreceptor: `regime_switch_bleach` (light ≥ 2.2, transducin ≥ 1.6, PDE6 ≥ 1.6,
  Ca influx ≤ 0.5, recoverin ≤ 0.5); `intervention_dark_adaptation`
  (light ≤ 0.1, GC ≥ 1.6, cGMP high, Ca ≥ 1.6); `regime_switch_retinitis`
  (RPE65 ≤ 0.3, retinal ≤ 0.3, rhodopsin ≤ 0.3, PDE6 ≥ 1.5).
- hair follicle: `regime_switch_androgenetic` (DHT ≥ 2.0, AR ≥ 1.7, TGF-β ≥ 1.8,
  DKK1 ≥ 1.8, Wnt ≤ 0.35); `intervention_minoxidil_like` (Wnt ≥ 2.1, IGF-1 ≥ 1.9,
  VEGF ≥ 1.9, DKK1 ≤ 0.4).
- neutrophil: `regime_switch_sepsis` (bacteria ≥ 2.2, CXCL8 ≥ 2.1, NOX2 ≥ 1.6,
  MPO ≥ 1.6, oxygen ≥ 1.4, glucocorticoid 0); `intervention_steroid`
  (glucocorticoid ≥ 0.9, IL-10 ≥ 1.9).
- endothelium: `regime_switch_cytokine_storm` (VEGF ≥ 2.1, histamine ≥ 2.1,
  IL-6 ≥ 2.1, ROS ≥ 2.1, ang2 ≥ 2.1, glycocalyx ≤ 0.4); `intervention_recovery`
  (glycocalyx ≥ 1.8, Tie2 ≥ 1.8, eNOS ≥ 1.7, ROS ≤ 0.3, albumin ≥ 1.4).
- thyroid: `regime_switch_graves` (TSH ≤ 0.2, TSHR ≥ 1.6, TSI ≥ 1.6, iodine ≤ 0.3,
  TPO Ab 0); `regime_switch_hashimoto` (TPO antibody ≥ 2.5, TPO ≤ 0.4, Tg ≤ 0.4,
  TSH ≥ 2.0); `intervention_thyroxine_suppression` (TSH ≤ 0.2, iodine ≥ 2.3,
  TPO ≥ 1.6).
- dopaminergic: `regime_switch_parkinson` (α-synuclein ≥ 2.0, complex-I ≤ 0.4,
  ROS ≥ 2.0, proteasome ≤ 0.4, TH ≤ 0.4, VMAT2 ≤ 0.4); `intervention_l_dopa`
  (tyrosine ≥ 2.0, BH4 ≥ 1.7, TH ≥ 1.7, AADC ≥ 1.7, ROS ≤ 0.3).
- sperm: `regime_switch_oxidative_stress` (ROS ≥ 2.1, lipid peroxidation ≥ 1.4,
  DNA frag ≥ 0.5, viscosity ≥ 2.6, ATP ≤ 0.25); `regime_switch_capacitation`
  (progesterone ≥ 1.7, CatSper ≥ 1.6, Slo3 ≥ 1.6, pH ≥ 8.0, zinc ≤ 0.3).
- cochlea: `regime_switch_noise_trauma` (noise ≥ 2.1, ROS ≥ 2.1, stereocilia ≤ 0.4,
  tip link ≤ 0.4, connexin26 ≤ 0.4); `intervention_antioxidant` (ROS ≤ 0.25,
  noise ≤ 0.2, support cell ≥ 1.7, prestin ≥ 1.8).
- parietal: `regime_switch_ppi_refractory` (PPI ≥ 0.9, H. pylori ≥ 2.0,
  atrophy ≥ 0.8, histamine ≥ 2.0, gastrin ≥ 2.0); `regime_switch_atrophic`
  (atrophy ≥ 0.9, HKA ≤ 0.4, gastrin ≥ 2.0).
- chondrocyte: `regime_switch_oa_flare` (IL-1β ≥ 2.1, TNF-α ≥ 2.0, MMP-13 ≥ 1.6,
  ADAMTS ≥ 1.6, TIMP-3 ≤ 0.4, load ≥ 2.4); `intervention_anabolic`
  (TGF-β ≥ 2.0, IGF-1 ≥ 2.0, SOX9 ≥ 1.7, TIMP-3 ≥ 1.7, IL-1β ≤ 0.15).
- enteric neuron: `regime_switch_postop_ileus` (opioid ≥ 2.1, inflammation ≥ 2.1,
  nNOS ≥ 1.6, ACh ≤ 0.35, stretch ≤ 0.35); `intervention_prokinetic`
  (ACh ≥ 1.7, M3 ≥ 1.7, ICC ≥ 1.7, opioid 0, nNOS ≤ 0.4).
- mast cell: `regime_switch_anaphylaxis` (allergen ≥ 2.2, IgE ≥ 2.1, FcεRI ≥ 1.7,
  Syk ≥ 1.7, Ca influx ≥ 1.6, cromolyn 0); `intervention_stabiliser`
  (cromolyn ≥ 0.9, glucocorticoid ≥ 0.9, SHIP-1 ≥ 1.8).
- acinar: `regime_switch_pancreatitis` (CCK ≥ 2.4, trypsin activation ≥ 1.6,
  cathepsin B ≥ 1.6, NF-κB ≥ 2.0, autophagy ≤ 0.4); `intervention_secretagogue`
  (ACh ≥ 2.1, secretin ≥ 2.0, CFTR ≥ 1.7, zymogen ≥ 1.7, CCK ≤ 0.15).
- olfactory: `regime_switch_anosmia` (odorant ≥ 2.3, GRK3 ≥ 1.7, PDE1C ≥ 1.7,
  CaM ≥ 1.9, CNGA2 ≤ 0.4, ANO2 ≤ 0.4); `intervention_sensitisation`
  (PDE1C ≤ 0.3, GRK3 ≤ 0.3, CaM ≤ 0.3, ACIII ≥ 1.6, CNGA2 ≥ 1.6).
- jellyfish (31): the 13 named `PROTOCOLS` (control, ADT-007, BAY-293, LY294002,
  ipatasertib, SAHA, heat shock, co-treatments, persistent exposure) stored in
  `data/benchmark_protocols.json` and replayed through the simulator; scored as a
  protocol-replay read-out (Spearman ρ of the predicted vs simulated rejuvenated
  tissue G_end, washout-only ρ, top-3 overlap, AUROC of rejuvenated vs arrested).

The 8 dynamic organs use the same regime taxonomy with the biological meanings in
`scripts/build_benchmarks.py` (`DYNAMIC_REGIMES`): cardiomyocyte (bradycardia
1500 ms, tachycardia 1000 ms, M-cell-only, hERG-loss corner), hepatocyte
(high-fat high-sugar diet, fasting/low-insulin, high-VLDL-export), tumour–immune
(high PD-1 blockade × high avidity, immunosuppressive niche, antigen-loss niche),
gut (high-exposure × high-ROS, pore-forming, cytotoxic), alveolus (senescent
epithelium, high latent activation, fibrosis-prone), β-cell (low ATP/ADP,
K_ATP-gain-of-function, glucokinase-loss), oocyte (high ROS, SAC-weak, cohesin-low),
NSC (Notch-high, neurogenic-TF-overexpression, Sholl-like).

## What changed during implementation

Recorded here after the first full scoring pass, with the reason for each change:

1. **Saturated regimes are excluded from R² aggregates.** A regime whose simulator
   gold collapses onto a floor or ceiling (std < 10 % of the iid spread) has a
   numerically meaningless R² — e.g. the mast-cell non-IgE and anti-IgE regimes have
   gold std < 1e-4 while the twin's spread is the iid spread, so R² reads −10¹⁰ for
   every model. Such regimes are flagged `saturated`, keep their `r2_bulk`
   (1 − MSE / var_iid) and are excluded from B, the gate and the probes. The rule was
   raised from 5 % to 10 % once the first pass showed regimes at 6–8 % of the iid
   spread still inflating |R²| into the tens.
2. **Non-finite extended terms are sanitised to 0 in normalised space.** At a few
   synthetic corners the bone model's log/power intermediates leave their domain;
   previously that produced NaN features that poisoned the closed-form fit (theta
   had NaN entries and the twin predicted NaN everywhere). The extended feature
   blocker now maps non-finite values to 0 (zero contribution), which preserves the
   ordering of levels.
3. **The label-permutation probe was redefined.** The first implementation shuffled
   the *benchmark labels* and kept the fitted weights. That fired on the two
   best-scoring organs (platelet B = 0.86, mast cell B = 0.99): a twin that is
   closer to the truth than its prior is closer to a shuffled truth too, so the
   probe measured nothing about leakage. It is now the falsification it was meant
   to be: refit the candidate architecture on permuted calibration labels and test
   whether it still beats the prior on the real benchmark labels (both organs: 0 %).
4. **Two absolute bars were added to Tier A.** The first rule only required the
   gate + probes + extrapolation R², and awarded Tier A to organs whose benchmark
   headline B was negative (gut epithelium, skeletal muscle: iid R² > 0.9 but
   R² < 0 in censored regimes). Tier A now also requires B ≥ 0.60 and worst
   non-saturated regime R² ≥ 0.
5. **Organ 31 protocol rows moved out of the R² suite.** With 13 rows scored by R²
   they dominated nothing but made the regime mean noisy; they are now their own
   read-out (see above).
6. **Numerically invalid scenarios are dropped and counted.** A few corner
   scenarios leave a simulator's domain (non-finite output from the ODE
   integrator). They are dropped from the suite and the count is stored per
   regime as `n_dropped` in `data/benchmark_meta.json` (bone `extrap` 2,
   epidermis `extrap` 41 + `tail_high` 1, erythrocyte `extrap` 77). For the
   cardiomyocyte the ORd-based simulator is a stiff ODE system: a small number of
   extreme-corner scenarios did not integrate within a 12 s per-scenario budget
   and were dropped the same way (per-scenario SIGALRM in the builder).
7. **Dynamic organs' `extrap` / `tail` sampling is bounded by physical support.**
   Unbounded pushes produced non-physiological parameter combinations that the
   simulators cannot integrate or that collapse to a fixed point; sampling is
   therefore clipped at an explicit support box per organ (also in
   `scripts/build_benchmarks.py`).

8. **Corner rows inside the folds (a bug found by the conformal check).** In the
   first upgraded runs a reset flag (`_aug_folds = False` after the fold list was
   built) silently dropped the synthetic corners from the calibration fold training
   sets, while the final weights were still fitted with them. The cross-conformal
   interval exposed it: it is computed on the same block folds, so it under-covered
   the shipped model (e.g. 0.45 on the parietal cell, 0.58 on the chondrocyte,
   0.68 on the jellyfish) instead of the nominal 0.90. The flag is fixed, the
   conformal quantile is taken over the pooled block-fold residuals of the
   corner-augmented recipe, and every organ was re-run. All results quoted on the
   site and in `benchmarks/` are from the fixed runs.

9. **Resume trim over the gene cap (a second bug found while re-running organ
   21).** Pass 1 of organ 21 kept a 9-gene architecture while the cap is 8 genes.
   The resume step trimmed the kept architecture by the magnitude of the weights of
   `cfg.init_genome` — the linear prior, whose interaction-gene entries are all
   zero — so the trim kept an arbitrary subset (dominant term `TSH x TSHR` plus
   tail hinges on the axes) instead of the architecture pass 1 had chosen, and pass
   2 then rebuilt from scratch. The trim now refits the resumed architecture and
   ranks its interaction genes by the refitted weights. Organ 21 was re-run from
   scratch under the fixed verifier: its resumed pass now starts from the 8-gene
   architecture pass 1 kept and accepts 6 moves (CV R² 0.885 → 0.895; pass 1 of the
   re-run accepted 13 moves, CV 0.723 → 0.889). All organ-21 numbers on the site
   and in `benchmarks/` are from the re-run.

None of these changes reads benchmark gold to fit anything; they change what is
*scored* and how the tier is *awarded*.

## What was NOT done

- No benchmark scenario was used to choose an organ's axes, candidate terms or
  hyper-parameters before this file was written.
- The auxiliary read-outs in `benchmark_gold.npz` were always computed by the
  simulators; none is a measured dataset.
- The benchmark is still simulator-grounded: it tests generalisation across
  regimes and read-outs of the *same* mechanistic model, not biological validity.
