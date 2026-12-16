# Virtual Life Atlas

**Eight mechanistic virtual tissues, each built from first principles and improved by 120 generations of verifier-gated recursive self-improvement (RSI).**

[![Live site](https://img.shields.io/badge/site-ww20hust.github.io%2Fvirtual--organ--atlas-1f4fd8)](https://ww20hust.github.io/virtual-organ-atlas/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Python 3.13](https://img.shields.io/badge/python-3.13-blue.svg)](requirements.txt)

The Virtual Life Atlas is a research codebase and interactive showcase of eight virtual organs and tissues. Each organ is an executable biophysical model (ODE system, agent-based co-culture or gene-regulatory network) that defines a *virtual phenotype*. From a library of simulated perturbations we train a compact, interpretable **structured twin** — sign-constrained main effects plus a sparse set of interaction genes — and then let a **verifier-gated RSI loop** discover which interaction terms genuinely improve held-out prediction. The verifier inside the loop is repeated 5-fold cross-validation (2 × 5-fold) on the calibration pool (train + dev); the test split is never seen during evolution. A paired-bootstrap gate and two falsification probes decide whether an improvement counts. Improvement is organised as **stacked passes of one RSI history**: each pass re-reads the literature critically, audits the prior's sign directions against the simulator, cleans the hypothesis library, and resumes from the architecture the previous pass kept — 240 generations in one continuous record.

> **Scope and honesty.** Ground truth here is each organ's *simulator*, not a patient cohort. The twin is a surrogate of that simulator, and RSI improves the surrogate. Evidence tiers describe statistical robustness on held-out virtual scenarios, not clinical validity. This is research software, not a medical device.
>
> **Long-horizon goal — a virtual personalised human brain, consciousness preserved.** That is the north star this atlas points at, laid out rung by rung on the site (`#/horizon`): eight cell- and tissue-scale organs, then a coupled virtual organism, then a virtual brain, then consciousness preserved. Eight simulators are a first step on a long road — nobody has yet modelled a whole human brain at cell resolution, and how consciousness arises from physical structure is an open scientific question — which is exactly why the road starts here.

---

## Live site

**<https://ww20hust.github.io/virtual-organ-atlas/>**

A single-page, dependency-free (no CDN, no build step) interactive site in `docs/`, published with GitHub Pages from the `/docs` folder.

- **On landing — Live RSI console.** All eight organs evolve side by side, replaying their recorded history — 240 generations, two stacked passes in one continuous record — in lockstep: cross-validated R² rising, candidate moves accepted (`verifier_sweep:<term>`, `residual_scan:<term>`, `prune:<term>`, `refit+add_gene`, `refit+swap_gene`, …), interaction genes entering the archive, and **★ milestones** logged whenever best CV R² rises by ≥ +0.01 over the previous milestone. On completion each cell switches to its held-out R², gate Δ and evidence tier. Pause, replay and speed controls are in the console bar.
- **Major RSI improvements, logged as milestones.** A per-organ milestone board plots every ★ on the CV R² trajectory (hover for generation, gain, gene count and the move that produced it); a vertical rule on the organ chart marks where the second pass resumed from the kept architecture. The site is rebuilt from the same records after every run (`scripts/run_all.sh`), so a new milestone appears here as soon as a run lands.
- **First principles** (`#/first-principles`). For each organ: the physical law it starts from, the derivation of its candidate variables, the hypothesis space given to RSI, and what the gate kept read back in the language of the law.
- **Horizon** (`#/horizon`). The ladder from eight virtual organs to a virtual personalised human brain — with every rung labelled by stage (*current* / *next* / *later* / *final goal*).

For every organ the site renders:

- the headline R² (prior → evolved) and the paired-bootstrap Δ with 95% CI;
- interactive charts with crosshair tooltips — action potentials, diet trajectories, T-cell dose–response, TEER washout curves, bistable collagen trajectories, insulin pulse trains, aneuploidy dose–response, GRN trajectories, perturbation screens, and the RSI CV evolution curve with ★ milestone markers;
- a first-principles derivation box and a milestone log (every ★ with generation, gain, genes, move, and the operator mix of the run);
- the main-effect weights and the interaction genes kept by the gate;
- the label-permutation and leakage-probe verdicts, the verifier used inside the loop, a calibrated 90 % cross-conformal interval (coverage 0.87–0.92 on the held-out split), plus the evidence tier;
- a table view for accessibility and a light/dark theme.

The site reads `docs/data.json`, which is regenerated by `scripts/export_web_data.py`.

---

## The eight virtual organs (latest pass)

| # | Organ | Perturbation library | Prior R² | Evolved R² | Δ R² [95% CI] | Genes kept | Tier | Extra readouts |
|---|-------|---------------------:|---------:|-----------:|--------------:|-----------:|:----:|----------------|
| 1 | **Virtual Cardiomyocyte** — ion-channel remodelling → arrhythmia propensity (target: log(1 + hazard)) | 1,800 | 0.794 | 0.872 | +0.026 [0.015, 0.039] | 4 / 234 | **A** | arrhythmogenic AUROC 0.991 (prior 0.993) · 90 % interval coverage 0.91 |
| 2 | **Virtual Hepatocyte** — diet rhythms → lipid balance point | 1,200 | 0.821 | 0.875 | +0.122 [0.077, 0.170] | 8 / 89 | **A** | 3 sign priors released · 90 % interval coverage 0.87 |
| 3 | **Virtual Tumour–Immune Co-culture** — phenotypic states → immune escape | 3,000 | 0.637 | 0.756 | +0.164 [0.125, 0.206] | 7 / 105 | **A** | 1 sign prior released (stress) · niche ranking ρ 0.953 · coverage 0.87 |
| 4 | **Virtual Intestinal Epithelium** — chemical exposure → TEER loss | 2,400 | 0.677 | 0.936 | +0.086 [0.063, 0.117] | 5 / 74 | **A** | risk-ranking ρ 0.956 (test 0.957) · 90 % interval coverage 0.91 |
| 5 | **Virtual Alveolar Niche** — epithelial–fibroblast feedback → self-sustaining fibrosis | 3,600 | 0.697 | 0.733 | +0.084 [0.054, 0.115] | 4 / 119 | **A** | self-sustaining AUROC 0.958 · 90 % interval coverage 0.90 |
| 6 | **Virtual Pancreatic β-cell** — channel/metabolic remodelling → insulin pulse | 2,400 | 0.662 | 0.774 | +0.143 [0.098, 0.182] | 7 / 112 | **A** | 1 sign prior released (kca_gain) · responder AUROC 0.904 · coverage 0.92 |
| 7 | **Virtual Oocyte Spindle** — oxidative stress → chromosome mis-segregation | 2,400 | 0.938 | 0.962 | +0.083 [0.059, 0.110] | 8 / 119 | **A** | Brier 0.0035 → 0.0025, ECE 0.032 → 0.019 · coverage 0.89 |
| 8 | **Virtual Neural Stem Cell** — morphogen/TF pulls → lineage fate | 3,200 | 0.594 | 0.643 | +0.771 [0.533, 1.008] | 8 / 116 | **A** | Brier 0.056 → 0.050, ECE 0.066 → 0.063 · coverage 0.91 |

All R² values are on the untouched held-out test split (30 % of each organ's library; 55 % train, 15 % dev, with train + dev forming the calibration pool). The verifier is **repeated 5-fold cross-validation (5 folds × 2 repeats, averaged)** on that pool; the test split is only touched by the gate. Each organ has now run **240 verifier-gated generations** (two stacked passes of 120 generations × 28 candidates = 3,360 per pass; 6,720 per organ, 53,760 in total; 69 accepted moves, 26 ★ milestones excluding the gen-0 priors). **All eight organs reach Tier A** (gate significant: 95 % CI excludes zero and gain > 0.01, probes clear, held-out R² ≥ 0.60). Every organ's label-permutation probe is **0.0** and every leakage probe is **clear** (leakage Δ between −0.41 and −0.89). The 90 % cross-conformal interval built from calibration out-of-fold residuals covers **0.87–0.92** of held-out test scenarios across the eight organs. Held-out R² is 0.64–0.96 (cardiomyocyte 0.87 on log-hazard; NSC 0.64 on the bimodal logit target).

### What changed in the latest pass

1. **Critical literature pass (72 PubMed queries + NIH iCite, 652 unique records).** Two retracted records were excluded, 25 low-trust, 35 unverified and 6 preprints were not used for modelling; 523 established and 61 credible records were read for ideas (`research/literature_pass_pubmed.md`, raw JSON in `research/literature_raw_pubmed/`, script `research/query_pubmed.py`). Each organ gained **3–7 new physically motivated candidate genes** (named candidates now 74–234 per organ). **Four of the new candidates survived the verifier:** hepatocyte `lipogenic drive x FFA (dnl x ffa_base)`; tumour–immune `T-cell pressure x antigen heterogeneity (T x ag x frac_agdown)`; NSC `Notch^2 x neurogenic TF (Hes1 repression)` and `SHH x oligo TF x (1 - Notch) ventral oligodendrogenesis`. Several of the other new candidates were exact duplicates of terms already in the library and were masked (see 3).
2. **Prior-sign audit on calibration data.** Inside the loop, each CV training fold fits an unconstrained ridge model and votes on every main-effect axis. A prior direction is released when the calibration pool contradicts it in ≥ 85 % of folds and by ≥ 0.03 target SD per feature SD (the test split is never used). **Five prior directions were released:** hepatocyte eating window, insulin sensitivity and PFK (all raise day-3 TG in this model — PFK sits in the glucose-uptake term, insulin sensitivity scales the insulin signal that drives SREBP-1c), tumour–immune metabolic stress (it acts only by lowering tumour proliferation, so its marginal effect on escape is negative) and β-cell `kca_gain` (a Ca²⁺ half-activation constant, so a larger value means less K_Ca current and higher excitability). The released axes become free weights in the prior and the evolved twin. The prior baseline rose for hepatocyte (0.812 → 0.821) and β-cell (0.658 → 0.662) and is flat for tumour–immune (0.638 → 0.637); every other non-zero prior direction was confirmed.
3. **Exact-duplicate candidates collapsed.** **63 of 968 named candidate terms** (corr ≥ 0.9995 on the calibration pool) are synonyms of an earlier term (cardio 2, hepatocyte 7, tumour–immune 12, gut 5, alveolus 11, β-cell 7, oocyte 8, NSC 11). The engine masks the later copy from every search operator, so the verifier no longer pays for the same hypothesis twice; 905 unique candidates remain.
4. **Resume, and what the verifier kept and dropped.** Each pass resumes from `results/prev_architecture.json` (weights refitted on train; only the verifier decides whether it survives). In the second pass, **7 moves were accepted** and 4 of 8 organ architectures changed:
   - *Hepatocyte* (0.875): after the sign release the sweep pruned `n_meals x meal_window`, `ffa_base x vldl_max` and `unrestrained lipolysis in insulin resistance`, and added `lipogenic drive x FFA (dnl x ffa_base)`; kept 8 terms.
   - *Tumour–immune* (0.756, was 0.767): a gene swap replaced `pd1_block x exhaustion_rate` with `T-cell pressure x antigen heterogeneity (T x ag x frac_agdown)` and the verifier then pruned `t_cell_n x frac_agdown`; kept 7 terms. Calibration CV preferred the simpler 7-gene twin (0.7635 vs 0.7624) while the untouched test split scored it 0.011 lower — reported as measured.
   - *β-cell* (0.774): added `K_ATP x KDr (residual repolarisation with K_ATP gain)` from the residual scan; kept 7 terms.
   - *Neural stem cell* (0.643, was 0.632): added `Notch^2 x neurogenic TF` at generation 1 and, in a swap, replaced the tanh fate switch with `SHH x oligo TF x (1 - Notch)`; kept 8 terms. Brier improved (0.053 → 0.050) while ECE rose slightly (0.050 → 0.063).
   - *Cardiomyocyte, gut, alveolus and oocyte*: structure unchanged; none of the new candidates improved repeated CV.
5. **One continuous record.** The exporter (`scripts/export_web_data.py`) stitches the first pass's recorded history (`results/history_pass1.json`) before the second pass's `results/rsi_result.json` history and renumbers generations 1–240; milestones are recomputed on the stitched curve with the same ≥ +0.01 rule. The live console replays all 240 generations and logs when pass 2 resumes.

### Earlier passes — what each one corrected

RSI over a growing atlas is a sequence of passes, each stacked on the last. Three corrections from the early passes are still part of the method and the numbers.

1. **Sign-projection bug in `core/twin.py` (fixed).** `StructuredTwin.project` enforced the main-effect sign constraints with `sign * max(0, sign * w)` using the raw *magnitude* stored in `spec.base_sign`, so the prior's main weights were silently multiplied by sign² and shrunken. It now takes `np.sign(...)`. The corrected linear prior rose substantially (hepatocyte prior test R² 0.16 → 0.81, oocyte 0.39 → 0.94, tumour–immune 0.31 → 0.64); every baseline, evolution curve and gate number on the site and in `results/` was regenerated from the corrected prior.
2. **Cross-validated verifier inside the loop.** With the corrected prior a single 15 % dev split was too noisy to select structure, so the verifier became cross-validation on the calibration pool (train + dev, 70 % of the library); it is now the mean of **repeated 5-fold CV** (5 folds × `cv_repeats=2` = ten fold-splits). The test split is still untouched until the gate.
3. **Search operators.** Per-structure ridge regularisation chosen by inner CV (`ridge_grid = 1e-3 … 1.0`); a beam residual scan over the top 3 elites; a **verifier-guided sweep** — each generation, score every inactive candidate gene by CV fitness added to the best structure, accept the single best addition, and prune active genes that do not earn their complexity penalty; crossover, gene swap and σ-reheating every 40 generations.
4. **Two organ-specific re-parameterisations**, documented on the site: *cardiomyocyte target → log(1 + hazard)* (the raw hazard index is heavy-tailed while the physics is multiplicative; on the log scale the prior reaches 0.79 and the evolved twin 0.87) and *oocyte complexity penalty 0.001 instead of 0.003* (the prior sits near the binomial noise ceiling, so cross-validated gains from each extra gene are small). Both were decided on train/dev data without looking at the test split.
5. **Cross-conformal 90 % intervals.** Out-of-fold residuals of the repeated CV on the calibration pool are averaged over repeats and the conformal quantile `q̂ = quantile(|res|, min(1, ⌈(n+1)·0.9⌉/n), method='higher')` is applied to held-out predictions; coverage on the untouched test split is 0.87–0.92. The earlier bootstrap spread covered only 13–36 % at the nominal 90 % level and is no longer used as the uncertainty estimate.
6. **Hypothesis libraries grown by residual diagnosis.** After each pass the residuals on the calibration pool are diagnosed and the physical candidate library is extended (cardiomyocyte inverse-reserve and M-cell threshold terms; hepatocyte chrononutrition and VLDL-export terms; tumour–immune antigen-heterogeneity and saturation terms; gut junctional-internalisation terms; alveolus loop-gain / MMP-inhibition terms; β-cell K_ATP/KCa coupling; oocyte SAC-slippage terms; NSC repression-weight and fate-switch terms). The broader library never guarantees a change in structure: the cardiomyocyte kept the same four terms across the last two passes.

### Organ summaries (after 240 generations in one continuous record)

1. **Virtual Cardiomyocyte** (`01_virtual_cardiomyocyte/`) — a Numba-accelerated re-implementation of the O'Hara–Rudy dynamic (ORd, 41-state) human ventricular myocyte. 15 channel / Ca²⁺-handling parameters are perturbed as log2 multipliers across endo-, epi- and M-cells and pacing cycle lengths → composite hazard + arrhythmogenic label. First principles: APD ≈ Q/G_repol, so the physical variable is the **inverse** repolarising conductance and its transmural heterogeneity. Target: **log(1 + hazard)**. **0.794 → 0.872, Tier A**; kept four terms: `gkr × M-cell`, `M-cell × I_Kr share`, `M-cell × hERG-loss hinge[gkr < −1.5 log2]`, `M-cell × square[gkr]`. All 15 late-Na/CaMKII/EAD-window candidates (including 3 added in the latest pass) were rejected by repeated CV. Sign audit confirmed all 12 non-zero prior directions. Classification AUROC 0.991 (prior 0.993). Two ★ milestones.
2. **Virtual Hepatocyte** (`02_virtual_hepatocyte/`) — rule-based 6-pool ODE (G6P, ACC/malonyl-CoA, TG droplet, ROS, fatty-acyl-CoA, VLDL) under periodic meals, insulin, FFA and the malonyl-CoA → CPT1 switch. Target: TG balance point. First principles: mass balance dTG/dt = esterification − oxidation − export. **0.821 → 0.875, Tier A**; kept eight terms: `n_meals × meal_size`, `n_meals × cpt1_max`, `HFHS triple load (meals × load × FFA)`, `square[ffa_base]`, `square[meal_size]`, `square[n_meals]`, `meal frequency × lipolysis (n_meals × ATGL)` and the latest-pass `lipogenic drive x FFA (dnl x ffa_base)`. **Sign audit released 3 prior directions** (eating window, insulin sensitivity, PFK — all positively associated with day-3 TG in this simulator); after the release the verifier pruned `n_meals × meal_window`, `ffa_base × vldl_max` and `unrestrained lipolysis in insulin resistance`. Five ★.
3. **Virtual Tumour–Immune Co-culture** (`03_virtual_tumor_immune/`) — ABM of 5 tumour states and CD8⁺ T cells (avidity, PD-1/PD-L1, exhaustion, TGF-β, IFN-γ feedback). First principles: net growth = proliferation − killing; the checkpoint brake is `PD-L1 × (1 − block)`. **0.637 → 0.756, Tier A**; kept seven terms: `t_cell_n × pdl1_base`, `pd1_block × frac_agdown`, `checkpoint brake (pdl1_base × (1 − pd1_block))`, `brake : recognition ratio`, `peak killing hinge: T × avidity × ag × mhc`, `PD-1 blockade diminishing returns (block × T / (T + 20))` and the latest-pass `T-cell pressure x antigen heterogeneity (T x ag x frac_agdown)` (a swap removed `pd1_block × exhaustion_rate`; pruning removed `t_cell_n × frac_agdown`). **Sign audit released the `stress` prior** (it lowers tumour proliferation, so its marginal effect on escape is negative). The earlier 8-gene twin scored 0.767 on the held-out split; the simpler 7-gene twin has higher calibration CV but 0.756 held-out, reported as measured. 27-niche re-test ρ = 0.953. Five ★.
4. **Virtual Intestinal Epithelium** (`04_virtual_gut_epithelium/`) — 7-pool tight-junction turnover ODE with TEER from the paracellular gate; 24 h exposure + 24 h washout. First principles: quasi-steady insult loads L_ROS = E·potency/clearance, L_MLCK, L_pore, and the Hill-like cytotoxic load E²/(1 + 0.15E²)·cytotoxicity. **0.677 → 0.936, Tier A**; kept `log_conc × cytotoxicity`, `log_conc²`, `conc × ros × mlck`, `ROS load × cytotoxic load`, and `cumulative stress exposure (l_ros + l_mlck) × disassembly rate (k_int_occ + k_int_zo1 + k_int_cldn)`. Structure unchanged in the latest pass (3 of 4 new candidates were exact duplicates of existing library terms and masked; the fourth did not improve CV). Screening rank ρ = 0.956 over 2,400 virtual chemicals (test 0.957). Four ★.
5. **Virtual Alveolar Niche** (`05_virtual_alveolus/`) — bistable 4-variable ODE circuit (injured epithelium, TGF-β, myofibroblasts, collagen) with autocrine latent-TGF-β activation and stiffness mechanotransduction; intervention sweep for communication break-points. First principles: loop gain = latent-activation × TGF→myofibroblast × ECM deposition, damping = apoptosis × clearance. **0.697 → 0.733, Tier A**; kept `log(duration)`, `ECM turnover ratio (deposit / degrad)`, `loop gain / damping ratio` and `TGF drive × MMP inhibition`. Structure unchanged in the latest pass (2 new candidates were exact duplicates; 4 tested, none improved CV). Self-sustaining fibrosis AUROC 0.958. Two ★.
6. **Virtual Pancreatic β-cell** (`06_virtual_beta_cell/`) — metabolic–electrical model: glucose → Hill ATP/ADP (glucokinase K_m) → K_ATP closure → CaV1.2 bursting → biphasic exocytosis. First principles: ATP_inf(G), K_ATP open fraction k_open, closure drive 1 − k_open, excitability ratio. **0.662 → 0.774, Tier A**; kept seven terms: `gk_atp_max × atp_max`, `gk_atp_max × atp_katp_ki`, `gk_atp_max × g_step`, `g_kca_max × ca_pump`, `K_ATP open fraction at stim glucose`, `non-responder floor: hinge[k_open > 0.5]` and the latest-pass `K_ATP x KDr (residual repolarisation with K_ATP gain)`. **Sign audit released the `kca_gain` prior** (larger half-activation constant = less K_Ca current = higher excitability). Responder AUROC 0.904. Three ★ (one in the second pass).
7. **Virtual Oocyte Spindle** (`07_virtual_oocyte/`) — mechanochemical spindle coupled to a stochastic kinetochore attachment state machine (Aurora B correction, tension-sensitive SAC); 220 oocytes per condition. First principles: aneuploidy risk = error load / error correction. **0.938 → 0.962, Tier A**; kept `ros × cohesin`, `ros × k_corr`, `syntelic error rate × ROS`, `SAC slippage time curvature square[tau_sac]`, `ROS × MT reserve (ros × mt0)`, `ROS × biorientation rate (ros × k_bi)`, `ROS × SAC slippage (ros × tau_sac)` and `MT turnover under ROS (ros × cata / nuc)`. Probability-space Brier 0.0035 → 0.0025, ECE 0.032 → 0.019. Structure unchanged in the latest pass; no prior released. Complexity penalty 0.001. Two ★.
8. **Virtual Neural Stem Cell** (`08_virtual_neural_stem_cell/`) — four-module GRN (P/N/A/O) with Hill-2 self-activation, cross-inhibition and seven morphogens; TF dosage multipliers give knockdown/overexpression; 80 virtual cells per scenario. First principles: module-priming drives u_N, u_A, u_O, u_P and the neuro : astro TF-dosage ratio. **0.594 → 0.643, Tier A**; kept eight terms: `shh × tf_astro`, `tf_neuro × tf_astro`, `tf_astro × tf_oligo`, `astrocytic TF × Notch (Hes1-dependent astrogliogenesis)`, `neurogenic TF × N->A repression (tf_neuro × inh_n_to_a)`, `oligo TF × N->A repression (tf_oligo × inh_n_to_a)`, and the latest-pass `Notch^2 x neurogenic TF (Hes1 repression)` and `SHH x oligo TF x (1 - Notch) ventral oligodendrogenesis` (a swap replaced the tanh fate switch). Brier 0.056 → 0.050; ECE 0.066 → 0.063. Three ★. Held-out R² is the logit-scale number; the target is nearly bimodal in the simulator, so probability-space calibration is reported alongside.

### Milestones — what a "major improvement" means

Every organ's exported `history` (240 generations: the first pass's recorded history from `results/history_pass1.json` stitched before the latest pass's `results/rsi_result.json` history, renumbered 1–240) and `milestones` list: the audited prior (gen 0) plus each generation where best **cross-validated** R² rose by ≥ +0.01 over the previous milestone. Each entry records the generation, CV R², gain, gene count, active interactions, the move that produced it (e.g. `gen 2:prune:M-cell x severe hERG loss hinge[gkr < -2.5 log2]`, `gen 5:verifier_sweep:pd1_block x pdl1_base`) and the cumulative candidates tried. There are **26 milestones** across the eight continuous records (2 cardiomyocyte, 5 hepatocyte, 5 tumour–immune, 4 gut, 2 alveolus, 3 β-cell, 2 oocyte, 3 NSC, excluding the gen-0 prior; one of them, β-cell gen 121, is in the second pass), out of **69 accepted moves** (6, 13, 13, 8, 4, 8, 8, 9). By operator: verifier-guided sweep 39, beam residual scan 18, gene swap 7, prune 5. The website renders them three ways: ★ markers in the organ-results evolution chart (with a vertical rule where pass 2 resumes), a milestone log on each organ page, and a milestone board on the home page; the live console replays all 240 generations in lockstep and logs `★ gen … +Δ CV …` as it reaches each one. Re-running `scripts/run_all.sh` regenerates `docs/data.json`, so new milestones appear on the site when the data is committed and pushed.

### Virtualise from first principles

Each `twin_spec()` in `0X_*/run_rsi.py` encodes its candidate interaction library as a list of named physical hypotheses, and the export ships an English derivation per organ (`scripts/first_principles.py`): the governing law, the derivation from the law to dimensionless groups and thresholds, the hypothesis space, and a reading of what the gate kept. See the site pages `#/first-principles` and `#/horizon`.

---

## The RSI method

The same engine (`core/rsi.py`, `core/twin.py`) powers every organ.

**Structured twin.** A phenotype is predicted as

```
η(x) = b + Σₖ wₖ · zₖ(x) + Σⱼ gⱼ · vⱼ · uⱼ(x)
```

where `z` are normalised perturbation features, `u` are candidate interaction / nonlinearity terms (pairwise products, hinges, powers, triples, ratios, reciprocals), and `g ∈ {0,1}` are architecture genes. Main-effect weights carry sign priors from physiology and are projected after every mutation (signs only). The **prior baseline** is the sign-constrained linear model fitted on the training split (directions from biology, magnitudes from data); before the loop starts, a **prior-sign audit** releases any direction that the calibration pool contradicts in ≥ 85 % of CV folds and by ≥ 0.03 target SD per feature SD (`sign_audit=True`), so the baseline is a sign-constrained linear model on the confirmed axes and free on the released ones.

**Loop (calibration pool only — test split never seen).**
0. Before generation 1: (a) **dedupe** — candidate terms whose calibration-pool columns correlate ≥ 0.9995 with an earlier term are masked (`dedupe_candidates=True`); (b) **prior-sign audit** as above; (c) **resume** — the architecture the previous pass kept (`results/prev_architecture.json`) is refitted on train and seeded as the initial best if its CV fitness beats the prior (`init_genes`).
1. The verifier is the mean **repeated 5-fold cross-validated R²** (5 folds × `cv_repeats=2` independent fold partitions = 10 fold-splits) over train + dev (70 % of the library). Each structure's ridge penalty is chosen by inner CV from `ridge_grid = (1e-3, 1e-2, 1e-1, 1.0)`.
2. Each generation: first the **verifier-guided sweep** — evaluate every inactive candidate gene by CV fitness added to the best structure, accept the single best improving addition (`verifier_sweep:<term>`), then prune active genes that do not pay their complexity penalty (`prune:<term>`), when enabled (`verify_scan_every=1`). Then sample 28 candidate proposals: weight jitter, gene toggle, closed-form ridge refit of a mutated structure (`refit+add_gene`, `refit+drop_gene`, `refit+swap_gene`, `refit_structure`), and exploration operators — **beam residual scan** over the top-3 elites (score every inactive term by |corr(term, residual)|, switch on the strongest and refit; `residual_scan_prob=0.35`), **elite crossover** (`crossover_prob=0.06`), **gene swap** (`swap_prob=0.06`).
3. Keep a candidate only if CV fitness `R² − penalty·(#active genes)` improves over its parent and the global best (penalty 0.003; 0.001 for the oocyte).
4. Maintain a deduplicated archive of elites (parents from the top 4). Mutation scale σ decays 0.985 per generation and is **reheated every 40 generations** (`reheat_every=40`) so the search does not freeze.
5. Run **120 generations per pass**; record a ★ milestone whenever best CV R² rises by ≥ 0.01 over the last milestone (`milestone_gain`). The exported record stitches the passes into one continuous 240-generation history. The 40-member bootstrap ensemble of refitted weights is still stored for per-scenario spread, but the calibrated uncertainty is now the **90 % cross-conformal interval**: out-of-fold residuals of the repeated CV on the calibration pool are averaged over repeats and the conformal quantile `q̂ = quantile(|res|, min(1, ⌈(n+1)·0.9⌉/n), method='higher')` is applied to the held-out predictions (`conformal` in each result JSON; coverage on the untouched test split 0.87–0.92).

**Held-out gate.** On the test split, compute per-scenario losses for prior and evolved twin, take paired differences (prior − evolved), and bootstrap the mean 2,000 times. "Significant" requires the 95 % CI lower bound > 0 and an R² gain > 0.01.

**Falsification probes.**
- *Label permutation*: shuffle test labels 120 times and re-run a fast bootstrap gate; a sound gate fires at most 10 % of the time (observed: 0 % for all eight organs).
- *Leakage*: refit the evolved structure on shuffled training labels; if it still beats the prior on real labels by > 0.05 R², the gain is structural leakage (flagged: none; observed Δ −0.43 to −0.90).

**Evidence tiers.**

| Tier | Requirement |
|:----:|-------------|
| **A** | Gate significant, probes clear, held-out R² ≥ 0.60 (classification organs: AUROC ≥ 0.80) |
| **B** | Gate significant, probes clear, held-out R² < 0.60 |
| **C** | Positive mean improvement but not significant (or gain ≤ 0.01), probes clear |
| **D** | No improvement, or a probe fired |

**AlphaFold Kinome as a design reference.** Like the DeepMind kinase-substrate resource, each organ ships a *precomputed perturbation library* (a virtual screen), *per-scenario confidence* (bootstrap ensemble spread), and an *explicit abstention/evidence tier* rather than a single headline score. The twins are small and inspectable so the discovered interaction terms can be read back as biological hypotheses.

### Literature passes — critical reading, one pass after another

Three literature passes have shaped the atlas. In each, nothing was copied; every paper shaped a candidate gene, an operator or a framing decision, and the verifier then decided whether the idea survives.

**Pass 1 — operators and framing (OpenAlex, December 2026).** `research/literature_pass_operators.md`, raw JSON in `research/literature_raw_operators/`. Four areas:

- **Self-improving agents and verifiers**: Co-Scientist (*Nature* 2026, 10.1038/s41586-026-10644-y); AlphaEvolve (10.48550/arxiv.2506.13131); Gödel Agent (10.18653/v1/2025.acl-long.1354); Recursive Introspection (10.52202/079017-1754); "Recursive Self-Improvement in AI: From Bounded Self-Refinement to Autonomous Research Loops" (10.48550/arxiv.2607.07663); scaling test-time compute with verifiers (10.48550/arxiv.2408.03314); Multi-Agent Verification (10.48550/arxiv.2502.20379). *Takeaway used here:* a cheap, frequent, held-out verifier beats a single end-of-run score — hence the per-generation verifier-guided sweep and the beam over elites.
- **Symbolic regression / equation discovery**: LLM-SR (10.48550/arxiv.2404.18400); "Think like a Scientist: Physics-guided LLM Agent for Equation Discovery" (10.48550/arxiv.2602.12259); DrSR (10.48550/arxiv.2506.04282); In-Context Symbolic Regression (10.18653/v1/2024.acl-srw.49). *Takeaway:* physics-guided hypothesis libraries plus sparse structure selection — the role of `scripts/first_principles.py` and the complexity penalty.
- **Virtual cells / digital twins**: "AI-driven virtual cell models in preclinical research" (10.1038/s41746-025-02198-6); "A systematic comparison of single-cell perturbation response prediction models" (10.1126/sciadv.aed3414); VCWorld (10.48550/arxiv.2512.00306); CellFlux (10.48550/arxiv.2502.09775); virtual patients and QSP digital twins in immuno-oncology (10.1038/s41746-024-01188-4; 10.1002/cpt.3498; 10.1093/bib/bbae131); AI + QSP (10.1016/j.drudis.2025.104448). *Takeaway:* purely data-driven perturbation predictors generalise poorly across contexts — the atlas stays simulator-grounded and reports evidence tiers rather than leaderboard scores.
- **Organ-specific modelling**: cardiac toxicity stacking ensembles (10.1002/psp4.13229) and channel–drug arrhythmia simulation (10.1016/j.bpj.2025.12.015); MASLD digital twins (10.3384/9789180757348); inflammation/energy-metabolism oxidative stress (10.1093/toxsci/kfaf176); tumour–immune dynamics under checkpoint blockade (10.1016/j.jtbi.2025.112310; 10.1007/s11538-025-01507-0); multiscale β-cell networks (10.1016/j.bpj.2026.08.013; 10.3389/fchbi.2026.1996838); maternal age genome instability (10.1007/s00204-026-04540-7); cortical cell-fate GRNs (10.1038/s41586-025-09997-7); holistic mathematical modelling (10.1098/rsif.2025.0468). *Takeaway:* the organs' dominant control variables (repolarisation reserve, lipogenic-vs-oxidative flux, checkpoint brake, loop gain/damping) match what the current literature highlights; the horizon material also drew on two Zenodo preprints on typed ladders for mind uploading (10.5281/zenodo.21925368, 10.5281/zenodo.22853616) — flagged as speculative, low-citation material, not evidence.

**Pass 2 — organ evidence, critical appraisal (OpenAlex + retraction probes, December 2026).** `research/literature_pass_organs.md`, raw JSON in `research/literature_raw_organs/` and `research/literature_raw_organs_fix/`, script `research/query_organs_openalex.py`. **65 queries, 477 unique records**; every record was appraised before use:

- **Retractions excluded at the source** (`is_retracted:false`) and screened for retraction / withdrawal / expression-of-concern flags or retracted venues; targeted `is_retracted:true` probes per area found retracted items in the topic neighbourhoods (T-cell exhaustion / PD-1: 4; NSC / Notch: 2; hepatic steatosis / DNL: 1; none in the kept sets; 0 in the other five areas).
- **Heuristic quality labels** — *established* (recognised venue or ≥ 4 cites/yr), *credible* (velocity ≥ 1), *preprint* (ideas only), *unverified*, *low-trust* (< 3 citations more than 2 years after publication), *speculative*, *reject*. Only established / credible sources were used for modelling; flagged records are listed under "Not used" in the note.

What the credible sources changed: the methods line (conformal prediction, cross-validation stability) led to repeated 5-fold CV and cross-conformal intervals; each organ gained 12–17 candidate genes from its literature (CaMKII / late-Na synergy, chrononutrition and VLDL export, exhaustion and antigen heterogeneity, junctional internalisation, AT2 senescence / MMP inhibition, K_ATP closure / KCa coupling, SAC slippage / cohesion fatigue, Notch–repression fate switches). The verifier kept some in each organ and rejected the rest — see the organ summaries above.

**Pass 3 — PubMed + iCite scan (December 2026).** `research/literature_pass_pubmed.md`, queries `research/literature_queries_pubmed.json`, raw JSON in `research/literature_raw_pubmed/`, script `research/query_pubmed.py`. OpenAlex was rate-limited (HTTP 429, "Insufficient budget … resets at midnight UTC") on this network, so the survey moved to NCBI PubMed E-utilities with NIH iCite citation metrics. **72 queries, 662 records returned, 652 unique**: 523 established, 61 credible, 35 unverified, 25 low-trust, 6 preprints, **2 rejected as retracted** (a 2021 nicorandil cardiac-microvascular paper; a 2020 NSAID intestinal-epithelium paper — both excluded, neither entered a model). One query (`oocyte_dynein`) returned no hits; several queries returned tangential material that was not used. Each organ gained 3–7 new candidates. What survived the verifier: hepatocyte `lipogenic drive x FFA (dnl x ffa_base)`; tumour–immune `T-cell pressure x antigen heterogeneity (T x ag x frac_agdown)`; NSC `Notch^2 x neurogenic TF (Hes1 repression)` and `SHH x oligo TF x (1 - Notch)`. The pass also produced two engine changes from the previous pass's residuals: the **prior-sign audit** (5 prior directions released) and **exact-duplicate candidate masking** (63 of 968 named candidates masked). Ideas that need dimensions the simulators do not have yet — drug-concentration axes for β-cell secretagogues, antifibrotics or checkpoint-blockade dose; fusion/fission states for oocyte mitochondria; an immune-cell dimension for the post-viral alveolar niche — are recorded as gaps, not as model terms.

**Not used (all passes):** retracted records, speculative mind-uploading material, low-trust and unverified items, and tangential high-citation hits that the queries surfaced — listed per organ in the notes; none entered a model.

---

## Ultimate goal — a virtual personalised human brain

The long-horizon north star of this project is stated on the site under **Horizon** (`#/horizon`). A person's own biology modelled from their own data, from molecule to organ to brain, simulated forward in time and improved by a self-correcting loop like this one; if every organ can be virtualised, personalised and kept learning, a mind's physical substrate could in principle be modelled with a fidelity that outlasts the tissue — continuity of a mind through a faithful virtual model of the brain that carries it.

The road is long: eight cell- and tissue-scale simulators are a first step; nobody has modelled a whole human brain at cell resolution, dynamically and personally; and how consciousness arises from physical structure is an open scientific question. The ladder has four rungs — Virtual Life Atlas (**built**), coupled multi-organ physiology (**next**), virtual personalised human brain (**later**), consciousness preserved (**final goal**). The discipline that makes the goal worth pursuing is the one this repository already practises: virtualise from first principles, evolve with a verifier, and gate every claim on data the loop has never seen.

---

## Repository layout

```
.
├── core/
│   ├── twin.py            # TwinSpec + StructuredTwin (sign projection, closed-form fit, scoring)
│   ├── rsi.py             # RSIConfig, paired_bootstrap_gate, mutation operator, evolve() (repeated-CV verifier, verifier sweep, beam residual scan, crossover, cross-conformal intervals)
│   └── metrics.py         # R², RMSE, Spearman, AUROC, Brier, log-loss, ECE
├── 01_virtual_cardiomyocyte/   ord.py  sim.py  run_rsi.py  diag_headroom.py
├── 02_virtual_hepatocyte/      hep_model.py  run_rsi.py
├── 03_virtual_tumor_immune/    coculture_model.py  run_rsi.py
├── 04_virtual_gut_epithelium/  gut_model.py  run_rsi.py
├── 05_virtual_alveolus/        pulmonary_model.py  run_rsi.py
├── 06_virtual_beta_cell/       beta_model.py  run_rsi.py
├── 07_virtual_oocyte/          oocyte_model.py  run_rsi.py
├── 08_virtual_neural_stem_cell/ nsc_model.py  run_rsi.py
├── scripts/
│   ├── export_web_data.py # organ results/*.json → docs/data.json + figures (incl. milestones, operators, verifier)
│   ├── first_principles.py # per-organ first-principles derivations rendered on the site
│   └── run_all.sh         # run every organ's RSI, then re-export the site data
├── docs/                  # the static site (GitHub Pages source)
│   ├── index.html
│   ├── data.json
│   └── assets/figures/*.png
├── research/              # literature queries (Europe PMC / OpenAlex / PubMed), scan notes and raw JSON (literature_pass_*.md), query_pubmed.py
├── requirements.txt
└── LICENSE
```

Each `0X_*` folder contains:
- the **ground-truth simulator** (`*_model.py`, `ord.py` + `sim.py`),
- `run_rsi.py` — builds or loads the cached perturbation library (`data/*.npy`), runs RSI, writes `results/rsi_result.json`, `results/summary.json`, `results/traces.json`, `results/web_payload.json` and `results/figures/*.png`; `results/prev_architecture.json` holds the architecture the pass before the current one kept — the snapshot the latest run resumed from (set it to the current architecture to stack another pass) — and `results/history_pass1.json` holds the first pass's recorded history (stitched by the exporter into one 240-generation record).

`data/*.npy` caches hold the simulated perturbation libraries (about 21 MB in total) and are committed so re-running `run_rsi.py` is fast; delete a cache to regenerate it from the simulator.

---

## Quick start

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Re-run one organ's RSI (uses data/*.npy cache when present)
python 01_virtual_cardiomyocyte/run_rsi.py
python 07_virtual_oocyte/run_rsi.py

# Re-run everything and rebuild docs/data.json + docs/assets/figures
bash scripts/run_all.sh

# Preview the site locally
python -m http.server 8765 --directory docs
# then open http://localhost:8765/
```

Runtime notes: the cardiomyocyte screen (1,800 ORd simulations, 3 beats, dt = 0.002 ms) takes a few minutes on first build using a process pool; gut, hepatocyte, tumour–immune, alveolar, oocyte and NSC libraries build in seconds to ~1–2 minutes; the β-cell library takes about 15 s with a process pool. A full 120-generation pass takes about 15–100 s per organ once the library exists (hepatocyte ~17 s, cardiomyocyte ~100 s) — the generations × 28 candidates are cheap because refits are closed-form and the CV scores are cached per structure; the held-out gate, probes and conformal quantile add ~1–3 s. **To stack another pass:** copy the current `results/rsi_result.json` architecture into `results/prev_architecture.json` (the run already writes it at export time; see `scripts/export_web_data.py`), and keep the previous pass's history file if you want the continuous record extended. Numba JIT compilation is cached in `__pycache__` after the first call.

---

## Data provenance and references

- **Cardiomyocyte**: O'Hara T, Virág L, Varró A, Rudy Y. *Simulation of the undiseased human cardiac ventricular action potential: model formulation and experimental validation.* PLoS Comput Biol. 2011;7(5):e1002061. `ord.py` is a self-written Numba re-implementation from the published equations. A popular Python port (PyOhara, W. A. Coetzee) was consulted for the equations only and is **not** executed by this repository; an unmodified copy of that BSD-licensed reference lives in `research/vendor/pyohara/` for provenance (see its file header for copyright).
- **Hepatocyte**: rule-based model built on canonical hepatic lipid-handling phenotypes (GLUT2/GK uptake, SREBP-1c/ChREBP lipogenesis, malonyl-CoA/CPT1 switch, VLDL export). Rate constants are calibrated to qualitative phenotypes, not to one dataset.
- **Tumour–immune**: ABM implementing canonical immuno-oncology rules (TCR avidity, MHC-I, PD-1/PD-L1, exhaustion, TGF-β, IFN-γ adaptive resistance). Parameters are illustrative; validated only against its own ABM re-test.
- **Intestinal epithelium**: tight-junction turnover model; TEER derived from claudin/occludin/ZO-1/claudin-2 turnover and viability. Virtual chemicals are mode-of-action profiles, not measured compounds.
- **Alveolar niche**: bistable TGF-β / myofibroblast / stiffness circuit, with literature motifs (autocrine latent-TGF-β activation, mechanotransduction, senescence-impaired resolution).
- **β-cell**: metabolic–electrical bursting model following the Magnus–Keizer / Bertram–Chay family, plus Ca²⁺-triggered biphasic exocytosis.
- **Oocyte**: mechanochemical spindle + stochastic kinetochore state machine with Aurora B error correction and SAC tension sensing.
- **Neural stem cell**: four-module GRN with morphogen inputs; reference condition tuned to a multipotent fate boundary.

Literature queries used while building the library are logged under `research/`: early Europe PMC / OpenAlex queries with raw JSON in `research/raw/`; the operators/framing pass in `research/literature_pass_operators.md` (raw JSON `research/literature_raw_operators/`); the organ-evidence OpenAlex pass in `research/literature_pass_organs.md` (raw JSON `research/literature_raw_organs/`, `literature_raw_organs_fix/`; script `research/query_organs_openalex.py`); the PubMed + iCite pass in `research/literature_pass_pubmed.md` (raw JSON `research/literature_raw_pubmed/`; script `research/query_pubmed.py`).

---

## Limitations

- Ground truth is simulation; there are no wet-lab or clinical cohorts in this repository.
- **The prior is strong, and the RSI gains are uneven.** The sign-constrained linear prior explains 0.59–0.94 of held-out variance (cardiomyocyte on log-hazard 0.79, oocyte 0.94). Over the full record the gate keeps gains of +0.026 to +0.771 (R²-equivalent), but held-out R² is 0.64–0.96 and the last pass alone changed little: four architectures changed (hepatocyte, tumour–immune, β-cell, NSC) and four did not (cardiomyocyte, gut, alveolus, oocyte). The tumour–immune organ's held-out R² moved from 0.767 to 0.756 when the simpler 7-gene twin was selected on calibration CV; the site reports the measured held-out number and says so. The gate is significant and permutation is 0.0 for all eight.
- **Two organ parameterisations were changed after seeing dev-selection failures** (cardiomyocyte target → log(1 + hazard); oocyte complexity penalty → 0.001). Both are re-parameterisations of the same simulated phenotype, decided without looking at the test split, and are documented above and on the site.
- **The hypothesis libraries were broadened after seeing earlier results** (named candidates: cardiomyocyte 174 → 219 → 231 → 234; the other seven 56–115 → 74–119 over the passes). The new candidates came from the literature and from a residual diagnosis on the calibration pool only, after the literature scan was done. This is legitimate model-building, but the per-organ candidate count is not a pre-registered constant; the gate and probes are unchanged, and the cardiomyocyte shows the broader library does not guarantee a change in structure.
- **Each pass resumes from the previous pass's architecture, and duplicates are collapsed.** Resume means the second pass starts from the architecture the first pass kept (refitted on train; the verifier decides whether it survives), so the continuous 240-generation record is not a single uninterrupted run — it is two runs stacked, and the exporter stitches the two recorded histories. Exact-duplicate candidates (63 of 968, correlation ≥ 0.9995 on the calibration pool) are masked from the search; the first occurrence is kept.
- **The prior-sign audit changes the baseline.** On three organs the calibration pool contradicts a textbook sign prior (hepatocyte eating window, insulin sensitivity, PFK; tumour–immune metabolic stress; β-cell `kca_gain`), and the audit releases those directions. That raises the prior baseline for hepatocyte (0.812 → 0.821) and β-cell (0.658 → 0.662) and leaves it flat for tumour–immune. The audit uses the calibration pool only and the released axes are free weights in both the prior and the evolved twin; this is a correction of a prior that the simulator contradicts, not a way to gain on the test split.
- Parameter provenance differs across organs: the cardiomyocyte is a faithful published model; the others are mechanistic hypothesis spaces with illustrative rate constants.
- The twin is a surrogate, not the simulator itself; see each organ's `results/rsi_result.json` and the stitched history in `docs/data.json` for `history`, `milestones`, theta vectors, conformal quantiles, `sign_audit`, `dedupe` and bootstrap ensembles. The bootstrap spread was under-calibrated (empirical 90 % coverage 0.13–0.36) and is kept only as a relative signal; the calibrated uncertainty is the **90 % cross-conformal interval** (test coverage 0.87–0.92, `conformal` in each result JSON), which assumes the calibration and test scenarios are exchangeable — it does not cover a shift to a different simulator or to real biology.
- **The literature appraisal is heuristic.** Retraction status comes from OpenAlex metadata (earlier pass) or PubMed `CommentsCorrections` / publication types plus iCite metrics (latest pass), and venue / citation-velocity labels can misclassify. Established / credible records were treated as sources of modelling hypotheses, and every hypothesis had to survive the held-out verifier; no literature claim is used as ground truth. Several queries returned tangential records that were not used, and some ideas needed simulator dimensions that do not exist yet (drug dose, mitochondrial fission/fusion, an alveolar immune dimension).
- The horizon material on the site (virtual personalised human brain; consciousness preserved) is labelled by stage — *next*, *later*, *final goal* — not presented as built.

## License

Code and documentation: [MIT](LICENSE). The reference file under `research/vendor/pyohara/` retains its own BSD-style copyright notice.
