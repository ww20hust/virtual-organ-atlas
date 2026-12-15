# -*- coding: utf-8 -*-
"""First-principles derivations for the Virtual Organ Atlas website (English).
For each organ: the conservation law / balance / rate principle the virtual organ is
built from, how that principle becomes the candidate hypothesis library of RSI, and
the falsifiable reading of the evolved interactions."""

FIRST_PRINCIPLES = {
"cardiomyocyte": {
 "principle": "Membrane voltage is a capacitor: C_m dV/dt = −(I_Na + I_NaL + I_to + I_CaL + I_Kr + I_Ks + I_K1 + I_NaCa + I_NaK + I_pCa + I_b). An action potential ends only when the integrated outward K⁺ charge exceeds the inward charge that triggered it.",
 "derivation": [
  "Charge balance. Net repolarising conductance G_repol = I_Kr + I_Ks + I_K1. Duration of repolarisation scales inversely with G_repol (APD ≈ Q / G_repol), so the physical variable is 1/Σg_K, not Σg_K.",
  "Inward load. Late Na⁺ (I_NaL) and Ca²⁺ (I_CaL) current arrive during the plateau; reactivation of I_CaL produces early after-depolarisations (EADs) only when the plateau is long, i.e. when reserve is low.",
  "Transmural heterogeneity. M-cells have intrinsically weak I_Ks and endocardial cells stronger I_Ks, so the same hERG loss is far more arrhythmogenic in an M-cell (inverse-reserve × cell-type term).",
  "Calcium handling. SR load is set by the RyR2 leak / SERCA2a reuptake balance — a dimensionless ratio, not a sum of two independent effects.",
  "Rate dependence. Bradycardia lengthens the plateau, an exposure effect that scales as 1/reserve × log(1000/CL)."
 ],
 "hypotheses": "219 hypotheses (174 original + 18 charge-balance terms + 19 inverse-reserve terms + 8 M-cell threshold terms): pairwise conductance products, channel × rate/cell-type terms, repolarisation-reserve hinges (g_Kr, g_Ks, g_K1 below −1.5 log2, i.e. < 35% of nominal), persistent-Na⁺ fraction I_NaL/(I_Na+I_NaL), Ca-balance log2(RyR2/SERCA2a), inverse-reserve 1/(Σg_K) alone and multiplied by M-cell / endocardial identity, and steep M-cell × hERG-loss hinges (gkr < −2.5 and < −1.5 log2) with their square and I_CaL cross-terms.",
 "reading": "The target is log(1 + hazard): the raw hazard index is heavy-tailed (a few repolarisation-failure cases carry most of the squared error) while the underlying physics is multiplicative (APD ≈ Q/G_repol; hazard grows as reserve falls and as ectopic failure turns on), so the round-2 runs predict on the log scale. On that scale the gate kept four terms, all transmural-hERG interactions: I_Kr × M-cell, M-cell × I_Kr share, M-cell × hERG-loss hinge (gkr < −1.5 log2) and M-cell × square[gkr]. Read against the library: 86% of high-hazard cases (hazard > 5) have I_Kr below 35% of nominal (log-hazard vs log total repolarising conductance r = −0.58); at moderate hERG loss (gkr between −1.5 and −1 log2) M-cells average hazard 4.9 versus 0.7 in endocardial and 1.4 in epicardial cells; and with severe hERG loss (gkr < −2.5 log2) 94% of M-cells fail to repolarise versus 17% of endocardial and 34% of epicardial cells. The repolarisation-failure tail is a threshold event in M-cells — exactly what the hinge and square terms encode."
},
"hepatocyte": {
 "principle": "Hepatic triglyceride is a mass-balance pool: dTG/dt = esterification(DNL + FFA uptake + lipolysis) − oxidation(β-oxidation) − export(VLDL). The day-3 balance point is where production integrates to clearance over the diurnal nutrient cycle.",
 "derivation": [
  "DNL flux is a product of four molecular capacities: SREBP-1c × ChREBP × ACC × FAS. Only the product is a flux; its logarithm is the additive lipogenic drive.",
  "The lipogenic–oxidative balance is the ratio DNL / CPT1 (β-oxidation capacity). The same ratio is supplied as log(DNL/CPT1).",
  "Malonyl-CoA (ACC) inhibits CPT1 — the Randle switch — so a malonyl-CoA brake term enters FAO non-additively.",
  "Clearance saturates: VLDL export capacity is bounded, so when DNL exceeds VLDL the excess is trapped as TG — a DNL : VLDL bottleneck ratio.",
  "Chrononutrition. The load integral over a day is meals × meal load; a compressed eating window or late phase concentrates it into a shorter insulin-free interval, and insulin resistance leaves lipolysis unsuppressed (ATGL × (1.6 − sensitivity))."
 ],
 "hypotheses": "68 hypotheses: pairwise products of meal rhythm, FFA, insulin sensitivity, SREBP/ChREBP and β-oxidation/export capacities, plus 23 first-principles terms — log DNL capacity, log(DNL/CPT1), log(DNL/VLDL), carb load / insulin sensitivity, HFHS triple load, late-eating × meal load, meals × compressed window, FFA exposure integral, malonyl-CoA brake on CPT1, and hinges at FFA > 0.55 and meal load > 12.",
 "reading": "The gate kept seven terms: three pairwise nutrient-rhythm products (meals × meal size, meals × CPT1 capacity, eating window × VLDL export), the HFHS triple load (meals × load × FFA), the hyperinsulinaemic SREBP-1c drive (insulin × sensitivity × SREBP), and the quadratic FFA and meal-size loads. The dominant control is the diurnal load integrated over meals and its interaction with oxidative and export capacity — hyperinsulinaemic drive on top — rather than any single enzyme."
},
"tumor_immune": {
 "principle": "Net tumour growth = proliferation − killing. Killing flux per tumour cell is J_kill = (E:T) × avidity × antigen × MHC-I × (1 − exhaustion) / [(1 + PD-L1 checkpoint brake) × (1 + TGF-β)]. Escape happens when killing falls below proliferation across the state composition.",
 "derivation": [
  "Effector : target ratio. Killing is proportional to the local T-cell / tumour ratio, saturating when T cells are in excess (T × avidity / (1 + T/50)).",
  "Checkpoint brake. PD-1/PD-L1 engagement divides killing by (1 + k × PD-L1); anti-PD-1 blockade multiplies that brake by (1 − 0.92 × block). The natural variable is thus the brake pdl1 × (1 − block).",
  "Recognition and antigen loss. antigen-presence × MHC-I; antigen-down and MHC-low states (B2M loss) are both recognition failure.",
  "Escape composition. Escape-prone states are immunosuppressive, antigen-down and mesenchymal; survival weighting is 0.9·f_imm + 0.8·f_agdown + 0.5·f_mes + 0.3·f_stem.",
  "Feedback. Killing releases IFN-γ, which raises MHC-I (adaptive sensitisation) and PD-L1 (adaptive resistance): the IFN-γ/(1 + TGF-β) ratio."
 ],
 "hypotheses": "85 hypotheses: pairwise products of T-cell quality, checkpoint tone, tumour burden and composition, plus 23 first-principles terms — effector : target ratio, saturating killing capacity, checkpoint brake, brake : recognition ratio, escape-prone composition, triple checkpoint (imm × agdown × mes), antigen-down × PD-L1, and peak-killing hinges.",
 "reading": "The gate kept eight terms: the brake : recognition ratio and the log peak-killing hinge (T × avidity × antigen × MHC) from the first-principles block, plus pairwise products linking T-cell number and PD-1 blockade to PD-L1 and the antigen-down fraction (T × PD-L1, T × antigen-down, blockade × PD-L1, blockade × antigen-down, PD-L1 × antigen-down) and avidity × exhaustion rate. Escape is governed jointly by T-cell supply and the two recognition-brake axes — checkpoint tone and antigen loss — rather than by either alone. The evolved twin also ranks the 27 state-combination niches in the same order as a fresh ABM re-test (ρ = 0.95)."
},
"gut_epithelium": {
 "principle": "TEER is set by the paracellular conductance of the tight junction: R_par = R_base · Via · [Cldn · Occ · √ZO-1] / (1 + α · Cldn2). Each chemical perturbs a pool; the barrier fails when the summed insult load exceeds the junctional reserve.",
 "derivation": [
  "ROS insult load. The ROS pool satisfies dROS/dt = k_ros · potency · E − clearance · ROS, so its quasi-steady load is L_ROS = E · ROS-potency / clearance.",
  "MLCK insult load. dMLCK/dt = k_MLCK · potency · E − clearance · MLCK, so L_MLCK ∝ E · MLCK-potency.",
  "Pore-pathway load. Claudin-2 is induced by stress (0.5 MLCK + 0.5 ROS) and opens a cation pore; its weight in TEER is α · Cldn2 / kd, so L_pore ∝ E · pore-induction.",
  "Cytotoxic load. The death term is Hill-like in exposure, ∝ E²/(1 + 0.15 E²)·cytotoxicity; it is non-monotonic in E (mitigated exposure E/(1 + 0.15E²)).",
  "The four loads are the axes of a stress tensor; barrier loss follows from their sum and cross terms (oxidative + contractile co-stress, oxidative + cytotoxic co-stress)."
 ],
 "hypotheses": "56 hypotheses: pairwise mode-of-action products, squared-exposure and hinge terms, plus 24 first-principles terms — L_ROS, L_MLCK, L_pore, L_cytotoxic, mitigated exposure E/(1+0.15E²), ROS : clearance ratio, ROS × MLCK load, ROS × cytotoxic load, total insult load, and antioxidant-failure and lethal-regime hinges.",
 "reading": "The gate kept five terms: two first-principles co-stress terms (ROS load × cytotoxic load, ROS load × square[E]) and three library terms capturing concentration curvature and the triple oxidative–contractile co-stress (log-concentration × cytotoxicity, log_conc², concentration × ROS × MLCK). Barrier loss is driven by oxidative stress amplified by cytotoxicity and by the steep concentration dependence of the insult. The twin reproduces the ABM screening rank across all 2,400 chemicals (Spearman ρ = 0.95)."
},
"alveolus": {
 "principle": "The alveolar niche is a feedback circuit: injury → injured epithelium E → TGF-β T → myofibroblasts M → collagen C → stiffness s(C) → M (mechanotransduction), plus autocrine M → latent TGF-β → T. Fibrosis self-sustains when the loop gain exceeds damping.",
 "derivation": [
  "Loop gain. A perturbation in M is amplified around the cycle by latent-activation × (TGF-β→myofibroblast gain) × ECM deposition. Its logarithm is the natural 'amplification' variable.",
  "Damping. The negative arm is myofibroblast apoptosis × TGF-β clearance. The dimensionless stability variable is loop gain / damping.",
  "Stiffness switch. s(C) = C²/(K² + C²) is a Hill-2 threshold on collagen; stiffness × ECM deposition is the second, slower positive loop that makes the state bistable.",
  "Injury dose. Injury decays exponentially with time constant τ = injury_dur, so total exposure is the integral D = injury · (1 − e^(−dur)).",
  "TGF-β tone is a production : clearance ratio (epithelial + senescent SASP + autocrine) / clearance, and ECM burden is a turnover ratio deposit / degrad (impaired by MMP inhibition)."
 ],
 "hypotheses": "99 hypotheses: pairwise products of the 12 circuit parameters, injury × duration and dose terms, plus 25 first-principles terms — log loop gain, log stiffness-loop gain, epithelial and senescent TGF drives, TGF production : clearance ratio, log damping, ECM turnover ratio, injury dose integral, loop gain / damping ratio, and hinges on sustained injury, senescence, autocrine gain, apoptosis and clearance.",
 "reading": "The gate kept three terms: the loop gain / damping ratio, the ECM turnover ratio (deposit / degrad), and log injury duration. Fibrosis becomes irreversible when loop gain crosses damping and the ECM turnover ratio exceeds one — the bistable attractor is a property of the circuit's gain structure, not of any single cytokine — with exposure duration setting how far the circuit is pushed."
},
"beta_cell": {
 "principle": "Stimulus–secretion coupling in four physical steps: (1) metabolism ATP(G) = 0.55 + ATP_max·G³/(G³ + Km³); (2) K_ATP open fraction k_open = 1/(1 + (ATP/IC50)³); (3) electrical excitability Ca²⁺ flux ∝ g_CaV / (g_Kdr + g_KCa + g_KATP·k_open); (4) exocytosis = RRP_max × potentiation × Ca²⁺-Hill + reserve recruitment.",
 "derivation": [
  "The glucokinase threshold is the glucose step expressed in Km units: G_step / Km. A β-cell responds only if the ATP fold ATP(G_step) − ATP(G_base) pushes ATP above the K_ATP IC50 — the hinge ATP_inf(G_step) > IC50.",
  "K_ATP closure drive is 1 − k_open; its product with CaV1.2 conductance, g_CaV × (1 − k_open), is the effective Ca²⁺ influx capacity — the first gene the residual scan found at generation 1.",
  "Excitability is a conductance ratio: g_CaV / (g_Kdr + g_KCa). The absolute opposing K⁺ conductance (Kv2.1 + KCa + K_ATP·k_open) sets how far the membrane depolarises.",
  "Secretory gain factors into readily-releasable pool × potentiation × reserve recruitment, and the second phase adds metabolic amplification proportional to ATP_inf.",
  "The ATP-sensitivity IC50 is compared directly with ATP_max − IC50 (metabolic reserve) and with predicted ATP_inf at stimulatory glucose."
 ],
 "hypotheses": "91 hypotheses: pairwise products of 11 channel/metabolic/granule parameters, the original GCK threshold terms (G_step/Km, hinges at G_step > Km and Km > 9 mM), plus 25 first-principles terms — ATP fold, ATP_inf(G_step), K_ATP open fraction, closure drive, excitability ratio, opposing K⁺ conductance, g_CaV × closure drive, hinge[ATP_inf > IC50], secretory gain and metabolic reserve.",
 "reading": "The gate kept five terms: the K_ATP open fraction at stimulatory glucose (first principles) and four pairwise couplings of K_ATP conductance and ATP sensitivity with the metabolic and electrical axes (g_KATP × ATP_max, g_KATP × IC50, g_KATP × glucose step, g_KCa × Ca pump). Excitability is set by how far the K_ATP pool is open at stimulatory glucose and how strongly it is pulled shut by ATP capacity and ATP sensitivity. The evolved twin predicts the glucose-responder phenotype on held-out β-cells with AUROC 0.90."
},
"oocyte": {
 "principle": "Spindle mechanics + a stochastic kinetochore attachment state machine. MT mass M = mt0·nuc/(1 + cata·(0.35 + 0.75·ROS) + 0.25·ROS²); length L set by Eg5 vs dynein; tension τ = f(M)·f(L)·cohesin·(1 − 0.22·ROS)·(1 + tension_gain). Aneuploidy arises when the error load (merotelic + syntelic generation) exceeds error correction (Aurora B × k_corr × (1 − 0.18·ROS)) before SAC release.",
 "derivation": [
  "Error load. Merotelic errors arise at rate k_mero · (0.5 + L) · (0.5 + 0.9·ROS) and syntelic errors at k_syn · (0.6 + 0.5·ROS). Their sum is the error-generation flux.",
  "Correction. Aurora B–dependent correction is k_corr · Aurora · (1 − 0.18·ROS). The dimensionless risk variable is error load : correction ratio.",
  "ROS enters quadratically through catastrophe and linearly through every error rate; distinct hinges at ROS > 0.8 (candidate) and ROS > 1.2 (high-stress regime).",
  "Cohesion and the SAC are two independent surveillance layers — their product SAC × cohesin is the total surveillance, and losses in either create a distinct phenotype (precocious anaphase vs lagging chromosomes).",
  "Attachment flux is k_bi · nuc (biorientation depends on MT mass), and tension feedback enters as tension_gain × cohesin."
 ],
 "hypotheses": "99 hypotheses: pairwise products of 12 mechanochemical parameters, ROS⁴-regularised polynomials, ROS × cohesin/sac/aurora/cata/nuc, plus 25 first-principles terms — MT destabilisation by ROS, bipolarity ratio, log(eg5/dynein), tension index, error-correction capacity, merotelic error load, log(error load / correction), SAC × cohesin, and hinges on high ROS, SAC weakness and cohesin loss.",
 "reading": "The prior is already strong (held-out R² 0.94) because aneuploidy is nearly a smooth function of the oxidative-stress load on the spindle. The gate kept six terms that all carry ROS into the error-correction machinery: ROS × nucleation, ROS × cohesin, MT destabilisation by ROS (catastrophe load), error-correction collapse under ROS (aurora × k_corr × (1 − 0.18·ros)), syntelic error rate × ROS, and biorientation rate × nucleation (attachment flux). The evolved twin predicts per-condition aneuploidy with held-out R² 0.95 and calibrated probabilities (Brier 0.0031, ECE 0.024). Round 2 used a complexity penalty of 0.001 for this organ (others 0.003) because cross-validated gains near the noise ceiling are small."
},
"neural_stem_cell": {
 "principle": "A four-module gene-regulatory network (P = progenitor Sox2/Hes1/Pax6; N = neuronal Neurog2/NeuroD1/Tbr1; A = astrocytic Sox9/Nfia/Gfap; O = oligodendroglial Olig2/Sox10) with Hill-2 self-activation, morphogen priming and winner-take-all cross-inhibition. Fate is decided by the priming drives u_N, u_A, u_O, u_P and TF dosage multipliers.",
 "derivation": [
  "Neurogenic priming is u_N = 0.8·Wnt + 0.5·FGF + 0.08 − 0.30·Notch/(0.6 + Notch): the Notch term is saturating (Hes1), not linear.",
  "Astrocytic priming is u_A = 0.8·Notch + 0.55·BMP4 + 0.36·IL-6 + 0.2·TH + 0.04; oligodendroglial priming u_O = 0.8·Shh + 0.18·FGF + 0.04.",
  "The fate decision is a difference of drives (u_N − u_A, u_N − u_O), and the TF dosage acts as a multiplier on each module's regulatory output: the TF dominance fraction tf_neuro/(tf_neuro + tf_astro + tf_oligo) is the natural dosage variable.",
  "A 'pro-neural' regime is a threshold crossing: ring drive 0.8·Wnt + 0.5·FGF − 0.30·Notch/(0.6+Notch) > ~0.6.",
  "Synergy: Wnt × FGF × tf_neuro for neurons, Notch × BMP × IL-6 for astrocytes, Shh × FGF for oligodendrocytes."
 ],
 "hypotheses": "94 hypotheses: pairwise products of the 11 morphogen/TF dimensions plus 28 first-principles terms — the four module-priming drives, their differences, Notch inhibition saturation, the pro-neural hinge, TF dominance and neuro : astro ratio, triads, and TF-dosage switches at > 0.5 log2.",
 "reading": "The gate kept five terms: astrocytic TF dosage × Notch (Hes1-dependent astrogliogenesis, first principles) and four pairwise morphogen–TF couplings (Shh × astrocytic TF, BMP4 × neurogenic TF, neurogenic × astrocytic TF, astrocytic × oligodendroglial TF). Neuronal fate is governed by the balance of astrocytic Notch/Hes1 signalling against neurogenic TF dosage, and by the cross-inhibition between the neurogenic and astrocytic modules. Held-out R² is 0.62 because the target is the logit of neuron probability, which is nearly bimodal in the simulator; probability-space calibration gives Brier 0.054 and ECE 0.067."
}
}
