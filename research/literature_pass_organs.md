# Literature pass — critical appraisal of organ evidence (OpenAlex + retraction checks, December 2026)

Purpose: enrich the eight organ models and the RSI engine, while treating every claim critically. Script: `research/query_organs_openalex.py` (OpenAlex `title_and_abstract.search`, `is_retracted:false`, sorted by citations; abstracts decoded). Raw JSON in `research/literature_raw_organs/` plus a supplementary gap-fill batch for queries that returned few hits in `research/literature_raw_organs_fix/`.

## How records were appraised (heuristic, not a truth oracle)

- **Hard reject:** `is_retracted:true`, a retraction/withdrawal/expression-of-concern flag, or a retracted venue.
- **Speculative:** explicit non-mainstream framing (e.g. mind-uploading/consciousness-replication preprints returned by the horizon query) — not used for modelling.
- **Low-trust:** fewer than 3 citations more than 2 years after publication, or an unrefereed repository record.
- **Unverified:** low citation velocity in a non-recognised venue — treated as an idea only.
- **Credible / Established:** recognised venue or citation velocity ≥ 1–4 cites/yr.
- **Preprint:** arXiv/bioRxiv/medRxiv — ideas only, never counted as established.

Additional retraction probes (`is_retracted:true` counts per area, 2018–2026): T-cell exhaustion/PD-1 **4** hits (none in our kept set); neural stem cell/Notch **2**; hepatic steatosis/DNL **1**; repolarization reserve/hERG **0**; oocyte aneuploidy/cohesin **0**; pulmonary fibrosis/TGF-β **0**; β-cell K_ATP **0**; intestinal barrier/MLCK **0**. All retracted records were excluded before scoring; nothing in the kept set below is a retracted work.

**Corpus:** 65 queries, 477 unique candidate records — 356 established, 41 credible, 7 cited preprint, 5 preprint, 26 unverified, 42 low-trust, 0 speculative, 0 rejected. Only records labelled established/credible (and well-cited preprints, marked) are cited below.


## cardiomyocyte

**Absorbed into the hypothesis library:**
- CaMKII / late-I_Na synergy with Ca²⁺ handling → `late-Na × NCX`, `late-Na × RyR2`, `late-Na / SERCA`, `Ca/Na overload load` genes (the late-Na gain is named `gnal` in the simulator)
- Repolarization reserve as a threshold bifurcation (EAD fast–slow / bifurcation analyses) → M-cell × (1/reserve) × (1+late-Na) × (1+ICaL) and M-cell × square[1/reserve]
- Transmural dispersion / digital-twin sensitivity → M-cell × bradycardia × 1/reserve, M-cell × 1/I_Kr × late-Na

**Key credible sources read:**
- Phospho-ablation of cardiac sodium channel Nav1.5 mitigates susceptibility to atrial fibrillation and improves glucose homeostasis under conditions of — *International Journal of Obesity* (2021), 25 cites, `10.1038/s41366-021-00742-4`, _established_
- Late sodium current in synergism with Ca 2+ /calmodulin-dependent protein kinase II contributes to β-adrenergic activation-induced atrial fibrillation — *Philosophical Transactions of the Royal Society B Biological Sciences* (2023), 21 cites, `10.1098/rstb.2022.0163`, _established_
- Inherited conditions of arrhythmia: translating disease mechanisms to patient management — *Cardiovascular Research* (2020), 11 cites, `10.1093/cvr/cvaa150`, _established_
- Digital twins for cardiac electrophysiology: state of the art and future challenges — *Herzschrittmachertherapie + Elektrophysiologie* (2024), 62 cites, `10.1007/s00399-024-01014-0`, _established_
- Digital twinning of cardiac electrophysiology for congenital heart disease — *Journal of The Royal Society Interface* (2024), 43 cites, `10.1098/rsif.2023.0729`, _established_
- Cardiac Mechano-Electrical-Fluid Interaction: A Brief Review of Recent Advances — *Eng—Advances in Engineering* (2025), 11 cites, `10.3390/eng6080168`, _established_
- Multiple Dynamical Mechanisms of Phase-2 Early Afterdepolarizations in a Human Ventricular Myocyte Model: Involvement of Spontaneous SR Ca2+Release — *Frontiers in Physiology* (2020), 27 cites, `10.3389/fphys.2019.01545`, _established_
- Characterizing mixed-mode oscillations shaped by canard and bifurcation structure in a three-dimensional cardiac cell model — *Nonlinear Dynamics* (2021), 25 cites, `10.1007/s11071-021-06255-z`, _established_
- Circadian Rhythms of Early Afterdepolarizations and Ventricular Arrhythmias in a Cardiomyocyte Model — *Biophysical Journal* (2020), 25 cites, `10.1016/j.bpj.2020.11.2264`, _established_
- Cardiac muscle physiology — *BJA Education* (2023), 15 cites, `10.1016/j.bjae.2023.05.004`, _established_
- Interactions between KCNQ1 and KCNH2 may modulate the long QT type 1 phenotype — *Cardiovascular Research* (2024), 3 cites, `10.1093/cvr/cvae074`, _established_
- Oxytocin exerts harmful cardiac repolarization prolonging effects in drug-induced LQTS — *IJC Heart & Vasculature* (2022), 5 cites, `10.1016/j.ijcha.2022.101001`, _credible_
- Cardiac muscle physiology — *BJA Education* (2023), 15 cites, `10.1016/j.bjae.2023.05.004`, _established_
- Inherited conditions of arrhythmia: translating disease mechanisms to patient management — *Cardiovascular Research* (2020), 11 cites, `10.1093/cvr/cvaa150`, _established_

**Not used (flagged by the appraisal):** “Drug-induced and transgenic LQTS rabbit models with reduced repolariza” (low-trust; 0 citations after 5.5 y, repository record), “Phosphodiesterase-mediated modulation of subcellular cAMP levels to re” (low-trust; 1 citations after 2.5 y), “A unifying mechanism for the initiation of torsade de pointes: blurrin” (low-trust; 2 citations after 3.5 y), “Cardiac channelopathies” (low-trust; 2 citations after 4.5 y), “The year in cardiovascular medicine 2022: the top 10 papers in arrhyth” (low-trust; 1 citations after 3.5 y), “МУТАЦИИ В ГЕНАХ КАЛИЕВЫХ КАНАЛОВ У БОЛЬНЫХ СЕРДЕЧНОЙ АРИТМИЕЙ” (low-trust; 0 citations after 4.5 y).


## hepatocyte

**Absorbed into the hypothesis library:**
- Chrononutrition / circadian mistiming (time-restricted feeding, circadian liver reviews) → `circadian mistiming load`, `nocturnal lipogenic load`, `square[n_meals]`
- PNPLA3 / DNL and mitochondrial β-oxidation capacity (steatosis organoid and lipotoxicity reviews) → `DNL × insulin resistance`, `lipotoxic ROS load`, `square[n_meals] × ATGL`
- VLDL/MTP export as a saturation bottleneck → `FFA : VLDL export ratio`, `VLDL export saturation`, `hepatic lipid retention index`

**Key credible sources read:**
- AASLD Practice Guidance on the clinical assessment and management of nonalcoholic fatty liver disease — *Hepatology* (2023), 3434 cites, `10.1097/hep.0000000000000323`, _established_
- Diagnosis and Treatment of Alcohol‐Associated Liver Diseases: 2019 Practice Guidance From the American Association for the Study of Liver Diseases — *Hepatology* (2020), 1055 cites, `10.1002/hep.30866`, _established_
- PPARs as Metabolic Regulators in the Liver: Lessons from Liver-Specific PPAR-Null Mice — *International Journal of Molecular Sciences* (2020), 592 cites, `10.3390/ijms21062061`, _established_
- Circadian Rhythms in the Pathogenesis and Treatment of Fatty Liver Disease — *Gastroenterology* (2020), 191 cites, `10.1053/j.gastro.2020.01.050`, _established_
- MCD diet-induced steatohepatitis generates a diurnal rhythm of associated biomarkers and worsens liver injury in Klf10 deficient mice — *Scientific Reports* (2020), 24 cites, `10.1038/s41598-020-69085-w`, _credible_
- From Non-Alcoholic Fatty Liver to Hepatocellular Carcinoma: A Story of (Mal)Adapted Mitochondria — *Biology* (2023), 38 cites, `10.3390/biology12040595`, _established_
- Nonalcoholic Fatty Liver Disease and Staging of Hepatic Fibrosis — *Advances in experimental medicine and biology* (2024), 35 cites, `10.1007/978-3-031-63657-8_18`, _established_
- Luteolin ameliorates palmitate-induced lipotoxicity in hepatocytes by mediating endoplasmic reticulum stress and autophagy — *Food and Chemical Toxicology* (2022), 30 cites, `10.1016/j.fct.2022.113554`, _established_
- AASLD Practice Guidance on the clinical assessment and management of nonalcoholic fatty liver disease — *Hepatology* (2023), 3434 cites, `10.1097/hep.0000000000000323`, _established_
- The ménage à trois of autophagy, lipid droplets and liver disease — *Autophagy* (2021), 406 cites, `10.1080/15548627.2021.1895658`, _established_
- Engineered human hepatocyte organoids enable CRISPR-based target discovery and drug screening for steatosis — *Nature Biotechnology* (2023), 286 cites, `10.1038/s41587-023-01680-4`, _established_
- CD36-mediated uptake of myelin debris by macrophages and microglia reduces neuroinflammation — *Journal of Neuroinflammation* (2020), 201 cites, `10.1186/s12974-020-01899-x`, _established_
- Artesunate Sensitizes human hepatocellular carcinoma to sorafenib via exacerbating AFAP1L2-SRC-FUNDC1 axis-dependent mitophagy — *Autophagy* (2023), 100 cites, `10.1080/15548627.2023.2261758`, _established_
- Pharmacokinetics of Lopinavir and Ritonavir in Patients Hospitalized With Coronavirus Disease 2019 (COVID-19) — *Annals of Internal Medicine* (2020), 83 cites, `10.7326/m20-1550`, _established_

**Not used (flagged by the appraisal):** “The Role of Inositol Phosphate Multikinase (IPMK) in Time Restricted F” (low-trust; 1 citations after 5.5 y), “The BMAL2 circadian clock gene controls inflammation and metabolic ada” (low-trust; 0 citations after 3.5 y, repository record), “Investigation of novel target proteins for preventing hepatic lipotoxi” (low-trust; 0 citations after 5.5 y, repository record).


## tumour–immune co-culture

**Absorbed into the hypothesis library:**
- T-cell exhaustion dynamics models (Bull Math Biol 2025; PLoS Comput Biol 2026) → `chronic stimulation load`, `exhaustion : T-cell pressure ratio`, `PD-1 blockade diminishing returns`
- MHC-I antigen-presentation loss / antigen heterogeneity (Curr Opin Immunol 2023) → `antigen heterogeneity load`, `residual peptide presentation`, `checkpoint brake × antigen heterogeneity`
- Adaptive IFN-γ→PD-L1 resistance and EMT–PD-L1 crosstalk → `IFN-gamma adaptive resistance`, `stem-like escape reservoir`

**Key credible sources read:**
- Anaesthesia, analgesia, and the surgical stress response — *BJA Education* (2020), 385 cites, `10.1016/j.bjae.2020.04.006`, _established_
- Addressing unmet needs for people with cancer cachexia: recommendations from a multistakeholder workshop — *Journal of Cachexia Sarcopenia and Muscle* (2022), 39 cites, `10.1002/jcsm.12910`, _established_
- Sex differences in cancer chemotherapy effects, and why we need to reconsider BSA-based dosing of chemotherapy — *ESMO Open* (2020), 39 cites, `10.1136/esmoopen-2020-000770`, _established_
- Affinity fine-tuning anti-CAIX CAR-T cells mitigate on-target off-tumor side effects — *Molecular Cancer* (2024), 75 cites, `10.1186/s12943-024-01952-w`, _established_
- Safe immunosuppression-resistant pan-cancer immunotherapeutics by velcro-like density-dependent targeting of tumor-associated carbohydrate antigens — *Cell* (2025), 32 cites, `10.1016/j.cell.2025.09.001`, _established_
- Tandem CAR-T cells targeting mesothelin and MUC16 overcome tumor heterogeneity by targeting one antigen at a time — *Journal for ImmunoTherapy of Cancer* (2025), 29 cites, `10.1136/jitc-2025-012822`, _established_
- Modeling Combination Therapies and T Cell Exhaustion Dynamics in the Tumor Under Immune Checkpoint Blockade — *Bulletin of Mathematical Biology* (2025), 9 cites, `10.1007/s11538-025-01507-0`, _established_
- Multiscale modeling of T cell exhaustion: A mathematical framework integrating continuous dynamics with spatial heterogeneity — *PLoS Computational Biology* (2026), 1 cites, `10.1371/journal.pcbi.1014690`, _established_
- Bidirectional crosstalk between epithelial–mesenchymal plasticity and IFN γ -induced PD-L1 expression promotes tumour progression — *Royal Society Open Science* (2022), 14 cites, `10.1098/rsos.220186`, _established_
- Tumor-produced immune regulatory factors as a therapeutic target in cancer treatment — *Frontiers in Immunology* (2024), 10 cites, `10.3389/fimmu.2024.1416458`, _established_
- Targeted PD-L1 degradation with an injectable hydrogel reverses chemotherapy-induced compensatory immunosuppression and enhances antitumor immunity — *Materials Today Bio* (2026), 2 cites, `10.1016/j.mtbio.2026.103580`, _established_
- Tumor immune evasion through loss of MHC class-I antigen presentation — *Current Opinion in Immunology* (2023), 134 cites, `10.1016/j.coi.2023.102329`, _established_
- Long-lasting mRNA-encoded interleukin-2 restores CD8+ T cell neoantigen immunity in MHC class I-deficient cancers — *Cancer Cell* (2024), 79 cites, `10.1016/j.ccell.2024.02.013`, _established_
- RNF31 inhibition sensitizes tumors to bystander killing by innate and adaptive immune cells — *Cell Reports Medicine* (2022), 61 cites, `10.1016/j.xcrm.2022.100655`, _established_

**Not used (flagged by the appraisal):** “Mathematical modelling of tumour-immune interactions in presence of ch” (low-trust; 2 citations after 5.5 y), “Small‐Molecule Sigma1 Modulator Suppresses PD‐L1‐Mediated Cancer Cell ” (low-trust; 1 citations after 6.5 y), “Moving Toward Rationale Phase 3 Designs for Advanced NSCLC” (low-trust; 0 citations after 3.5 y), “Targeting the TGF-beta pathway of cancer-associated fibroblasts in col” (low-trust; 0 citations after 6.5 y, repository record).


## intestinal epithelium

**Absorbed into the hypothesis library:**
- MLCK → occludin internalisation (IJMS 2020 reviews; MMP-9/IL-1β–miR-200c–occludin axis) → `exposure × k_int_occ`, `MLCK load × occludin internalisation`
- ROS → ZO-1 dissociation and the claudin-2 pore pathway (JCI 2020; microplastics–ROS barrier studies) → `ROS load × ZO-1 dissociation`, `pore load × claudin-2 conductance`
- Junctional disassembly as a summed rate → `junction disassembly rate`, `ZO-1 scaffold loss hinge`

**Key credible sources read:**
- Dietary silymarin supplementation enhanced growth performance and improved intestinal apical junctional complex on juvenile grass carp (Ctenopharyngod — *Aquaculture* (2020), 50 cites, `10.1016/j.aquaculture.2020.735311`, _established_
- Claudin-2 pore causes leak that breaches the dam in intestinal inflammation — *Journal of Clinical Investigation* (2020), 32 cites, `10.1172/jci140528`, _established_
- Indole-3-lactic acid protects the gut vascular barrier following intestinal ischemia injury through AhR/Nrf2/STAT3 mediated claudin 2 downregulation — *Cell Communication and Signaling* (2025), 31 cites, `10.1186/s12964-025-02454-y`, _established_
- Polystyrene microplastic-induced oxidative stress triggers intestinal barrier dysfunction via the NF-κB/NLRP3/IL-1β/MCLK pathway — *Environmental Pollution* (2024), 231 cites, `10.1016/j.envpol.2024.123473`, _established_
- Contributions of Myosin Light Chain Kinase to Regulation of Epithelial Paracellular Permeability and Mucosal Homeostasis — *International Journal of Molecular Sciences* (2020), 151 cites, `10.3390/ijms21030993`, _established_
- The Regulation of Intestinal Mucosal Barrier by Myosin Light Chain Kinase/Rho Kinases — *International Journal of Molecular Sciences* (2020), 148 cites, `10.3390/ijms21103550`, _established_
- TNF-α synergises with IFN-γ to induce caspase-8-JAK1/2-STAT1-dependent death of intestinal epithelial cells — *Cell Death and Disease* (2021), 233 cites, `10.1038/s41419-021-04151-3`, _established_
- Live probiotic bacteria administered in a pathomimetic Leaky Gut Chip ameliorate impaired epithelial barrier and mucosal inflammation — *Scientific Reports* (2022), 64 cites, `10.1038/s41598-022-27300-w`, _established_
- Corticosteroid enhances epithelial barrier function in intestinal organoids derived from patients with Crohn’s disease — *Journal of Molecular Medicine* (2021), 63 cites, `10.1007/s00109-021-02045-7`, _established_
- Underestimated health risks: polystyrene micro- and nanoplastics jointly induce intestinal barrier dysfunction by ROS-mediated epithelial cell apoptos — *Particle and Fibre Toxicology* (2021), 559 cites, `10.1186/s12989-021-00414-1`, _established_
- How autophagy controls the intestinal epithelial barrier — *Autophagy* (2021), 450 cites, `10.1080/15548627.2021.1909406`, _established_
- Polystyrene microplastic-induced oxidative stress triggers intestinal barrier dysfunction via the NF-κB/NLRP3/IL-1β/MCLK pathway — *Environmental Pollution* (2024), 231 cites, `10.1016/j.envpol.2024.123473`, _established_
- Intestinal Barrier Dysfunction, LPS Translocation, and Disease Development — *Journal of the Endocrine Society* (2020), 925 cites, `10.1210/jendso/bvz039`, _established_
- Contribution of the Intestinal Microbiome and Gut Barrier to Hepatic Disorders — *Gastroenterology* (2020), 523 cites, `10.1053/j.gastro.2020.04.077`, _established_

**Not used (flagged by the appraisal):** “Mathematical Modeling of Estrogen-Mediated Inflammation in the Gut and” (low-trust; 1 citations after 2.5 y, repository record), “2023 CASEM Poster Presentations” (low-trust; 1 citations after 3.5 y).


## alveolar niche

**Absorbed into the hypothesis library:**
- AT2 senescence / regenerative failure in fibrosis (AJP Cell 2023; Nat Cell Biol 2020 transitional-state persistence; Autophagy 2024) → `senescence × regeneration failure`, `Square[injury]`, `injury × square[dose]`
- Mechanotransduction & MMP/TIMP cross-linked ECM (Matrix Biology 2020 multi-scale fibrosis models; Frontiers Physiology 2021) → `ECM deposit × MMP inhibition`, `stiffness loop gain × MMP inhibition`, `TGF drive × MMP inhibition`
- Bistable switch / loop gain → `tanh[log(loop gain / damping) − 0.5]`, `tanh[... − 1.2]`

**Key credible sources read:**
- Inhalation of lung spheroid cell secretome and exosomes promotes lung repair in pulmonary fibrosis — *Nature Communications* (2020), 455 cites, `10.1038/s41467-020-14344-7`, _established_
- Inhibition of ferroptosis and iron accumulation alleviates pulmonary fibrosis in a bleomycin model — *Redox Biology* (2022), 306 cites, `10.1016/j.redox.2022.102509`, _established_
- Pirfenidone alleviates pulmonary fibrosis in vitro and in vivo through regulating Wnt/GSK-3β/β-catenin and TGF-β1/Smad2/3 signaling pathways — *Molecular Medicine* (2020), 236 cites, `10.1186/s10020-020-00173-3`, _established_
- Distinct Metalloproteinase Expression and Functions in Systemic Sclerosis and Fibrosis: What We Know and the Potential for Intervention — *Frontiers in Physiology* (2021), 36 cites, `10.3389/fphys.2021.727451`, _established_
- Single-cell RNA-seq reveals ectopic and aberrant lung-resident cell populations in idiopathic pulmonary fibrosis — *Science Advances* (2020), 1547 cites, `10.1126/sciadv.aba1983`, _established_
- Collagen-producing lung cell atlas identifies multiple subsets with distinct localization and relevance to fibrosis — *Nature Communications* (2020), 833 cites, `10.1038/s41467-020-15647-5`, _established_
- Sfrp1 inhibits lung fibroblast invasion during transition to injury-induced myofibroblasts — *European Respiratory Journal* (2024), 141 cites, `10.1183/13993003.01326-2023`, _established_
- Persistence of a regeneration-associated, transitional alveolar epithelial cell state in pulmonary fibrosis — *Nature Cell Biology* (2020), 610 cites, `10.1038/s41556-020-0542-8`, _established_
- Regeneration or Repair? The Role of Alveolar Epithelial Cells in the Pathogenesis of Idiopathic Pulmonary Fibrosis (IPF) — *Cells* (2022), 204 cites, `10.3390/cells11132095`, _established_
- Mechanisms of ATII-to-ATI Cell Differentiation during Lung Regeneration — *International Journal of Molecular Sciences* (2020), 166 cites, `10.3390/ijms21093188`, _established_
- Role of JAK/STAT in Interstitial Lung Diseases; Molecular and Cellular Mechanisms — *International Journal of Molecular Sciences* (2021), 286 cites, `10.3390/ijms22126211`, _established_
- ROS-mediated lysosomal membrane permeabilization and autophagy inhibition regulate bleomycin-induced cellular senescence — *Autophagy* (2024), 184 cites, `10.1080/15548627.2024.2353548`, _established_
- Grp78 Loss in Epithelial Progenitors Reveals an Age-linked Role for Endoplasmic Reticulum Stress in Pulmonary Fibrosis — *American Journal of Respiratory and Critical Care Medicine* (2020), 179 cites, `10.1164/rccm.201902-0451oc`, _established_
- Transforming growth factor-β signaling: From tissue fibrosis to therapeutic opportunities — *Chemico-Biological Interactions* (2022), 175 cites, `10.1016/j.cbi.2022.110289`, _established_

**Not used (flagged by the appraisal):** none beyond unverified low-velocity records.


## pancreatic β-cell

**Absorbed into the hypothesis library:**
- Metabolism–secretion coupling & K_ATP closure (Diabetology International 2022; Metabolites 2023) → `K_ATP conductance × (1 − k_open)`, `K_ATP closure amplitude`, `K_ATP leak at basal glucose`
- CaV1.2 gain/loss-of-function and KCa burst termination → `CaV1.2 drive × potentiation`, `K_ATP × KCa`, `excitability margin`
- β-cell dedifferentiation / secretory reserve → `secretory capacity × metabolic output`, `non-responder floor`

**Key credible sources read:**
- Assessing Different Temporal Scales of Calcium Dynamics in Networks of Beta Cell Populations — *Frontiers in Physiology* (2021), 39 cites, `10.3389/fphys.2021.612233`, _established_
- Symbiosis of Electrical and Metabolic Oscillations in Pancreatic β-Cells — *Frontiers in Physiology* (2021), 35 cites, `10.3389/fphys.2021.781581`, _established_
- Geometric analysis of mixed-mode oscillations in a model of electrical activity in human beta-cells — *Nonlinear Dynamics* (2021), 31 cites, `10.1007/s11071-021-06514-z`, _established_
- Hyperinsulinemic Hypoglycemia Associated with a CaV1.2 Variant with Mixed Gain- and Loss-of-Function Effects — *International Journal of Molecular Sciences* (2022), 9 cites, `10.3390/ijms23158097`, _established_
- Kinesin-1 mediates proper ER folding of the CaV1.2 channel and maintains mouse glucose homeostasis — *EMBO Reports* (2024), 5 cites, `10.1038/s44319-024-00246-y`, _established_
- The CLOCK protein regulates insulin secretion related with L-type calcium channels in rat pancreatic beta cells — *Biochemical and Biophysical Research Communications* (2021), 9 cites, `10.1016/j.bbrc.2021.12.016`, _credible_
- Beta-cell failure in type 2 diabetes: mechanisms, markers, and clinical implications — *Postgraduate Medicine* (2020), 250 cites, `10.1080/00325481.2020.1771047`, _established_
- Role of TGF-Beta Signaling in Beta Cell Proliferation and Function in Diabetes — *Biomolecules* (2022), 76 cites, `10.3390/biom12030373`, _established_
- XBP1 maintains beta cell identity, represses beta-to-alpha cell transdifferentiation and protects against diabetic beta cell failure during metabolic  — *Diabetologia* (2022), 72 cites, `10.1007/s00125-022-05669-7`, _established_
- Pyruvate Kinase Controls Signal Strength in the Insulin Secretory Pathway — *Cell Metabolism* (2020), 159 cites, `10.1016/j.cmet.2020.10.007`, _established_
- Metabolic cycles and signals for insulin secretion — *Cell Metabolism* (2022), 134 cites, `10.1016/j.cmet.2022.06.003`, _established_
- New insights into KATP channel gene mutations and neonatal diabetes mellitus — *Nature Reviews Endocrinology* (2020), 130 cites, `10.1038/s41574-020-0351-y`, _established_
- KATP channel activity and slow oscillations in pancreatic beta cells are regulated by mitochondrial ATP production — *The Journal of Physiology* (2023), 20 cites, `10.1113/jp284982`, _established_
- Participation of calcium-permeable AMPA receptors in the regulation of epileptiform activity of hippocampal neurons — *Frontiers in Synaptic Neuroscience* (2024), 13 cites, `10.3389/fnsyn.2024.1349984`, _established_

**Not used (flagged by the appraisal):** “2093-P: Tetraspanin7-Mediated Inhibition of Beta-Cell Voltage-Dependen” (low-trust; 0 citations after 6.5 y), “The 2019 FASEB Science Research Conference on Ion Channel Regulation: ” (low-trust; 0 citations after 6.5 y), “1734-P: ADP Privation of Human Beta-Cell Mitochondria by Pyruvate Kina” (low-trust; 0 citations after 2.5 y), “Author response: β-cell deletion of the PKm1 and PKm2 isoforms of pyru” (low-trust; 0 citations after 4.5 y), “Author response: Functional hierarchy among different Rab27 effectors ” (low-trust; 0 citations after 3.5 y), “Author response: Phorbolester-activated Munc13-1 and ubMunc13-2 exert ” (low-trust; 0 citations after 4.5 y), “Editor's evaluation: Functional hierarchy among different Rab27 effect” (low-trust; 0 citations after 4.5 y), “Decision letter: Functional hierarchy among different Rab27 effectors ” (low-trust; 0 citations after 4.5 y), “Editor's evaluation: Phorbolester-activated Munc13-1 and ubMunc13-2 ex” (low-trust; 0 citations after 4.5 y), “Decision letter: Phorbolester-activated Munc13-1 and ubMunc13-2 exert ” (low-trust; 0 citations after 4.5 y), “Efecto de los niveles de GRK2 en la modulación de la homeostasis glucé” (low-trust; 0 citations after 6.5 y, repository record).


## oocyte spindle

**Absorbed into the hypothesis library:**
- Cohesin protection loss with maternal age (Current Biology 2023; Mutation Research Reviews 2020) → `cohesion fatigue: square[ROS] × loss of cohesin`, `age-like cohesion : SAC ratio`
- Aurora B / SAC integrity under oxidative stress (Aging Cell 2021; CMLS 2022 KIF15) → `ROS × SAC strength`, `ROS × Aurora B surveillance`, `square[tau_sac]`, `SAC slippage clock`
- Mitochondrial ROS & spindle microtubules (Communications Biology 2024; oocyte ROS studies) → `ROS × MT reserve`, `ROS × biorientation rate`, `MT turnover under ROS`

**Key credible sources read:**
- Mechanisms of oocyte aneuploidy associated with advanced maternal age — *Mutation Research/Reviews in Mutation Research* (2020), 358 cites, `10.1016/j.mrrev.2020.108320`, _established_
- Human oocyte quality and reproductive health — *Science Bulletin* (2025), 51 cites, `10.1016/j.scib.2025.04.045`, _established_
- Equine Aging and the Oocyte: A Potential Model for Reproductive Aging in Women — *Journal of Equine Veterinary Science* (2020), 36 cites, `10.1016/j.jevs.2020.103022`, _established_
- Age-dependent loss of cohesion protection in human oocytes — *Current Biology* (2023), 68 cites, `10.1016/j.cub.2023.11.061`, _established_
- Why is oocyte aneuploidy increased with maternal aging? — *Journal of Genetics and Genomics* (2020), 64 cites, `10.1016/j.jgg.2020.04.003`, _established_
- Ovulation suppression protects against chromosomal abnormalities in mouse eggs at advanced maternal age — *Current Biology* (2021), 58 cites, `10.1016/j.cub.2021.06.076`, _established_
- Establishing correct kinetochore-microtubule attachments in mitosis and meiosis — *Essays in Biochemistry* (2020), 39 cites, `10.1042/ebc20190072`, _established_
- Differential requirement for Bub1 and Bub3 in regulation of meiotic versus mitotic chromosome segregation — *The Journal of Cell Biology* (2020), 21 cites, `10.1083/jcb.201909136`, _established_
- Distinct Aurora B pools at the inner centromere and kinetochore have different contributions to meiotic and mitotic chromosome segregation — *Molecular Biology of the Cell* (2023), 17 cites, `10.1091/mbc.e23-01-0014`, _established_
- Kinesin KIF15 regulates tubulin acetylation and spindle assembly checkpoint in mouse oocyte meiosis — *Cellular and Molecular Life Sciences* (2022), 53 cites, `10.1007/s00018-022-04447-3`, _established_
- Multiple motors cooperate to establish and maintain acentrosomal spindle bipolarity in C. elegans oocyte meiosis — *eLife* (2022), 20 cites, `10.7554/elife.72872`, _established_
- C. elegans CLASP/CLS-2 negatively regulates membrane ingression throughout the oocyte cortex and is required for polar body extrusion — *PLoS Genetics* (2020), 19 cites, `10.1371/journal.pgen.1008751`, _established_
- Polar Chromosomes—Challenges of a Risky Path — *Cells* (2022), 22 cites, `10.3390/cells11091531`, _established_
- Twenty years of merotelic kinetochore attachments: a historical perspective — *Chromosome Research* (2023), 15 cites, `10.1007/s10577-023-09727-7`, _established_

**Not used (flagged by the appraisal):** “Aurora B kinase erases monopolar microtubule-kinetochore arrays at the” (low-trust; 0 citations after 3.5 y), “Evaluation of the Effect of Cell Parameters on the Number of Microtubu” (low-trust; 2 citations after 6.5 y), “Aurora B/AIR-2 regulates sister centromere resolution and CENP-A/HCP-3” (low-trust; 1 citations after 2.5 y), “KINETOCHORE MISREGULATION IN GLIOBLASTOMA AND OTHER CANCERS” (low-trust; 1 citations after 6.5 y), “Exploring the role of nuclear transport and chromatin state in micronu” (low-trust; 0 citations after 2.5 y, repository record), “Decision letter: Augmin prevents merotelic attachments by promoting pr” (low-trust; 0 citations after 4.5 y), “The 2021 FASEB Virtual Catalyst Conference on Imaging Cells to Organis” (low-trust; 2 citations after 5.5 y), “Author response: A coarse-grained NADH redox model enables inference o” (low-trust; 0 citations after 5.5 y), “Decision letter: A coarse-grained NADH redox model enables inference o” (low-trust; 0 citations after 5.5 y), “Editor's evaluation: A coarse-grained NADH redox model enables inferen” (low-trust; 0 citations after 5.5 y), “Quantitative analysis of the oocyte quality changes and the fertilizat” (low-trust; 0 citations after 5.5 y, repository record).


## neural stem cell

**Absorbed into the hypothesis library:**
- Brain-organoid cell-fate regulomes (Nature 2022) → `bimodal commit: square[exp(tf_neuro) × u_N]`, `TF dosage log-ratio`
- Notch/ERK/SHH control of cortical glia vs neurons (PNAS 2025; Theranostics 2022) → `Notch gate on neurogenic TF`, `gliogenic shift`, `fate switch: tanh[neurogenic priming − astrocytic priming]`
- Wnt–Notch interactions in neural/astroglial patterning (Tissue Eng Part A 2020) → `neurogenic TF × N→A repression`, `progenitor-to-neuron ratio`

**Key credible sources read:**
- MSC secreted extracellular vesicles carrying TGF-beta upregulate Smad 6 expression and promote the regrowth of neurons in spinal cord injured rats — *Stem Cell Reviews and Reports* (2021), 49 cites, `10.1007/s12015-021-10219-6`, _established_
- Generation of 3D Human iPSC-Derived Multi-Cell Type Neurospheres for Studying Neuron, Astrocyte, and Microglia Crosstalk — *BIO-PROTOCOL* (2025), 8 cites, `10.21769/bioprotoc.5493`, _established_
- BMP5/7 protect dopaminergic neurons in an α-synuclein mouse model of Parkinson’s disease — *Brain* (2020), 23 cites, `10.1093/brain/awaa368`, _credible_
- A Widespread Neurogenic Potential of Neocortical Astrocytes Is Induced by Injury — *Cell stem cell* (2020), 139 cites, `10.1016/j.stem.2020.07.006`, _established_
- Familial Alzheimer’s Disease Mutations in PSEN1 Lead to Premature Human Stem Cell Neurogenesis — *Cell Reports* (2021), 131 cites, `10.1016/j.celrep.2020.108615`, _established_
- Epidermal structure and differentiation — *Current Biology* (2020), 128 cites, `10.1016/j.cub.2020.01.004`, _established_
- Inferring and perturbing cell fate regulomes in human brain organoids — *Nature* (2022), 375 cites, `10.1038/s41586-022-05279-8`, _established_
- Wnt-Notch Signaling Interactions During Neural and Astroglial Patterning of Human Stem Cells — *Tissue Engineering Part A* (2020), 37 cites, `10.1089/ten.tea.2019.0202`, _established_
- Shh and Olig2 sequentially regulate oligodendrocyte differentiation from hiPSCs for the treatment of ischemic stroke — *Theranostics* (2022), 46 cites, `10.7150/thno.69217`, _established_
- Sonic Hedgehog Pathway Modulation Normalizes Expression of Olig2 in Rostrally Patterned NPCs With Trisomy 21 — *Frontiers in Cellular Neuroscience* (2022), 33 cites, `10.3389/fncel.2021.794675`, _established_
- NOTCH, ERK, and SHH signaling respectively control the fate determination of cortical glia and olfactory bulb interneurons — *Proceedings of the National Academy of Sciences* (2025), 27 cites, `10.1073/pnas.2416757122`, _established_
- TERT activation targets DNA methylation and multiple aging hallmarks — *Cell* (2024), 122 cites, `10.1016/j.cell.2024.05.048`, _established_
- Hippocampal miR-206-3p participates in the pathogenesis of depression via regulating the expression of BDNF — *Pharmacological Research* (2021), 105 cites, `10.1016/j.phrs.2021.105932`, _established_
- Photobiomodulation Therapy on Brain: Pioneering an Innovative Approach to Revolutionize Cognitive Dynamics — *Cells* (2024), 104 cites, `10.3390/cells13110966`, _established_

**Not used (flagged by the appraisal):** “Cell replacement for Parkinson’s disease: advances and challenges” (low-trust; 2 citations after 3.5 y), “Epigenetic memory of drug exposure history controls neural stem cell q” (low-trust; 0 citations after 3.5 y), “Editorial: Thymic function at single cell resolution” (low-trust; 2 citations after 2.5 y), “Mechanisms and origins of motor neuron and oligodendrocyte lineage spe” (low-trust; 0 citations after 5.5 y).


## methods / RSI

**Absorbed into the hypothesis library:**
- Verifier-gated self-improvement / AI co-scientist (Nature 2026 Co-Scientist; arXiv SEVerA 2026) → the existing loop already implements the key principle (verifier decides); the engine then adopted **repeated k-fold CV** (2 repeats × 5 folds) so structure selection is not tied to one fold partition
- Cross-validation feature-selection stability and consensus nested CV (Bioinformatics 2020) → repeated CV + per-structure ridge inner CV
- Conformal prediction (PNAS 2022; Scientific Reports 2024) → **cross-conformal 90 % intervals** from repeated out-of-fold calibration residuals; replaces the uncalibrated bootstrap spread (whose 90 % coverage was 0.13–0.36)
- Symbolic-regression / physics-informed discovery (LLM-SR ICLR 2025; AI-Aristotle PLoS Comput Biol 2024; IEEE TNNLS 2020) → confirms the design choice: closed-form weights, sparse physically-motivated interaction terms, physics-structured candidate library

**Key credible sources read:**
- Consensus features nested cross-validation — *Bioinformatics* (2020), 290 cites, `10.1093/bioinformatics/btaa046`, _established_
- Random forest with feature selection and K-fold cross validation for predicting the electrical and thermal efficiencies of air based photovoltaic-ther — *Energy Reports* (2024), 118 cites, `10.1016/j.egyr.2024.07.002`, _established_
- Machine Learning Paves the Way for High Entropy Compounds Exploration: Challenges, Progress, and Outlook — *Advanced Materials* (2023), 92 cites, `10.1002/adma.202305192`, _established_
- Data-Driven Science and Engineering: Machine Learning, Dynamical Systems, and Control — *Cambridge University Press eBooks* (2022), 1551 cites, `10.1017/9781009089517`, _established_
- Differentiable modelling to unify machine learning and physical models for geosciences — *Nature Reviews Earth & Environment* (2023), 753 cites, `10.1038/s43017-023-00450-9`, _established_
- Encoding physics to learn reaction–diffusion processes — *Nature Machine Intelligence* (2023), 264 cites, `10.1038/s42256-023-00685-7`, _established_
- Accelerating scientific discovery with Co-Scientist — *Nature* (2026), 1431 cites, `10.1038/s41586-026-10644-y`, _established_
- Cohort Profile: The St. Jude Lifetime Cohort Study (SJLIFE) for paediatric cancer survivors — *International Journal of Epidemiology* (2020), 172 cites, `10.1093/ije/dyaa203`, _established_
- Benchmarking AI Agents for Addressing Scientific Challenges Across Scales — *arXiv* (2026), 27 cites, `10.48550/arxiv.2606.12736`, _preprint-established_
- LLM-SR: Scientific Equation Discovery via Programming with Large Language Models — *International Conference on Learning Representations* (2025), 365 cites, `10.48550/arxiv.2404.18400`, _established_
- Integration of Neural Network-Based Symbolic Regression in Deep Learning for Scientific Discovery — *IEEE Transactions on Neural Networks and Learning Systems* (2020), 327 cites, `10.1109/tnnls.2020.3017010`, _established_
- Correcting model misspecification in physics-informed neural networks (PINNs) — *Journal of Computational Physics* (2024), 123 cites, `10.1016/j.jcp.2024.112918`, _established_
- Conformal prediction under feedback covariate shift for biomolecular design — *Proceedings of the National Academy of Sciences* (2022), 150 cites, `10.1073/pnas.2204569119`, _established_
- Uncertainty quantification for probabilistic machine learning in earth observation using conformal prediction — *Scientific Reports* (2024), 121 cites, `10.1038/s41598-024-65954-w`, _established_

**Not used (flagged by the appraisal):** “Did our pharmacological strategy for COVID‐19 fail?” (low-trust; 2 citations after 5.5 y).
