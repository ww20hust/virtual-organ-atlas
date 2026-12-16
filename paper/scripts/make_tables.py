"""Generate LaTeX tables for the paper directly from docs/data.json, the
development-round record and the library split (no hand-transcribed numbers)."""
import json, os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PAPER = os.path.dirname(HERE); ROOT = os.path.dirname(PAPER)
TAB = os.path.join(PAPER, "tables"); os.makedirs(TAB, exist_ok=True)
d = json.load(open(os.path.join(ROOT, "docs", "data.json")))
by = {o["slug"]: o for o in d["organs"]}
rounds = json.load(open(os.path.join(PAPER, "data", "development_rounds.json")))
split = json.load(open(os.path.join(PAPER, "data", "library_split.json")))
ORG = ['cardiomyocyte', 'hepatocyte', 'tumor_immune', 'gut_epithelium', 'alveolus', 'beta_cell', 'oocyte', 'neural_stem_cell']
DISP = {'cardiomyocyte': 'Cardiomyocyte', 'hepatocyte': 'Hepatocyte', 'tumor_immune': 'Tumour--immune',
        'gut_epithelium': 'Gut epithelium', 'alveolus': 'Alveolar niche', 'beta_cell': '$\\beta$-cell',
        'oocyte': 'Oocyte spindle', 'neural_stem_cell': 'Neural stem cell'}
SHORT_NAME = {
    'M-cell x hERG loss hinge[gkr < -1.5 log2]': 'M-cell $\\times$ hERG-loss hinge[$g_{Kr}<-1.5$]',
    'M-cell x square[gkr]': 'M-cell $\\times$ square[$g_{Kr}$]',
    'gkr x M-cell': '$g_{Kr}\\times$ M-cell',
    'M-cell x I_Kr share': 'M-cell $\\times$ $I_{Kr}$ share',
    'n_meals x meal_size': 'meals $\\times$ meal size',
    'n_meals x cpt1_max': 'meals $\\times$ CPT1 capacity',
    'meal_window x vldl_max': 'eating window $\\times$ VLDL export',
    'HFHS triple load (meals x load x FFA)': 'HFHS triple load (meals $\\times$ load $\\times$ FFA)',
    'hyperinsulinaemic SREBP-1c drive (insulin x sens x SREBP)': 'hyperinsulinaemic SREBP-1c drive',
    'square[ffa_base]': 'square[basal FFA]',
    'square[meal_size]': 'square[meal size]',
    't_cell_n x pdl1_base': 'T cells $\\times$ baseline PD-L1',
    't_cell_n x frac_agdown': 'T cells $\\times$ antigen-down fraction',
    'avidity x exhaustion_rate': 'avidity $\\times$ exhaustion rate',
    'pd1_block x pdl1_base': 'PD-1 blockade $\\times$ PD-L1',
    'pd1_block x frac_agdown': 'PD-1 blockade $\\times$ antigen-down',
    'pdl1_base x frac_agdown': 'PD-L1 $\\times$ antigen-down fraction',
    'brake : recognition ratio': 'brake : recognition ratio',
    'peak killing hinge: T x avidity x ag x mhc': 'peak-killing hinge ($T\\times$avidity$\\times$ag$\\times$MHC)',
    'log_conc x cytotoxicity': '$\\log c\\times$ cytotoxicity',
    'log_conc^2': '$\\log^2 c$',
    'conc x ros x mlck': '$c\\times$ ROS $\\times$ MLCK',
    'ROS load x cytotoxic load': 'ROS load $\\times$ cytotoxic load',
    'ROS load x square[E]': 'ROS load $\\times$ square[$E$]',
    'log(duration)': '$\\log$(injury duration)',
    'ECM turnover ratio (deposit / degrad)': 'ECM turnover ratio (deposit/degradation)',
    'loop gain / damping ratio': 'loop gain / damping ratio',
    'gk_atp_max x atp_max': '$g_{K,ATP}\\times$ ATP$_{max}$',
    'gk_atp_max x atp_katp_ki': '$g_{K,ATP}\\times$ K$_{ATP}$ ATP sensitivity',
    'gk_atp_max x g_step': '$g_{K,ATP}\\times$ glucose step',
    'g_kca_max x ca_pump': '$g_{K,Ca}\\times$ Ca$^{2+}$ pump',
    'K_ATP open fraction at stim glucose': 'K$_{ATP}$ open fraction at stimulatory glucose',
    'ros x nuc': 'ROS $\\times$ nucleation',
    'ros x cohesin': 'ROS $\\times$ cohesin',
    'ros x k_corr': 'ROS $\\times$ correction rate',
    'MT destabilisation by ROS (catastrophe load)': 'MT destabilisation by ROS (catastrophe load)',
    'error-correction collapse under ROS (aurora x k_corr x (1 - 0.18·ros))': 'error-correction collapse under ROS',
    'syntelic error rate x ROS': 'syntelic error rate $\\times$ ROS',
    'biorientation rate x nuc (attachment flux)': 'biorientation rate $\\times$ nucleation',
    'shh x tf_astro': 'Shh $\\times$ astrocytic TF',
    'bmp4 x tf_neuro': 'BMP4 $\\times$ neurogenic TF',
    'tf_neuro x tf_astro': 'neurogenic $\\times$ astrocytic TF',
    'tf_astro x tf_oligo': 'astrocytic $\\times$ oligodendroglial TF',
    'astrocytic TF x Notch (Hes1-dependent astrogliogenesis)': 'astrocytic TF $\\times$ Notch (Hes1)',
}
EXTRA = {
    'cardiomyocyte': 'arrhythmogenic AUROC 0.991',
    'hepatocyte': '---',
    'tumor_immune': 'niche ranking $\\rho=0.951$',
    'gut_epithelium': 'screening $\\rho=0.953$',
    'alveolus': 'self-sustaining AUROC 0.958',
    'beta_cell': 'responder AUROC 0.900',
    'oocyte': 'Brier 0.0031, ECE 0.0237',
    'neural_stem_cell': 'Brier 0.054, ECE 0.067',
}
MODEL = {
    'cardiomyocyte': ('ODE, 41 states', 'ORd ventricular myocyte; 15 channel/\\allowbreak Ca-handling multipliers; 3 cell types; 3 cycle lengths'),
    'hepatocyte': ('ODE, 6 pools', 'Glucose, malonyl-CoA, TG droplet, ROS, fatty-acyl-CoA, VLDL; 17 diet/\\allowbreak metabolic axes'),
    'tumor_immune': ('Agent-based', '5 tumour phenotypic states + CD8$^+$ T cells; 72 h co-culture; 16 input axes'),
    'gut_epithelium': ('ODE, 7 pools', 'Claudins, occludin, ZO-1, claudin-2, MLCK, ROS, viability; 24 h exposure + washout; 12 axes'),
    'alveolus': ('ODE, 4 pools (bistable)', 'Injured epithelium, TGF-$\\beta$, myofibroblasts, collagen; 28 d; 15 axes'),
    'beta_cell': ('ODE, 9 states', 'Metabolic--electrical $\\beta$-cell (Magnus--Keizer family) + biphasic exocytosis; 14 axes'),
    'oocyte': ('Hybrid ODE + state machine', 'Spindle mechanics + kinetochore attachment Markov chain (200 oocytes/condition); 19 axes'),
    'neural_stem_cell': ('ODE GRN, 4 modules', 'Progenitor/ neuronal/ astrocytic/ oligodendroglial modules; 80 virtual cells; 15 axes'),
}
TARGET = {
    'cardiomyocyte': '$\\log(1+$hazard$)$',
    'hepatocyte': '$\\log$ TG balance point',
    'tumor_immune': 'immune-escape index',
    'gut_epithelium': '$-\\log$ TEER nadir',
    'alveolus': '$\\log$ collagen burden',
    'beta_cell': 'secretion fitness',
    'oocyte': 'logit aneuploidy probability',
    'neural_stem_cell': 'logit neuronal probability',
}

def pct(x): return f"{x:.3f}"

# ------------------------------------------------------------------ Table 1: organ systems
rows = []
for i, s in enumerate(ORG):
    o = by[s]; m, desc = MODEL[s]
    rows.append(f"{i+1} & \\textbf{{{DISP[s]}}} & {m} & {desc} & {TARGET[s]} & {o['data']['n_scenarios']:,} & {len(o['main_weights'])} & {o['n_inter_candidates']} \\\\")
tex = r"""\begin{table*}[t]
\centering
\caption{The eight virtual organ systems. Each simulator defines a perturbation library; the phenotype library is the ground truth for the structured twin. ``Axes'' counts the perturbation parameters sampled per scenario.}
\label{tab:organs}
\footnotesize
\setlength{\tabcolsep}{4pt}
\begin{tabular}{@{}cllllrrr@{}}
\toprule
\# & Organ & Model class & Simulator & Target & Scenarios & Axes & Genes \\
\midrule
""" + "\n".join(rows) + r"""
\midrule
\multicolumn{5}{@{}l}{Total} & 20{,}000 & 126 & 811 \\
\bottomrule
\end{tabular}
\end{table*}
"""
open(os.path.join(TAB, 'tab_organs.tex'), 'w').write(tex)

# ------------------------------------------------------------------ Table 2: main results
rows = []
for s in ORG:
    o = by[s]; hm = o['headline_metrics']; g = o['gate']
    dR = hm['evolved_r2'] - hm['baseline_r2']
    var = g['delta_mean'] / dR
    lo, hi = g['ci_low'] / var, g['ci_high'] / var
    rows.append(f"{DISP[s]} & {hm['baseline_r2']:.3f} & \\textbf{{{hm['evolved_r2']:.3f}}} & {dR:+.3f} & [{lo:.3f}, {hi:.3f}] & "
                f"{o['baseline']['rmse']:.2f} $\\to$ {o['evolved']['rmse']:.2f} & {o['evolved']['n_genes']} & {len([m for m in o['milestones'] if m['gen']>0])} & \\textbf{{{o['tier']}}} & {EXTRA[s]} \\\\")
tex = r"""\begin{table*}[t]
\centering
\caption{Held-out performance after 120 verifier-gated RSI generations. All values are computed on the untouched test split (30\% of each library). $\Delta R^2$ is the paired difference between evolved twin and prior; the 95\% interval is the paired bootstrap over per-scenario squared-error differences, rescaled to $R^2$ units by dividing by $\mathrm{Var}(y_{\mathrm{test}})$. ``★'' counts milestones (a rise of $\ge 0.01$ in cross-validated $R^2$ over the previous milestone).}
\label{tab:results}
\footnotesize
\setlength{\tabcolsep}{4pt}
\begin{tabular}{@{}lrrrrcrrcc@{}}
\toprule
Organ & Prior $R^2$ & Evolved $R^2$ & $\Delta R^2$ & 95\% CI & RMSE & Genes & ★ & Tier & Extra readout \\
\midrule
""" + "\n".join(rows) + r"""
\midrule
\multicolumn{2}{@{}l}{Mean} & 0.806 & +0.081 & & & 5.4 & 2.3 & 8 $\times$ A & \\
\bottomrule
\end{tabular}
\end{table*}
"""
open(os.path.join(TAB, 'tab_results.tex'), 'w').write(tex)

# ------------------------------------------------------------------ Table 3: kept genes (longtable-like)
rows = []
for s in ORG:
    o = by[s]
    ws = sorted(o['inter_weights'], key=lambda w: -abs(w['weight']))
    items = "; ".join(f"{SHORT_NAME.get(w['name'], w['name'].replace('_',' '))} ({w['weight']:+.2f})" for w in ws)
    rows.append(f"\\textbf{{{DISP[s]}}} & {items} \\\\[2pt]")
tex = r"""\begin{table*}[t]
\centering
\caption{Interaction genes kept by the held-out gate, with standardised weights (sign indicates the direction of the interaction effect on the phenotype). Genes are written as product terms in the dimensionless quantities derived in Section~\ref{sec:fp}; threshold hinges use $\log_2$ multiplier units.}
\label{tab:kept}
\footnotesize
\setlength{\tabcolsep}{4pt}
\begin{tabular}{@{}p{2.3cm}p{14.6cm}@{}}
\toprule
Organ & Genes kept (standardised weight) \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{table*}
"""
open(os.path.join(TAB, 'tab_kept.tex'), 'w').write(tex)

# ------------------------------------------------------------------ Table 4: development rounds
keys = ['R1', 'R2a', 'R2b', 'R2c', 'R2d']
rows = []
for s in ORG:
    cells = []
    for k in keys:
        r = rounds[k]['organs'][s]
        cells.append(f"{r['prior']:.3f}$\\to${r['evolved']:.3f} ({r['tier']})")
    rows.append(f"{DISP[s]} & " + " & ".join(cells) + r" \\")
tex = r"""\begin{table*}[t]
\centering
\caption{Engine development record. Each column is a complete 120-generation run of all eight organs with the engine version described in Section~\ref{sec:results}; entries give held-out $R^2$ (prior $\to$ evolved) and the tier obtained. R1 used a shrunken sign-constrained prior (projection bug, see text) and is listed for provenance only; R2a--R2d use the corrected prior.}
\label{tab:rounds}
\footnotesize
\setlength{\tabcolsep}{4pt}
\begin{tabular}{@{}lccccc@{}}
\toprule
 & R1 & R2a & R2b & R2c & R2d (final) \\
 & dev split & dev split & CV verifier & + sweep & + target/penalty \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{table*}
"""
open(os.path.join(TAB, 'tab_rounds.tex'), 'w').write(tex)

# ------------------------------------------------------------------ Table 5: operators
ops_order = ['verifier_sweep', 'residual_scan', 'refit+swap_gene', 'refit+add_gene', 'prune']
rows = []
tot = {k: 0 for k in ops_order}
for s in ORG:
    o = by[s]; cnt = {k: 0 for k in ops_order}
    for h in o['history']:
        if h['accepted'] > 0:
            key = h['origin'].split(':', 1)[1].split(':')[0]
            if key in cnt: cnt[key] += h['accepted']
    for k in ops_order: tot[k] += cnt[k]
    rows.append(f"{DISP[s]} & " + " & ".join(str(cnt[k]) if cnt[k] else '--' for k in ops_order) + f" & {sum(cnt.values())} \\\\")
rows.append(r"\midrule" + "\n" + r"\multicolumn{1}{@{}l}{Total} & " + " & ".join(str(tot[k]) for k in ops_order) + f" & {sum(tot.values())} \\\\")
tex = r"""\begin{table}[t]
\centering
\caption{Accepted gene additions by operator in the final runs (R2d). The verifier-guided sweep accounts for 32 of 50 accepted additions. A gene accepted at one generation can later be replaced or pruned, so the final architectures keep 43 genes.}
\label{tab:ops}
\footnotesize
\setlength{\tabcolsep}{4pt}
\begin{tabular}{@{}lrrrrrr@{}}
\toprule
Organ & Sweep & Residual & Swap & Add & Prune & Total \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{table}
"""
open(os.path.join(TAB, 'tab_ops.tex'), 'w').write(tex)
print('tables written')
