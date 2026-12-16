"""Build the paper figures from the recorded round-2 results (docs/data.json) and
the cached cardiomyocyte perturbation library."""
import json, os, re
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
PAPER = os.path.dirname(HERE)
ROOT = os.path.dirname(PAPER)
FIG = os.path.join(PAPER, "figures")
os.makedirs(FIG, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8.2, "axes.titlesize": 8.8,
    "axes.labelsize": 8.2, "xtick.labelsize": 7.2, "ytick.labelsize": 7.2,
    "legend.fontsize": 6.6, "axes.linewidth": 0.7, "xtick.major.width": 0.6,
    "ytick.major.width": 0.6, "axes.spines.top": False, "axes.spines.right": False,
    "lines.linewidth": 1.4, "figure.dpi": 150, "savefig.dpi": 300,
    "pdf.fonttype": 42, "ps.fonttype": 42,
})
ORG = ['cardiomyocyte', 'hepatocyte', 'tumor_immune', 'gut_epithelium', 'alveolus',
       'beta_cell', 'oocyte', 'neural_stem_cell']
SHORT = {'cardiomyocyte': 'Cardiomyocyte', 'hepatocyte': 'Hepatocyte', 'tumor_immune': 'Tumour–immune',
         'gut_epithelium': 'Gut epithelium', 'alveolus': 'Alveolar niche', 'beta_cell': 'β-cell',
         'oocyte': 'Oocyte spindle', 'neural_stem_cell': 'Neural stem cell'}
COL = ['#1f6feb', '#d97706', '#0f9d8a', '#b45309', '#c2417a', '#2e8b2e', '#6d4bd1', '#d64545']
DIRS = {'cardiomyocyte': '01_virtual_cardiomyocyte', 'hepatocyte': '02_virtual_hepatocyte',
        'tumor_immune': '03_virtual_tumor_immune', 'gut_epithelium': '04_virtual_gut_epithelium',
        'alveolus': '05_virtual_alveolus', 'beta_cell': '06_virtual_beta_cell',
        'oocyte': '07_virtual_oocyte', 'neural_stem_cell': '08_virtual_neural_stem_cell'}

data = json.load(open(os.path.join(ROOT, "docs", "data.json")))
by = {o["slug"]: o for o in data["organs"]}
rounds = json.load(open(os.path.join(PAPER, "data", "development_rounds.json")))


def save(fig, name):
    fig.savefig(os.path.join(FIG, name + ".pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(FIG, name + ".png"), bbox_inches="tight", dpi=170)
    plt.close(fig)


# --------------------------------------------------------------------------- Fig 1
def fig_phenotypes():
    fig, axes = plt.subplots(2, 4, figsize=(11.4, 5.0))
    ax = axes.ravel()
    tr = by['cardiomyocyte']['extras']['traces']
    cols = ['#111827', '#1f6feb', '#d97706', '#d64545']
    for (k, v), c in zip(tr.items(), cols):
        ax[0].plot(v['t'], v['V'], color=c, lw=1.0 if k != 'WT' else 1.3, label=k)
    ax[0].set(xlabel='Time (ms)', ylabel='Membrane potential (mV)', title='Cardiomyocyte: ORd action potentials')
    ax[0].legend(frameon=False, loc='center right', fontsize=5.6, bbox_to_anchor=(1.02, 0.36))

    hc = by['hepatocyte']['curves']
    for (k, v), c in zip(hc.items(), ['#111827', '#1f6feb', '#d97706', '#d64545', '#6d4bd1']):
        ax[1].plot(v['t_h'], v['tg'], color=c, lw=1.2, label=k)
    ax[1].set(xlabel='Time (h)', ylabel='Hepatocyte TG (rel. units)', title='Hepatocyte: diurnal lipid balance')
    ax[1].legend(frameon=False, fontsize=5.3, loc='upper left', ncol=2, columnspacing=0.6, handlelength=1.2)
    ax[1].set_ylim(-5, 470)

    tc = by['tumor_immune']['curves']
    tn = [5, 10, 20, 40, 60, 80, 120, 160]
    ax[2].plot(tn, tc['no blockade'], 'o-', color='#d64545', ms=3.5, label='no blockade')
    ax[2].plot(tn, tc['anti-PD-1'], 'o-', color='#0f9d8a', ms=3.5, label='anti-PD-1')
    ax[2].set(xlabel='T cells per well', ylabel='Immune escape index', title='Tumour–immune: checkpoint brake')
    ax[2].legend(frameon=False, loc='upper right')

    gc = by['gut_epithelium']['curves']
    for (k, v), c in zip(gc.items(), ['#111827', '#1f6feb', '#d97706', '#d64545', '#6d4bd1']):
        ax[3].plot(v['t'], v['teer_pct'], color=c, lw=1.2, label=k.split(' (')[0])
    ax[3].set(xlabel='Time (h)', ylabel='TEER (% of baseline)', title='Gut epithelium: barrier washout')
    ax[3].legend(frameon=False, fontsize=5.8, loc='center right')

    ac = by['alveolus']['curves']['bistability']
    for (k, v), c in zip(ac.items(), ['#1f6feb', '#0f9d8a', '#d97706', '#c2417a', '#d64545']):
        ax[4].plot(v['t'], v['C'], color=c, lw=1.2, label=k)
    ax[4].set(xlabel='Time (days)', ylabel='Collagen / ECM burden', title='Alveolar niche: bistable fibrosis')
    ax[4].legend(frameon=False, fontsize=5.8, loc='center right')

    bc = by['beta_cell']['curves']
    glu = [4, 6, 8, 10, 12, 15, 20]
    for (k, v), c in zip(bc.items(), ['#111827', '#d64545', '#d97706', '#1f6feb']):
        ax[5].plot(glu, v, 'o-', color=c, ms=3.2, lw=1.2, label=k)
    ax[5].set(xlabel='Glucose step (mM)', ylabel='Insulin secretion rate', title='β-cell: glucose dose–response')
    ax[5].legend(frameon=False, fontsize=5.6, loc='upper left')
    ax[5].set_ylim(-0.3, 17.5)

    oc = by['oocyte']['curves']
    for (k, v), c in zip(oc['backgrounds'].items(), ['#111827', '#1f6feb', '#d97706', '#c2417a', '#d64545']):
        ax[6].plot(oc['ros_grid'], v, 'o-', color=c, ms=3.0, lw=1.2, label=k.split(' (')[0])
    ax[6].set(xlabel='Oxidative stress (ROS)', ylabel='Aneuploidy probability', title='Oocyte: ROS → mis-segregation')
    ax[6].legend(frameon=False, fontsize=5.6, loc='upper left')

    nc = by['neural_stem_cell']['curves']['trajectories']['Baseline']
    for k, c, ls in [('P', '#64748b', '--'), ('N', '#1f6feb', '-'), ('A', '#d97706', '-'), ('O', '#6d4bd1', '-.')]:
        ax[7].plot(nc['t_h'], nc[k], color=c, ls=ls, lw=1.3,
                   label={'P': 'progenitor', 'N': 'neuronal', 'A': 'astrocytic', 'O': 'oligodendroglial'}[k])
    ax[7].set(xlabel='Differentiation time (h)', ylabel='Module activity', title='Neural stem cell: GRN fate choice')
    ax[7].legend(frameon=False, fontsize=5.8, loc='center right', bbox_to_anchor=(1.0, 0.33))
    for a, L in zip(ax, 'abcdefgh'):
        a.text(-0.16, 1.06, L, transform=a.transAxes, fontsize=9.5, fontweight='bold')
        a.title.set_fontsize(7.8)
    fig.tight_layout(w_pad=1.5, h_pad=1.6)
    save(fig, 'fig1_phenotypes')


# --------------------------------------------------------------------------- Fig 2
def fp_labels(slug_dir):
    src = open(os.path.join(ROOT, slug_dir, 'run_rsi.py'), encoding='utf-8').read()
    i = src.find('first-principles candidates')
    nxt = src.find('\n    def ', i)
    span = src[i:nxt]
    labels = []
    for m in re.finditer(r'inter_names\s*\+=\s*\[', span):
        k = span.find('[', m.start()); depth = 0; end = k
        for pos in range(k, len(span)):
            if span[pos] == '[': depth += 1
            elif span[pos] == ']':
                depth -= 1
                if depth == 0:
                    end = pos; break
        labels += re.findall(r'"((?:[^"\\]|\\.)*)"', span[k:end])
    return labels


def library_split():
    out = {}
    for s in ORG:
        o = by[s]
        fp = set(fp_labels(DIRS[s]))
        act = [w['name'] for w in o['inter_weights']]
        out[s] = {'n_total': o['n_inter_candidates'], 'n_fp': len(fp),
                  'n_other': o['n_inter_candidates'] - len(fp),
                  'n_active': len(act), 'n_active_fp': sum(1 for a in act if a in fp),
                  'fp_names': sorted(fp)}
    json.dump(out, open(os.path.join(PAPER, 'data', 'library_split.json'), 'w'), indent=1)
    return out


def fig_first_principles():
    split = library_split()
    fig = plt.figure(figsize=(11.4, 4.0))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.15, 1.35, 0.85], wspace=0.40)
    ax = fig.add_subplot(gs[0, 0])
    blob = np.load(os.path.join(ROOT, '01_virtual_cardiomyocyte', 'data', 'mutation_library.npy'), allow_pickle=True).item()
    tasks, results = blob['tasks'], blob['results']
    X = np.array([list(t[1]) + [np.log(1000.0 / t[2]), float(t[3] == 0), float(t[3] == 2)] for t in tasks])
    haz = np.log1p(np.array([r['hazard'] for r in results]))
    gkr = X[:, 4]; mcell = X[:, 17] > 0.5; endo = X[:, 16] > 0.5
    ax.scatter(gkr[endo], haz[endo], s=5, color='#1f6feb', alpha=0.45, lw=0, label='endocardial')
    ax.scatter(gkr[mcell], haz[mcell], s=5, color='#d64545', alpha=0.5, lw=0, label='M-cell')
    for xv, lab in ((-1.5, '−1.5'), (-2.5, '−2.5')):
        ax.axvline(xv, color='#6b7280', ls='--', lw=0.8)
        ax.text(xv + 0.08, 0.12, 'gkr = ' + lab, fontsize=6.2, color='#374151', ha='left', rotation=90, va='bottom')
    ax.set(xlabel='log₂ I_Kr multiplier (hERG loss →)', ylabel='log(1 + hazard)',
          title='M-cell hERG-loss threshold')
    ax.legend(frameon=False, loc='upper right', fontsize=6.6, bbox_to_anchor=(1.0, 0.90))
    ax.set_xlim(-4.6, 2.6); ax.set_ylim(-0.05, 3.5)
    ax.text(-0.16, 1.08, 'a', transform=ax.transAxes, fontsize=9.5, fontweight='bold')

    ax = fig.add_subplot(gs[0, 1])
    y = np.arange(len(ORG))[::-1]
    other = [split[s]['n_other'] for s in ORG]; fpn = [split[s]['n_fp'] for s in ORG]
    ax.barh(y, other, color='#cbd5e1', height=0.62, label='original candidates (products, hinges, powers)')
    ax.barh(y, fpn, left=other, color='#1f6feb', height=0.62, label='first-principles candidates')
    for yi, s in zip(y, ORG):
        ax.text(split[s]['n_total'] + 4, yi, f"{split[s]['n_active']} kept", va='center', fontsize=6.6, color='#111827')
    ax.set_yticks(y); ax.set_yticklabels([SHORT[s] for s in ORG])
    ax.set(xlabel='candidate interaction genes', title='Hypothesis spaces')
    ax.legend(frameon=False, fontsize=6.3, loc='upper center', bbox_to_anchor=(0.45, -0.16), ncol=1)
    ax.set_xlim(0, 290)
    ax.text(-0.30, 1.08, 'b', transform=ax.transAxes, fontsize=9.5, fontweight='bold')

    ax = fig.add_subplot(gs[0, 2])
    fa = [split[s]['n_active_fp'] for s in ORG]; oa = [split[s]['n_active'] - split[s]['n_active_fp'] for s in ORG]
    ax.barh(y, fa, color='#1f6feb', height=0.62, label='first-principles')
    ax.barh(y, oa, left=fa, color='#94a3b8', height=0.62, label='original candidates')
    for yi, s in zip(y, ORG):
        ax.text(split[s]['n_active'] + 0.15, yi, f"{split[s]['n_active']}", va='center', fontsize=6.6)
    ax.set_yticks(y); ax.set_yticklabels([])
    ax.set(xlabel='genes kept by the gate', title='Kept genes by origin')
    ax.legend(frameon=False, fontsize=6.3, loc='upper center', bbox_to_anchor=(0.45, -0.16), ncol=1)
    ax.set_xlim(0, 10)
    ax.text(-0.16, 1.08, 'c', transform=ax.transAxes, fontsize=9.5, fontweight='bold')
    save(fig, 'fig2_first_principles')
    return split


# --------------------------------------------------------------------------- Fig 3
def fig_trajectories():
    fig, axes = plt.subplots(2, 4, figsize=(11.4, 4.8))
    ax = axes.ravel()
    for k, s in enumerate(ORG):
        o = by[s]; h = o['history']; c = COL[k]
        g = [x['gen'] for x in h]; cv = [x['best_dev_score'] for x in h]
        ax[k].axhline(o['history_base_dev'], color='#6b7280', ls='--', lw=0.9)
        ax[k].plot(g, cv, color=c, lw=1.6)
        ms = [m for m in o['milestones'] if m['gen'] > 0]
        for m in ms:
            ax[k].scatter([m['gen']], [m['dev_score']], marker='*', s=62, color='#f59e0b', edgecolor='#7c2d12', lw=0.5, zorder=5)
        hm = o['headline_metrics']
        ax[k].axhline(hm['evolved_r2'], color=c, ls=':', lw=1.0)
        ax[k].axhline(hm['baseline_r2'], color='#9ca3af', ls=':', lw=0.9)
        lo = min(o['history_base_dev'], hm['baseline_r2'], min(cv)) - 0.015
        hi = max(max(cv), hm['evolved_r2']) + 0.042
        ax[k].set_ylim(lo, hi); ax[k].set_xlim(-2, 122)
        ax[k].set_title(SHORT[s], fontsize=8.2, color=c, fontweight='bold')
        ax[k].set_xlabel('RSI generation')
        if k % 4 == 0:
            ax[k].set_ylabel('R²')
        txt = f"CV {o['history_base_dev']:.3f} → {cv[-1]:.3f}\nheld-out {hm['baseline_r2']:.3f} → {hm['evolved_r2']:.3f}"
        ax[k].text(0.98, 0.06, txt, transform=ax[k].transAxes, ha='right', va='bottom', fontsize=6.1,
                   color='#111827', bbox=dict(boxstyle='round,pad=0.18', fc='white', ec='none', alpha=0.85))
        if k == 0:
            m = ms[0]
            ax[k].annotate("gen 1: " + m['origin'].split(':')[-1] + "\n(two genes entered at once)", xy=(m['gen'], m['dev_score']),
                           xytext=(34, 0.835), fontsize=5.8, color='#374151',
                           arrowprops=dict(arrowstyle='->', lw=0.6, color='#6b7280'),
                           textcoords='data', va='center')
        ax[k].text(-0.16, 1.07, 'abcdefgh'[k], transform=ax[k].transAxes, fontsize=9.5, fontweight='bold')
    fig.tight_layout(w_pad=1.2, h_pad=1.6)
    save(fig, 'fig3_rsi_trajectories')


# --------------------------------------------------------------------------- Fig 4
def fig_process():
    fig = plt.figure(figsize=(11.4, 3.9))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.0, 1.25, 0.95], wspace=0.44)
    ops_order = ['verifier_sweep', 'residual_scan', 'refit+swap_gene', 'refit+add_gene', 'prune']
    ops_lab = {'verifier_sweep': 'verifier sweep', 'residual_scan': 'residual scan', 'refit+swap_gene': 'gene swap',
               'refit+add_gene': 'add gene', 'prune': 'prune'}
    ops_col = {'verifier_sweep': '#1f6feb', 'residual_scan': '#0f9d8a', 'refit+swap_gene': '#d97706',
               'refit+add_gene': '#c2417a', 'prune': '#6b7280'}
    ax = fig.add_subplot(gs[0, 0])
    y = np.arange(len(ORG))[::-1]
    seen = set()
    for s in ORG:
        o = by[s]
        counts = {k: 0 for k in ops_order}
        for h in o['history']:
            if h['accepted'] > 0:
                key = h['origin'].split(':', 1)[1].split(':')[0]
                if key in counts:
                    counts[key] += h['accepted']
        left = 0
        for k in ops_order:
            if counts[k]:
                ax.barh(y[ORG.index(s)], counts[k], left=left, color=ops_col[k], height=0.62,
                        label=ops_lab[k] if k not in seen else None)
                seen.add(k)
                left += counts[k]
    ax.set_yticks(y); ax.set_yticklabels([SHORT[s] for s in ORG])
    ax.set(xlabel='accepted genes', title='Which operators add genes')
    ax.legend(frameon=False, fontsize=6.0, loc='upper center', bbox_to_anchor=(0.45, -0.20), ncol=3, columnspacing=0.8)
    ax.set_xlim(0, 11.2)
    ax.text(-0.34, 1.06, 'a', transform=ax.transAxes, fontsize=9.5, fontweight='bold')

    ax = fig.add_subplot(gs[0, 1])
    for k, s in enumerate(ORG):
        o = by[s]; yy = len(ORG) - 1 - k
        for h in o['history']:
            if h['accepted'] > 0:
                key = h['origin'].split(':', 1)[1].split(':')[0]
                ax.scatter([h['gen']], [yy], s=22 + 8 * h['accepted'], color=ops_col.get(key, '#111827'),
                           edgecolor='white', lw=0.4, zorder=3)
        for m in o['milestones']:
            if m['gen'] > 0:
                ax.scatter([m['gen']], [yy + 0.33], marker='*', s=34, color='#f59e0b', edgecolor='#7c2d12', lw=0.4, zorder=4)
    ax.set_yticks(range(len(ORG))[::-1]); ax.set_yticklabels([SHORT[s] for s in ORG])
    ax.set_xlabel('RSI generation'); ax.set_xlim(-1, 122)
    ax.set_title('When structure changes (★ = milestone)')
    ax.set_ylim(-0.7, len(ORG) - 0.1)
    ax.text(-0.30, 1.06, 'b', transform=ax.transAxes, fontsize=9.5, fontweight='bold')

    ax = fig.add_subplot(gs[0, 2])
    for k, s in enumerate(ORG):
        o = by[s]
        cvf = o['history'][-1]['best_dev_score']; te = o['headline_metrics']['evolved_r2']; pr = o['headline_metrics']['baseline_r2']
        ax.plot([0, 1], [o['history_base_dev'], cvf], '--', color=COL[k], lw=0.9, alpha=0.8)
        ax.scatter([0], [pr], s=26, facecolor='white', edgecolor=COL[k], lw=1.2, zorder=4)
        ax.scatter([1], [cvf], s=26, facecolor=COL[k], edgecolor='white', lw=0.5, zorder=5)
        ax.plot([1, 2], [cvf, te], '--', color=COL[k], lw=0.9, alpha=0.8)
        ax.scatter([2], [te], s=30, marker='D', color=COL[k], edgecolor='white', lw=0.5, zorder=5)
        ax.text(2.14, te, SHORT[s], fontsize=5.8, va='center', color='#111827')
    ax.set_xticks([0, 1, 2]); ax.set_xticklabels(['prior\n(test)', 'evolved\n(CV)', 'evolved\n(test)'], fontsize=6.8)
    ax.set_xlim(-0.25, 3.95)
    ax.set_ylim(0.53, 0.975)
    ax.set_ylabel('R²'); ax.set_title('Cross-validated selection → held-out test')
    ax.text(-0.20, 1.06, 'c', transform=ax.transAxes, fontsize=9.5, fontweight='bold')
    save(fig, 'fig4_rsi_process')


# --------------------------------------------------------------------------- Fig 5
SHORTNAME = {
    'M-cell x hERG loss hinge[gkr < -1.5 log2]': 'M-cell × hERG-loss hinge\n[gkr < −1.5 log₂]',
    'M-cell x square[gkr]': 'M-cell × square[gkr]',
    'gkr x M-cell': 'gkr × M-cell',
    'M-cell x I_Kr share': 'M-cell × I_Kr share',
    'n_meals x meal_size': 'meals × meal size',
    'n_meals x cpt1_max': 'meals × CPT1 capacity',
    'meal_window x vldl_max': 'eating window × VLDL export',
    'HFHS triple load (meals x load x FFA)': 'HFHS triple load\n(meals × load × FFA)',
    'hyperinsulinaemic SREBP-1c drive (insulin x sens x SREBP)': 'hyperinsulinaemic\nSREBP-1c drive',
    'square[ffa_base]': 'square[basal FFA]',
    'square[meal_size]': 'square[meal size]',
    't_cell_n x pdl1_base': 'T cells × baseline PD-L1',
    't_cell_n x frac_agdown': 'T cells × antigen-down fraction',
    'avidity x exhaustion_rate': 'avidity × exhaustion rate',
    'pd1_block x pdl1_base': 'PD-1 blockade × PD-L1',
    'pd1_block x frac_agdown': 'PD-1 blockade × antigen-down',
    'pdl1_base x frac_agdown': 'PD-L1 × antigen-down fraction',
    'brake : recognition ratio': 'brake : recognition ratio',
    'peak killing hinge: T x avidity x ag x mhc': 'peak-killing hinge\n(T × avidity × ag × MHC)',
    'log_conc x cytotoxicity': 'log(conc.) × cytotoxicity',
    'log_conc^2': 'log(conc.)²',
    'conc x ros x mlck': 'conc. × ROS × MLCK',
    'ROS load x cytotoxic load': 'ROS load × cytotoxic load',
    'ROS load x square[E]': 'ROS load × square[E]',
    'log(duration)': 'log(injury duration)',
    'ECM turnover ratio (deposit / degrad)': 'ECM turnover ratio\n(deposit / degradation)',
    'loop gain / damping ratio': 'loop gain / damping ratio',
    'gk_atp_max x atp_max': 'gK_ATP × ATP max',
    'gk_atp_max x atp_katp_ki': 'gK_ATP × K_ATP ATP sensitivity',
    'gk_atp_max x g_step': 'gK_ATP × glucose step',
    'g_kca_max x ca_pump': 'gK_Ca × Ca pump',
    'K_ATP open fraction at stim glucose': 'K_ATP open fraction\nat stimulatory glucose',
    'ros x nuc': 'ROS × nucleation',
    'ros x cohesin': 'ROS × cohesin',
    'MT destabilisation by ROS (catastrophe load)': 'MT destabilisation by ROS\n(catastrophe load)',
    'error-correction collapse under ROS (aurora x k_corr x (1 - 0.18·ros))': 'error-correction collapse\nunder ROS',
    'syntelic error rate x ROS': 'syntelic error rate × ROS',
    'biorientation rate x nuc (attachment flux)': 'biorientation rate × nucleation\n(attachment flux)',
    'shh x tf_astro': 'Shh × astrocytic TF',
    'bmp4 x tf_neuro': 'BMP4 × neurogenic TF',
    'tf_neuro x tf_astro': 'neurogenic × astrocytic TF',
    'tf_astro x tf_oligo': 'astrocytic × oligodendroglial TF',
    'astrocytic TF x Notch (Hes1-dependent astrogliogenesis)': 'astrocytic TF × Notch\n(Hes1-dependent)',
}


def fig_kept():
    fig, axes = plt.subplots(2, 4, figsize=(11.6, 5.4))
    ax = axes.ravel()
    for k, s in enumerate(ORG):
        o = by[s]
        ws = sorted(o['inter_weights'], key=lambda w: abs(w['weight']))
        names = [SHORTNAME.get(w['name'], w['name']) for w in ws]; wts = [w['weight'] for w in ws]
        cols = ['#0f9d8a' if w >= 0 else '#d97706' for w in wts]
        ax[k].barh(range(len(ws)), wts, color=cols, height=0.6)
        ax[k].axvline(0, color='#374151', lw=0.7)
        ax[k].set_yticks(range(len(ws)))
        ax[k].set_yticklabels(names, fontsize=5.9)
        ax[k].tick_params(axis='y', length=0)
        ax[k].set_title(SHORT[s], fontsize=8.2, color=COL[k], fontweight='bold')
        ax[k].set_xlabel('standardised interaction weight', fontsize=7.4)
        mx = max(abs(np.array(wts)))
        ax[k].set_xticks([-mx, 0, mx]); ax[k].set_xticklabels([f'{-mx:.1f}', '0', f'{mx:.1f}'], fontsize=6.6)
        ax[k].set_xlim(-mx * 1.42, mx * 1.42)
        ax[k].set_ylim(-0.6, len(ws) - 0.4)
        ax[k].text(-0.52, 1.08, 'abcdefgh'[k], transform=ax[k].transAxes, fontsize=9.5, fontweight='bold')
    fig.tight_layout(h_pad=2.0, w_pad=3.0)
    save(fig, 'fig5_kept_genes')


if __name__ == '__main__':
    fig_phenotypes()
    split = fig_first_principles()
    fig_trajectories()
    fig_process()
    fig_kept()
    print('figures written to', FIG)
