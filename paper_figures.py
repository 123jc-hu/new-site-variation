"""Figures of the manuscript, read from outputs/ summary tables; writes vector PDFs to paper/figures/.

Style and colour jobs (Arial, validated palette): gold/green = patients/controls; blue = site-level evaluation
and the alternatives it recommends; red = standard practice; grey = reference; small translucent dots = sites, large
white-edged markers = means.
"""
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'paper' / 'figures'
BLUE, BLUE_LIGHT, INK, INK2, GRID, BAND = '#2a78d6', '#77a9e8', '#0b0b0b', '#52514e', '#e4e3df', '#f3f2ef'
CASE, CTRL, RED, BLUE_DARK, GREY = '#eda100', '#1baf7a', '#e34948', '#174a8c', '#a3a29d'  # palette checked for colour-vision deficiency (2026-11-23)
COHORTS = [('ABIDE-I', 'ABIDE-I'), ('MDD', 'SRPBS MDD'), ('SZ', 'SRPBS SZ')]
COHORTS4 = COHORTS + [('ABIDE-II', 'ABIDE-II')]

plt.rcParams.update({
    'font.family': 'Arial', 'font.size': 8, 'axes.labelsize': 8, 'axes.titlesize': 8.5,
    'xtick.labelsize': 7, 'ytick.labelsize': 7, 'legend.fontsize': 7, 'axes.linewidth': 0.6,
    'xtick.major.width': 0.6, 'ytick.major.width': 0, 'xtick.major.size': 2.5, 'ytick.major.size': 0,
    'axes.edgecolor': INK2, 'xtick.color': INK2, 'ytick.color': INK, 'axes.labelcolor': INK,
    'axes.spines.top': False, 'axes.spines.right': False, 'axes.spines.left': False, 'pdf.fonttype': 42,
    'savefig.dpi': 600, 'mathtext.fontset': 'custom', 'mathtext.rm': 'Arial', 'mathtext.it': 'Arial:italic',
})


def fig_pi():
    """Forest plot: pre-deployment 80% / 95% prediction intervals and the observed within-site AUC of each held-out site (intervals drawn up to AUC = 1)."""
    r = pd.concat([pd.read_csv(ROOT / 'outputs/E3/summary_prediction_interval.csv'),
                   pd.read_csv(ROOT / 'outputs/T42/summary_prediction_interval.csv').assign(cohort='ABIDE-II')])
    columns = [[('ABIDE-I', 'a  ABIDE-I'), ('MDD', 'b  SRPBS MDD')], [('SZ', 'c  SRPBS SZ'), ('ABIDE-II', 'd  ABIDE-II')]]
    fig = plt.figure(figsize=(7.2, 5.0))
    for col, (sub, cohorts) in enumerate(zip(fig.subfigures(1, 2, wspace=0.0), columns)):
        ratios = [int((r.cohort == c).sum()) + 1.6 for c, _ in cohorts]
        ratios += [26.2 - sum(ratios)] if col else []  # equal row pitch in both columns; the spare rows hold the legend
        axes = sub.subplots(len(ratios), 1, gridspec_kw=dict(height_ratios=ratios, hspace=0.3))
        for ax, (c, title) in zip(axes, cohorts):
            g = r[r.cohort == c].sort_values('mu', ascending=False).reset_index(drop=True)
            y = np.arange(len(g))[::-1]
            ax.grid(axis='x', color=GRID, lw=0.5, zorder=0)
            ax.hlines(y, g.mu - g.PI95_width / 2, np.minimum(g.mu + g.PI95_width / 2, 1), color=BLUE_LIGHT, lw=1.2, zorder=1)
            ax.hlines(y, g.mu - g.PI80_width / 2, np.minimum(g.mu + g.PI80_width / 2, 1), color=BLUE, lw=3.2, zorder=2)
            ax.scatter(g.mu, y, marker='|', s=22, color='white', lw=1.0, zorder=3)
            inside = g.PI80_cover.astype(bool).to_numpy()
            ax.scatter(g.actual[inside], y[inside], s=14, color=INK, ec='white', lw=0.6, zorder=4)
            ax.scatter(g.actual[~inside], y[~inside], s=16, facecolor='white', ec=INK, lw=1.0, zorder=4)
            ax.set_yticks(y, [f'{s} ({a}/{b})' for s, a, b in zip(g.site, g.n1, g.n0)])
            ax.set_ylim(-0.8, len(g) - 0.2)
            ax.set_xlim(0.3, 1.0)
            ax.set_title(title, loc='left', fontweight='bold', pad=4)
            ax.text(1.0, 1.0, f"80%: {inside.sum()}/{len(g)} covered", transform=ax.transAxes, ha='right', va='bottom', fontsize=7, color=INK2)
        axes[0].set_xticklabels([])
        axes[1].set_xlabel('Within-site AUC at the held-out site')
        sub.subplots_adjust(left=0.36, right=0.97, top=0.96, bottom=0.08)
    axes[2].axis('off')
    handles = [Line2D([], [], color=BLUE, lw=3.2, label='80% prediction interval'),
               Line2D([], [], color=BLUE_LIGHT, lw=1.2, label='95% prediction interval'),
               Line2D([], [], ls='', marker='o', ms=4, color=INK, mec='white', label='observed, inside 80%'),
               Line2D([], [], ls='', marker='o', ms=4, mfc='white', mec=INK, label='observed, outside 80%')]
    axes[2].legend(handles=handles, loc='lower left', ncol=1, frameon=False, handlelength=1.6, bbox_to_anchor=(-0.2, -0.1))
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / 'figS_prediction_interval.pdf')
    fig.savefig(OUT / 'figS_prediction_interval.png', dpi=200)


def panel_title(ax, letter, text):
    ax.set_title(f'{letter}  {text}', loc='left', fontweight='bold', pad=4)


def mean_marker(ax, x, y, color, ms=6, marker='o'):
    ax.plot(x, y, marker=marker, ms=ms, color=color, mec='white', mew=0.9, ls='', zorder=5)


def tidy(ax, grid='y'):
    ax.spines['left'].set_visible(True)
    ax.tick_params(axis='y', length=2.5, width=0.6)
    if grid:
        ax.grid(axis=grid, color=GRID, lw=0.5, zorder=0)


def fig_data():
    """Patients and controls per site in the four cohorts, and runs per traveling-subject cell."""
    import json
    counts = json.load(open(ROOT / 'outputs/T26/config.json'))['case_control_counts']
    ab2 = pd.read_csv(ROOT / 'outputs/T42/summary_prediction_interval.csv')
    counts['ABIDE-II'] = {r.site: dict(case=int(r.n1), control=int(r.n0)) for r in ab2.itertuples()}
    assert sum(v['case'] for v in counts['ABIDE-II'].values()) == 226 and sum(v['control'] for v in counts['ABIDE-II'].values()) == 320
    fig = plt.figure(figsize=(7.2, 3.6))
    gs = fig.add_gridspec(1, 5, width_ratios=[1.05, 0.72, 0.72, 0.9, 1.1], wspace=0.55)
    for k, (c, name) in enumerate(COHORTS4):
        ax = fig.add_subplot(gs[0, k])
        sites = sorted(counts[c], key=lambda s: counts[c][s]['case'] + counts[c][s]['control'])
        y = np.arange(len(sites))
        n1 = np.array([counts[c][s]['case'] for s in sites]); n0 = np.array([counts[c][s]['control'] for s in sites])
        ax.barh(y, n1, height=0.72, color=CASE, zorder=2)
        ax.barh(y, n0, left=n1 + 2, height=0.72, color=CTRL, zorder=2)
        ax.set_yticks(y, sites, fontsize=7)
        ax.set_xlabel('Participants')
        tidy(ax, 'x')
        panel_title(ax, 'abcd'[k], name)
    ax = fig.add_subplot(gs[0, 4])
    u = pd.read_csv(ROOT / 'outputs/T25/summary_A.csv')
    u = u[u.section == 'units'].set_index('site').sort_index()[['n_subjects', 'n_sequences']].astype(int).set_axis(['subjects', 'runs'], axis=1).iloc[::-1]
    y = np.arange(len(u))
    ax.barh(y, u.runs, height=0.72, color=BLUE, zorder=2)
    for i, (k, r) in enumerate(zip(u.subjects, u.runs)):
        ax.text(r + 0.6, i, f'{k}', va='center', fontsize=7, color=INK2)
    ax.set_yticks(y, u.index, fontsize=7)
    ax.set_xlim(0, 33); ax.set_xlabel('Runs (number: subjects)')
    tidy(ax, 'x')
    panel_title(ax, 'e', 'Traveling subjects')
    fig.legend(handles=[Line2D([], [], color=CASE, lw=5, label='patients'), Line2D([], [], color=CTRL, lw=5, label='controls')],
               loc='lower left', ncol=2, frameon=False, bbox_to_anchor=(0.06, -0.01))
    fig.subplots_adjust(left=0.105, right=0.975, top=0.91, bottom=0.2)
    save(fig, 'figS_data')


def fig_hetero():
    """Power of the two heterogeneity tests at the real site sizes (semi-synthetic, pooled-residual base)."""
    cal = pd.read_csv(ROOT / 'outputs/T26b/summary_calibration.csv')
    real = pd.read_csv(ROOT / 'outputs/T26b/summary_real.csv').set_index('cohort')
    cal = cal[cal.base == 'P']
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.4), sharey=True)
    for k, (ax, (c, name)) in enumerate(zip(axes, COHORTS)):
        g = cal[cal.cohort == c]
        for test, col, lab in (('replacement', RED, 'resampling with replacement'), ('signflip', BLUE, 'sign flipping')):
            h = g[g.test == test].sort_values('rho')
            ax.fill_between(h.rho, h.lower, h.upper, color=col, alpha=0.15, lw=0, zorder=1)
            ax.plot(h.rho, h.rejection_rate, color=col, lw=2, marker='o', ms=3.5, mec='white', mew=0.6, label=lab, zorder=3)
        ax.axhline(0.8, color=INK2, lw=0.6, ls=(0, (3, 2)), zorder=1)
        ax.axhline(0.05, color=INK2, lw=0.6, ls=(0, (1, 2)), zorder=1)
        r = real.loc[c, 'rho_q']
        ax.axvline(r, color=INK, lw=0.8, zorder=2)
        tx = r + 0.006 if c != 'ABIDE-I' else 0.13
        ax.annotate(f'observed\n$\\hat\\rho$ = {r:.3f}', xy=(r, 0.24), xytext=(tx, 0.30), fontsize=7, va='top', color=INK,
                    arrowprops=dict(arrowstyle='-', lw=0.5, color=INK) if c == 'ABIDE-I' else None)
        ax.set_xlim(-0.01, 0.31); ax.set_ylim(0, 1.03)
        tidy(ax)
        panel_title(ax, 'abc'[k], name)
    axes[0].set_ylabel('Rejection rate')
    axes[0].text(0.3, 0.82, '0.8', fontsize=7, color=INK2, ha='right', va='bottom')
    axes[0].text(0.3, 0.07, '0.05', fontsize=7, color=INK2, ha='right', va='bottom')
    axes[0].legend(loc='center right', frameon=False, fontsize=7, handlelength=1.6)
    fig.supxlabel(r'True site deviation $\rho$ (energy relative to the sampling noise of the contrasts)', fontsize=8, y=0.02)
    fig.subplots_adjust(left=0.07, right=0.99, top=0.88, bottom=0.2, wspace=0.12)
    save(fig, 'figS_heterogeneity')


def fig_ts():
    """Traveling-subject scanner bias: variance shares, shared subspace, and effect of projection on held-out AUC."""
    a = pd.read_csv(ROOT / 'outputs/T25/summary_A.csv')
    auc = pd.read_csv(ROOT / 'outputs/T25/summary_auc.csv')
    fig = plt.figure(figsize=(7.2, 2.5))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.0, 1.15, 1.25], wspace=0.45)
    ax = fig.add_subplot(gs[0, 0])
    a0 = a[a.section == 'A0']
    for i, scope in enumerate(('site', 'day')):
        left = 0
        for comp, col in (('subject', BLUE_DARK), ('site', RED), ('day', RED), ('residual', GREY)):
            row = a0[(a0.scope == scope) & (a0.component == comp)]
            if len(row):
                f = float(row.fraction.iloc[0])
                ax.barh(i, f, left=left, color=col, height=0.6, edgecolor='white', lw=1)
                if f > 0.15:
                    ax.text(left + f / 2, i, f'{f:.2f}', ha='center', va='center', fontsize=7, color='white')
                if comp in ('site', 'day'):  # too narrow for a number inside the bar
                    ax.text(left + f / 2, i + 0.36, f'{comp} {f:.2f}', ha='center', va='top', fontsize=7, color=RED)
                left += f
    ax.set_yticks([0, 1], ['12 sites', 'one site,\n5 days'])
    ax.set_xlim(0, 1); ax.set_xlabel('Share of sum of squares')
    ax.set_ylim(1.7, -0.65)
    for x, lab in ((0.18, 'participant'), (0.74, 'residual')):
        ax.text(x, -0.36, lab, ha='center', va='bottom', fontsize=7, color=INK2)
    panel_title(ax, 'a', 'Variance shares')
    ax = fig.add_subplot(gs[0, 1])
    a2 = a[a.section == 'A2']
    for site, g in a2.groupby('site'):
        ax.plot(g.r, g.fstar, color=BLUE_LIGHT, lw=0.8, zorder=1)
    m = a2.groupby('r').fstar.median()
    ax.plot(m.index, m.values, color=BLUE, lw=2, marker='o', ms=3.5, mec='white', mew=0.6, zorder=3, label='median over 12 left-out sites')
    ax.axhline(0.2, color=INK2, lw=0.6, ls=(0, (3, 2)))
    ax.text(10, 0.19, 'criterion 0.2', ha='right', va='top', fontsize=7, color=INK2)
    ax.set_xlabel('Rank $q$ of the scanner subspace'); ax.set_ylabel('Captured share of\nleft-out bias (corrected)')
    ax.set_ylim(0, 0.9); tidy(ax)
    ax.legend(loc='upper left', frameon=False, fontsize=7, borderaxespad=0.1)
    panel_title(ax, 'b', 'Shared subspace')
    ax = fig.add_subplot(gs[0, 2])
    auc = auc[~auc.site.isin(['pooled', 'mean_within_site'])]
    w = auc[auc.method.isin(['B', 'TS-P'])].pivot_table(index=['cohort', 'site'], columns='method', values='auc').reset_index()
    w['d'] = w['TS-P'] - w['B']
    ax.axhspan(-0.01, 0.01, color=BAND, zorder=0)
    ax.axhline(0, color=INK2, lw=0.6)
    for k, (c, col) in enumerate((('MDD', BLUE), ('SZ', BLUE_DARK))):
        g = w[w.cohort == c].reset_index(drop=True)
        x = k + np.linspace(-0.25, 0.25, len(g))
        ax.scatter(x, g.d, s=14, color=col, alpha=0.45, lw=0, zorder=3)
        mean_marker(ax, k, g.d.mean(), col, ms=7)
        ax.text(k + 0.34, g.d.mean(), f'{g.d.mean():+.3f}'.replace('-', '\u2212'), fontsize=7, va='center')
    ax.text(2.06, -0.0095, 'predicted\n\u00b10.01', fontsize=7, color=INK2, ha='right', va='bottom', linespacing=1.1)
    ax.set_xticks([0, 1], ['SRPBS MDD', 'SRPBS SZ']); ax.set_xlim(-0.5, 2.1)
    ax.set_ylabel('Change in within-site AUC'); tidy(ax)
    panel_title(ax, 'c', 'Removing scanner bias')
    fig.subplots_adjust(left=0.09, right=0.99, top=0.88, bottom=0.2)
    save(fig, 'fig4_traveling')


def fig_methods():
    """Per-site AUC differences of seven method comparisons and the power of three tests."""
    t = pd.concat([pd.read_csv(ROOT / 'outputs/T26/summary_tau_diff.csv'),
                   pd.read_csv(ROOT / 'outputs/T42/summary_tau_diff.csv').assign(cohort='ABIDE-II')])
    pm = pd.read_csv(ROOT / 'outputs/minimum_sites/summary_power.csv')
    names = {('R3+M0', 'R1+M0'): 'Correlation', ('R2+M0', 'R3+M0'): 'Shrinkage corr.', ('R4+M0', 'R3+M0'): 'Per-site reference',
             ('R3+L1', 'R3+M0'): 'Site intercept', ('R3+L3', 'R3+M0'): 'WSPL', ('BNT', 'R3+M0'): 'BNT', ('BrainNetCNN', 'R3+M0'): 'BrainNetCNN'}
    order = list(names.values())
    t['name'] = [names[(m, b)] for m, b in zip(t.method, t.baseline)]
    t['delta'] = np.where(t.method == 'R3+M0', -t.d, t.d)  # every comparison as alternative minus tangent-space baseline
    fig, axes = plt.subplots(2, 4, figsize=(7.2, 5.0), gridspec_kw=dict(height_ratios=[1.25, 1], hspace=0.52, wspace=0.12))
    for k, (c, name) in enumerate(COHORTS4):
        ax = axes[0, k]
        g = t[t.cohort == c]
        mde = float(pm[(pm.cohort == c) & (pm.test == 'random_effects_z')].delta80.iloc[0])
        ax.axvspan(-mde, mde, color=BAND, zorder=0)
        ax.axvline(0, color=INK2, lw=0.6)
        for j, n in enumerate(order[::-1]):
            h = g[g.name == n]
            ax.scatter(h.delta, np.full(len(h), j) + np.random.default_rng(j).uniform(-0.18, 0.18, len(h)), s=6, color=BLUE, alpha=0.35, lw=0, zorder=2)
            mean_marker(ax, h.delta.mean(), j, BLUE_DARK, ms=6)
        ax.set_yticks(range(len(order)), order[::-1] if k == 0 else [])
        ax.set_xlim(-0.3, 0.3)
        ax.set_xticks([-0.2, 0, 0.2])
        if k == 1:
            ax.set_xlabel('Within-site AUC difference at each site (alternative minus tangent space)', x=1.05)
        tidy(ax, 'x'); panel_title(ax, 'abcd'[k], name)
        ax.text(mde + 0.012, -0.95, f'\u00b1{mde:.3f}', fontsize=7, color=INK2, ha='left', va='center')
        ax.set_ylim(-1.3, len(order) - 0.4)
        ax = axes[1, k]
        for test, col, lab in (('random_effects_z', BLUE, 'random-effects $z$'), ('site_t', BLUE_DARK, 'site-level $t$'),
                               ('t22_within', RED, 'test participants only')):
            h = pm[(pm.cohort == c) & (pm.test == test)].sort_values('delta')
            h = h[h.delta <= 0.1]
            ax.plot(h.delta, h.rejection_rate, color=col, lw=1.8, label=lab)
        ax.axhline(0.8, color=INK2, lw=0.6, ls=(0, (3, 2))); ax.axhline(0.05, color=INK2, lw=0.6, ls=(0, (1, 2)))
        ax.set_ylim(0, 1.03)
        if k == 1:
            ax.set_xlabel(r'True mean difference $\delta$ in within-site AUC', x=1.05)
        if k == 0:
            ax.set_ylabel('Rejection rate')
            fig.legend(*ax.get_legend_handles_labels(), loc='center', ncol=3, frameon=False, fontsize=7, handlelength=1.5, bbox_to_anchor=(0.565, 0.462))
        else:
            ax.set_yticklabels([])
        tidy(ax); panel_title(ax, 'efgh'[k], name)
    fig.subplots_adjust(left=0.14, right=0.99, top=0.95, bottom=0.1)
    save(fig, 'fig5_methods')


def fig_pooled():
    """Within-site, pooled and centered pooled AUC under leave-one-site-out evaluation; the same classifier under random splits."""
    t22 = pd.read_csv(ROOT / 'outputs/T22/summary_auc.csv')
    t22 = t22[(t22.representation == 'R3') & (t22.method == 'M0') & t22.variant.isin(['nogsr', 'pcp'])]
    cells = pd.read_csv(ROOT / 'outputs/T42/summary_cells.csv').set_index('cell').loc['R3+M0']
    sites2 = pd.read_csv(ROOT / 'outputs/T42/summary_site_auc.csv').auc.to_numpy()
    scheme = pd.read_csv(ROOT / 'outputs/T47/summary_split_scheme.csv').groupby(['cohort', 'scheme'])[['pooled_auc', 'mean_within_auc']].mean()
    diff = pd.read_csv(ROOT / 'outputs/T47/summary_split_difference.csv').set_index(['cohort', 'scheme', 'quantity'])['diff']
    names = [c for c, _ in COHORTS4]
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.75), gridspec_kw=dict(width_ratios=[1.6, 1.25, 1.05], wspace=0.3))
    ax = axes[0]
    for k, c in enumerate(names):
        if c == 'ABIDE-II':
            sites, pooled, centered = sites2, cells.pooled_auc, cells.pooled_auc_centered
        else:
            g = t22[t22.cohort == c].set_index('site')
            sites = g.auc.drop(['mean_within_site', 'pooled']).to_numpy()
            pooled, centered = g.loc['pooled', 'auc'], g.loc['pooled', 'auc_centered']
        ax.scatter(np.full(len(sites), k - 0.27), sites, s=9, color=BLUE, alpha=0.4, lw=0, zorder=3)
        mean_marker(ax, k - 0.27, sites.mean(), BLUE, ms=7)
        mean_marker(ax, k, pooled, RED, ms=7)
        ax.plot(k + 0.27, centered, marker='o', ms=5.5, mfc='white', mec=RED, mew=1.2, ls='', zorder=5)
    ax.axhline(0.5, color=INK2, lw=0.6, ls=(0, (1, 2)))
    ax.set_xticks(range(4), names); ax.set_xlim(-0.5, 3.5); ax.set_ylim(0.4, 1.0); ax.set_yticks([0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    ax.set_ylabel('AUC at held-out sites'); tidy(ax); panel_title(ax, 'a', 'Leave-one-site-out')
    ax = axes[1]
    for k, c in enumerate(names):
        for column, col in (('mean_within_auc', BLUE), ('pooled_auc', RED)):
            v = [scheme.loc[(c, 'LOSO'), column], scheme.loc[(c, 'R10'), column]]
            ax.plot([k - 0.2, k + 0.2], v, color=col, lw=1.4, zorder=3)
            mean_marker(ax, [k - 0.2, k + 0.2], v, col, ms=5.5)
        ax.text(k - 0.2, 0.462, 'L', ha='center', va='center', fontsize=6.5, color=INK2)
        ax.text(k + 0.2, 0.462, 'R', ha='center', va='center', fontsize=6.5, color=INK2)
    ax.axhline(0.5, color=INK2, lw=0.6, ls=(0, (1, 2)))
    ax.set_xticks(range(4), names); ax.set_xlim(-0.5, 3.5); ax.set_ylim(0.44, 0.9); ax.set_yticks([0.5, 0.6, 0.7, 0.8, 0.9])
    ax.set_ylabel('AUC'); tidy(ax); panel_title(ax, 'b', 'Same classifier, two splits')
    ax = axes[2]
    for k, c in enumerate(names[::-1]):
        w, x = diff[(c, 'R10', 'within_pairs')], diff[(c, 'R10', 'pi_gap')]
        ax.barh(k, w, height=0.5, color=BLUE, ec='white', lw=0.8, zorder=3)
        ax.barh(k, x, left=w, height=0.5, color=RED, ec='white', lw=0.8, zorder=3)
        ax.text(w + x + 0.006, k, f"{diff[(c, 'R10', 'pooled')]:.3f}", va='center', fontsize=7, color=INK)
    ax.set_yticks(range(4), names[::-1]); ax.set_xlim(0, 0.32); ax.set_xticks([0, 0.1, 0.2]); ax.set_ylim(-0.6, 3.6)
    ax.set_xlabel('Pooled AUC, R minus L'); tidy(ax, 'x'); panel_title(ax, 'c', 'Parts of the difference')
    handles = [Line2D([], [], ls='', marker='o', ms=6, color=BLUE, mec='white', label='within-site'),
               Line2D([], [], ls='', marker='o', ms=6, color=RED, mec='white', label='pooled'),
               Line2D([], [], ls='', marker='o', ms=5.5, mfc='white', mec=RED, mew=1.2, label='pooled, scores centered'),
               plt.Rectangle((0, 0), 1, 1, color=BLUE, label='within-site part'), plt.Rectangle((0, 0), 1, 1, color=RED, label='cross-site part')]
    fig.legend(handles=handles, loc='upper center', ncol=5, frameon=False, bbox_to_anchor=(0.5, 1.01), handlelength=1.1, columnspacing=1.6)
    fig.subplots_adjust(left=0.065, right=0.985, top=0.83, bottom=0.15)
    save(fig, 'fig2_pooled_auc')


def fig_corrections():
    """Change in mean within-site AUC (ranking) and pooled AUC (location) for each site correction, linear and RBF models."""
    lin = pd.concat([pd.read_csv(ROOT / f'outputs/T43/{f}.csv') for f in ('summary_rank_location', 'summary_rank_location_abide2')])
    plus = pd.read_csv(ROOT / 'outputs/T44/summary_offsets.csv').set_index(['cohort', 'arm']).diff_pooled_auc
    svm = pd.read_csv(ROOT / 'outputs/T45/summary_svm.csv')
    arms = [('S', 'Score centering'), ('F2', 'Site centering'), ('F1', 'Site standardization'), ('C1', 'ComBat'),
            ('R4', 'Per-site reference'), ('TS', 'Scanner subspace')]
    fig, axes = plt.subplots(2, 4, figsize=(7.2, 4.6), gridspec_kw=dict(hspace=0.5, wspace=0.12, height_ratios=[5, 6]))
    for k, (c, name) in enumerate(COHORTS4):
        for row, ax in enumerate(axes[:, k]):
            ax.axvline(0, color=INK2, lw=0.6)
            if row == 0:
                ax.axvspan(-0.01, 0.01, color=BAND, zorder=0)
            shown = arms[1:] if row == 0 else arms
            for j, (arm, _) in enumerate(shown[::-1]):
                for model, g, dy, col, marker in (('lin', lin, 0.15, BLUE, 'o'), ('svm', svm, -0.15, BLUE_DARK, 'D')):
                    h = g[(g.cohort == c) & (g.arm == arm)]
                    if h.empty:
                        continue
                    h = h.iloc[0]
                    if row == 0:
                        ax.hlines(j + dy, h.diff_p025, h.diff_p975, color=col, lw=1.0, zorder=2)
                        mean_marker(ax, h.diff_within_auc, j + dy, col, ms=5, marker=marker)
                    else:
                        mean_marker(ax, h.diff_pooled_auc, j + dy, col, ms=5, marker=marker)
                        if model == 'lin' and arm != 'S':
                            ax.plot(plus[(c, f'{arm}+S')], j + dy, marker='o', ms=5, mfc='white', mec=col, mew=1.0, ls='', zorder=6)
            ax.set_yticks(range(len(shown)), [n for _, n in shown[::-1]] if k == 0 else [])
            ax.set_ylim(-0.6, len(shown) - 0.4)
            ax.set_xlim(*((-0.1, 0.1) if row == 0 else (-0.2, 0.2)))
            tidy(ax, 'x'); panel_title(ax, 'abcdefgh'[k + 4 * row], name)
        axes[0, k].set_xticks([-0.05, 0, 0.05]); axes[1, k].set_xticks([-0.1, 0, 0.1])
    axes[0, 1].set_xlabel('Change in within-site AUC (discrimination)', x=1.05)
    axes[1, 1].set_xlabel('Change in pooled AUC', x=1.05)
    handles = [Line2D([], [], ls='', marker='o', ms=5, color=BLUE, mec='white', label='linear'),
               Line2D([], [], ls='', marker='o', ms=5, mfc='white', mec=BLUE, label='linear, then score centering'),
               Line2D([], [], ls='', marker='D', ms=5, color=BLUE_DARK, mec='white', label='RBF support vector machine')]
    fig.legend(handles=handles, loc='upper center', ncol=3, frameon=False, bbox_to_anchor=(0.57, 1.0))
    fig.subplots_adjust(left=0.15, right=0.99, top=0.9, bottom=0.09)
    save(fig, 'fig3_corrections')


def fig_thresholds():
    """Balanced accuracy at held-out sites with the default threshold and with the out-of-site threshold."""
    d = pd.read_csv(ROOT / 'outputs/thresholds/summary_default_vs_oos.csv')
    loc = pd.read_csv(ROOT / 'outputs/thresholds/summary_threshold_check.csv')[['cohort', 'site', 'ba_localcv']]
    d = pd.concat([d.merge(loc, on=['cohort', 'site']), pd.read_csv(ROOT / 'outputs/T42/summary_thresholds.csv')])
    fig, axes = plt.subplots(1, 4, figsize=(7.2, 2.5), sharey=True)
    for k, (ax, (c, name)) in enumerate(zip(axes, COHORTS4)):
        g = d[d.cohort == c]
        for _, r in g.iterrows():
            ax.plot([0, 1], [r.ba_default, r.ba_oos], color=GRID, lw=0.9, zorder=1)
        ax.scatter(np.zeros(len(g)), g.ba_default, s=10, color=RED, alpha=0.45, lw=0, zorder=3)
        ax.scatter(np.ones(len(g)), g.ba_oos, s=10, color=BLUE, alpha=0.45, lw=0, zorder=3)
        ax.scatter(np.full(len(g), 2), g.ba_localcv, s=10, color=GREY, alpha=0.6, lw=0, zorder=3)
        for x, col, v in ((0, RED, g.ba_default.mean()), (1, BLUE, g.ba_oos.mean()), (2, GREY, g.ba_localcv.mean())):
            mean_marker(ax, x, v, col, ms=7)
            ax.text(x, 0.255, f'{v:.3f}', ha='center', fontsize=7, color=INK)
        ax.axhline(0.5, color=INK2, lw=0.6, ls=(0, (1, 2)))
        ax.set_xticks([0, 1, 2], ['default\n(p = 0.5)', 'out-of-\nsite', 'half of\nown labels'], fontsize=7)
        ax.set_xlim(-0.5, 2.5); ax.set_ylim(0.24, 1.0)
        tidy(ax); panel_title(ax, 'abcd'[k], name)
    axes[0].set_ylabel('Balanced accuracy at held-out site')
    axes[0].text(2.45, 0.49, 'chance', ha='right', va='top', fontsize=7, color=INK2)
    fig.subplots_adjust(left=0.08, right=0.99, top=0.88, bottom=0.2, wspace=0.08)
    save(fig, 'figS_thresholds')


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f'{name}.pdf')
    fig.savefig(OUT / f'{name}.png', dpi=200)
    plt.close(fig)


if __name__ == '__main__':
    fig_pi()
    fig_data()
    fig_hetero()
    fig_ts()
    fig_methods()
    fig_pooled()
    fig_thresholds()
    fig_corrections()
