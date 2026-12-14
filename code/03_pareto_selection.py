"""
03_pareto_selection.py
Pareto front of the fifteen ML/DL models and model-selection figure (Figure 12).
Run 01_ml_benchmark.py first.  Run from any folder:  python code/03_pareto_selection.py

Inputs (results/tables/):
  holdout_metrics.csv               -> hold-out test MSE / R2      (Table 8)
  cv_results_5fold.csv              -> mean 5-fold CV MSE / R2     (Table 9)
  loto_validation_summary.csv       -> mean / minimum LOTO R2      (Table 10)
  computational_cost.csv            -> training time (s)           (Table 11)

Outputs:
  results/tables/pareto_table.csv               -> criteria, ranks and Pareto status
  results/figures/Figure_model_selection.png    -> Figure 12
"""
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

# ---------------------------------------------------------------- data
ROOT = Path(__file__).resolve().parents[1]
TAB = ROOT / 'results' / 'tables'
FIG = ROOT / 'results' / 'figures'
FIG.mkdir(parents=True, exist_ok=True)
ho = pd.read_csv(TAB / 'holdout_metrics.csv').set_index('Model')
cv = pd.read_csv(TAB / 'cv_results_5fold.csv').set_index('Model')
lo = pd.read_csv(TAB / 'loto_validation_summary.csv').set_index('Model')
ct = pd.read_csv(TAB / 'computational_cost.csv').set_index('Model')

d = pd.DataFrame({
    'HO_MSE':      ho.Test_MSE,          # hold-out MSE           (minimize)
    'CV_MSE':      cv.CV_MSE_mean,       # mean CV MSE            (minimize)
    'LOTO_R2min':  lo.LOTO_R2_min,       # minimum LOTO R2        (maximize)
    'Time':        ct.Training_time_s,   # training time (s)      (minimize)
    'HO_R2':       ho.Test_R2,
    'CV_R2':       cv.CV_R2_mean,
    'LOTO_R2mean': lo.LOTO_R2_mean,
})

# --------------------------------------------------------- Pareto front
# Four criteria; sign +1 = minimize, -1 = maximize.
# Only the ordering of each criterion is used, so the result does not
# depend on the scale of the metrics and no weights are needed.
CRIT = [('HO_MSE', 1), ('CV_MSE', 1), ('LOTO_R2min', -1), ('Time', 1)]

def dominates(a, b):
    """True if model a dominates model b: at least as good on every
    criterion and strictly better on at least one."""
    no_worse = all(a[c] * s <= b[c] * s for c, s in CRIT)
    better   = any(a[c] * s <  b[c] * s for c, s in CRIT)
    return no_worse and better

d['ParetoOpt'] = [not any(dominates(d.loc[o], d.loc[m]) for o in d.index if o != m)
                  for m in d.index]

# ranks (1 = best) for information
for c in ['HO_MSE', 'CV_MSE', 'Time']:
    d['rk_' + c] = d[c].rank()
d['rk_LOTO'] = (-d.LOTO_R2min).rank()

pd.set_option('display.width', 250)
print(d.sort_values('CV_MSE').to_string(float_format=lambda v: f'{v:.4g}'))
print('\nNon-dominated models:', list(d.index[d.ParetoOpt]))
d.to_csv(TAB / 'pareto_table.csv', index_label='Model')

# ------------------------------------------------------------- Figure 12
d = d.reset_index().rename(columns={'index': 'Model'})
fam = {'Random Forest': 'T', 'Gradient Boosting': 'T', 'XGBoost': 'T',
       'LightGBM': 'T', 'Stacking Ensemble': 'S'}               # others = neural networks
d['fam'] = d.Model.map(lambda m: fam.get(m, 'N'))
col = {'T': '#f47230', 'N': '#257de0', 'S': '#00b894'}
mk  = {'T': 's', 'N': 'o', 'S': 'D'}

plt.rcParams.update({'font.family': 'serif', 'font.size': 9,
                     'axes.spines.top': False, 'axes.spines.right': False})
fig, ax = plt.subplots(1, 2, figsize=(7.2, 3.4), sharex=True)

# label offsets (dx, dy, ha, arrow) for panel (a) / panel (b), in points.
# Labels are placed for the deposited run; adjust here if the run changes.
off = {'Stacking Ensemble': ((8, -3, 'left', False),    (8, -3, 'left', False)),
       'Gradient Boosting': ((10, -46, 'left', True),  (10, 6, 'left', False)),
       'Random Forest':     ((10, -28, 'left', True),  (10, -3, 'left', False)),
       'Autoencoder':       ((-10, -3, 'right', False),    (-10, -3, 'right', False)),
       'Residual Network':  ((-10, -3, 'right', False), (-6, 10, 'right', True)),
       'Deep MLP':          ((-10, 8, 'right', True),  (-12, -20, 'right', True)),
       'Baseline DL':       ((8, -16, 'left', True),   (8, -10, 'left', False)),
       'Attention-based':   ((0, 8, 'center', False),  (0, 8, 'center', False))}
# the three fast tree models overlap: one label for the group
group_label = {'Random Forest': 'RF, XGBoost, LightGBM'}

panels = [(ax[0], 'LOTO_R2min', 'Minimum LOTO R²'),
          (ax[1], 'Time', 'Training time (s)')]
for k, (a, yc, ylab) in enumerate(panels):
    for _, r in d.iterrows():
        c = col[r.fam]
        fc = c if r.ParetoOpt else 'white'          # filled = non-dominated
        a.scatter(r.CV_MSE, r[yc], marker=mk[r.fam], s=42, facecolors=fc,
                  edgecolors=c, linewidths=1.4, zorder=3)
        if r.ParetoOpt and r.Model in off:
            dx, dy, ha, arr = off[r.Model][k]
            a.annotate(group_label.get(r.Model, r.Model), (r.CV_MSE, r[yc]), xytext=(dx, dy),
                       textcoords='offset points', fontsize=7.5, color='#222', ha=ha,
                       arrowprops=dict(arrowstyle='-', color='#888', lw=0.6,
                                       shrinkA=0, shrinkB=4) if arr else None)
    g = d[d.Model == 'Gradient Boosting'].iloc[0]   # selected model (cost priority)
    a.scatter(g.CV_MSE, g[yc], s=170, facecolors='none', edgecolors='#222',
              linewidths=1.0, zorder=4)
    a.set_xscale('log')
    a.set_xlabel('Mean 5-fold CV MSE (MR units)')
    a.set_ylabel(ylab)
    a.grid(True, which='major', color='#e6e6e6', lw=0.6)
    a.set_axisbelow(True)

ax[0].set_ylim(0.915, 0.995)
ax[1].set_yscale('log')
ax[0].set_title('(a) Accuracy vs. unseen-temperature robustness', fontsize=8.5, loc='left')
ax[1].set_title('(b) Accuracy vs. training cost', fontsize=8.5, loc='left')

h = [Line2D([], [], marker='s', ls='', mfc='#f47230', mec='#f47230', label='Tree-based'),
     Line2D([], [], marker='o', ls='', mfc='#257de0', mec='#257de0', label='Neural networks'),
     Line2D([], [], marker='D', ls='', mfc='#00b894', mec='#00b894', label='Stacking'),
     Line2D([], [], marker='o', ls='', mfc='#999', mec='#999', label='Non-dominated (Pareto)'),
     Line2D([], [], marker='o', ls='', mfc='white', mec='#999', label='Dominated'),
     Line2D([], [], marker='o', ls='', mfc='none', mec='#222', ms=11, label='Selected (cost priority)')]
fig.legend(handles=h, loc='lower center', ncol=3, fontsize=7.3, frameon=False,
           bbox_to_anchor=(0.5, -0.01), columnspacing=2.5)
fig.tight_layout(rect=(0, 0.12, 1, 1))
fig.savefig(FIG / 'Figure_model_selection.png', dpi=600)
