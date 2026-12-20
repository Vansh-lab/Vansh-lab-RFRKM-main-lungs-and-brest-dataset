"""Builds the result tables of the six-head study (RFRKM-final, KNN, RVFL, LogReg, Ridge, RandomForest) in ../data6
from the repository results (SVM heads are retired). Friedman / Nemenyi / Wilcoxon-Holm are recomputed here; the paired bootstrap of seed 42 is
taken from the earlier run (its intervals do not depend on which other heads exist)."""
import os, glob, warnings, numpy as np, pandas as pd
from scipy.stats import friedmanchisquare, wilcoxon, studentized_range, rankdata
R = os.environ.get('RES', '/home/claude/vansh-lab-rfrkm-main-lungs-and-brest-dataset/results'); O = '../data6/'; os.makedirs(O, exist_ok=True)
OLD = '../data/'
BASE = ['KNN', 'RVFL', 'LogReg', 'Ridge', 'RandomForest']; M6 = ['RFRKM-final'] + BASE
for f in ['Lung_summary.csv', 'Lung_rfrkm_choice.csv', 'Lung_ranks.csv', 'Lung_summary_pooled.csv']: pd.read_csv(R + '/' + f).to_csv(O + f, index=False)
for b in ('resnet50', 'efficientnet_b0', 'densenet121'):
    d = pd.read_csv(OLD + 'Lung_frozen_%s.csv' % b); d[~d.model.str.contains('svm', case=False)].to_csv(O + 'Lung_frozen_%s.csv' % b, index=False)
for f in ['TL5_Lung_duplicates.csv', 'lung_dedup_summary.csv', 'tuning_Lung_frozen_densenet121.csv']: pd.read_csv(OLD + f).to_csv(O + f, index=False)
t = pd.read_csv(OLD + 'TL6_Lung_clean_subset.csv'); t[~t.model.str.contains('SVM')].to_csv(O + 'TL6_Lung_clean_subset.csv', index=False)
b = pd.read_csv(OLD + 'stats_lung_bootstrap_seed42.csv'); b[~b.other.str.contains('SVM')].to_csv(O + 'stats_lung_bootstrap_seed42.csv', index=False)
# per-block accuracies
rows = []
for bb in ('resnet50', 'efficientnet_b0', 'densenet121'):
    fz = pd.read_csv(O + 'Lung_frozen_%s.csv' % bb); ch = pd.read_csv(O + 'Lung_rfrkm_choice.csv')
    for sd in (42, 70, 165):
        g = fz[fz.seed == sd]; c = ch[(ch.backbone == bb) & (ch.run == 'split%d' % sd)].iloc[0]
        r = {'block': '%s|%d' % (bb, sd), 'RFRKM-final': g[g.model == c.picked].iloc[0].accuracy}
        for m in BASE: r[m] = g[g.model == m].iloc[0].accuracy
        rows.append(r)
A = pd.DataFrame(rows).set_index('block')[M6]; A.to_csv(O + 'block_accuracy.csv')
N, k = A.shape
with warnings.catch_warnings():
    warnings.simplefilter('ignore'); st, pv = friedmanchisquare(*[A[c].values for c in M6])
pd.DataFrame([dict(n_blocks=N, k_models=k, friedman_chi2=st, friedman_p=pv)]).to_csv(O + 'stats_lung_friedman.csv', index=False)
Rk = np.vstack([rankdata(-A.values[i]) for i in range(N)]); avg = Rk.mean(0); CD = studentized_range.ppf(0.95, k, np.inf) / np.sqrt(2) * np.sqrt(k * (k + 1) / (6 * N))
pd.DataFrame([dict(model=m, avg_rank=avg[j], CD_alpha05=CD, within_CD_of_best=bool(avg[j] - avg.min() <= CD)) for j, m in enumerate(M6)]).to_csv(O + 'stats_lung_cd.csv', index=False)
wp = []
for m in BASE:
    d = A['RFRKM-final'] - A[m]
    with warnings.catch_warnings():
        warnings.simplefilter('ignore'); wp.append(wilcoxon(d, zero_method='wilcox').pvalue if (d != 0).any() else 1.0)
o = np.argsort(wp); adj = np.empty(len(wp)); run = 0
for rank, i in enumerate(o):
    run = max(run, (len(wp) - rank) * wp[i]); adj[i] = min(1, run)
ph = []
for m, p, a in zip(BASE, wp, adj):
    d = A['RFRKM-final'] - A[m]; ph.append(dict(ref='RFRKM-final', other=m, n_blocks=N, mean_diff_acc=d.mean(), wins=int((d > 0).sum()), ties=int((d == 0).sum()), losses=int((d < 0).sum()), wilcoxon_p=p, holm_p=a, significant_after_holm_005=bool(a < 0.05)))
pd.DataFrame(ph).to_csv(O + 'stats_lung_posthoc.csv', index=False)
print('friedman', st, pv, 'CD', CD); print(pd.DataFrame({'avg_rank': avg}, index=M6)); print(pd.DataFrame(ph)[['other', 'mean_diff_acc', 'wins', 'ties', 'losses', 'wilcoxon_p', 'holm_p']])
