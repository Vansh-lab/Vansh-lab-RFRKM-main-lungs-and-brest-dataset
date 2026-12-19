"""compare_distill_vs_rfrkm.py -- paired comparison of the re-run Distill-FusionNet students with RFRKM-final on IDENTICAL test images.
Inputs : results_distill/lung_distill_preds.csv (from run_distill_faithful.py), results/Lung_rfrkm_preds.csv (RFRKM-final, one backbone per row group)
Output : results/lung_distill_vs_rfrkm_paired.csv  (per seed, student, loss, backbone: accuracies, errors, discordant counts, exact McNemar p, bootstrap 95% CI of accuracy difference)
"""
import sys, os, numpy as np, pandas as pd
from scipy.stats import binomtest
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
dp = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "kaggle_package", "results_distill", "lung_distill_preds.csv")
rp = os.path.join(ROOT, "results", "Lung_rfrkm_preds.csv")
D, R = pd.read_csv(dp), pd.read_csv(rp); rng = np.random.default_rng(0); rows = []
for (seed, model, loss), g in D.groupby(["seed", "model", "loss"]):
    for bb, r in R[R.run_id == f"split{seed}"].groupby("backbone"):
        m = g.merge(r, on="filepath", suffixes=("_d", "_r"))
        if len(m) == 0: continue
        cd = ((m.score_d >= 0.5).astype(int) == m.y_true_d).values; cr = (m.y_pred == m.y_true_r).values
        b, c = int((cr & ~cd).sum()), int((~cr & cd).sum())          # RFRKM right & DFN wrong ; DFN right & RFRKM wrong
        p = binomtest(b, b + c, 0.5).pvalue if b + c else 1.0
        idx = rng.integers(0, len(m), (2000, len(m))); diff = (cr[idx].mean(1) - cd[idx].mean(1)) * 100
        rows.append(dict(seed=seed, student=model, loss=loss, backbone=bb, n=len(m), acc_rfrkm=100 * cr.mean(), acc_dfn=100 * cd.mean(),
                         err_rfrkm=int((~cr).sum()), err_dfn=int((~cd).sum()), rfrkm_only_right=b, dfn_only_right=c, mcnemar_p=p,
                         diff_pts=100 * (cr.mean() - cd.mean()), ci_lo=np.percentile(diff, 2.5), ci_hi=np.percentile(diff, 97.5)))
out = pd.DataFrame(rows); os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
out.to_csv(os.path.join(ROOT, "results", "lung_distill_vs_rfrkm_paired.csv"), index=False); print(out.round(3).to_string(index=False))
