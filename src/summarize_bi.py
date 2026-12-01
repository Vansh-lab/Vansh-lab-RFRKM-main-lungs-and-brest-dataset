"""Summaries for BI (reads results/BI_{protocol}_{backbone}.csv written by run_experiments.py).
Outputs: results/BI_summary.csv (mean +- std per protocol/backbone/model), results/BI_rfrkm_choice.csv (which variant the validation-only rule picked),
results/BI_ranks.csv, results/BI_wilcoxon_robust.csv.
'RFRKM-final' = per run, the variant (RFRKM or RFRKM-scaled) chosen by tuning.select_final_rfrkm from VALIDATION numbers only."""
import os, sys, glob, warnings
import numpy as np, pandas as pd
from scipy.stats import wilcoxon
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); sys.path.insert(0, HERE)
from tuning import select_final_rfrkm

FT = "--ft" in sys.argv          # --ft: only fine-tuned features (files BI_*_ft-*.csv), outputs BI_ft_*.csv; default: frozen only, outputs unchanged
PRE = "ft_" if FT else ""
keep = (lambda f: "ft-" in os.path.basename(f)) if FT else (lambda f: "ft-" not in os.path.basename(f))
METRICS = ["accuracy", "balanced_acc", "precision", "recall", "specificity", "f1", "gmean", "mcc", "roc_auc", "pr_auc", "train_time", "infer_time"]
BASE = ["SVM-RBF", "SVM-linear", "LogReg", "RandomForest", "KNN", "Ridge", "RVFL"]

df = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f"{ROOT}/results/BI_paper_*.csv")) if "reported" not in f and keep(f)] +
               [pd.read_csv(f) for f in sorted(glob.glob(f"{ROOT}/results/BI_robust_*.csv")) if keep(f)], ignore_index=True)
df = df.drop_duplicates(["protocol", "backbone", "run", "model"], keep="last")

final_rows, choice = [], []
for (p, b, r), g in df.groupby(["protocol", "backbone", "run"]):
    a = g[g.model == "RFRKM"]; s = g[g.model == "RFRKM-scaled"]
    if len(a) != 1 or len(s) != 1: continue
    pick = select_final_rfrkm(a.iloc[0], s.iloc[0])
    row = (a if pick == "RFRKM" else s).iloc[0].copy(); row["model"] = "RFRKM-final"; row["variant"] = pick
    final_rows.append(row)
    choice.append(dict(protocol=p, backbone=b, run=r, picked=pick, val_acc_plain=a.iloc[0].val_acc, val_auc_plain=a.iloc[0].val_auc,
                       val_acc_scaled=s.iloc[0].val_acc, val_auc_scaled=s.iloc[0].val_auc))
df = pd.concat([df, pd.DataFrame(final_rows)], ignore_index=True)
pd.DataFrame(choice).to_csv(f"{ROOT}/results/BI_{PRE}rfrkm_choice.csv", index=False)

agg = df.groupby(["protocol", "backbone", "model"])[METRICS].agg(["mean", "std"])
agg.columns = [f"{m}_{s}" for m, s in agg.columns]
agg["n_runs"] = df.groupby(["protocol", "backbone", "model"]).size()
agg = agg.reset_index(); agg.to_csv(f"{ROOT}/results/BI_{PRE}summary.csv", index=False)

# ranks by mean accuracy among {baselines + RFRKM-final}, and among all 9 models
rk = []
for (p, b), g in agg.groupby(["protocol", "backbone"]):
    for label, models in (("with_RFRKM-final", BASE + ["RFRKM-final"]), ("all_variants", BASE + ["RFRKM", "RFRKM-scaled"])):
        h = g[g.model.isin(models)].sort_values("accuracy_mean", ascending=False).reset_index(drop=True)
        for i, row in h.iterrows():
            rk.append(dict(protocol=p, backbone=b, set=label, model=row.model, rank=1 + (h.accuracy_mean > row.accuracy_mean).sum(),
                           accuracy_mean=row.accuracy_mean, accuracy_std=row.accuracy_std))
pd.DataFrame(rk).to_csv(f"{ROOT}/results/BI_{PRE}ranks.csv", index=False)

# Wilcoxon (robust protocol only: paired over the 10 outer folds). Folds of repeated CV are not independent -> p-values are indicative.
w = []
for b, g in df[df.protocol == "robust"].groupby("backbone"):
    piv = g.pivot(index="run", columns="model", values="accuracy")
    for ref in ("RFRKM-final", "RFRKM", "RFRKM-scaled"):
        for m in BASE + ["RFRKM", "RFRKM-scaled"]:
            if m == ref or m not in piv or ref not in piv: continue
            d = piv[ref] - piv[m]
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore"); pv = wilcoxon(d, zero_method="wilcox").pvalue if (d != 0).any() else 1.0
            except ValueError: pv = np.nan
            w.append(dict(backbone=b, ref=ref, other=m, n_folds=len(d), mean_diff_acc=d.mean(), wins=int((d > 0).sum()), ties=int((d == 0).sum()), losses=int((d < 0).sum()), wilcoxon_p=pv))
pd.DataFrame(w).to_csv(f"{ROOT}/results/BI_{PRE}wilcoxon_robust.csv", index=False)

pd.set_option("display.width", 250)
for (p, b), g in agg.groupby(["protocol", "backbone"]):
    print(f"\n== {p} / {b}")
    print(g[["model", "accuracy_mean", "accuracy_std", "f1_mean", "roc_auc_mean", "mcc_mean", "n_runs"]].round(3).to_string(index=False))
