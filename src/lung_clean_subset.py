"""POST-HOC sensitivity analysis for Lung (frozen features, own 35/35/30 split): accuracy on the "clean" part of each test set = test images WITHOUT an exact or near duplicate
(16x16 average hash, Hamming <= 8, same rule as the BreakHis check) among the train+validation images of the same split. The primary results (full test part) are unchanged and stay the headline;
nothing is re-tuned or re-selected here, the saved test predictions (results/scores/Lung_frozen_*.npz) are only re-scored on a subset, so this cannot feed back into any model choice.
Inputs: results/Lung_frozen_*.csv (to know which RFRKM variant RFRKM-final used), scores npz, results/lung_neardup_mask_split{seed}.npy (from lung_dupcheck.py).
Outputs: results/Lung_clean_runs.csv (per backbone/run/model), results/Lung_clean_summary.csv (mean/std over seeds), results/Lung_clean_stats.csv (Friedman/avg rank on the clean subset).
Usage: python src/lung_clean_subset.py"""
import os, sys, glob, warnings
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); sys.path.insert(0, HERE)
import numpy as np, pandas as pd
from scipy.stats import friedmanchisquare, rankdata
from tuning import select_final_rfrkm
BASE = ["LogReg", "RandomForest", "KNN", "Ridge", "RVFL"]; MODELS8 = ["RFRKM-final"] + BASE

fs = [f for f in sorted(glob.glob(f"{ROOT}/results/Lung_frozen_*.csv")) if "reported" not in f and "notebook" not in f]
df = pd.concat([pd.read_csv(f) for f in fs], ignore_index=True).drop_duplicates(["backbone", "run", "model"], keep="last")
df = df[~df.model.astype(str).str.contains("svm", case=False, na=False)].copy()
rows = []
for (b, r), g in df.groupby(["backbone", "run"]):
    seed = int(r.replace("split", "")); mk = np.load(f"{ROOT}/results/lung_neardup_mask_split{seed}.npy"); near = mk[1].astype(bool)
    a, s = g[g.model == "RFRKM"], g[g.model == "RFRKM-scaled"]
    src = {m: m for m in BASE + ["RFRKM", "RFRKM-scaled"]}
    if len(a) == 1 and len(s) == 1: src["RFRKM-final"] = select_final_rfrkm(a.iloc[0], s.iloc[0])
    for m, sm in src.items():
        if g[g.model == sm].empty: continue
        z = np.load(f"{ROOT}/results/scores/Lung_frozen_{b}_{r}_{sm}.npz"); assert (z["rows"] == mk[0]).all(), "test rows differ from the duplicate mask"
        wrong = z["y"] != z["pred"]; n, nc = len(wrong), int((~near).sum())
        rows.append(dict(backbone=b, run=r, seed=seed, model=m, n_test=n, n_clean=nc, n_near_dup=int(near.sum()), errors_full=int(wrong.sum()), errors_clean=int(wrong[~near].sum()), errors_in_dup_part=int(wrong[near].sum()),
                         acc_full=100 * (1 - wrong.mean()), acc_clean=100 * (1 - wrong[~near].mean())))
runs = pd.DataFrame(rows); runs.to_csv(f"{ROOT}/results/Lung_clean_runs.csv", index=False)
sm = runs.groupby(["backbone", "model"]).agg(acc_full_mean=("acc_full", "mean"), acc_full_std=("acc_full", "std"), acc_clean_mean=("acc_clean", "mean"), acc_clean_std=("acc_clean", "std"),
                                             errors_clean_mean=("errors_clean", "mean"), errors_in_dup_part_mean=("errors_in_dup_part", "mean"), n_clean_mean=("n_clean", "mean"), n_runs=("run", "size")).reset_index()
sm.to_csv(f"{ROOT}/results/Lung_clean_summary.csv", index=False)
# rank test on the clean subset (same blocks as the primary analysis: backbone x seed), indicative only
runs["block"] = runs.backbone + "|" + runs.run; M = runs[runs.model.isin(MODELS8)].pivot(index="block", columns="model", values="acc_clean")
st = []
if not M.isna().any().any() and M.shape[0] >= 3:
    M = M[MODELS8]; N, k = M.shape
    with warnings.catch_warnings():
        warnings.simplefilter("ignore"); chi, p = friedmanchisquare(*[M[c].values for c in MODELS8])
    avg = np.vstack([rankdata(-M.values[i]) for i in range(N)]).mean(0)
    for j, m in enumerate(MODELS8): st.append(dict(n_blocks=N, k_models=k, model=m, avg_rank_clean=avg[j], friedman_chi2=chi, friedman_p=p))
pd.DataFrame(st).to_csv(f"{ROOT}/results/Lung_clean_stats.csv", index=False)
pd.set_option("display.width", 220)
print(sm[sm.model.isin(MODELS8)].round(3).sort_values(["backbone", "acc_clean_mean"], ascending=[True, False]).to_string(index=False))
if st: print(pd.DataFrame(st)[["model", "avg_rank_clean", "friedman_p"]].round(4).to_string(index=False))
