"""Summaries for Lung (reads results/Lung_frozen_{backbone}.csv written by run_lung.py; nothing is re-run).
Protocol: FROZEN ImageNet features only, our own 35/35/30 stratified split (same code/sizes as the Distill-FusionNet notebooks, NOT the notebooks' image assignment; teacher features are not used -> no leakage).
Runs are the three seeds split42 (notebook seed, primary), split70, split165. RFRKM-final = per run the variant chosen by tuning.select_final_rfrkm from VALIDATION numbers only.
Outputs: results/Lung_summary.csv (mean/std per backbone/model over the 3 seeds), Lung_summary_pooled.csv (over backbones too), Lung_ranks.csv, Lung_rfrkm_choice.csv."""
import os, sys, glob
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); sys.path.insert(0, HERE)
from tuning import select_final_rfrkm
MET = ["accuracy", "balanced_acc", "precision", "recall", "specificity", "f1", "gmean", "mcc", "roc_auc", "pr_auc", "train_time", "infer_time"]
BASE = ["LogReg", "RandomForest", "KNN", "Ridge", "RVFL"]


def load():
    fs = [f for f in sorted(glob.glob(f"{ROOT}/results/Lung_frozen_*.csv")) if "reported" not in f and "notebook" not in f]
    if not fs: raise SystemExit("no results/Lung_frozen_*.csv yet")
    df = pd.concat([pd.read_csv(f) for f in fs], ignore_index=True).drop_duplicates(["backbone", "run", "model"], keep="last")
    df = df[~df.model.astype(str).str.contains("svm", case=False, na=False)].copy()
    fin, ch = [], []
    for (b, r), g in df.groupby(["backbone", "run"]):
        a, s = g[g.model == "RFRKM"], g[g.model == "RFRKM-scaled"]
        if len(a) != 1 or len(s) != 1: continue
        pick = select_final_rfrkm(a.iloc[0], s.iloc[0]); row = (a if pick == "RFRKM" else s).iloc[0].copy(); row["model"] = "RFRKM-final"; row["src_model"] = pick; fin.append(row)
        ch.append(dict(backbone=b, run=r, picked=pick, val_acc_plain=a.iloc[0].val_acc, val_auc_plain=a.iloc[0].val_auc, val_acc_scaled=s.iloc[0].val_acc, val_auc_scaled=s.iloc[0].val_auc))
    pd.DataFrame(ch).to_csv(f"{ROOT}/results/Lung_rfrkm_choice.csv", index=False)
    return pd.concat([df, pd.DataFrame(fin)], ignore_index=True)


def main():
    df = load()
    s = df.groupby(["backbone", "model"])[MET].agg(["mean", "std"]); s.columns = [f"{m}_{k}" for m, k in s.columns]
    s["n_runs"] = df.groupby(["backbone", "model"]).size(); s = s.reset_index(); s.to_csv(f"{ROOT}/results/Lung_summary.csv", index=False)
    sp = df.groupby(["model"])[MET].agg(["mean", "std"]); sp.columns = [f"{m}_{k}" for m, k in sp.columns]; sp["n_runs"] = df.groupby(["model"]).size(); sp.reset_index().to_csv(f"{ROOT}/results/Lung_summary_pooled.csv", index=False)
    rk = []
    for b, g in s.groupby("backbone"):
        for label, models in (("with_RFRKM-final", BASE + ["RFRKM-final"]), ("all_variants", BASE + ["RFRKM", "RFRKM-scaled"])):
            h = g[g.model.isin(models)]
            if len(h) < len(models): continue
            for _, r in h.iterrows(): rk.append(dict(backbone=b, set=label, model=r.model, rank=int(1 + (h.accuracy_mean > r.accuracy_mean).sum()), accuracy_mean=r.accuracy_mean, accuracy_std=r.accuracy_std))
    pd.DataFrame(rk).to_csv(f"{ROOT}/results/Lung_ranks.csv", index=False)
    pd.set_option("display.width", 250)
    for b, g in s.groupby("backbone"):
        print(f"\n== {b}"); print(g[["model", "accuracy_mean", "accuracy_std", "balanced_acc_mean", "f1_mean", "roc_auc_mean", "mcc_mean", "n_runs"]].round(3).sort_values("accuracy_mean", ascending=False).to_string(index=False))


if __name__ == "__main__":
    main()
