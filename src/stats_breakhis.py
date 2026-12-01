"""BreakHis summaries and statistics (reads results/BreakHis_{protocol}_{backbone}.csv written by run_breakhis.py; nothing is re-run).
RFRKM-final = per run the variant chosen by tuning.select_final_rfrkm on VALIDATION numbers.
Blocks: patient-wise frozen = 4 magnifications x 5 patient splits (20 blocks per backbone; the four magnifications share the same patients, so blocks are NOT independent);
image-level = 4 magnifications x 3 splits (ResNet-50 only); fine-tuned = 4 magnifications (one run each) -> descriptive only, no tests.
Outputs: results/BreakHis_summary.csv (mean/std per protocol/backbone/mag/model), BreakHis_summary_pooled.csv (over magnifications), BreakHis_ranks.csv, BreakHis_rfrkm_choice.csv,
stats_breakhis_friedman.csv, stats_breakhis_posthoc.csv (Wilcoxon+Holm, RFRKM-final vs baselines), stats_breakhis_bootstrap.csv, stats_breakhis_cd.csv."""
import os, sys, glob, warnings
import numpy as np, pandas as pd
from scipy.stats import friedmanchisquare, wilcoxon, studentized_range, rankdata
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); sys.path.insert(0, HERE)
from tuning import select_final_rfrkm
from stats import holm, BASE, MODELS8
MET = ["accuracy", "balanced_acc", "precision", "recall", "specificity", "f1", "gmean", "mcc", "roc_auc", "pr_auc", "train_time", "infer_time"]


def load():
    df = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f"{ROOT}/results/BreakHis_patient_*.csv")) + sorted(glob.glob(f"{ROOT}/results/BreakHis_image_*.csv")) if "reported" not in f and "duplicates" not in f and "cnn_head" not in f], ignore_index=True)
    df = df.drop_duplicates(["protocol", "backbone", "run", "model"], keep="last"); df["src_model"] = df.model; df["setting"] = np.where(df.backbone.str.startswith("ft-"), "fine-tuned", "frozen"); df["bb"] = df.backbone.str.replace("ft-", "", regex=False)
    fin, ch = [], []
    for (p, b, r), g in df.groupby(["protocol", "backbone", "run"]):
        a, s = g[g.model == "RFRKM"], g[g.model == "RFRKM-scaled"]
        if len(a) != 1 or len(s) != 1: continue
        pick = select_final_rfrkm(a.iloc[0], s.iloc[0]); row = (a if pick == "RFRKM" else s).iloc[0].copy(); row["model"] = "RFRKM-final"; row["src_model"] = pick; fin.append(row)
        ch.append(dict(protocol=p, backbone=b, run=r, mag=a.iloc[0].mag, picked=pick, val_acc_plain=a.iloc[0].val_acc, val_auc_plain=a.iloc[0].val_auc, val_acc_scaled=s.iloc[0].val_acc, val_auc_scaled=s.iloc[0].val_auc))
    pd.DataFrame(ch).to_csv(f"{ROOT}/results/BreakHis_rfrkm_choice.csv", index=False)
    return pd.concat([df, pd.DataFrame(fin)], ignore_index=True)


def main():
    df = load(); rng = np.random.RandomState(0)
    s = df.groupby(["protocol", "backbone", "mag", "model"])[MET].agg(["mean", "std"]); s.columns = [f"{m}_{k}" for m, k in s.columns]; s["n_runs"] = df.groupby(["protocol", "backbone", "mag", "model"]).size()
    s = s.reset_index(); s.to_csv(f"{ROOT}/results/BreakHis_summary.csv", index=False)
    sp = df.groupby(["protocol", "backbone", "model"])[MET].agg(["mean", "std"]); sp.columns = [f"{m}_{k}" for m, k in sp.columns]; sp["n_runs"] = df.groupby(["protocol", "backbone", "model"]).size(); sp.reset_index().to_csv(f"{ROOT}/results/BreakHis_summary_pooled.csv", index=False)
    rk = []
    for (p, b, m), g in s.groupby(["protocol", "backbone", "mag"]):
        for label, models in (("with_RFRKM-final", BASE + ["RFRKM-final"]), ("all_variants", BASE + ["RFRKM", "RFRKM-scaled"])):
            h = g[g.model.isin(models)]
            if len(h) < len(models): continue
            for _, r in h.iterrows(): rk.append(dict(protocol=p, backbone=b, mag=m, set=label, model=r.model, rank=int(1 + (h.accuracy_mean > r.accuracy_mean).sum()), accuracy_mean=r.accuracy_mean, accuracy_std=r.accuracy_std))
    pd.DataFrame(rk).to_csv(f"{ROOT}/results/BreakHis_ranks.csv", index=False)
    fr, wil, boot, cd = [], [], [], []
    for (p, b), g in df.groupby(["protocol", "backbone"]):
        if b.startswith("ft-"): continue
        blocks = sorted(g.run.unique())
        M = g[g.model.isin(MODELS8)].pivot(index="run", columns="model", values="accuracy")
        if M.isna().any().any() or M.shape[0] < 5 or any(m not in M for m in MODELS8): continue
        M = M[MODELS8]; N, k = M.shape; tag = dict(protocol=p, backbone=b, n_blocks=N, k_models=k, note="blocks = magnification x split; magnifications share patients, so blocks are not independent")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore"); st, pv = friedmanchisquare(*[M[c].values for c in MODELS8])
        fr.append(dict(**tag, friedman_chi2=st, friedman_p=pv))
        R = np.vstack([rankdata(-M.values[i]) for i in range(N)]); avg = R.mean(0); CD = studentized_range.ppf(0.95, k, np.inf) / np.sqrt(2) * np.sqrt(k * (k + 1) / (6 * N))
        for j, m in enumerate(MODELS8): cd.append(dict(**tag, model=m, avg_rank=avg[j], CD_alpha05=CD, within_CD_of_best=bool(avg[j] - avg.min() <= CD)))
        acc = g.pivot(index="run", columns="model", values="accuracy"); wp = []
        for m in BASE:
            d = acc["RFRKM-final"] - acc[m]
            with warnings.catch_warnings():
                warnings.simplefilter("ignore"); wp.append(wilcoxon(d, zero_method="wilcox").pvalue if (d != 0).any() else 1.0)
        adj = holm(wp)
        for m, pv_, pa in zip(BASE, wp, adj):
            d = acc["RFRKM-final"] - acc[m]; wil.append(dict(**tag, ref="RFRKM-final", other=m, mean_diff_acc=d.mean(), wins=int((d > 0).sum()), ties=int((d == 0).sum()), losses=int((d < 0).sum()), wilcoxon_p=pv_, holm_p_7=pa, significant_after_holm_005=bool(pa < 0.05)))
        for refm in ("RFRKM-final", "RFRKM", "RFRKM-scaled"):
            for m in [x for x in BASE + ["RFRKM", "RFRKM-scaled", "RFRKM-final"] if x != refm]:
                d = (acc[refm] - acc[m]).values; bs = np.array([d[rng.randint(0, N, N)].mean() for _ in range(10000)])
                boot.append(dict(**tag, ref=refm, other=m, unit="blocks (magnification x split)", mean_diff_acc=d.mean(), ci95_lo=np.percentile(bs, 2.5), ci95_hi=np.percentile(bs, 97.5)))
    for name, rows in (("stats_breakhis_friedman", fr), ("stats_breakhis_posthoc", wil), ("stats_breakhis_bootstrap", boot), ("stats_breakhis_cd", cd)): pd.DataFrame(rows).to_csv(f"{ROOT}/results/{name}.csv", index=False)
    pd.set_option("display.width", 220)
    for (p, b), g in sp.reset_index().groupby(["protocol", "backbone"]): print(f"\n== {p} / {b}"); print(g[["model", "accuracy_mean", "accuracy_std", "roc_auc_mean", "mcc_mean", "n_runs"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
