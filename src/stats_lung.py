"""Statistics for Lung (frozen features, own 35/35/30 split, seeds 42/70/165). Reads results/Lung_frozen_*.csv and the saved test scores only; nothing is re-run.
Blocks for the rank test = 3 seeds x 3 backbones = 9 (the test images are reused across backbones and the seeds share training data, so blocks are NOT independent -> p-values are indicative).
Primary split = seed 42 (the notebook seed): paired bootstrap over its test images (per-image correctness, paired RFRKM-final/RFRKM/RFRKM-scaled vs each model).
Outputs: results/stats_lung_friedman.csv, stats_lung_cd.csv, stats_lung_posthoc.csv (Wilcoxon+Holm over the 9 blocks), stats_lung_bootstrap_seed42.csv."""
import os, sys, glob, warnings
import numpy as np, pandas as pd
from scipy.stats import friedmanchisquare, wilcoxon, studentized_range, rankdata
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); sys.path.insert(0, HERE)
from tuning import select_final_rfrkm
from stats import holm
BASE = ["LogReg", "RandomForest", "KNN", "Ridge", "RVFL"]
MODELS8 = BASE + ["RFRKM-final"]


def load():
    fs = [f for f in sorted(glob.glob(f"{ROOT}/results/Lung_frozen_*.csv")) if "reported" not in f and "notebook" not in f]
    df = pd.concat([pd.read_csv(f) for f in fs], ignore_index=True).drop_duplicates(["backbone", "run", "model"], keep="last")
    df = df[~df.model.astype(str).str.contains("svm", case=False, na=False)].copy(); df["src_model"] = df.model
    fin = []
    for (b, r), g in df.groupby(["backbone", "run"]):
        a, s = g[g.model == "RFRKM"], g[g.model == "RFRKM-scaled"]
        if len(a) != 1 or len(s) != 1: continue
        pick = select_final_rfrkm(a.iloc[0], s.iloc[0]); row = (a if pick == "RFRKM" else s).iloc[0].copy(); row["model"] = "RFRKM-final"; row["src_model"] = pick; fin.append(row)
    return pd.concat([df, pd.DataFrame(fin)], ignore_index=True)


def main():
    df = load(); rng = np.random.RandomState(0)
    # block = backbone x run(seed); accuracy matrix (9 x 8)
    df["block"] = df.backbone + "|" + df.run
    M = df[df.model.isin(MODELS8)].pivot(index="block", columns="model", values="accuracy")
    fr, cd, wil = [], [], []
    if not M.isna().any().any() and M.shape[0] >= 3:
        M = M[MODELS8]; N, k = M.shape; note = "blocks = 3 seeds x 3 backbones; test images reused and seeds share training data -> not independent"
        with warnings.catch_warnings():
            warnings.simplefilter("ignore"); st, pv = friedmanchisquare(*[M[c].values for c in MODELS8])
        fr.append(dict(n_blocks=N, k_models=k, friedman_chi2=st, friedman_p=pv, note=note))
        R = np.vstack([rankdata(-M.values[i]) for i in range(N)]); avg = R.mean(0); CD = studentized_range.ppf(0.95, k, np.inf) / np.sqrt(2) * np.sqrt(k * (k + 1) / (6 * N))
        for j, m in enumerate(MODELS8): cd.append(dict(n_blocks=N, k_models=k, model=m, avg_rank=avg[j], CD_alpha05=CD, within_CD_of_best=bool(avg[j] - avg.min() <= CD), note=note))
        acc = df.pivot_table(index="block", columns="model", values="accuracy").loc[M.index, MODELS8]  # complete blocks only (a block with a missing model would give NaN p-values, which holm() would turn into 0.0)
        wp = []
        for m in BASE:
            d = acc["RFRKM-final"] - acc[m]
            with warnings.catch_warnings():
                warnings.simplefilter("ignore"); wp.append(wilcoxon(d, zero_method="wilcox").pvalue if (d != 0).any() else 1.0)
        assert not np.isnan(wp).any(), "NaN Wilcoxon p-value: incomplete blocks"; adj = holm(wp)
        for m, pv_, pa in zip(BASE, wp, adj):
            d = acc["RFRKM-final"] - acc[m]; wil.append(dict(ref="RFRKM-final", other=m, n_blocks=N, mean_diff_acc=d.mean(), wins=int((d > 0).sum()), ties=int((d == 0).sum()), losses=int((d < 0).sum()), wilcoxon_p=pv_, holm_p_7=pa, significant_after_holm_005=bool(pa < 0.05), note=note))
    # paired bootstrap over the test images of seed 42 (per backbone), per-image correctness
    boot = []
    for b, g in df[df.run == "split42"].groupby("backbone"):
        corr = {}
        for m in BASE + ["RFRKM", "RFRKM-scaled", "RFRKM-final"]:
            r = g[g.model == m]
            if r.empty: continue
            z = np.load(f"{ROOT}/results/scores/Lung_frozen_{b}_split42_{r.iloc[0].src_model}.npz"); corr[m] = (z["y"] == z["pred"]).astype(float)
        if "RFRKM-final" not in corr: continue
        n = len(corr["RFRKM-final"]); idx = [rng.randint(0, n, n).astype(np.uint16) for _ in range(10000)]  # same draws as int64, 4x less memory (n < 65536)
        for refm in ("RFRKM-final", "RFRKM", "RFRKM-scaled"):
            for m in [x for x in corr if x != refm]:
                d = (corr[refm] - corr[m]) * 100; bs = np.array([d[i].mean() for i in idx])
                boot.append(dict(backbone=b, ref=refm, other=m, unit="test images (seed 42)", n_test=n, mean_diff_acc=d.mean(), ci95_lo=np.percentile(bs, 2.5), ci95_hi=np.percentile(bs, 97.5)))
    for name, rows in (("stats_lung_friedman", fr), ("stats_lung_cd", cd), ("stats_lung_posthoc", wil), ("stats_lung_bootstrap_seed42", boot)): pd.DataFrame(rows).to_csv(f"{ROOT}/results/{name}.csv", index=False)
    pd.set_option("display.width", 220)
    if cd: print(pd.DataFrame(cd)[["model", "avg_rank", "within_CD_of_best"]].to_string(index=False))
    if wil: print(pd.DataFrame(wil)[["other", "mean_diff_acc", "wins", "losses", "holm_p_7", "significant_after_holm_005"]].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
