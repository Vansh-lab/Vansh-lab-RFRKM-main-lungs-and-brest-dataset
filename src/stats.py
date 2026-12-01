"""Stage 7 statistics for BI (frozen / fine-tuned x paper-style / robust x backbone). Reads existing result CSVs and saved test predictions only.

Models compared: the 7 baselines + RFRKM-final (per run, the variant chosen by tuning.select_final_rfrkm from validation numbers). RFRKM and RFRKM-scaled
are also reported individually in the paired-difference file.
Blocks: robust protocol = 10 outer folds; paper-style = 5 seeds (same 36 test images in every seed, so blocks are NOT independent samples of data).
Outputs (results/): stats_friedman.csv, stats_nemenyi_p.csv, stats_posthoc_wilcoxon_holm.csv, stats_paired_bootstrap.csv, stats_cd_data.csv
  * Friedman test on per-block accuracy; Nemenyi post-hoc (scikit-posthocs) and pairwise Wilcoxon signed-rank with Holm correction (RFRKM-final vs each baseline)
  * Paired difference RFRKM-X minus model, 95% percentile bootstrap CI (10000 resamples, seed 0):
      robust : resample the 10 folds (difference of fold accuracies)
      paper  : resample the 36 test images (per-image correctness averaged over the 5 seeds; paired)
  * Critical-difference data: average ranks and Nemenyi CD (alpha 0.05, k models, N blocks)."""
import os, sys, glob, warnings
import numpy as np, pandas as pd
from scipy.stats import friedmanchisquare, wilcoxon, studentized_range, rankdata
import scikit_posthocs as sp
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); sys.path.insert(0, HERE)
from tuning import select_final_rfrkm

BASE = ["SVM-RBF", "SVM-linear", "LogReg", "RandomForest", "KNN", "Ridge", "RVFL"]
MODELS8 = BASE + ["RFRKM-final"]


def load_all():
    parts = []
    for f in sorted(glob.glob(f"{ROOT}/results/BI_paper_*.csv")) + sorted(glob.glob(f"{ROOT}/results/BI_robust_*.csv")):
        if "reported" in f: continue
        parts.append(pd.read_csv(f))
    df = pd.concat(parts, ignore_index=True).drop_duplicates(["protocol", "backbone", "run", "model"], keep="last")
    df["setting"] = np.where(df.backbone.str.startswith("ft-"), "fine-tuned", "frozen")
    df["bb"] = df.backbone.str.replace("ft-", "", regex=False)
    df["src_model"] = df.model
    fin = []
    for (p, b, r), g in df.groupby(["protocol", "backbone", "run"]):
        a, s = g[g.model == "RFRKM"], g[g.model == "RFRKM-scaled"]
        if len(a) != 1 or len(s) != 1: continue
        pick = select_final_rfrkm(a.iloc[0], s.iloc[0]); row = (a if pick == "RFRKM" else s).iloc[0].copy()
        row["model"] = "RFRKM-final"; row["src_model"] = pick; fin.append(row)
    return pd.concat([df, pd.DataFrame(fin)], ignore_index=True)


def npz(row):
    z = np.load(f"{ROOT}/results/scores/BI_{row.protocol}_{row.backbone}_{row.run}_{row.src_model}.npz"); return z["y"], z["pred"]


def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); m = len(p); adj = np.empty(m); run = 0.0
    for k, i in enumerate(o): run = max(run, (m - k) * p[i]); adj[i] = min(1.0, run)
    return adj


def main():
    df = load_all(); rng = np.random.RandomState(0)
    fr, nem, wil, boot, cd = [], [], [], [], []
    for (setting, protocol, bb), g in df.groupby(["setting", "protocol", "bb"]):
        blocks = sorted(g.run.unique(), key=lambda s: (len(s), s))
        M = g[g.model.isin(MODELS8)].pivot(index="run", columns="model", values="accuracy").loc[blocks, MODELS8]
        if M.isna().any().any(): continue
        N, k = M.shape; tag = dict(setting=setting, protocol=protocol, backbone=bb, n_blocks=N, k_models=k)
        # Friedman
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore"); st, p = friedmanchisquare(*[M[c].values for c in MODELS8])
        except ValueError: st, p = np.nan, np.nan
        fr.append(dict(**tag, friedman_chi2=st, friedman_p=p, note="blocks are seeds on one fixed 36-image test set: not independent data samples" if protocol == "paper" else "blocks are 5x2-CV folds: overlapping training data, indicative"))
        # ranks (1 = best accuracy; ties averaged) and CD
        R = np.vstack([rankdata(-M.values[i]) for i in range(N)]); avg = R.mean(0)
        q = studentized_range.ppf(0.95, k, np.inf) / np.sqrt(2); CD = q * np.sqrt(k * (k + 1) / (6 * N))
        best = avg.min()
        for j, m in enumerate(MODELS8): cd.append(dict(**tag, model=m, avg_rank=avg[j], CD_alpha05=CD, within_CD_of_best=bool(avg[j] - best <= CD)))
        # Nemenyi
        try:
            P = sp.posthoc_nemenyi_friedman(M.values)
            for a_ in range(k):
                for b_ in range(a_ + 1, k): nem.append(dict(**tag, model_a=MODELS8[a_], model_b=MODELS8[b_], nemenyi_p=P.iloc[a_, b_]))
        except Exception as e: pass
        # paired comparisons for RFRKM-final (and the two variants) vs every other model
        acc = g.pivot(index="run", columns="model", values="accuracy").loc[blocks]
        wp, others = [], [m for m in BASE]
        for m in others:
            d = acc["RFRKM-final"] - acc[m]
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore"); pv = wilcoxon(d, zero_method="wilcox").pvalue if (d != 0).any() else 1.0
            except ValueError: pv = np.nan
            wp.append(pv)
        adj = holm(np.nan_to_num(wp, nan=1.0))
        for m, pv, pa in zip(others, wp, adj):
            d = acc["RFRKM-final"] - acc[m]
            wil.append(dict(**tag, ref="RFRKM-final", other=m, mean_diff_acc=d.mean(), wins=int((d > 0).sum()), ties=int((d == 0).sum()), losses=int((d < 0).sum()), wilcoxon_p=pv, holm_p_7_comparisons=pa,
                            significant_after_holm_005=bool(pa < 0.05)))
        # paired bootstrap CI
        if protocol == "robust":
            for refm in ("RFRKM-final", "RFRKM", "RFRKM-scaled"):
                for m in [x for x in BASE + ["RFRKM", "RFRKM-scaled", "RFRKM-final"] if x != refm]:
                    d = (acc[refm] - acc[m]).values; bs = np.array([d[rng.randint(0, N, N)].mean() for _ in range(10000)])
                    boot.append(dict(**tag, ref=refm, other=m, unit="folds", mean_diff_acc=d.mean(), ci95_lo=np.percentile(bs, 2.5), ci95_hi=np.percentile(bs, 97.5)))
        else:
            corr = {}
            for m in BASE + ["RFRKM", "RFRKM-scaled", "RFRKM-final"]:
                cs = []
                for r in blocks:
                    row = g[(g.run == r) & (g.model == m)].iloc[0]; y, pr = npz(row); cs.append((y == pr).astype(float))
                corr[m] = np.mean(cs, axis=0)
            n_img = len(next(iter(corr.values())))
            for refm in ("RFRKM-final", "RFRKM", "RFRKM-scaled"):
                for m in [x for x in corr if x != refm]:
                    d = (corr[refm] - corr[m]) * 100; bs = np.array([d[rng.randint(0, n_img, n_img)].mean() for _ in range(10000)])
                    boot.append(dict(**tag, ref=refm, other=m, unit="test images", mean_diff_acc=d.mean(), ci95_lo=np.percentile(bs, 2.5), ci95_hi=np.percentile(bs, 97.5)))
    for name, rows in (("stats_friedman", fr), ("stats_nemenyi_p", nem), ("stats_posthoc_wilcoxon_holm", wil), ("stats_paired_bootstrap", boot), ("stats_cd_data", cd)):
        pd.DataFrame(rows).to_csv(f"{ROOT}/results/{name}.csv", index=False)
    pd.set_option("display.width", 220)
    print(pd.DataFrame(fr)[["setting", "protocol", "backbone", "n_blocks", "friedman_chi2", "friedman_p"]].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
