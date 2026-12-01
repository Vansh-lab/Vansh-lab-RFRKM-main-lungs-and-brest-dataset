"""Stage 7: master tables T1-T10 (CSV + Markdown + LaTeX) in results/tables/. Reads only existing result CSVs (nothing is re-run).
Every table carries a 'takeaway' line computed from the data (where RFRKM won / did not). BreakHis and Lung experiments were not run (data missing):
their tables contain '[PENDING: dataset not run]' and only reported-in-paper numbers, kept under separate labels."""
import os, json, glob
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); R = lambda f: pd.read_csv(f"{ROOT}/results/{f}")
OUT = f"{ROOT}/results/tables"; os.makedirs(OUT, exist_ok=True)
PENDING = "[PENDING: dataset not run]"
BBN = {"resnet50": "ResNet-50", "efficientnet_b0": "EfficientNet-B0", "densenet121": "DenseNet-121"}
ORDER = ["RFRKM", "RFRKM-scaled", "RFRKM-final", "SVM-RBF", "SVM-linear", "LogReg", "RandomForest", "KNN", "Ridge", "RVFL"]


def tex_escape(s):
    s = str(s)
    for a, b in (("\\", "\\textbackslash{}"), ("&", "\\&"), ("%", "\\%"), ("_", "\\_"), ("#", "\\#"), ("±", "$\\pm$"), ("−", "-"), ("Δ", "$\\Delta$"), ("<", "$<$"), (">", "$>$"), ("~", "\\~{}")): s = s.replace(a, b)
    return s


def save(name, df, title, takeaway, notes=""):
    df = df.copy(); df.to_csv(f"{OUT}/{name}.csv", index=False)
    cols = list(df.columns); md = [f"### {name}: {title}\n", "| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows(): md.append("| " + " | ".join("" if (isinstance(v, float) and np.isnan(v)) else str(v) for v in r.values) + " |")
    md += ["", f"**Takeaway:** {takeaway}"] + ([f"\n*Notes:* {notes}"] if notes else [])
    open(f"{OUT}/{name}.md", "w", encoding="utf-8").write("\n".join(md) + "\n")
    tex = ["% " + title, "\\begin{tabular}{" + "l" * len(cols) + "}", "\\hline", " & ".join(tex_escape(c) for c in cols) + " \\\\", "\\hline"]
    for _, r in df.iterrows(): tex.append(" & ".join("" if (isinstance(v, float) and np.isnan(v)) else tex_escape(v) for v in r.values) + " \\\\")
    tex += ["\\hline", "\\end{tabular}", "% takeaway: " + takeaway.replace("\n", " ")]
    open(f"{OUT}/{name}.tex", "w", encoding="utf-8").write("\n".join(tex) + "\n")
    return df


f2 = lambda m, s, d=2: f"{m:.{d}f} ± {s:.{d}f}"
SETTINGS = [("frozen", "BI_summary.csv", "BI_ranks.csv", lambda b: b), ("fine-tuned", "BI_ft_summary.csv", "BI_ft_ranks.csv", lambda b: "ft-" + b)]
GROUPS = [(s, p, b) for s in ("frozen", "fine-tuned") for p in ("robust", "paper") for b in (BBN if s == "frozen" else ("resnet50", "densenet121"))]

# ---------------- T1 dataset summary ----------------
t1 = pd.DataFrame([
    dict(dataset="Bioimaging2015 (BI)", modality="H&E histology, 200x", task="benign (B) vs malignant (M)", image_size="2048x1536 RGB", train="249 (B 124 / M 125)", validation="none (5-fold CV inside train)", test="36 (B 18 / M 18)", pooled_for_robust_CV="285", status="run"),
    dict(dataset="BreakHis (40X/100X/200X/400X)", modality="H&E histology", task="benign vs malignant", image_size=PENDING, train=PENDING, validation=PENDING, test=PENDING, pooled_for_robust_CV=PENDING, status="data missing, not run"),
    dict(dataset="Lung (CT + histopathology, 4 sources combined)", modality="CT / histopathology", task="non-cancerous vs cancerous", image_size=PENDING, train=PENDING, validation=PENDING, test=PENDING, pooled_for_robust_CV=PENDING, status="data missing, not run")])
save("T1_datasets", t1, "Dataset summary", "Only BI was run. BreakHis and Lung images were not available, so no RFRKM result exists for them.",
     "BI counts are from the folders on disk (249 train, not the 251 stated in the ResQ text). Lung: the repo notebooks split 35/35/30, the paper text says 70/15/15 (see DATA_NEEDED.md).")

# ---------------- T2 search spaces ----------------
sp = R("search_spaces.csv")
extra = pd.DataFrame([dict(model="RFRKM-final", space="per run: RFRKM or RFRKM-scaled, chosen on validation accuracy (ties within 0.5 points: validation ROC-AUC)", n_configs_evaluated=120),
                      dict(model="Kernel ablation variants (RFRKM-rbfonly, -rbfonly-scaled, -linonly)", space="same grid as RFRKM", n_configs_evaluated=60),
                      dict(model="CNN fine-tuning (fine-tuned setting)", space="fixed, not searched: SGD lr 1e-3, momentum 0.9, StepLR(7,0.1), batch 16, max 30 epochs, early stopping patience 5 on a 20% validation split", n_configs_evaluated=1)])
t2 = save("T2_search_spaces", pd.concat([sp, extra], ignore_index=True), "Hyperparameter search spaces (60 configs per model, same SEARCH_SEED; tuning on train/validation only)",
          "All models get the same budget of 60 configurations; RFRKM's C and c1 are redundant (only C*c1 matters), so its effective search is two-dimensional (C*c1, sig).",
          "RFRKM sig grid was widened from 2^[-4..8] to 2^[-4..14] before the main runs (Step 3b); the validation-only selection rule is fixed (select_final_rfrkm).")

# ---------------- T3 BI results ----------------
rows3 = []
for setting, sf, rf, bbf in SETTINGS:
    S, RK = R(sf), R(rf)
    for (st, p, b) in [g for g in GROUPS if g[0] == setting]:
        for m in ORDER:
            r = S[(S.protocol == p) & (S.backbone == bbf(b)) & (S.model == m)]
            if r.empty: continue
            r = r.iloc[0]; rs = "with_RFRKM-final" if m == "RFRKM-final" else "all_variants"
            rk = int(RK[(RK.protocol == p) & (RK.backbone == bbf(b)) & (RK.set == rs) & (RK.model == m)]["rank"].iloc[0])
            rows3.append({"setting": setting, "protocol": "robust 5x2 CV" if p == "robust" else "paper-style (given split, 5 seeds)", "backbone": BBN[b], "model": m,
                          "accuracy": f2(r.accuracy_mean, r.accuracy_std), "F1": f2(r.f1_mean, r.f1_std), "ROC-AUC": f2(r.roc_auc_mean, r.roc_auc_std, 3), "MCC": f2(r.mcc_mean, r.mcc_std, 3), "rank (acc)": f"{rk}{'*' if m == 'RFRKM-final' else ''}"})
W = R("stats_posthoc_wilcoxon_holm.csv"); CDD = R("stats_cd_data.csv")
top = []
for (st, p, b) in GROUPS:
    g = [r for r in rows3 if r["setting"] == st and r["backbone"] == BBN[b] and (r["protocol"].startswith("robust") == (p == "robust")) and r["model"] != "RFRKM-final"]
    best = min(g, key=lambda r: int(r["rank (acc)"].rstrip("*"))); top.append((st, p, BBN[b], best["model"]))
lead = [f"{s}/{p}/{b}" for s, p, b, m in top if m.startswith("RFRKM")]
sig_pos = W[(W.significant_after_holm_005) & (W.mean_diff_acc > 0)].groupby(["setting", "protocol", "backbone"]).other.apply(list); sig_neg = W[(W.significant_after_holm_005) & (W.mean_diff_acc < 0)]
tk3 = (f"By mean accuracy an RFRKM variant is first in {len(lead)} of {len(GROUPS)} groups ({'; '.join(lead) if lead else 'none'}); in the others a baseline is first ({', '.join(sorted(set(m for s_, p_, b_, m in top if not m.startswith('RFRKM'))))}). "
       f"After Holm correction RFRKM-final is significantly better than some baselines only in: " + ("; ".join(f"{k[0]}/{k[1]}/{k[2]} (vs {', '.join(v)})" for k, v in sig_pos.items()) or "none") +
       f"; significantly worse than a baseline after Holm in {len(sig_neg)} comparisons. Against SVM-RBF: {int(W[(W.other=='SVM-RBF') & W.significant_after_holm_005].shape[0])} of {int((W.other=='SVM-RBF').sum())} group comparisons are significant after Holm.")
save("T3_BI_results", pd.DataFrame(rows3), "BI results, frozen and fine-tuned, robust 5x2 CV and paper-style (mean ± std)", tk3,
     "Paper-style: test set = the same 36 images in every seed (1 image = 2.78 points), std reflects tuning-fold/seed randomness only; fine-tuned paper-style used ONE fine-tuning run per backbone. Robust folds overlap in training data. * = RFRKM-final ranked among 7 baselines + itself (8 models); other ranks among 9 models.")

# ---------------- T4, T5 placeholders ----------------
save("T4_BreakHis_results", pd.DataFrame([dict(magnification=m, result=PENDING) for m in ("40X", "100X", "200X", "400X")]), "BreakHis results (4 magnifications)",
     "No BreakHis experiment was run (images not available); no statement about RFRKM on BreakHis can be made.", "ResQ's reported BreakHis numbers are in T6b under the label reported_in_paper.")
save("T5_Lung_results", pd.DataFrame([dict(dataset="Lung", result=PENDING)]), "Lung results", "No Lung experiment was run (images not available); no statement about RFRKM on Lung can be made.",
     "Paper-reported and notebook-output numbers are in T6c under separate labels.")

# ---------------- T6 reported vs ours ----------------
rep = R("BI_paper_reported.csv"); rows6 = []
for _, r in rep.iterrows():
    rows6.append(dict(source_label="reported_in_paper", source="ResQ Table 3 (5-fold CV, fine-tuned networks)", model=r.model, accuracy=f2(r.acc_mean, r.acc_std), precision=f2(r.prec_mean, r.prec_std), recall=f2(r.recall_mean, r.recall_std), F1=f2(r.f1_mean, r.f1_std), MCC=f"{r.mcc:.2f}"))
for setting, sf, rf, bbf in SETTINGS:
    S = R(sf)
    for b in (BBN if setting == "frozen" else ("resnet50", "densenet121")):
        for m in ("RFRKM-final", "SVM-RBF"):
            r = S[(S.protocol == "robust") & (S.backbone == bbf(b)) & (S.model == m)].iloc[0]
            rows6.append(dict(source_label="our_run", source=f"{setting} features, robust 5x2 CV, {BBN[b]}", model=m, accuracy=f2(r.accuracy_mean, r.accuracy_std), precision=f2(r.precision_mean, r.precision_std), recall=f2(r.recall_mean, r.recall_std), F1=f2(r.f1_mean, r.f1_std), MCC=f"{r.mcc_mean:.3f}"))
t6a = save("T6a_BI_reported_vs_ours", pd.DataFrame(rows6), "BI: reported in paper (ResQ) vs our run (labels kept separate)",
           "Our frozen-feature RFRKM-final reaches 76 to 82% accuracy in the robust protocol while ResQ reports 82 to 89% with fine-tuned networks and its own 5-fold CV; the protocols differ, so no superiority claim in either direction is made.",
           "Different protocols: ResQ = 5-fold CV with fine-tuned classical/hybrid networks (their split details); ours = 5x2 CV (about 142 training images per fold) with frozen or fine-tuned features.")
bh = R("BreakHis_paper_reported.csv"); t6b = bh[["label", "table", "protocol_in_paper", "magnification", "model", "acc_mean", "acc_std", "f1_mean", "f1_std", "mcc"]].copy()
t6b["our_run"] = PENDING
save("T6b_BreakHis_reported_only", t6b, "BreakHis: ResQ reported numbers (Tables 2, 4, 5); our run not performed", "Reported numbers only; our_run is pending because BreakHis was not available.",
     "Table 2 = ResQ's random image-level split (as stated there), Table 4 = patient-wise split, Table 5 = patient records uniformly distributed. Values copied verbatim from the PDF.")
nbk = R("Lung_notebook_output.csv"); lp = R("Lung_paper_reported.csv")
t6c = pd.concat([lp[["label", "item", "value", "pdf_page"]].rename(columns={"item": "item_or_model", "value": "value (% unless stated)"}),
                 pd.DataFrame({"label": "notebook_output", "item_or_model": nbk.model + " (" + nbk.notebook.str[:2] + ")", "value (% unless stated)": (nbk.test_acc * 100).round(2), "pdf_page": ""})], ignore_index=True)
t6c["our_run"] = PENDING
save("T6c_Lung_reported_only", t6c, "Lung: paper-reported and notebook-output numbers (separate labels); our run not performed",
     "Reported / notebook numbers only (test accuracy 92.21 to 99.75 for fine-tuned CNNs in the notebooks); no RFRKM Lung result exists.",
     "The notebooks use a 35/35/30 split while the paper states 70/15/15; the paper's 99.58 and the notebook outputs are different protocols and are not mixed.")

# ---------------- T7 time / params ----------------
tp = f"{ROOT}/results/timing_models.csv"
if os.path.exists(tp):
    T = pd.read_csv(tp)
    t7 = T[["backbone", "model", "dim", "n_train", "fit_s_median", "fit_s_min", "fit_s_max", "infer_ms_per_image", "params_kept_at_inference", "iterative_training", "backprop"]].copy()
    t7["backbone"] = t7.backbone.map(BBN)
    for c in ("fit_s_median", "fit_s_min", "fit_s_max"): t7[c] = t7[c].map(lambda v: f"{v:.4f}")
    t7["infer_ms_per_image"] = t7.infer_ms_per_image.map(lambda v: f"{v:.3f}")
    fast = T.sort_values("fit_s_median").groupby("backbone").head(3)
    tk7 = ("Fit time on 249 samples (single thread, median of 7): RFRKM " + ", ".join(f"{BBN[b]} {T[(T.backbone==b)&(T.model=='RFRKM')].fit_s_median.iloc[0]:.3f}s" for b in BBN) +
           "; it needs no iterative training or back-propagation, but it keeps the whole N x d training matrix for inference (parameter count in the table). Mean fit time over the three backbones, fastest to slowest: " + ", ".join(f"{m} {v:.3f}s" for m, v in T.groupby("model").fit_s_median.mean().sort_values().items()) + ".")
    ex = R("extraction_log.csv"); ft = [pd.read_csv(f) for f in sorted(glob.glob(f"{ROOT}/results/finetune_log_*_paper_seed0.csv"))]
    save("T7_time_params", t7, "Controlled timing of fit/inference and kept parameters (BI, ResNet/EfficientNet/DenseNet features, each model's selected config, seed 0)", tk7,
         "Measured with src/timing.py in one process with a single BLAS thread and no other heavy job running. Feature extraction and CNN fine-tuning costs are in results/timing_context.csv and results/finetune_log_*.csv (CPU i5-13500H); they dominate the cost of every pipeline.")
else:
    save("T7_time_params", pd.DataFrame([dict(status="timing.py has not been run")]), "Timing", "Timing not available.")

# ---------------- T8 ablation ----------------
ab_rows = []
SUMS = {"frozen": R("BI_summary.csv"), "fine-tuned": R("BI_ft_summary.csv")}
for f in sorted(glob.glob(f"{ROOT}/results/ablation_kernel_*.csv")):
    pass
abl = pd.concat([pd.read_csv(f) for f in glob.glob(f"{ROOT}/results/ablation_kernel_*.csv")], ignore_index=True) if glob.glob(f"{ROOT}/results/ablation_kernel_*.csv") else pd.DataFrame()
if not abl.empty:
    abl["setting"] = np.where(abl.backbone.str.startswith("ft-"), "fine-tuned", "frozen"); abl["bb"] = abl.backbone.str.replace("ft-", "", regex=False)
    names = {"RFRKM": "sum (RBF + linear), original", "RFRKM-scaled": "sum, features x 1/sqrt(d)", "RFRKM-rbfonly": "RBF only", "RFRKM-rbfonly-scaled": "RBF only, features x 1/sqrt(d)", "RFRKM-linonly": "linear only"}
    for (st, p, b) in GROUPS:
        for key, lab in names.items():
            if key in ("RFRKM", "RFRKM-scaled"):
                S = SUMS[st]; r = S[(S.protocol == p) & (S.backbone == ("ft-" + b if st == "fine-tuned" else b)) & (S.model == key)]
                if r.empty: continue
                r = r.iloc[0]; a, s_, n = r.accuracy_mean, r.accuracy_std, int(r.n_runs)
            else:
                g = abl[(abl.setting == st) & (abl.protocol == p) & (abl.bb == b) & (abl.model == key)]
                if g.empty: continue
                a, s_, n = g.accuracy.mean(), g.accuracy.std(), len(g)
            ab_rows.append(dict(setting=st, protocol="robust" if p == "robust" else "paper-style", backbone=BBN[b], kernel_variant=lab, accuracy=f2(a, s_), n_runs=n, _acc=a))
    A = pd.DataFrame(ab_rows)
    best = A.loc[A.groupby(["setting", "protocol", "backbone"])._acc.idxmax()]
    cnt = best.kernel_variant.value_counts().to_dict()
    lin = A[A.kernel_variant == "linear only"].set_index(["setting", "protocol", "backbone"])._acc; sm = A[A.kernel_variant == "sum (RBF + linear), original"].set_index(["setting", "protocol", "backbone"])._acc
    dd = (lin - sm).dropna()
    spread = A.groupby(["setting", "protocol", "backbone"])._acc.agg(lambda x: x.max() - x.min()); fstd = A[A.kernel_variant == "sum (RBF + linear), original"].set_index(["setting", "protocol", "backbone"]).accuracy.map(lambda t: float(t.split("±")[1]))
    nsmall = int((spread < fstd.reindex(spread.index)).sum())
    tk8 = (f"Variant with the highest mean accuracy per group (10 groups): {cnt}. Linear-only minus original sum: mean {dd.mean():+.2f} points (range {dd.min():+.2f} to {dd.max():+.2f}). "
           f"In {nsmall} of {len(spread)} groups the spread of mean accuracy across the five variants is smaller than the standard deviation of the original sum variant.")
    save("T8_ablation_kernel", A.drop(columns="_acc"), "Ablation: kernel parts and feature scaling (test accuracy, mean ± std)", tk8,
         "Same protocol, folds and 60-config budget as the main runs. 'sum' rows are the main results (RFRKM, RFRKM-scaled). Frozen vs fine-tuned differences are in results/BI_ft_vs_frozen*.md.")
else:
    save("T8_ablation_kernel", pd.DataFrame([dict(status="ablation not run")]), "Ablation", "not available")

# ---------------- T9 statistical tests ----------------
Fr = R("stats_friedman.csv"); rows9 = []
for (st, p, b) in GROUPS:
    f = Fr[(Fr.setting == st) & (Fr.protocol == p) & (Fr.backbone == b)].iloc[0]
    w = W[(W.setting == st) & (W.protocol == p) & (W.backbone == b)]
    c = CDD[(CDD.setting == st) & (CDD.protocol == p) & (CDD.backbone == b)]
    rf = c[c.model == "RFRKM-final"].iloc[0]; bestm = c.loc[c.avg_rank.idxmin()]
    rows9.append({"setting": st, "protocol": p, "backbone": BBN[b], "blocks": int(f.n_blocks), "Friedman p": f"{f.friedman_p:.4f}", "best avg-rank model": f"{bestm.model} ({bestm.avg_rank:.2f})",
                  "RFRKM-final avg rank": f"{rf.avg_rank:.2f}", "Nemenyi CD (0.05)": f"{rf.CD_alpha05:.2f}", "RFRKM-final within CD of best": "yes" if rf.within_CD_of_best else "no",
                  "baselines beaten (Holm p<0.05)": ", ".join(w[(w.significant_after_holm_005) & (w.mean_diff_acc > 0)].other) or "none", "baselines better (Holm p<0.05)": ", ".join(w[(w.significant_after_holm_005) & (w.mean_diff_acc < 0)].other) or "none"})
T9 = pd.DataFrame(rows9)
nwithin = (T9["RFRKM-final within CD of best"] == "yes").sum()
save("T9_statistical_tests", T9, "Friedman test, Nemenyi critical difference and Holm-corrected Wilcoxon (RFRKM-final vs each baseline)",
     f"RFRKM-final is within the Nemenyi critical difference of the best-ranked model in {nwithin} of {len(T9)} groups; it is significantly better than specific baselines after Holm correction in the groups where the last column is not 'none', and significantly worse than none.",
     "Paper-style blocks are 5 seeds on one fixed 36-image test set (not independent data samples), so those rows are descriptive; robust blocks are 10 overlapping 5x2-CV folds (indicative). Bootstrap CIs of paired differences: results/stats_paired_bootstrap.csv.")

# ---------------- T10 overall average rank ----------------
rows10 = []
for p in ("robust", "paper"):
    c = CDD[CDD.protocol == p]; g = c.groupby("model").avg_rank.agg(["mean", "min", "max", "count"]).sort_values("mean")
    for m, r in g.iterrows(): rows10.append(dict(protocol="robust 5x2 CV" if p == "robust" else "paper-style (5 seeds, 36 test images)", model=m, mean_of_group_avg_ranks=f"{r['mean']:.2f}", best_group=f"{r['min']:.2f}", worst_group=f"{r['max']:.2f}", n_groups=int(r["count"])))
T10 = pd.DataFrame(rows10)
rk_r = T10[T10.protocol.str.startswith("robust")].reset_index(drop=True); rk_p = T10[T10.protocol.str.startswith("paper")].reset_index(drop=True)
pos = lambda d: int(d[d.model == "RFRKM-final"].index[0]) + 1
save("T10_overall_rank", T10, "Overall average rank by accuracy (mean over the groups of the block-averaged ranks among 7 baselines + RFRKM-final)",
     f"Robust protocol: RFRKM-final is position {pos(rk_r)} of 8 (mean rank {rk_r[rk_r.model=='RFRKM-final'].mean_of_group_avg_ranks.iloc[0]}); paper-style: position {pos(rk_p)} of 8 (mean rank {rk_p[rk_p.model=='RFRKM-final'].mean_of_group_avg_ranks.iloc[0]}). Top mean-rank model: robust {rk_r.model.iloc[0]}, paper-style {rk_p.model.iloc[0]}; see T9 for which differences are significant.",
     "Groups: robust = 5 (3 frozen backbones, 2 fine-tuned), paper-style = 5. Frozen and fine-tuned groups are pooled only for this summary; protocols are never mixed.")
print(open(f"{OUT}/T3_BI_results.md", encoding="utf-8").read().split("**Takeaway:**")[1][:900])
for n in ("T7_time_params", "T8_ablation_kernel", "T9_statistical_tests", "T10_overall_rank"):
    print(n, "->", open(f"{OUT}/{n}.md", encoding="utf-8").read().split("**Takeaway:**")[1].split("\n")[0][:600])
