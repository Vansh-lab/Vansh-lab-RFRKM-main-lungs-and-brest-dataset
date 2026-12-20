"""Lung tables (frozen features, own 35/35/30 split, seeds 42/70/165). Reads results/Lung_summary.csv, Lung_ranks.csv, Lung_notebook_output.csv, Lung_paper_reported.csv,
stats_lung_*.csv. Writes results/tables/TL1_Lung_results.{csv,md,tex}, TL2_Lung_reported_vs_ours.*, TL3_Lung_stats.*. Nothing is re-run."""
import os, sys
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); sys.path.insert(0, HERE)
OUT = f"{ROOT}/results/tables"; os.makedirs(OUT, exist_ok=True)


def tex_escape(s):
    s = str(s)
    for a, b in (("\\", "\\textbackslash{}"), ("&", "\\&"), ("%", "\\%"), ("_", "\\_"), ("#", "\\#"), ("±", "$\\pm$"), ("−", "-"), ("<", "$<$"), (">", "$>$")): s = s.replace(a, b)
    return s


def save(name, df, title, takeaway, notes=""):
    df = df.copy(); df.to_csv(f"{OUT}/{name}.csv", index=False)
    cols = list(df.columns); md = [f"### {name}: {title}\n", "| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows(): md.append("| " + " | ".join("" if (isinstance(v, float) and np.isnan(v)) else str(v) for v in r.values) + " |")
    md += ["", f"**Takeaway:** {takeaway}"] + ([f"\n*Notes:* {notes}"] if notes else [])
    open(f"{OUT}/{name}.md", "w", encoding="utf-8").write("\n".join(md) + "\n")
    tex = ["% " + title, "\\begin{tabular}{" + "l" * len(cols) + "}", "\\hline", " & ".join(tex_escape(c) for c in cols) + " \\\\", "\\hline"]
    for _, r in df.iterrows(): tex.append(" & ".join("" if (isinstance(v, float) and np.isnan(v)) else tex_escape(v) for v in r.values) + " \\\\")
    tex += ["\\hline", "\\end{tabular}"]
    open(f"{OUT}/{name}.tex", "w", encoding="utf-8").write("\n".join(tex) + "\n")
    return df
BBN = {"resnet50": "ResNet-50", "efficientnet_b0": "EfficientNet-B0", "densenet121": "DenseNet-121"}
BASE = ["LogReg", "RandomForest", "KNN", "Ridge", "RVFL"]
MODELS = ["RFRKM", "RFRKM-scaled", "RFRKM-final"] + BASE
R = lambda f: pd.read_csv(f"{ROOT}/results/{f}")
f2 = lambda m, s: f"{m:.2f} ± {s:.2f}"


def main():
    s = R("Lung_summary.csv")
    rows = []
    for b in ["resnet50", "efficientnet_b0", "densenet121"]:
        g = s[s.backbone == b]
        best = g[g.model.isin(MODELS)].sort_values("accuracy_mean", ascending=False).iloc[0].model
        for m in MODELS:
            r = g[g.model == m]
            if r.empty: continue
            r = r.iloc[0]; acc = f2(r.accuracy_mean, r.accuracy_std) + ("  (best)" if m == best else "")
            rows.append(dict(backbone=BBN[b], model=m, **{"accuracy (%)": acc, "balanced_acc": f"{r.balanced_acc_mean:.2f}", "F1": f"{r.f1_mean:.2f}", "ROC_AUC": f"{r.roc_auc_mean:.4f}", "MCC": f"{r.mcc_mean:.3f}", "n_seeds": int(r.n_runs)}))
    best_line = []
    for b in ["resnet50", "efficientnet_b0", "densenet121"]:
        g = s[(s.backbone == b) & s.model.isin(BASE + ["RFRKM-final"])]; top = g.sort_values("accuracy_mean", ascending=False).iloc[0]
        rf = g[g.model == "RFRKM-final"].iloc[0]; best_line.append(f"{BBN[b]}: best {top.model} {top.accuracy_mean:.2f}%, RFRKM-final {rf.accuracy_mean:.2f}%")
    save("TL1_Lung_results", pd.DataFrame(rows), "Lung (frozen ImageNet features, our own 35/35/30 split; mean ± std over seeds 42/70/165)",
         "; ".join(best_line), "Positive class = cancerous. NOT the Distill-FusionNet teacher/distilled numbers (different split; see TL2). Our split sizes match the notebooks (6111/6111/5239) but not the image assignment.")

    # reported vs ours
    nb = R("Lung_notebook_output.csv"); pr = R("Lung_paper_reported.csv"); rows = []
    for _, r in nb.iterrows():
        rows.append(dict(label="notebook_output", source=r.notebook, model=r.model, **{"test accuracy (%)": f"{100 * r.test_acc:.2f}" if r.test_acc <= 1 else f"{r.test_acc:.2f}", "F1 (%)": f"{100 * r.f1:.2f}" if pd.notna(r.f1) and r.f1 <= 1 else "", "AUC": f"{r.auc:.4f}" if pd.notna(r.auc) else ""}))
    ds = pr[pr.value.notna()]
    for _, r in ds.iterrows():
        rows.append(dict(label="reported_in_paper", source=f"Distill-FusionNet PDF p{int(r.pdf_page)}", model=r['item'], **{"test accuracy (%)": f"{r.value:.2f}", "F1 (%)": "", "AUC": ""}))
    for b in ["resnet50", "efficientnet_b0", "densenet121"]:
        g = s[(s.backbone == b) & (s.model == "RFRKM-final")].iloc[0]
        rows.append(dict(label="our_run", source="this paper (frozen features, own split, 3 seeds)", model=f"RFRKM-final, frozen {BBN[b]}", **{"test accuracy (%)": f"{g.accuracy_mean:.2f}", "F1 (%)": f"{g.f1_mean:.2f}", "AUC": f"{g.roc_auc_mean:.4f}"}))
    nbv = [100 * r.test_acc for _, r in nb[nb.notebook.str.startswith("01")].iterrows()]; ours = [s[(s.backbone == b) & (s.model == "RFRKM-final")].iloc[0].accuracy_mean for b in ["resnet50", "efficientnet_b0", "densenet121"]]
    save("TL2_Lung_reported_vs_ours", pd.DataFrame(rows), "Lung: reported numbers (Distill-FusionNet notebooks and paper, their split and fully trained/distilled CNNs) vs our frozen-feature RFRKM-final (our split). Not like-for-like.",
         f"The notebook-01 CNNs reach {min(nbv):.2f}-{max(nbv):.2f}% on the notebooks' split; our frozen-feature RFRKM-final reaches {min(ours):.2f}-{max(ours):.2f}% on our own split. Different splits and test images, so the two blocks are not comparable.", "Labels: notebook_output = printed in the repo notebooks; reported_in_paper = stated in the PDF; our_run = this study.")

    # duplicates and the post-hoc clean-subset sensitivity analysis (only if those analyses have been run)
    if os.path.exists(f"{ROOT}/results/lung_duplicates.csv"):
        d = R("lung_duplicates.csv"); ds = R("lung_duplicates_dataset.csv").iloc[0]
        rows = [dict(item=f"dataset: {int(ds.n_images)} images, {int(ds.n_unique_md5)} unique files; {int(ds.n_images_in_exact_duplicate_groups)} images in {int(ds.n_exact_duplicate_groups)} exact-duplicate groups; groups spanning both classes: {int(ds.n_groups_spanning_both_classes)}", seed="", n_test="", exact_dup_test_images="", near_dup_test_images="", near_dup_pct="", nearest_label_conflicts="")]
        rows += [dict(item="test vs train+validation", seed=int(r.seed), n_test=int(r.n_test), exact_dup_test_images=int(r.exact_dup_test_images_in_trainval), near_dup_test_images=int(r.near_dup_test_images_hamming_le8), near_dup_pct=f"{r.near_dup_fraction_pct:.2f}", nearest_label_conflicts=int(r.near_dup_nearest_label_conflicts)) for _, r in d.iterrows()]
        save("TL5_Lung_duplicates", pd.DataFrame(rows), "Lung: exact (md5) and near (16x16 average hash, Hamming <= 8) duplicates between test and train+validation images", "A sizeable share of test images has a byte-identical or near-identical, same-label copy in train+validation; the dataset has no patient identifiers, so the split cannot be made patient-wise.",
             "Hash rule identical to the BreakHis check. 'nearest_label_conflicts' = near-duplicate test images whose nearest train/val image has the other label.")
    if os.path.exists(f"{ROOT}/results/Lung_clean_summary.csv"):
        cs = R("Lung_clean_summary.csv"); rows = []
        for b in ["resnet50", "efficientnet_b0", "densenet121"]:
            for m in ["RFRKM-final"] + BASE:
                r = cs[(cs.backbone == b) & (cs.model == m)]
                if r.empty: continue
                r = r.iloc[0]; rows.append(dict(backbone=BBN[b], model=m, **{"accuracy full test (%)": f2(r.acc_full_mean, r.acc_full_std), "accuracy clean subset (%)": f2(r.acc_clean_mean, r.acc_clean_std), "mean errors in duplicate part": f"{r.errors_in_dup_part_mean:.1f}", "mean n_clean": f"{r.n_clean_mean:.0f}", "n_seeds": int(r.n_runs)}))
        save("TL6_Lung_clean_subset", pd.DataFrame(rows), "Lung, POST-HOC sensitivity: accuracy on the full test part vs on the clean subset (test images with no exact/near duplicate in train+validation)",
             "Re-scoring of the saved predictions on the clean subset; no re-tuning, the full-test results remain the primary ones.", "Mean ± std over seeds 42/70/165; clean subset = Hamming > 8 to every train/validation image.")

    # stats
    cd = R("stats_lung_cd.csv"); ph = R("stats_lung_posthoc.csv"); fr = R("stats_lung_friedman.csv"); rows = []
    if len(fr):
        rows.append(dict(quantity=f"Friedman p ({int(fr.k_models.iloc[0])} models, {int(fr.n_blocks.iloc[0])} blocks)", value=f"{fr.friedman_p.iloc[0]:.4f}"))
        rows.append(dict(quantity="Nemenyi CD (alpha 0.05)", value=f"{cd.CD_alpha05.iloc[0]:.2f}"))
        rf = cd[cd.model == "RFRKM-final"].iloc[0]; rows.append(dict(quantity=f"RFRKM-final average rank (of {int(fr.k_models.iloc[0])})", value=f"{rf.avg_rank:.2f}"))
        rows.append(dict(quantity="RFRKM-final within CD of best", value="yes" if bool(rf.within_CD_of_best) else "no"))
        sig = ph[ph.significant_after_holm_005 & (ph.mean_diff_acc > 0)]
        rows.append(dict(quantity="baselines RFRKM-final significantly beats (Holm)", value=", ".join(sig.other) if len(sig) else "none"))
        worse = ph[ph.significant_after_holm_005 & (ph.mean_diff_acc < 0)]
        rows.append(dict(quantity="baselines significantly better than RFRKM-final", value=", ".join(worse.other) if len(worse) else "none"))
    save("TL3_Lung_stats", pd.DataFrame(rows), "Lung statistics (frozen features; blocks = 3 seeds x 3 backbones = 9, not independent)",
         "Rank test over 9 non-independent blocks; see results/stats_lung_bootstrap_seed42.csv for per-image bootstrap CIs on the primary split.", "p-values are indicative (blocks share images and training data).")
    print("Lung tables written to", OUT)


if __name__ == "__main__":
    main()
