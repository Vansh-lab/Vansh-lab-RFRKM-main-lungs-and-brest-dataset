"""Lung helpers for build_paper.py: @@lg...@@ placeholders (numbers) and @@TABLE|LUNG_...@@ (tables), all read from results/*.csv.
Protocol: frozen ImageNet features, our own 35/35/30 split (seeds 42/70/165), positive class = cancerous. Teacher/distilled features are not used (would leak)."""
import os
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); RES = f"{ROOT}/results"
BASE = ["SVM-RBF", "SVM-linear", "LogReg", "RandomForest", "KNN", "Ridge", "RVFL"]
BBN = {"resnet50": "ResNet-50", "efficientnet_b0": "EfficientNet-B0", "densenet121": "DenseNet-121"}
R = lambda f: pd.read_csv(f"{RES}/{f}")
S = CH = CD = WL = FR = BT = VER = None
def _load():  # lazy: Lung CSVs exist only after the chain + run_lung_post.sh; build_paper may import this module earlier
    global S, CH, CD, WL, FR, BT, VER
    if S is not None: return
    S = R("Lung_summary.csv"); CH = R("Lung_rfrkm_choice.csv"); CD = R("stats_lung_cd.csv"); WL = R("stats_lung_posthoc.csv"); FR = R("stats_lung_friedman.csv"); BT = R("stats_lung_bootstrap_seed42.csv")
    try:
        import json; VER = json.load(open(f"{RES}/lung_verify_listdir.json"))
    except Exception: VER = {}
PM = lambda m, s, d=2: f"{m:.{d}f}$\\pm${s:.{d}f}"


def row(b, m): return S[(S.backbone == b) & (S.model == m)].iloc[0]
def bestbase(b): return max(BASE, key=lambda x: row(b, x).accuracy_mean)
def pos(b): a = row(b, "RFRKM-final").accuracy_mean; return 1 + sum(row(b, x).accuracy_mean > a for x in BASE)


def resolve(key):
    _load()
    k = key.split("|"); kind, a = k[0], k[1:]
    if kind in ("lgacc", "lgaccm", "lgauc", "lgmcc", "lgf1", "lgbacc"):
        b, m = a; r = row(b, m)
        return {"lgacc": PM(r.accuracy_mean, r.accuracy_std), "lgaccm": f"{r.accuracy_mean:.2f}", "lgauc": f"{r.roc_auc_mean:.4f}", "lgmcc": f"{r.mcc_mean:.3f}", "lgf1": f"{r.f1_mean:.2f}", "lgbacc": f"{r.balanced_acc_mean:.2f}"}[kind]
    if kind == "lgbest": return bestbase(a[0])
    if kind == "lgbestacc": return f"{row(a[0], bestbase(a[0])).accuracy_mean:.2f}"
    if kind == "lgpos": return str(pos(a[0]))
    if kind == "lgchoice": b = a[0]; g = CH[CH.backbone == b]; return f"{int((g.picked == 'RFRKM-scaled').sum())}/{len(g)}"
    if kind == "lgdiff": b, m, o = a; r = BT[(BT.backbone == b) & (BT.ref == m) & (BT.other == o)].iloc[0]; return _m(f"{r.mean_diff_acc:+.2f}")
    if kind == "lgci": b, m, o = a; r = BT[(BT.backbone == b) & (BT.ref == m) & (BT.other == o)].iloc[0]; return _m(f"[{r.ci95_lo:+.2f}, {r.ci95_hi:+.2f}]")
    if kind == "lgfried": return f"{FR.friedman_p.iloc[0]:.4f}" if FR.friedman_p.iloc[0] >= 1e-4 else "$<$0.0001"
    if kind == "lgcd": return f"{CD.CD_alpha05.iloc[0]:.2f}"
    if kind == "lgrank": return f"{CD[CD.model == a[0]].avg_rank.iloc[0]:.2f}"
    if kind == "lgnsig": g = WL[WL.significant_after_holm_005 & (WL.mean_diff_acc > 0)]; return str(len(g))
    if kind == "lgsigbeat": g = WL[WL.significant_after_holm_005 & (WL.mean_diff_acc > 0)]; return ", ".join(g.other) or "none"
    if kind == "lgsigworse": return str(int((WL.significant_after_holm_005 & (WL.mean_diff_acc < 0)).sum()))
    if kind == "lgver":  # teacher fingerprint test numbers
        if not VER: return "n/a"
        w = a[0]; return {"tn": str(VER["tn"]), "fp": str(VER["fp"]), "fn": str(VER["fn"]), "tp": str(VER["tp"]), "loss": f"{VER['loss']:.4f}", "auc": f"{VER['auc']:.4f}",
                          "nbtn": str(VER["notebook"]["tn"]), "nbfp": str(VER["notebook"]["fp"]), "nbfn": str(VER["notebook"]["fn"]), "nbtp": str(VER["notebook"]["tp"]), "nbloss": f"{VER['notebook']['loss']:.4f}", "nbauc": f"{VER['notebook']['auc']:.4f}"}[w]
    if kind == "lgrep":  # a reported value from the Distill-FusionNet PDF
        pr = R("Lung_paper_reported.csv"); r = pr[pr['item'].str.contains(a[0])]; return f"{r.value.iloc[0]:.2f}" if len(r) and pd.notna(r.value.iloc[0]) else "n/a"
    if kind == "lgnb":  # notebook teacher accuracy for a backbone key (resnet50/efficientnet_b0/densenet121)
        nb = R("Lung_notebook_output.csv"); name = {"resnet50": "ResNet50", "efficientnet_b0": "EfficientNetB0", "densenet121": "DenseNet121"}[a[0]]; r = nb[nb.model == name]; return f"{100 * r.test_acc.iloc[0]:.2f}"
    if kind in ("lgdiffbest", "lgcibest"):  # seed-42 paired bootstrap: RFRKM-final minus the baseline with the best 3-seed mean accuracy on this backbone
        b = a[0]; r = BT[(BT.backbone == b) & (BT.ref == "RFRKM-final") & (BT.other == bestbase(b))].iloc[0]
        return _m(f"{r.mean_diff_acc:+.2f}" if kind == "lgdiffbest" else f"[{r.ci95_lo:+.2f}, {r.ci95_hi:+.2f}]")
    if kind in ("lgminacc", "lgmaxacc"):  # range of the 3-seed mean accuracy over the eight distinct models (RFRKM-final + 7 baselines) and the three backbones
        v = [row(b, m).accuracy_mean for b in BBN for m in ["RFRKM-final"] + BASE]; return f"{(min(v) if kind == 'lgminacc' else max(v)):.2f}"
    if kind == "lgnbrange":  # range of the notebooks' fine-tuned teacher test accuracies (notebook 01 outputs), a[0] in {min, max}
        nb = R("Lung_notebook_output.csv"); nb = nb[nb.notebook.str.startswith("01")]; v = 100 * nb.test_acc; return f"{(v.min() if a[0] == 'min' else v.max()):.2f}"
    if kind == "lgdup":  # hash-based duplicate check (results/lung_duplicates.csv): a = [seed, field]
        D = R("lung_duplicates.csv"); r = D[D.seed == int(a[0])].iloc[0]
        f = {"n_test": r.n_test, "exact": r.exact_dup_test_images_in_trainval, "near": r.near_dup_test_images_hamming_le8, "nearpct": r.near_dup_fraction_pct, "minham": r.min_hamming,
             "agree": r.near_dup_nearest_label_agrees, "conflict": r.near_dup_nearest_label_conflicts}[a[1]]
        return f"{f:.2f}" if a[1] == "nearpct" else _n(int(f))
    if kind == "lgduprange":  # range over the three split seeds: a = [exact|near|exactpct|nearpct, min|max]
        D = R("lung_duplicates.csv"); v = {"exact": D.exact_dup_test_images_in_trainval, "near": D.near_dup_test_images_hamming_le8, "nearpct": D.near_dup_fraction_pct, "exactpct": 100 * D.exact_dup_test_images_in_trainval / D.n_test}[a[0]]
        x = v.min() if a[1] == "min" else v.max(); return f"{x:.1f}" if a[0].endswith("pct") else _n(int(x))
    if kind in ("lgcl", "lgclm", "lgcldiff"):  # post-hoc clean-subset accuracy: a = [backbone, model]
        C = R("Lung_clean_summary.csv"); r = C[(C.backbone == a[0]) & (C.model == a[1])].iloc[0]
        return {"lgcl": PM(r.acc_clean_mean, r.acc_clean_std), "lgclm": f"{r.acc_clean_mean:.2f}", "lgcldiff": _m(f"{r.acc_clean_mean - r.acc_full_mean:+.2f}")}[kind]
    if kind in ("lgclmin", "lgclmax"):  # range of the clean-subset mean accuracy over the eight distinct models and three backbones
        C = R("Lung_clean_summary.csv"); v = C[C.model.isin(["RFRKM-final"] + BASE)].acc_clean_mean; return f"{(v.min() if kind == 'lgclmin' else v.max()):.2f}"
    if kind == "lgnclean":  # number of clean test images for a split seed (a[0]) and of near-duplicate test images
        C = R("Lung_clean_runs.csv"); r = C[C.seed == int(a[0])].iloc[0]; return _n(int(r.n_clean))
    if kind == "lgclrank": S2 = R("Lung_clean_stats.csv"); return f"{S2[S2.model == a[0]].avg_rank_clean.iloc[0]:.2f}"
    if kind == "lgclp": S2 = R("Lung_clean_stats.csv"); p = S2.friedman_p.iloc[0]; return f"{p:.4f}" if p >= 1e-4 else "$<$0.0001"
    if kind == "lgdupds":  # dataset-level exact duplicates (results/lung_duplicates_dataset.csv)
        D = R("lung_duplicates_dataset.csv").iloc[0]; return _n(int(D[{"n": "n_images", "uniq": "n_unique_md5", "inDup": "n_images_in_exact_duplicate_groups", "groups": "n_exact_duplicate_groups", "cross": "n_groups_spanning_both_classes"}[a[0]]]))
    raise KeyError(key)


def _n(v): return f"{v:,}".replace(",", "{,}")
def _m(t): return t.replace("-", "$-$")  # typographic minus in text mode
def _bold(t, on): return f"\\textbf{{{t}}}" if on else t


def table(name):
    _load()
    if name == "LUNG_MAIN":
        models = ["RFRKM", "RFRKM-scaled", "RFRKM-final"] + BASE; bbs = ["resnet50", "efficientnet_b0", "densenet121"]
        L = ["\\begin{table*}[t]", "\\centering", "\\caption{Lung cancer (frozen ImageNet features, our own 35/35/30 stratified split; mean$\\pm$std over seeds 42, 70, 165). Positive class = cancerous. Bold = highest mean accuracy (2 decimals, ties all bold) among the nine distinct models in that column; RFRKM-final is a per-run choice between the two RFRKM rows and is not bolded. AUC to 4 decimals. These are NOT the Distill-FusionNet teacher/distilled numbers (different split, fully trained networks; see Table~\\ref{tab:lung_rep}).}", "\\label{tab:lung_main}", "\\scriptsize",
             "\\begin{tabular}{l" + "cc" * 3 + "}", "\\toprule", "Model & " + " & ".join(f"\\multicolumn{{2}}{{c}}{{{BBN[b]}}}" for b in bbs) + " \\\\", " & " + " & ".join("Acc (\\%) & AUC" for _ in bbs) + " \\\\", "\\midrule"]
        best = {b: max(round(row(b, x).accuracy_mean, 2) for x in ["RFRKM", "RFRKM-scaled"] + BASE) for b in bbs}  # bold every model tied at the best displayed (2-decimal) mean
        for m in models:
            cells = []
            for b in bbs: r = row(b, m); cells += [_bold(PM(r.accuracy_mean, r.accuracy_std), m != "RFRKM-final" and round(r.accuracy_mean, 2) == best[b]), f"{r.roc_auc_mean:.4f}"]
            L.append(("\\midrule\n" if m == "SVM-RBF" else "") + f"{m} & " + " & ".join(cells) + " \\\\")
        return "\n".join(L + ["\\bottomrule", "\\end{tabular}", "\\end{table*}"])
    if name == "LUNG_REP":
        nb = R("Lung_notebook_output.csv"); nb = nb[nb.notebook.str.startswith("01")]
        L = ["\\begin{table}[t]", "\\centering", "\\caption{Lung: numbers reported in the Distill-FusionNet material (fully trained/distilled networks on \\emph{their} split) next to our frozen-feature RFRKM-final (our split). Not like-for-like.}", "\\label{tab:lung_rep}", "\\scriptsize",
             "\\begin{tabular}{lll}", "\\toprule", "Label & Model / setting & Test acc (\\%) \\\\", "\\midrule"]
        for _, r in nb.iterrows(): L.append(f"notebook\\_output & {r.model} (fine-tuned) & {100 * r.test_acc:.2f} \\\\")
        pr = R("Lung_paper_reported.csv"); d = pr[pr['item'].str.contains("distilled student")]
        if len(d): L.append(f"reported\\_in\\_paper & distilled student (paper) & {d.value.iloc[0]:.2f} \\\\")
        L.append("\\midrule")
        for b in ["resnet50", "efficientnet_b0", "densenet121"]: L.append(f"our\\_run & RFRKM-final, frozen {BBN[b]} & {row(b, 'RFRKM-final').accuracy_mean:.2f} \\\\")
        return "\n".join(L + ["\\bottomrule", "\\end{tabular}", "\\end{table}"])
    if name == "LUNG_CLEAN":
        C = R("Lung_clean_summary.csv"); bbs = ["resnet50", "efficientnet_b0", "densenet121"]; models = ["RFRKM-final"] + BASE; cr = lambda b, m: C[(C.backbone == b) & (C.model == m)].iloc[0]
        bf = {b: max(round(cr(b, m).acc_full_mean, 2) for m in models) for b in bbs}; bc = {b: max(round(cr(b, m).acc_clean_mean, 2) for m in models) for b in bbs}
        L = ["\\begin{table*}[t]", "\\centering", "\\caption{Lung, \\emph{post-hoc} sensitivity analysis: mean accuracy (\\%) over seeds 42, 70, 165 on the full test part (Full) and on the clean subset (Clean), i.e. the test images without an exact or near duplicate (16$\\times$16 average hash, Hamming $\\le 8$) among the train and validation images of the same split. The saved predictions are re-scored on the subset; nothing is re-tuned, and the full-test numbers of Table~\\ref{tab:lung_main} remain the primary results. Bold = highest 2-decimal mean in the column.}",
             "\\label{tab:lung_clean}", "\\scriptsize", "\\begin{tabular}{l" + "cc" * 3 + "}", "\\toprule", "Model & " + " & ".join(f"\\multicolumn{{2}}{{c}}{{{BBN[b]}}}" for b in bbs) + " \\\\", " & " + " & ".join("Full & Clean" for _ in bbs) + " \\\\", "\\midrule"]
        for m in models:
            cells = []
            for b in bbs: r = cr(b, m); cells += [_bold(f"{r.acc_full_mean:.2f}", round(r.acc_full_mean, 2) == bf[b]), _bold(f"{r.acc_clean_mean:.2f}", round(r.acc_clean_mean, 2) == bc[b])]
            L.append(("\\midrule\n" if m == "SVM-RBF" else "") + f"{m} & " + " & ".join(cells) + " \\\\")
        nt = {b: (cr(b, "RFRKM-final").n_clean_mean) for b in bbs}
        L += ["\\midrule", "Test images (mean over seeds) & " + " & ".join(f"{_n(5239)} & {_n(int(round(nt[b])))}" for b in bbs) + " \\\\"]
        return "\n".join(L + ["\\bottomrule", "\\end{tabular}", "\\end{table*}"])
    raise KeyError(name)
