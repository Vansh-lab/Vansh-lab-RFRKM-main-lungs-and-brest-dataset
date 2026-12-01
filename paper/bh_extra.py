"""BreakHis helpers for build_paper.py: placeholders @@bh...|args@@ (numbers) and @@TABLE|BH_...@@ (tables), all read from results/*.csv (nothing typed by hand).
Protocol names: patient (patient-wise 3:1:1, zero patient overlap), image (random image-level 3:1:1, patients overlap).
Backbone names: resnet50, efficientnet_b0, densenet121, ft-resnet50."""
import os, json
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); RES = f"{ROOT}/results"
BASE = ["SVM-RBF", "SVM-linear", "LogReg", "RandomForest", "KNN", "Ridge", "RVFL"]
BBN = {"resnet50": "ResNet-50", "efficientnet_b0": "EfficientNet-B0", "densenet121": "DenseNet-121", "ft-resnet50": "fine-tuned ResNet-50"}
MAGS = ["40X", "100X", "200X", "400X"]
R = lambda f: pd.read_csv(f"{RES}/{f}")
SP, SM = R("BreakHis_summary_pooled.csv"), R("BreakHis_summary.csv")
FR, WL, BT, CDX = R("stats_breakhis_friedman.csv"), R("stats_breakhis_posthoc.csv"), R("stats_breakhis_bootstrap.csv"), R("stats_breakhis_cd.csv")
CH, DUP, TIM = R("BreakHis_rfrkm_choice.csv"), R("breakhis_duplicates.csv"), R("timing_breakhis.csv")
ABF, ABT = R("ablation_breakhis_frozen.csv"), R("ablation_breakhis_ft.csv"); REP = R("BreakHis_paper_reported.csv")
PM = lambda m, s, d=2: f"{m:.{d}f}$\\pm${s:.{d}f}"


def pooled(p, b, m): return SP[(SP.protocol == p) & (SP.backbone == b) & (SP.model == m)].iloc[0]
def permag(p, b, mag, m): return SM[(SM.protocol == p) & (SM.backbone == b) & (SM.mag == mag) & (SM.model == m)].iloc[0]
def best_base(p, b): return max(BASE, key=lambda x: pooled(p, b, x).accuracy_mean)
def pos(p, b): a = pooled(p, b, "RFRKM-final").accuracy_mean; return 1 + sum(pooled(p, b, x).accuracy_mean > a for x in BASE)


def resolve(key):
    k = key.split("|"); kind, a = k[0], k[1:]
    if kind in ("bhacc", "bhaccm", "bhauc", "bhmcc", "bhf1"):
        p, b, m = a; r = pooled(p, b, m)
        return {"bhacc": PM(r.accuracy_mean, r.accuracy_std), "bhaccm": f"{r.accuracy_mean:.2f}", "bhauc": f"{r.roc_auc_mean:.3f}", "bhmcc": f"{r.mcc_mean:.3f}", "bhf1": f"{r.f1_mean:.2f}"}[kind]
    if kind == "bhbest": return best_base(*a)
    if kind == "bhbestacc": p, b = a; return f"{pooled(p, b, best_base(p, b)).accuracy_mean:.2f}"
    if kind == "bhpos": return str(pos(*a))
    if kind == "bhdiff": p, b, m, o = a; r = BT[(BT.protocol == p) & (BT.backbone == b) & (BT.ref == m) & (BT.other == o)].iloc[0]; return f"{r.mean_diff_acc:+.2f}"
    if kind == "bhci": p, b, m, o = a; r = BT[(BT.protocol == p) & (BT.backbone == b) & (BT.ref == m) & (BT.other == o)].iloc[0]; return f"[{r.ci95_lo:+.2f}, {r.ci95_hi:+.2f}]"
    if kind in ("bhholm", "bhwins", "bhrawp"):
        p, b, o = a; r = WL[(WL.protocol == p) & (WL.backbone == b) & (WL.other == o)].iloc[0]
        return {"bhholm": f"{r.holm_p_7:.3f}", "bhrawp": f"{r.wilcoxon_p:.3f}", "bhwins": f"{int(r.wins)}/{int(r.ties)}/{int(r.losses)}"}[kind]
    if kind == "bhnsig": p, b = a; g = WL[(WL.protocol == p) & (WL.backbone == b)]; return str(int((g.significant_after_holm_005 & (g.mean_diff_acc > 0)).sum()))
    if kind == "bhsigbeat": p, b = a; g = WL[(WL.protocol == p) & (WL.backbone == b)]; return ", ".join(g[g.significant_after_holm_005 & (g.mean_diff_acc > 0)].other) or "none"
    if kind == "bhsigworse": p, b = a; g = WL[(WL.protocol == p) & (WL.backbone == b)]; return str(int((g.significant_after_holm_005 & (g.mean_diff_acc < 0)).sum()))
    if kind == "bhfried": p, b = a; v = FR[(FR.protocol == p) & (FR.backbone == b)].friedman_p.iloc[0]; return f"{v:.4f}" if v >= 1e-4 else "$<$0.0001"
    if kind == "bhcd": p, b = a; return f"{CDX[(CDX.protocol == p) & (CDX.backbone == b)].CD_alpha05.iloc[0]:.2f}"
    if kind == "bhavgrank": p, b, m = a; return f"{CDX[(CDX.protocol == p) & (CDX.backbone == b) & (CDX.model == m)].avg_rank.iloc[0]:.2f}"
    if kind == "bhdup":
        p, what = a; g = DUP[DUP.protocol == p]
        return {"exact": str(int(g.exact_dup_test_vs_trainval.sum())), "near": str(int(g.near_dup_test_images_hamming_le8.sum())), "nearmax": str(int(g.near_dup_test_images_hamming_le8.max())),
                "patov": str(int(g.patients_overlapping_test_vs_trainval.sum())), "ntest": str(int(g.n_test.sum())), "runs": str(len(g)), "patovmax": str(int(g.patients_overlapping_test_vs_trainval.max()))}[what]
    if kind == "bhchoice": p, b = a; g = CH[(CH.protocol == p) & (CH.backbone == b)]; return f"{int((g.picked == 'RFRKM-scaled').sum())}/{len(g)}"
    if kind == "bhft": mag, m = a; return f"{permag('patient', 'ft-resnet50', mag, m).accuracy_mean:.2f}"
    if kind == "bhmag": p, b, mag, m = a; r = permag(p, b, mag, m); return PM(r.accuracy_mean, r.accuracy_std)
    if kind == "bhrep":
        t, mag, m = a; r = REP[(REP.table == f"Table {t}") & (REP.magnification == mag) & (REP.model == m)].iloc[0]; return PM(r.acc_mean, r.acc_std)
    if kind == "bhabl":   # mean test accuracy of ablation variant over all runs of a setting
        s, v = a; d = ABF if s == "frozen" else ABT
        if v in ("RFRKM", "RFRKM-scaled"):
            b = "resnet50" if s == "frozen" else "ft-resnet50"; return f"{pooled('patient', b, v).accuracy_mean:.2f}" if s == "frozen" else f"{SM[(SM.protocol == 'patient') & (SM.backbone == b) & (SM.model == v)].accuracy_mean.mean():.2f}"
        return f"{d[d.model == v].accuracy.mean():.2f}"
    if kind == "bhtime": bb, m = a; return f"{TIM[(TIM.backbone == bb) & (TIM.model == m)].fit_s_median.iloc[0]:.2f}"
    if kind == "bhtune":   # median wall-clock tuning time (s) of RFRKM over runs; sleep gaps excluded by the median
        p, b, m = a; d = pd.read_csv(f"{RES}/BreakHis_{p}_{b}.csv"); d = d[d.model == m]; return f"{d.tune_seconds.median():.0f}"
    raise KeyError(key)


def _bold(txt, on): return f"\\textbf{{{txt}}}" if on else txt


def table(name):
    if name == "BH_FROZEN":
        bbs = ["resnet50", "efficientnet_b0", "densenet121"]; models = ["RFRKM", "RFRKM-scaled", "RFRKM-final"] + BASE
        L = ["\\begin{table*}[t]", "\\centering", "\\caption{BreakHis, frozen ImageNet features, \\emph{patient-wise} split (no patient shared between train, validation and test): test accuracy (mean$\\pm$std over 20 runs = 4 magnifications $\\times$ 5 patient splits) and ROC-AUC (mean). The four magnifications share the same patients. Bold = highest mean accuracy among the nine distinct models.}", "\\label{tab:bh_frozen}", "\\scriptsize",
             "\\begin{tabular}{l" + "cc" * 3 + "}", "\\toprule", "Model & " + " & ".join(f"\\multicolumn{{2}}{{c}}{{{BBN[b]}}}" for b in bbs) + " \\\\", " & " + " & ".join("Acc (\\%) & AUC" for _ in bbs) + " \\\\", "\\midrule"]
        best = {b: max(["RFRKM", "RFRKM-scaled"] + BASE, key=lambda x: pooled("patient", b, x).accuracy_mean) for b in bbs}
        for m in models:
            cells = []
            for b in bbs: r = pooled("patient", b, m); cells += [_bold(PM(r.accuracy_mean, r.accuracy_std), m == best[b]), f"{r.roc_auc_mean:.3f}"]
            L.append(("\\midrule\n" if m == "SVM-RBF" else "") + f"{m} & " + " & ".join(cells) + " \\\\")
        return "\n".join(L + ["\\bottomrule", "\\end{tabular}", "\\end{table*}"])
    if name == "BH_MAG":
        cols = ["RFRKM-final", "SVM-RBF", "LogReg", "Ridge", "RVFL"]
        L = ["\\begin{table*}[t]", "\\centering", "\\caption{BreakHis, frozen features, patient-wise split, per magnification: test accuracy (\\%, mean$\\pm$std over 5 patient splits) of RFRKM-final and four baselines (the remaining baselines are in \\texttt{results/BreakHis\\_summary.csv}). Bold = highest mean in the row among these columns.}", "\\label{tab:bh_mag}", "\\scriptsize",
             "\\begin{tabular}{ll" + "c" * len(cols) + "}", "\\toprule", "Backbone & Mag. & " + " & ".join(cols) + " \\\\", "\\midrule"]
        for b in ["resnet50", "efficientnet_b0", "densenet121"]:
            for mg in MAGS:
                v = [permag("patient", b, mg, m) for m in cols]; top = max(range(len(cols)), key=lambda i: v[i].accuracy_mean)
                L.append(f"{BBN[b]} & {mg} & " + " & ".join(_bold(PM(r.accuracy_mean, r.accuracy_std), i == top) for i, r in enumerate(v)) + " \\\\")
            if b != "densenet121": L.append("\\midrule")
        return "\n".join(L + ["\\bottomrule", "\\end{tabular}", "\\end{table*}"])
    if name == "BH_FT":
        models = ["RFRKM", "RFRKM-scaled", "RFRKM-final"] + BASE
        L = ["\\begin{table}[t]", "\\centering", "\\caption{BreakHis, ResNet-50 fine-tuned on split-0 training patients only, patient-wise split 0: test accuracy (\\%) of each head. One fine-tuning run per magnification, so there is no standard deviation and no test is run. Bold = highest value in the column.}", "\\label{tab:bh_ft}", "\\scriptsize",
             "\\begin{tabular}{lccccc}", "\\toprule", "Model & 40X & 100X & 200X & 400X & Mean \\\\", "\\midrule"]
        best = {mg: max(models, key=lambda x: permag("patient", "ft-resnet50", mg, x).accuracy_mean) for mg in MAGS}
        for m in models:
            v = [permag("patient", "ft-resnet50", mg, m).accuracy_mean for mg in MAGS]
            L.append(("\\midrule\n" if m == "SVM-RBF" else "") + f"{m} & " + " & ".join(_bold(f"{x:.2f}", m == best[mg]) for x, mg in zip(v, MAGS)) + f" & {np.mean(v):.2f} \\\\")
        return "\n".join(L + ["\\bottomrule", "\\end{tabular}", "\\end{table}"])
    if name == "BH_IMG":
        models = ["RFRKM", "RFRKM-scaled", "RFRKM-final"] + BASE
        L = ["\\begin{table}[t]", "\\centering", "\\caption{BreakHis, frozen ResNet-50 features, \\emph{random image-level} 3:1:1 split (patients overlap between train and test): test accuracy (mean$\\pm$std over 12 runs = 4 magnifications $\\times$ 3 splits) and ROC-AUC. This protocol is easier than the patient-wise one and is shown only for context.}", "\\label{tab:bh_img}", "\\scriptsize",
             "\\begin{tabular}{lcc}", "\\toprule", "Model & Acc (\\%) & AUC \\\\", "\\midrule"]
        best = max(models, key=lambda x: pooled("image", "resnet50", x).accuracy_mean)
        for m in models: r = pooled("image", "resnet50", m); L.append(("\\midrule\n" if m == "SVM-RBF" else "") + f"{m} & {_bold(PM(r.accuracy_mean, r.accuracy_std), m == best)} & {r.roc_auc_mean:.3f} \\\\")
        return "\n".join(L + ["\\bottomrule", "\\end{tabular}", "\\end{table}"])
    if name == "BH_REP":
        L = ["\\begin{table*}[t]", "\\centering", "\\caption{BreakHis accuracy (\\%): numbers reported in the ResQ paper (label \\texttt{reported\\_in\\_paper}; Table 2 = random image-level split, Table 4 = patient-wise split, Table 5 = patient records spread over train/validation/test; fine-tuned networks, their own splits and training) versus our runs (label \\texttt{our\\_run}; RFRKM-final heads, our own splits). Not like-for-like.}", "\\label{tab:bh_rep}", "\\scriptsize",
             "\\begin{tabular}{lllcccc}", "\\toprule", "Label & Source & Model / setting & 40X & 100X & 200X & 400X \\\\", "\\midrule"]
        for t, nm in (("2", "image-level"), ("4", "patient-wise"), ("5", "patient records mixed")):
            for m in ("ResNet-50", "ResQ-50"): L.append(f"reported\\_in\\_paper & ResQ Table {t} ({nm}) & {m} & " + " & ".join(resolve(f"bhrep|{t}|{mg}|{m}") for mg in MAGS) + " \\\\")
        L.append("\\midrule")
        for lab, p, b, st in (("image-level, frozen ResNet-50", "image", "resnet50", "RFRKM-final"), ("patient-wise, frozen ResNet-50", "patient", "resnet50", "RFRKM-final"), ("patient-wise, frozen DenseNet-121", "patient", "densenet121", "RFRKM-final"), ("patient-wise, fine-tuned ResNet-50 (1 run)", "patient", "ft-resnet50", "RFRKM-final")):
            cells = [(f"{permag(p, b, mg, st).accuracy_mean:.2f}" if b == "ft-resnet50" else resolve(f"bhmag|{p}|{b}|{mg}|{st}")) for mg in MAGS]
            L.append(f"our\\_run & this paper & RFRKM-final, {lab} & " + " & ".join(cells) + " \\\\")
        return "\n".join(L + ["\\bottomrule", "\\end{tabular}", "\\end{table*}"])
    if name == "BH_ABL":
        vs = [("RFRKM", "Sum (original)"), ("RFRKM-scaled", "Sum, scaled"), ("RFRKM-rbfonly", "RBF only"), ("RFRKM-rbfonly-scaled", "RBF only, scaled"), ("RFRKM-linonly", "Linear only")]
        L = ["\\begin{table}[t]", "\\centering", "\\caption{BreakHis kernel ablation, ResNet-50, patient-wise split: mean test accuracy (\\%) over 20 runs (frozen features) and over the four single fine-tuned runs. The sum rows are the main-experiment RFRKM and RFRKM-scaled results.}", "\\label{tab:bh_abl}", "\\scriptsize",
             "\\begin{tabular}{lcc}", "\\toprule", "Kernel variant & Frozen & Fine-tuned \\\\", "\\midrule"]
        for v, lab in vs: L.append(f"{lab} & {resolve(f'bhabl|frozen|{v}')} & {resolve(f'bhabl|ft|{v}')} \\\\")
        return "\n".join(L + ["\\bottomrule", "\\end{tabular}", "\\end{table}"])
    raise KeyError(name)
