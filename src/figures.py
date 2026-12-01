"""Stage 8 figures (BI only; BreakHis and Lung data were not available). PNG + PDF at 300 dpi in figures/, captions in figures/captions.md,
skipped parts in figures/SKIPPED.md. All numbers come from existing result CSVs / saved test scores; nothing is tuned or estimated here.
Usage: python src/figures.py [F1 F5 ...]   (no argument = all figures that can be made)"""
import os, sys, json, glob, warnings
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from sklearn.metrics import roc_curve, precision_recall_curve
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); sys.path.insert(0, HERE)
from stats import load_all, BASE
R = lambda f: pd.read_csv(f"{ROOT}/results/{f}")
FIG = f"{ROOT}/figures"; os.makedirs(FIG, exist_ok=True)
plt.rcParams.update({"font.size": 10, "axes.titlesize": 10, "axes.labelsize": 10, "legend.fontsize": 9, "xtick.labelsize": 9, "ytick.labelsize": 9, "figure.dpi": 100, "savefig.dpi": 300,
                     "axes.spines.top": False, "axes.spines.right": False, "font.family": "DejaVu Sans"})
COL = {"RFRKM-final": "#D55E00", "RFRKM": "#D55E00", "RFRKM-scaled": "#882255", "SVM-RBF": "#0072B2", "SVM-linear": "#56B4E9", "LogReg": "#009E73", "RandomForest": "#E69F00", "KNN": "#CC79A7", "Ridge": "#000000", "RVFL": "#999999"}
BBN = {"resnet50": "ResNet-50", "efficientnet_b0": "EfficientNet-B0", "densenet121": "DenseNet-121"}
M8 = ["RFRKM-final"] + BASE
CAP, SKIP = {}, []
want = set(sys.argv[1:])
DF = None


def df():
    global DF
    if DF is None: DF = load_all()
    return DF


def done(name, fig, caption):
    fig.savefig(f"{FIG}/{name}.png", bbox_inches="tight"); fig.savefig(f"{FIG}/{name}.pdf", bbox_inches="tight"); plt.close(fig); CAP[name] = caption; print("saved", name, flush=True)


def scores(row):
    z = np.load(f"{ROOT}/results/scores/BI_{row.protocol}_{row.backbone}_{row.run}_{row.src_model}.npz"); return z["y"], z["score"], z["pred"]


def run(name):
    return (not want) or (name in want)


def box(ax, xy, w, h, text, fc="#E8F1FA", ec="#0072B2", fs=9):
    ax.add_patch(FancyBboxPatch(xy, w, h, boxstyle="round,pad=0.02,rounding_size=0.06", fc=fc, ec=ec, lw=1.4)); ax.text(xy[0] + w / 2, xy[1] + h / 2, text, ha="center", va="center", fontsize=fs)


def arrow(ax, a, b): ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=14, lw=1.4, color="#444444"))


# ---------------------------------------------------------------- F1 workflow
if run("F1_workflow"):
    fig, ax = plt.subplots(figsize=(11, 3.4)); ax.set_xlim(0, 11); ax.set_ylim(0, 3.4); ax.axis("off")
    stages = [("1  Data\nBI histology images\n(train / test or CV folds)", "#F3F3F3", "#666666"), ("2  CNN feature extractor\nImageNet weights\n(frozen, or fine-tuned on\nthe train part only)", "#E8F1FA", "#0072B2"),
              ("3  Standardize\nz-score with TRAIN\nstatistics only", "#E8F6EF", "#009E73"), ("4  Optional scaling\nx 1/sqrt(d)\n(RFRKM-scaled variant)", "#FDF1E3", "#E69F00"),
              ("5  RFRKM / baselines\n60-config tuning on\nvalidation (5-fold CV)", "#FBE9E0", "#D55E00"), ("6  Evaluation\none test evaluation\n(36 images / outer fold)", "#F3F3F3", "#666666")]
    x = 0.1
    for i, (t, fc, ec) in enumerate(stages):
        box(ax, (x, 1.0), 1.55, 1.5, t, fc, ec, 8.5)
        if i < len(stages) - 1: arrow(ax, (x + 1.58, 1.75), (x + 1.8, 1.75))
        x += 1.8
    ax.text(5.5, 0.5, "RFRKM-final = RFRKM or RFRKM-scaled, picked per run on validation data only", ha="center", fontsize=9)
    ax.text(5.5, 3.1, "Pipeline used in all experiments (no augmentation at feature-extraction time; test data never used for tuning)", ha="center", fontsize=10)
    done("F1_workflow", fig, "Workflow of the study: images, CNN features (frozen or fine-tuned on the train part), train-only standardization, optional 1/sqrt(d) scaling, tuned classifier (RFRKM or baseline), single test evaluation. Shows only steps implemented in the code.")

# ---------------------------------------------------------------- F2 RFRKM formulation
if run("F2_rfrkm_formulation"):
    fig, ax = plt.subplots(figsize=(10, 4.4)); ax.set_xlim(0, 10); ax.set_ylim(0, 4.4); ax.axis("off")
    box(ax, (0.1, 1.7), 1.7, 1.1, "Features X (N x d)\nstandardized\n[x 1/sqrt(d) in\nRFRKM-scaled]", "#E8F6EF", "#009E73", 8.5)
    box(ax, (2.6, 2.9), 2.3, 1.0, "RBF kernel\nexp(-||xi - xj||^2 / (2 sig))", "#E8F1FA", "#0072B2", 8.5)
    box(ax, (2.6, 0.5), 2.3, 1.0, "Linear kernel\nX X^T", "#E8F1FA", "#0072B2", 8.5)
    box(ax, (5.5, 1.7), 1.9, 1.1, "K = K_rbf + K_lin\n(N x N)", "#FDF1E3", "#E69F00", 8.5)
    box(ax, (7.9, 1.7), 2.0, 1.1, "beta = ((1/C) K + c1 I)^-1 Y\n(one linear solve;\nno back-propagation)", "#FBE9E0", "#D55E00", 8.0)
    arrow(ax, (1.85, 2.45), (2.55, 3.3)); arrow(ax, (1.85, 2.05), (2.55, 1.1)); arrow(ax, (4.95, 3.3), (5.45, 2.5)); arrow(ax, (4.95, 1.1), (5.45, 2.0)); arrow(ax, (7.45, 2.25), (7.85, 2.25))
    ax.text(5.0, 0.12, "Prediction: score(x) = (1/C) [ K_rbf(x, X) + x X^T ] beta ;  label = argmax over the two score columns ;  ROC/PR use score_1 - score_0.\nY = one-hot labels. Only C*c1 and sig matter in practice (C and c1 are redundant). Note: for d >> 1 the linear term dominates unless features are scaled.", ha="center", fontsize=8.5)
    ax.text(5.0, 4.2, "RFRKM kernel formulation (as implemented in src/rfrkm.py, math of RVFL_RKM.py)", ha="center", fontsize=10)
    done("F2_rfrkm_formulation", fig, "RFRKM formulation: kernel = RBF + linear, closed-form solve for beta, scores as in the original code. The optional 1/sqrt(d) scaling (RFRKM-scaled) is applied to the standardized features before the kernels.")

# ---------------------------------------------------------------- F3 sample images (BI only)
if run("F3_sample_images"):
    from PIL import Image
    fl = R("..//features/BI_resnet50_train_files.csv") if False else pd.read_csv(f"{ROOT}/features/BI_resnet50_train_files.csv")
    BI_ROOT = os.path.join(os.path.dirname(ROOT), "Bioimaging2015 breast cancer dataseT", "Bioimaging2015", "train")
    fig, axs = plt.subplots(2, 4, figsize=(11, 4.4))
    for r, cls in enumerate(("B", "M")):
        files = fl[fl.class_name == cls].file.values[:4]
        for c, f in enumerate(files):
            im = Image.open(os.path.join(BI_ROOT, f)).convert("RGB"); im.thumbnail((512, 512)); axs[r, c].imshow(im); axs[r, c].axis("off"); axs[r, c].set_title(f"{'benign' if cls == 'B' else 'malignant'}: {f.split('/')[1]}", fontsize=9)
    fig.suptitle("Bioimaging2015 (BI) sample training images (first four per class, shown downscaled)", fontsize=10)
    done("F3_sample_images", fig, "First four benign and first four malignant BI training images. BreakHis and Lung (CT vs histopathology) panels are not shown because those datasets were not available.")
    SKIP.append("F3 (BreakHis and Lung panels, CT vs histopathology): datasets not available; BI panel only.")

# ---------------------------------------------------------------- F4 class distribution (BI)
if run("F4_class_distribution"):
    fig, ax = plt.subplots(figsize=(5.2, 3.4)); labs = ["train (249)", "test (36)", "pooled (285)"]; B = [124, 18, 142]; M = [125, 18, 143]
    x = np.arange(3); ax.bar(x - 0.18, B, 0.36, color="#0072B2", label="benign"); ax.bar(x + 0.18, M, 0.36, color="#D55E00", label="malignant")
    for i in range(3): ax.text(x[i] - 0.18, B[i] + 2, B[i], ha="center", fontsize=9); ax.text(x[i] + 0.18, M[i] + 2, M[i], ha="center", fontsize=9)
    ax.set_xticks(x); ax.set_xticklabels(labs); ax.set_ylabel("Number of images"); ax.legend(frameon=False); ax.set_ylim(0, 165); ax.set_title("BI class distribution")
    done("F4_class_distribution", fig, "BI class counts: train 124 benign / 125 malignant, test 18 / 18, pooled 142 / 143 (counts from the folders on disk). BreakHis and Lung distributions are not shown (data not available).")
    SKIP.append("F4 (BreakHis and Lung bars): datasets not available.")


def mean_curve(rows, kind):
    grid = np.linspace(0, 1, 201); ys = []
    for _, r in rows.iterrows():
        y, s, _ = scores(r)
        if kind == "roc": f, t, _ = roc_curve(y, s); ys.append(np.interp(grid, f, t))
        else: p, rc, _ = precision_recall_curve(y, s); ys.append(np.interp(grid, rc[::-1], p[::-1]))
    ys = np.array(ys); return grid, ys.mean(0), ys.std(0)


# ---------------------------------------------------------------- F5 ROC / F6 PR
for fname, kind, xl, yl in (("F5_roc", "roc", "False positive rate", "True positive rate"), ("F6_pr", "pr", "Recall", "Precision")):
    if run(fname):
        d = df(); fig, axs = plt.subplots(1, 3, figsize=(13, 4), sharey=True); lines = []
        for ax, bb in zip(axs, BBN):
            for m in ["RFRKM-final", "SVM-RBF", "LogReg", "Ridge"]:
                rows = d[(d.setting == "frozen") & (d.protocol == "robust") & (d.bb == bb) & (d.model == m)]; g, mu, sd = mean_curve(rows, kind)
                auc = rows.roc_auc.mean() if kind == "roc" else rows.pr_auc.mean(); ax.plot(g, mu, color=COL[m], lw=2, label=f"{m} ({'AUC' if kind=='roc' else 'AP'} {auc:.3f})"); ax.fill_between(g, np.clip(mu - sd, 0, 1), np.clip(mu + sd, 0, 1), color=COL[m], alpha=0.12)
            if kind == "roc": ax.plot([0, 1], [0, 1], "k:", lw=1)
            ax.set_title(BBN[bb] + " (frozen, robust 5x2 CV)"); ax.set_xlabel(xl); ax.legend(frameon=False, loc="lower right" if kind == "roc" else "lower left")
        axs[0].set_ylabel(yl)
        done(fname, fig, f"Mean {'ROC' if kind=='roc' else 'precision-recall'} curves over the 10 outer folds (shaded = ±1 std over folds) for RFRKM-final and three baselines chosen for display (SVM-RBF, LogReg, Ridge), frozen features. Legend shows the mean {'ROC-AUC' if kind=='roc' else 'average precision'} over folds (from the per-run CSVs). Fine-tuned and paper-style curves are available from results/scores.")

# ---------------------------------------------------------------- F7 confusion matrices
if run("F7_confusion"):
    d = df(); fig, axs = plt.subplots(2, 3, figsize=(10.5, 6.2)); note = []
    for j, bb in enumerate(BBN):
        sub = d[(d.setting == "frozen") & (d.protocol == "robust") & (d.bb == bb)]
        accm = sub[sub.model.isin(BASE)].groupby("model").accuracy.mean(); bestb = accm.idxmax()
        for i, m in enumerate(["RFRKM-final", bestb]):
            C = np.zeros((2, 2), int)
            for _, r in sub[sub.model == m].iterrows():
                y, _, p = scores(r); C += np.array([[((y == 0) & (p == 0)).sum(), ((y == 0) & (p == 1)).sum()], [((y == 1) & (p == 0)).sum(), ((y == 1) & (p == 1)).sum()]])
            ax = axs[i, j]; ax.imshow(C, cmap="Blues"); ax.set_xticks([0, 1]); ax.set_yticks([0, 1]); ax.set_xticklabels(["benign", "malignant"]); ax.set_yticklabels(["benign", "malignant"])
            for a in range(2):
                for b in range(2): ax.text(b, a, f"{C[a, b]}\n({100*C[a, b]/C[a].sum():.1f}%)", ha="center", va="center", color="white" if C[a, b] > C.max() / 2 else "black", fontsize=9)
            ax.set_title(f"{BBN[bb]}: {m}"); ax.set_xlabel("Predicted"); ax.set_ylabel("True"); note.append(f"{BBN[bb]} {m}: TN {C[0,0]}, FP {C[0,1]}, FN {C[1,0]}, TP {C[1,1]}")
    fig.tight_layout()
    done("F7_confusion", fig, "Confusion matrices summed over the 10 outer folds (frozen features, robust 5x2 CV): RFRKM-final (top) and the baseline with the highest mean accuracy on that backbone (bottom). Each image is tested 5 times (5 repeats), so counts are 5x the number of images; percentages are row-normalized. " + " | ".join(note))

# ---------------------------------------------------------------- F8 grouped bars
if run("F8_grouped_bars"):
    d = df(); fig, axs = plt.subplots(1, 3, figsize=(14, 4), sharey=True); mets = [("accuracy", "Accuracy (%)"), ("f1", "F1 (%)"), ("roc_auc", "ROC-AUC x 100")]
    for ax, bb in zip(axs, BBN):
        for k, (met, lab) in enumerate(mets):
            vals = [(d[(d.setting == "frozen") & (d.protocol == "robust") & (d.bb == bb) & (d.model == m)][met] * (100 if met == "roc_auc" else 1)) for m in M8]
            ax.bar(np.arange(8) + (k - 1) * 0.27, [v.mean() for v in vals], 0.27, yerr=[v.std() for v in vals], color=["#0072B2", "#009E73", "#E69F00"][k], label=lab, capsize=2, error_kw={"lw": 0.8})
        ax.set_xticks(range(8)); ax.set_xticklabels(M8, rotation=40, ha="right"); ax.set_title(BBN[bb] + " (frozen, robust 5x2 CV)"); ax.set_ylim(60, 100)
    axs[0].set_ylabel("Mean over 10 folds (± std)"); axs[0].legend(frameon=False, loc="upper right", ncol=1)
    fig.tight_layout(); done("F8_grouped_bars", fig, "Accuracy, F1 and ROC-AUC (x100) of RFRKM-final and the seven baselines, frozen features, robust 5x2 CV; bars = mean over 10 folds, whiskers = std. The y axis starts at 60.")

# ---------------------------------------------------------------- F9 radar
if run("F9_radar"):
    d = df(); fig, axs = plt.subplots(1, 3, figsize=(14, 4.8), subplot_kw=dict(polar=True)); met = [("accuracy", "Acc", 100), ("balanced_acc", "BalAcc", 100), ("precision", "Prec", 100), ("recall", "Recall", 100), ("specificity", "Spec", 100),
                                                                                     ("f1", "F1", 100), ("gmean", "G-mean", 100), ("mcc", "MCC", 1), ("roc_auc", "AUC", 1), ("pr_auc", "PR-AUC", 1)]
    ang = np.linspace(0, 2 * np.pi, len(met), endpoint=False); ang = np.r_[ang, ang[0]]
    for ax, bb in zip(axs, BBN):
        sub = d[(d.setting == "frozen") & (d.protocol == "robust") & (d.bb == bb) & (d.model.isin(M8))]; top5 = sub.groupby("model").accuracy.mean().sort_values(ascending=False).index[:5]
        for m in top5:
            v = [sub[sub.model == m][c].mean() / s for c, _, s in met]; ax.plot(ang, v + v[:1], color=COL[m], lw=2, label=m); ax.fill(ang, v + v[:1], color=COL[m], alpha=0.05)
        ax.set_xticks(ang[:-1]); ax.set_xticklabels([x[1] for x in met], fontsize=9); lo = 0.5; ax.set_ylim(lo, 1.0); ax.set_title(BBN[bb] + ": top-5 by accuracy", pad=18); ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.32), frameon=False, ncol=2)
    done("F9_radar", fig, "Radar chart of ten metrics (percent metrics /100; MCC, ROC-AUC, PR-AUC as is) for the five models with the highest mean accuracy per backbone (among RFRKM-final and the seven baselines), frozen features, robust 5x2 CV. Radial axis starts at 0.5.")

# ---------------------------------------------------------------- F10 heatmap
if run("F10_heatmap"):
    d = df(); cols, mat = [], []
    for st in ("frozen", "fine-tuned"):
        for p in ("robust", "paper"):
            for bb in (BBN if st == "frozen" else ("resnet50", "densenet121")): cols.append(f"{BBN[bb]}\n{st}\n{'robust' if p=='robust' else 'paper-style'}")
    for m in ["RFRKM", "RFRKM-scaled", "RFRKM-final"] + BASE:
        row = []
        for st in ("frozen", "fine-tuned"):
            for p in ("robust", "paper"):
                for bb in (BBN if st == "frozen" else ("resnet50", "densenet121")): row.append(d[(d.setting == st) & (d.protocol == p) & (d.bb == bb) & (d.model == m)].accuracy.mean())
        mat.append(row)
    mat = np.array(mat); rows = ["RFRKM", "RFRKM-scaled", "RFRKM-final"] + BASE
    fig, ax = plt.subplots(figsize=(13, 4.8)); im = ax.imshow(mat, cmap="viridis", aspect="auto", vmin=65, vmax=85)
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]): ax.text(j, i, f"{mat[i, j]:.1f}", ha="center", va="center", color="white" if mat[i, j] < 76 else "black", fontsize=8.5)
    ax.set_xticks(range(len(cols))); ax.set_xticklabels(cols, fontsize=7.5); ax.set_yticks(range(len(rows))); ax.set_yticklabels(rows); cb = fig.colorbar(im, ax=ax); cb.set_label("Mean test accuracy (%)")
    ax.set_title("BI: mean accuracy, model x (backbone, setting, protocol); BreakHis/Lung columns not available"); done("F10_heatmap", fig, "Heatmap of mean test accuracy (%) for all models over the 14 BI configurations (frozen 3 backbones and fine-tuned 2 backbones, each in robust and paper-style protocols). Columns for BreakHis and Lung are not available. Colour range 65 to 85.")
    SKIP.append("F10 (dataset axis): only BI available; the heatmap is model x BI configuration.")

# ---------------------------------------------------------------- F11 box plots
if run("F11_boxplots"):
    d = df(); groups = [("frozen", b) for b in BBN] + [("fine-tuned", b) for b in ("resnet50", "densenet121")]; fig, axs = plt.subplots(1, 5, figsize=(18, 4), sharey=True)
    for ax, (st, bb) in zip(axs, groups):
        data = [d[(d.setting == st) & (d.protocol == "robust") & (d.bb == bb) & (d.model == m)].accuracy.values for m in M8]
        bp = ax.boxplot(data, patch_artist=True, widths=0.6, medianprops=dict(color="k"))
        for patch, m in zip(bp["boxes"], M8): patch.set_facecolor(COL[m]); patch.set_alpha(0.6)
        ax.set_xticks(range(1, 9)); ax.set_xticklabels(M8, rotation=45, ha="right", fontsize=8); ax.set_title(f"{BBN[bb]} ({st})")
    axs[0].set_ylabel("Fold test accuracy (%)"); fig.tight_layout(); done("F11_boxplots", fig, "Distribution of the test accuracy over the 10 outer folds (robust 5x2 CV) for RFRKM-final and the baselines, frozen (three backbones) and fine-tuned (two backbones) features. Boxes: quartiles, line: median. Folds overlap in training data.")

# ---------------------------------------------------------------- F12 CD diagrams
if run("F12_cd_diagram"):
    C = R("stats_cd_data.csv"); groups = [("frozen", b) for b in BBN] + [("fine-tuned", b) for b in ("resnet50", "densenet121")]
    fig, axs = plt.subplots(len(groups), 1, figsize=(9, 2.1 * len(groups)))
    for ax, (st, bb) in zip(axs, groups):
        c = C[(C.setting == st) & (C.protocol == "robust") & (C.backbone == bb)].sort_values("avg_rank"); cd = c.CD_alpha05.iloc[0]; k = len(c)
        ax.set_xlim(k + 0.3, 0.7); ax.set_ylim(-1.6, 1.6); ax.axis("off"); ax.plot([1, k], [0, 0], "k", lw=1)
        for t in range(1, k + 1): ax.plot([t, t], [0, 0.08], "k", lw=1); ax.text(t, 0.2, str(t), ha="center", fontsize=8)
        half = k // 2
        for i, (_, r) in enumerate(c.iterrows()):
            up = i < half; yy = 0.6 + 0.3 * (i if up else (i - half)) if up else -(0.5 + 0.3 * (i - half))
            ax.plot([r.avg_rank, r.avg_rank], [0, yy * 0.9], color=COL[r.model], lw=1.2); ax.text(r.avg_rank, yy, f"{r.model} ({r.avg_rank:.2f})", ha="center", va="bottom" if up else "top", fontsize=8, color=COL[r.model] if r.model != "Ridge" else "k", fontweight="bold" if r.model == "RFRKM-final" else "normal")
        ranks = c.avg_rank.values; yb = -0.2; i = 0; used = []
        for a in range(k):
            b = max(j for j in range(a, k) if ranks[j] - ranks[a] <= cd)
            if b > a and not any(a >= u0 and b <= u1 for u0, u1 in used): ax.plot([ranks[a], ranks[b]], [yb, yb], "k", lw=3); yb -= 0.12; used.append((a, b))
        ax.set_title(f"{BBN[bb]} ({st}), robust 5x2 CV: average accuracy rank, CD = {cd:.2f}", fontsize=9, loc="left")
    fig.tight_layout(); done("F12_cd_diagram", fig, "Critical-difference diagrams (Nemenyi, alpha 0.05) of the average accuracy rank over the 10 outer folds for RFRKM-final and the seven baselines (rank 1 = best, left). Models connected by a thick bar are not significantly different. Paper-style CD data is in results/stats_cd_data.csv.")

# ---------------------------------------------------------------- F13 time vs accuracy
if run("F13_time_accuracy"):
    if os.path.exists(f"{ROOT}/results/timing_models.csv"):
        T = R("timing_models.csv"); d = df(); fig, axs = plt.subplots(1, 3, figsize=(14, 4), sharey=True)
        for ax, bb in zip(axs, BBN):
            for m in ["RFRKM", "RFRKM-scaled"] + BASE:
                t = T[(T.backbone == bb) & (T.model == m)].fit_s_median.iloc[0]; a = d[(d.setting == "frozen") & (d.protocol == "robust") & (d.bb == bb) & (d.model == m)].accuracy.mean()
                ax.scatter(t, a, s=70, color=COL[m], marker="o" if not m.startswith("RFRKM") else "D", edgecolor="k", zorder=3); ax.annotate(m, (t, a), textcoords="offset points", xytext=(5, 4), fontsize=8)
            ax.set_xscale("log"); ax.set_xlabel("Fit time on 249 samples (s, log scale, single thread)"); ax.set_title(BBN[bb] + " (frozen)")
        axs[0].set_ylabel("Mean accuracy, robust 5x2 CV (%)"); fig.tight_layout()
        done("F13_time_accuracy", fig, "Accuracy (robust 5x2 CV, frozen features) versus fit time (median of 7 timed fits of each model's selected config on 249 samples, one process, single BLAS thread, no other job running; log x axis). Feature extraction and CNN fine-tuning costs are not included.")
    else: SKIP.append("F13: results/timing_models.csv not available (run src/timing.py).")

# ---------------------------------------------------------------- F14 hyperparameter sensitivity
if run("F14_hyper_sensitivity"):
    fig, axs = plt.subplots(2, 2, figsize=(10.5, 7))
    for j, bb in enumerate(["resnet50", "densenet121"]):
        t = R(f"tuning_BI_paper_{bb}.csv")
        for m, ls in (("RFRKM", "-"), ("RFRKM-scaled", "--")):
            g = t[t.model == m].copy(); P = g.params.apply(json.loads); g["lam"] = [np.log10(p["C"] * p["c1"]) for p in P]; g["sig"] = [np.log2(p["sig"]) for p in P]
            for i, (col, lab) in enumerate((("lam", "log10(C x c1)"), ("sig", "log2(sig)"))):
                s = g.groupby(col).val_acc.agg(["mean", "std", "count"]).reset_index(); axs[i, j].plot(s[col], 100 * s["mean"], ls, marker="o", ms=4, color=COL[m], label=m); axs[i, j].fill_between(s[col], 100 * (s["mean"] - s["std"].fillna(0)), 100 * (s["mean"] + s["std"].fillna(0)), color=COL[m], alpha=0.1)
                axs[i, j].set_xlabel(lab); axs[i, j].set_ylabel("Validation accuracy (5-fold CV on train, %)"); axs[i, j].set_title(f"{BBN[bb]} (frozen)")
        axs[0, j].legend(frameon=False)
    fig.tight_layout(); done("F14_hyper_sensitivity", fig, "Validation accuracy (5-fold CV on the training set, paper-style tuning logs of 5 seeds x 60 sampled configurations) versus log10(C x c1) (top) and log2(sig) (bottom), mean ± std over the sampled configurations that share the x value. Only the product C x c1 matters; for unscaled features sig has almost no effect, for the 1/sqrt(d)-scaled variant it matters.")

# ---------------------------------------------------------------- F15 t-SNE
if run("F15_tsne"):
    from sklearn.manifold import TSNE
    fig, axs = plt.subplots(1, 4, figsize=(17, 4.2))
    for ax, (bb, lab) in zip(axs, [("resnet50", "ResNet-50 frozen"), ("densenet121", "DenseNet-121 frozen"), ("ft-resnet50", "ResNet-50 fine-tuned"), ("ft-densenet121", "DenseNet-121 fine-tuned")]):
        Xtr, Xte = [np.load(f"{ROOT}/features/BI_{bb}_{s}.npy").astype(float) for s in ("train", "test")]; ytr, yte = [np.load(f"{ROOT}/features/BI_{bb}_{s}_labels.npy") for s in ("train", "test")]
        mu, sd = Xtr.mean(0), Xtr.std(0); sd[sd == 0] = 1; Z = np.vstack([(Xtr - mu) / sd, (Xte - mu) / sd]); Y = np.r_[ytr, yte]; sp = np.r_[np.zeros(len(ytr)), np.ones(len(yte))]
        E = TSNE(n_components=2, perplexity=30, random_state=0, init="pca").fit_transform(Z)
        for c, nm, col in ((0, "benign", "#0072B2"), (1, "malignant", "#D55E00")):
            for s_, mk in ((0, "o"), (1, "^")): k = (Y == c) & (sp == s_); ax.scatter(E[k, 0], E[k, 1], s=22 if s_ == 0 else 45, marker=mk, color=col, alpha=0.7, edgecolor="k" if s_ else "none", lw=0.5, label=f"{nm} ({'train' if s_ == 0 else 'test'})")
        ax.set_title(lab); ax.set_xticks([]); ax.set_yticks([])
    axs[0].legend(frameon=False, fontsize=8, loc="best"); fig.tight_layout()
    done("F15_tsne", fig, "t-SNE (perplexity 30, PCA init, seed 0) of standardized BI features (train statistics) for frozen and paper-style fine-tuned backbones; colour = class, marker = train (circle) / test (triangle). BI is a single-modality dataset, so there is no modality colouring (CT vs histopathology needs the Lung data). Fine-tuned train features come from a CNN trained on those images.")
    SKIP.append("F15 (modality colouring): BI has one modality; Lung CT-vs-histopathology data not available.")

# ---------------------------------------------------------------- F16 score distribution
if run("F16_score_distribution"):
    d = df(); fig, axs = plt.subplots(1, 3, figsize=(13, 3.8))
    for ax, bb in zip(axs, BBN):
        rows = d[(d.setting == "frozen") & (d.protocol == "paper") & (d.bb == bb) & (d.model == "RFRKM-final") & (d.run == "seed0")]; y, s, _ = scores(rows.iloc[0])
        bins = np.linspace(s.min(), s.max(), 14)
        for c, nm, col in ((0, "benign", "#0072B2"), (1, "malignant", "#D55E00")): ax.hist(s[y == c], bins=bins, alpha=0.6, color=col, label=nm)
        ax.axvline(0, color="k", ls=":", lw=1); ax.set_xlabel("RFRKM-final decision score (score_1 - score_0)"); ax.set_ylabel("Test images"); ax.set_title(f"{BBN[bb]} ({rows.iloc[0].src_model} selected)")
    axs[0].legend(frameon=False); fig.tight_layout(); done("F16_score_distribution", fig, "Histogram of the RFRKM-final decision score (score_1 - score_0, > 0 means malignant) on the 36 BI test images, paper-style seed 0, frozen features. Scores are not calibrated probabilities.")

# ---------------------------------------------------------------- F17 reported vs ours
if run("F17_reported_vs_ours"):
    rep = R("BI_paper_reported.csv"); d = df(); S = R("BI_summary.csv"); Sf = R("BI_ft_summary.csv"); fig, ax = plt.subplots(figsize=(11, 4.4)); labels, vals, errs, cols, hat = [], [], [], [], []
    for m in ("ResNet-50", "ResQ-50", "ResNet-152", "ResQ-152"):
        r = rep[rep.model == m].iloc[0]; labels.append(m + "\n[reported]"); vals.append(r.acc_mean); errs.append(r.acc_std); cols.append("#999999"); hat.append("//")
    for st, SS, pre in (("frozen", S, ""), ("fine-tuned", Sf, "ft-")):
        for bb in (BBN if st == "frozen" else ("resnet50", "densenet121")):
            r = SS[(SS.protocol == "robust") & (SS.backbone == pre + bb) & (SS.model == "RFRKM-final")].iloc[0]; labels.append(f"RFRKM-final\n{BBN[bb]}\n{st}\n[our run]"); vals.append(r.accuracy_mean); errs.append(r.accuracy_std); cols.append("#D55E00"); hat.append("")
    bars = ax.bar(range(len(vals)), vals, yerr=errs, color=cols, capsize=3, edgecolor="k")
    for b, h in zip(bars, hat): b.set_hatch(h)
    ax.set_xticks(range(len(vals))); ax.set_xticklabels(labels, fontsize=7.5); ax.set_ylabel("BI accuracy (%)"); ax.set_ylim(60, 95)
    ax.legend([bars[0], bars[4]], ["reported_in_paper (ResQ Table 3, 5-fold CV, fine-tuned networks)", "our_run (robust 5x2 CV, RFRKM-final)"], frameon=False, loc="upper right"); ax.set_title("BI: reported in paper vs our run (different protocols; not like-for-like)")
    done("F17_reported_vs_ours", fig, "BI accuracy: ResQ-paper numbers (hatched grey, labelled reported_in_paper; 5-fold CV with fine-tuned networks) next to our RFRKM-final runs (orange; robust 5x2 CV; frozen and fine-tuned). Protocols differ, so the bars are not a like-for-like comparison. BreakHis and Lung comparisons need data that was not available.")
    SKIP.append("F17 (BreakHis, Lung bars): our runs not available.")

# ---------------------------------------------------------------- F18 misclassified samples
if run("F18_error_analysis"):
    from PIL import Image
    d = df(); bb = "densenet121"; sub = d[(d.setting == "frozen") & (d.protocol == "paper") & (d.bb == bb) & (d.model == "RFRKM-final")]
    ys, preds = [], []
    for _, r in sub.iterrows(): y, _, p = scores(r); ys.append(y); preds.append(p)
    y = ys[0]; wrong = (np.array(preds) != y).mean(0); files = pd.read_csv(f"{ROOT}/features/BI_{bb}_test_files.csv").file.values
    BI_TEST = os.path.join(os.path.dirname(ROOT), "Bioimaging2015 breast cancer dataseT", "Bioimaging2015", "test")
    idx = [i for i in np.argsort(-wrong) if wrong[i] > 0][:8]
    fig, axs = plt.subplots(2, 4, figsize=(12, 6.3)); axs = axs.ravel()
    for a in axs: a.axis("off")
    for a, i in zip(axs, idx):
        im = Image.open(os.path.join(BI_TEST, files[i])).convert("RGB"); im.thumbnail((512, 512)); a.imshow(im)
        a.set_title(f"{'benign' if y[i]==0 else 'malignant'} (true)\nmisclassified in {int(round(wrong[i]*len(preds)))}/{len(preds)} seeds", fontsize=8.5)
    n_ever = int((wrong > 0).sum()); fig.suptitle(f"BI test images misclassified by RFRKM-final (DenseNet-121 frozen, paper-style): {n_ever} of {len(y)} images were wrong in at least one seed", fontsize=10)
    done("F18_error_analysis", fig, f"The BI test images that RFRKM-final (frozen DenseNet-121 features, paper-style, 5 seeds) misclassifies most often (up to 8 shown, most frequent first); {n_ever} of 36 test images were misclassified in at least one seed. Image files are listed in features/BI_densenet121_test_files.csv. No clinical interpretation of the errors is attempted.")

# ---------------------------------------------------------------- captions / skipped
if CAP:
    old = {}
    if os.path.exists(f"{FIG}/captions.md"):
        for blk in open(f"{FIG}/captions.md", encoding="utf-8").read().split("\n### ")[1:]: old[blk.split("\n", 1)[0].strip()] = blk.split("\n", 1)[1]
    for k, v in CAP.items(): old[k] = f"**Caption:** {v}\n\n**Files:** figures/{k}.png, figures/{k}.pdf (300 dpi)\n"
    open(f"{FIG}/captions.md", "w", encoding="utf-8").write("# Figure captions and notes (BI only; BreakHis and Lung not run)\n\n" + "\n".join(f"### {k}\n{old[k]}" for k in sorted(old)))
if SKIP:
    prev = open(f"{FIG}/SKIPPED.md", encoding="utf-8").read().split("\n") if os.path.exists(f"{FIG}/SKIPPED.md") else ["# Skipped / partial figures", ""]
    open(f"{FIG}/SKIPPED.md", "w", encoding="utf-8").write("\n".join(prev + [f"- {s}" for s in SKIP if f"- {s}" not in prev]) + "\n")
