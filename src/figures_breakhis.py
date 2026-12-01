"""BreakHis figures (FB*), 300 dpi PNG+PDF in figures/, captions appended to figures/captions.md, skipped parts to figures/SKIPPED.md.
All numbers from results/BreakHis_*.csv and saved test scores (results/scores/BreakHis_*.npz). Usage: python src/figures_breakhis.py [FB5_roc ...]"""
import os, sys, json, traceback
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, precision_recall_curve
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); sys.path.insert(0, HERE)
from stats_breakhis import load
from stats import BASE
from breakhis_data import load_index, BH_ROOT, MAGS, split_rows
FIG = f"{ROOT}/figures"; os.makedirs(FIG, exist_ok=True)
plt.rcParams.update({"font.size": 10, "axes.titlesize": 10, "axes.labelsize": 10, "legend.fontsize": 9, "xtick.labelsize": 9, "ytick.labelsize": 9, "savefig.dpi": 300, "axes.spines.top": False, "axes.spines.right": False})
COL = {"RFRKM-final": "#D55E00", "RFRKM": "#D55E00", "RFRKM-scaled": "#882255", "SVM-RBF": "#0072B2", "SVM-linear": "#56B4E9", "LogReg": "#009E73", "RandomForest": "#E69F00", "KNN": "#CC79A7", "Ridge": "#000000", "RVFL": "#999999"}
BBN = {"resnet50": "ResNet-50", "efficientnet_b0": "EfficientNet-B0", "densenet121": "DenseNet-121"}
M8 = ["RFRKM-final"] + BASE
want = set(sys.argv[1:]); CAP, SKIP = {}, []; DF = load(); IDX = load_index()


def done(name, fig, cap): fig.savefig(f"{FIG}/{name}.png", bbox_inches="tight"); fig.savefig(f"{FIG}/{name}.pdf", bbox_inches="tight"); plt.close(fig); CAP[name] = cap; print("saved", name, flush=True)
def scores(r): z = np.load(f"{ROOT}/results/scores/BreakHis_{r.protocol}_{r.backbone}_{r.run}_{r.src_model}.npz"); return z["y"], z["score"], z["pred"], z["rows"]
def sel(setting, protocol, bb, model=None):
    d = DF[(DF.setting == setting) & (DF.protocol == protocol) & (DF.bb == bb)]; return d if model is None else d[d.model == model]
def figure(name):
    def deco(fn):
        if want and name not in want: return fn
        try: fn(name)
        except Exception as e: traceback.print_exc(); SKIP.append(f"{name}: not produced ({type(e).__name__}: {e})")
        return fn
    return deco


@figure("FB3_sample_images")
def _(n):
    from PIL import Image
    fig, axs = plt.subplots(2, 4, figsize=(11, 4.6))
    for c, cls in enumerate(("benign", "malignant")):
        for j, mag in enumerate(MAGS):
            r = IDX[(IDX.mag == mag) & (IDX.cls == cls)].iloc[0]; im = Image.open(f"{BH_ROOT}/{r.path}").convert("RGB"); axs[c, j].imshow(im); axs[c, j].axis("off"); axs[c, j].set_title(f"{cls} {mag}\n{r.patient_id}", fontsize=8.5)
    fig.suptitle("BreakHis sample images (first image of the first patient of each class and magnification)", fontsize=10); done(n, fig, "One benign and one malignant BreakHis image per magnification (first image in the index order), with patient ID. CT-vs-histopathology modality panels belong to the Lung data (not available).")


@figure("FB4_class_distribution")
def _(n):
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.6)); x = np.arange(4)
    B = [(IDX[(IDX.mag == m) & (IDX.label == 0)]).shape[0] for m in MAGS]; Mm = [(IDX[(IDX.mag == m) & (IDX.label == 1)]).shape[0] for m in MAGS]
    axs[0].bar(x - 0.18, B, 0.36, color="#0072B2", label="benign"); axs[0].bar(x + 0.18, Mm, 0.36, color="#D55E00", label="malignant")
    for i in range(4): axs[0].text(x[i] - 0.18, B[i] + 15, B[i], ha="center", fontsize=8.5); axs[0].text(x[i] + 0.18, Mm[i] + 15, Mm[i], ha="center", fontsize=8.5)
    axs[0].set_xticks(x); axs[0].set_xticklabels(MAGS); axs[0].set_ylabel("Images"); axs[0].legend(frameon=False); axs[0].set_title("Images per class and magnification (7,909 in total)")
    s = pd.read_csv(f"{ROOT}/results/breakhis_index.csv"); from breakhis_data import patient_split
    ps = patient_split(s, 0); pt = s.assign(split=ps).drop_duplicates("patient_id"); tab = pt.groupby(["split", "cls"]).size().unstack().loc[["train", "val", "test"]]
    axs[1].bar(np.arange(3) - 0.18, tab["benign"], 0.36, color="#0072B2"); axs[1].bar(np.arange(3) + 0.18, tab["malignant"], 0.36, color="#D55E00")
    for i, (a, b) in enumerate(zip(tab["benign"], tab["malignant"])): axs[1].text(i - 0.18, a + 0.5, a, ha="center", fontsize=8.5); axs[1].text(i + 0.18, b + 0.5, b, ha="center", fontsize=8.5)
    axs[1].set_xticks(range(3)); axs[1].set_xticklabels(["train", "validation", "test"]); axs[1].set_ylabel("Patients"); axs[1].set_title("Patients per split (patient-wise split, seed 0; 82 patients)")
    fig.tight_layout(); done(n, fig, "Left: BreakHis images per class and magnification. Right: patients per class in the three splits of patient-wise split 0 (60/20/20 % of the 82 patients, stratified by class; no patient is shared between splits).")


def mean_curve(rows, kind):
    grid = np.linspace(0, 1, 201); ys = []
    for _, r in rows.iterrows():
        y, s, _, _ = scores(r)
        if kind == "roc": f, t, _ = roc_curve(y, s); ys.append(np.interp(grid, f, t))
        else: p, rc, _ = precision_recall_curve(y, s); ys.append(np.interp(grid, rc[::-1], p[::-1]))
    ys = np.array(ys); return grid, ys.mean(0), ys.std(0)


for fname, kind, xl, yl in (("FB5_roc", "roc", "False positive rate", "True positive rate"), ("FB6_pr", "pr", "Recall", "Precision")):
    @figure(fname)
    def _(n, kind=kind, xl=xl, yl=yl):
        fig, axs = plt.subplots(1, 3, figsize=(13, 4), sharey=True)
        for ax, bb in zip(axs, BBN):
            d = sel("frozen", "patient", bb); top = d[d.model.isin(BASE)].groupby("model").accuracy.mean().sort_values(ascending=False).index[:3]
            for m in ["RFRKM-final"] + list(top):
                rows = d[d.model == m]; g, mu, sd = mean_curve(rows, kind); auc = rows.roc_auc.mean() if kind == "roc" else rows.pr_auc.mean()
                ax.plot(g, mu, color=COL[m], lw=2, label=f"{m} ({'AUC' if kind == 'roc' else 'AP'} {auc:.3f})"); ax.fill_between(g, np.clip(mu - sd, 0, 1), np.clip(mu + sd, 0, 1), color=COL[m], alpha=0.1)
            if kind == "roc": ax.plot([0, 1], [0, 1], "k:", lw=1)
            ax.set_title(f"{BBN[bb]} (frozen, patient-wise)"); ax.set_xlabel(xl); ax.legend(frameon=False, loc="lower right" if kind == "roc" else "lower left")
        axs[0].set_ylabel(yl); done(n, fig, f"Mean {'ROC' if kind == 'roc' else 'precision-recall'} curves over all 20 runs (4 magnifications x 5 patient-wise splits; shaded = +-1 std) for RFRKM-final and the three baselines with the highest mean accuracy on that backbone. Legend: mean {'ROC-AUC' if kind == 'roc' else 'average precision'}. Runs of different magnifications share patients.")


@figure("FB7_confusion")
def _(n):
    fig, axs = plt.subplots(2, 3, figsize=(10.5, 6.2)); note = []
    for j, bb in enumerate(BBN):
        d = sel("frozen", "patient", bb); bestb = d[d.model.isin(BASE)].groupby("model").accuracy.mean().idxmax()
        for i, m in enumerate(["RFRKM-final", bestb]):
            C = np.zeros((2, 2), int)
            for _, r in d[d.model == m].iterrows(): y, _, p, _ = scores(r); C += np.array([[((y == 0) & (p == 0)).sum(), ((y == 0) & (p == 1)).sum()], [((y == 1) & (p == 0)).sum(), ((y == 1) & (p == 1)).sum()]])
            ax = axs[i, j]; ax.imshow(C, cmap="Blues"); ax.set_xticks([0, 1]); ax.set_yticks([0, 1]); ax.set_xticklabels(["benign", "malignant"]); ax.set_yticklabels(["benign", "malignant"])
            for a_ in range(2):
                for b_ in range(2): ax.text(b_, a_, f"{C[a_, b_]}\n({100 * C[a_, b_] / C[a_].sum():.1f}%)", ha="center", va="center", color="white" if C[a_, b_] > C.max() / 2 else "black", fontsize=9)
            ax.set_title(f"{BBN[bb]}: {m}"); ax.set_xlabel("Predicted"); ax.set_ylabel("True"); note.append(f"{BBN[bb]} {m}: TN {C[0,0]}, FP {C[0,1]}, FN {C[1,0]}, TP {C[1,1]}")
    fig.tight_layout(); done(n, fig, "Confusion matrices summed over all 20 patient-wise runs (4 magnifications x 5 splits; test images of different runs overlap), frozen features: RFRKM-final (top) and the baseline with the highest mean accuracy (bottom). " + " | ".join(note))


@figure("FB8_grouped_bars")
def _(n):
    fig, axs = plt.subplots(1, 3, figsize=(14, 4), sharey=True)
    for ax, bb in zip(axs, BBN):
        d = sel("frozen", "patient", bb)
        for k, (met, lab) in enumerate((("accuracy", "Accuracy (%)"), ("f1", "F1 (%)"), ("roc_auc", "ROC-AUC x 100"))):
            v = [d[d.model == m][met] * (100 if met == "roc_auc" else 1) for m in M8]; ax.bar(np.arange(8) + (k - 1) * 0.27, [x.mean() for x in v], 0.27, yerr=[x.std() for x in v], color=["#0072B2", "#009E73", "#E69F00"][k], label=lab, capsize=2, error_kw={"lw": 0.8})
        ax.set_xticks(range(8)); ax.set_xticklabels(M8, rotation=40, ha="right"); ax.set_title(BBN[bb] + " (frozen, patient-wise)"); ax.set_ylim(60, 100)
    axs[0].set_ylabel("Mean over 20 runs (+- std)"); axs[0].legend(frameon=False); fig.tight_layout(); done(n, fig, "Accuracy, F1 and ROC-AUC (x100) of RFRKM-final and the baselines, frozen features, patient-wise protocol; mean over 20 runs (4 magnifications x 5 splits), whiskers = std (dominated by magnification and patient-split differences). Axis starts at 60.")


@figure("FB9_radar")
def _(n):
    met = [("accuracy", "Acc", 100), ("balanced_acc", "BalAcc", 100), ("precision", "Prec", 100), ("recall", "Recall", 100), ("specificity", "Spec", 100), ("f1", "F1", 100), ("gmean", "G-mean", 100), ("mcc", "MCC", 1), ("roc_auc", "AUC", 1), ("pr_auc", "PR-AUC", 1)]
    ang = np.linspace(0, 2 * np.pi, len(met), endpoint=False); ang = np.r_[ang, ang[0]]; fig, axs = plt.subplots(1, 3, figsize=(14, 4.8), subplot_kw=dict(polar=True))
    for ax, bb in zip(axs, BBN):
        d = sel("frozen", "patient", bb); d = d[d.model.isin(M8)]; top = d.groupby("model").accuracy.mean().sort_values(ascending=False).index[:5]
        for m in top: v = [d[d.model == m][c].mean() / s for c, _, s in met]; ax.plot(ang, v + v[:1], color=COL[m], lw=2, label=m); ax.fill(ang, v + v[:1], color=COL[m], alpha=0.05)
        ax.set_xticks(ang[:-1]); ax.set_xticklabels([x[1] for x in met]); ax.set_ylim(0.5, 1.0); ax.set_title(BBN[bb] + ": top-5 by accuracy", pad=18); ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.32), frameon=False, ncol=2)
    done(n, fig, "Ten metrics (percent metrics /100) of the five models with the highest mean accuracy per backbone, frozen features, patient-wise protocol (mean over 20 runs). Radial axis starts at 0.5.")


@figure("FB10_heatmap")
def _(n):
    cols, mat = [], []; spec = [("frozen", "patient", bb) for bb in BBN] + [("fine-tuned", "patient", "resnet50"), ("frozen", "image", "resnet50")]
    for st, pr, bb in spec:
        for m in MAGS: cols.append(f"{BBN[bb]}\n{st}\n{pr}\n{m}")
    rows = ["RFRKM", "RFRKM-scaled", "RFRKM-final"] + BASE
    for mdl in rows:
        row = []
        for st, pr, bb in spec:
            for m in MAGS: x = DF[(DF.setting == st) & (DF.protocol == pr) & (DF.bb == bb) & (DF.mag == m) & (DF.model == mdl)].accuracy; row.append(x.mean() if len(x) else np.nan)
        mat.append(row)
    mat = np.array(mat); fig, ax = plt.subplots(figsize=(15, 4.8)); im = ax.imshow(mat, cmap="viridis", aspect="auto", vmin=np.nanmin(mat), vmax=np.nanmax(mat))
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]): ax.text(j, i, "" if np.isnan(mat[i, j]) else f"{mat[i, j]:.1f}", ha="center", va="center", color="white" if (not np.isnan(mat[i, j]) and mat[i, j] < np.nanmean(mat)) else "black", fontsize=7.5)
    ax.set_xticks(range(len(cols))); ax.set_xticklabels(cols, fontsize=6.5); ax.set_yticks(range(len(rows))); ax.set_yticklabels(rows); fig.colorbar(im, ax=ax).set_label("Mean test accuracy (%)"); ax.set_title("BreakHis: mean accuracy, model x (backbone, setting, protocol, magnification)")
    done(n, fig, "BreakHis mean test accuracy (%): frozen features of three backbones (patient-wise, mean of 5 splits), fine-tuned ResNet-50 (patient-wise split 0, one run) and frozen ResNet-50 with the image-level split (mean of 3 splits, patients overlap: not comparable with the patient-wise columns). Empty cells = not run.")


@figure("FB11_boxplots")
def _(n):
    fig, axs = plt.subplots(1, 3, figsize=(14, 4), sharey=True)
    for ax, bb in zip(axs, BBN):
        d = sel("frozen", "patient", bb); bp = ax.boxplot([d[d.model == m].accuracy.values for m in M8], patch_artist=True, widths=0.6, medianprops=dict(color="k"))
        for p_, m in zip(bp["boxes"], M8): p_.set_facecolor(COL[m]); p_.set_alpha(0.6)
        ax.set_xticks(range(1, 9)); ax.set_xticklabels(M8, rotation=45, ha="right", fontsize=8); ax.set_title(BBN[bb] + " (frozen, patient-wise)")
    axs[0].set_ylabel("Test accuracy per run (%)"); fig.tight_layout(); done(n, fig, "Spread of the test accuracy over the 20 patient-wise runs (4 magnifications x 5 splits) per model; the spread is dominated by the magnification and by which patients fall into the test split.")


@figure("FB12_cd_diagram")
def _(n):
    C = pd.read_csv(f"{ROOT}/results/stats_breakhis_cd.csv"); C = C[C.protocol == "patient"]; fig, axs = plt.subplots(3, 1, figsize=(9, 6.5))
    for ax, bb in zip(axs, BBN):
        c = C[C.backbone == bb].sort_values("avg_rank"); cd = c.CD_alpha05.iloc[0]; k = len(c); ax.set_xlim(k + 0.3, 0.7); ax.set_ylim(-1.6, 1.6); ax.axis("off"); ax.plot([1, k], [0, 0], "k", lw=1)
        for t in range(1, k + 1): ax.plot([t, t], [0, 0.08], "k", lw=1); ax.text(t, 0.2, str(t), ha="center", fontsize=8)
        half = k // 2
        for i, (_, r) in enumerate(c.iterrows()):
            up = i < half; yy = 0.6 + 0.3 * i if up else -(0.5 + 0.3 * (i - half)); ax.plot([r.avg_rank, r.avg_rank], [0, yy * 0.9], color=COL[r.model], lw=1.2)
            ax.text(r.avg_rank, yy, f"{r.model} ({r.avg_rank:.2f})", ha="center", va="bottom" if up else "top", fontsize=8, color=COL[r.model], fontweight="bold" if r.model == "RFRKM-final" else "normal")
        ranks = c.avg_rank.values; yb = -0.2; used = []
        for a_ in range(k):
            b_ = max(j for j in range(a_, k) if ranks[j] - ranks[a_] <= cd)
            if b_ > a_ and not any(a_ >= u0 and b_ <= u1 for u0, u1 in used): ax.plot([ranks[a_], ranks[b_]], [yb, yb], "k", lw=3); yb -= 0.12; used.append((a_, b_))
        ax.set_title(f"{BBN[bb]} (frozen, patient-wise), average accuracy rank over {int(c.n_blocks.iloc[0])} runs, CD = {cd:.2f}", fontsize=9, loc="left")
    fig.tight_layout(); done(n, fig, "Critical-difference diagrams (Nemenyi, alpha 0.05) of the average accuracy rank over 20 patient-wise runs (4 magnifications x 5 splits; the magnifications share patients, so the runs are not independent and the diagram is descriptive).")


@figure("FB13_time_accuracy")
def _(n):
    T = pd.read_csv(f"{ROOT}/results/timing_breakhis.csv"); fig, axs = plt.subplots(1, 3, figsize=(14, 4), sharey=True)
    for ax, bb in zip(axs, BBN):
        d = sel("frozen", "patient", bb)
        for m in ["RFRKM", "RFRKM-scaled"] + BASE:
            t = T[(T.backbone == bb) & (T.model == m)].fit_s_median.iloc[0]; a = d[d.model == m].accuracy.mean(); ax.scatter(t, a, s=70, color=COL[m], marker="D" if m.startswith("RFRKM") else "o", edgecolor="k", zorder=3); ax.annotate(m, (t, a), textcoords="offset points", xytext=(5, 4), fontsize=8)
        ax.set_xscale("log"); ax.set_xlabel("Fit time (s, log scale, single thread)"); ax.set_title(BBN[bb] + " (frozen, patient-wise)")
    axs[0].set_ylabel("Mean accuracy over 20 runs (%)"); fig.tight_layout(); done(n, fig, "Accuracy versus fit time of each model's selected configuration (BreakHis 100X, patient split 0, about 1,290 training images; median of repeated fits in one process with one BLAS thread). Feature extraction and CNN fine-tuning costs are not included.")


@figure("FB14_hyper_sensitivity")
def _(n):
    t = pd.read_csv(f"{ROOT}/results/tuning_BreakHis_patient_resnet50.csv"); fig, axs = plt.subplots(1, 2, figsize=(10.5, 3.8))
    for m, ls in (("RFRKM", "-"), ("RFRKM-scaled", "--")):
        g = t[t.model == m].copy(); P = g.params.apply(json.loads); g["lam"] = [np.log10(p["C"] * p["c1"]) for p in P]; g["sig"] = [np.log2(p["sig"]) for p in P]
        for ax, (col, lab) in zip(axs, (("lam", "log10(C x c1)"), ("sig", "log2(sig)"))):
            s = g.groupby(col).val_acc.agg(["mean", "std"]).reset_index(); ax.plot(s[col], 100 * s["mean"], ls, marker="o", ms=4, color=COL[m], label=m); ax.fill_between(s[col], 100 * (s["mean"] - s["std"].fillna(0)), 100 * (s["mean"] + s["std"].fillna(0)), color=COL[m], alpha=0.1); ax.set_xlabel(lab); ax.set_ylabel("Validation accuracy (%)")
    axs[0].legend(frameon=False); axs[0].set_title("ResNet-50 frozen, BreakHis patient-wise (all runs)"); fig.tight_layout(); done(n, fig, "Validation accuracy (given patient-wise validation split) versus log10(C x c1) and log2(sig) for the 60 sampled configurations of every run (ResNet-50 frozen features, all magnifications and splits); mean +- std over configurations that share the x value.")


@figure("FB15_tsne")
def _(n):
    from sklearn.manifold import TSNE
    X = np.load(f"{ROOT}/features/BreakHis_resnet50_all.npy").astype(float); fig, axs = plt.subplots(1, 2, figsize=(11, 4.6))
    for ax, mag in zip(axs, ("100X", "400X")):
        d = IDX[IDX.mag == mag]; Z = X[d.row.values]; Z = (Z - Z.mean(0)) / np.where(Z.std(0) == 0, 1, Z.std(0)); E = TSNE(n_components=2, perplexity=30, random_state=0, init="pca").fit_transform(Z)
        for c, nm, col in ((0, "benign", "#0072B2"), (1, "malignant", "#D55E00")): k = (d.label.values == c); ax.scatter(E[k, 0], E[k, 1], s=6, color=col, alpha=0.6, label=nm)
        ax.set_title(f"BreakHis {mag}: frozen ResNet-50 features"); ax.set_xticks([]); ax.set_yticks([])
    axs[0].legend(frameon=False, markerscale=3); fig.tight_layout(); done(n, fig, "t-SNE (perplexity 30, PCA init, seed 0) of standardized frozen ResNet-50 features for all BreakHis images at 100X and 400X; colour = class. Standardization here uses all images of the magnification (visualisation only, not used for any result). No modality colouring: BreakHis is histopathology only.")


@figure("FB16_score_distribution")
def _(n):
    fig, axs = plt.subplots(1, 3, figsize=(13, 3.8))
    for ax, bb in zip(axs, BBN):
        r = sel("frozen", "patient", bb, "RFRKM-final"); r = r[r.run == "100X_split0"].iloc[0]; y, s, _, _ = scores(r); bins = np.linspace(s.min(), s.max(), 30)
        for c, nm, col in ((0, "benign", "#0072B2"), (1, "malignant", "#D55E00")): ax.hist(s[y == c], bins=bins, alpha=0.6, color=col, label=nm)
        ax.axvline(0, color="k", ls=":", lw=1); ax.set_xlabel("RFRKM-final decision score (score_1 - score_0)"); ax.set_ylabel("Test images"); ax.set_title(f"{BBN[bb]} (100X, split 0, {r.src_model})")
    axs[0].legend(frameon=False); fig.tight_layout(); done(n, fig, "Decision-score histograms of RFRKM-final on the test images of BreakHis 100X, patient-wise split 0, frozen features. Scores are not calibrated probabilities.")


@figure("FB17_reported_vs_ours")
def _(n):
    rep = pd.read_csv(f"{ROOT}/results/BreakHis_paper_reported.csv"); fig, axs = plt.subplots(1, 2, figsize=(13, 4.2), sharey=False)
    for ax, (tbl, prot, mine) in zip(axs, (("Table 4", "patient", "patient-wise"), ("Table 2", "image", "image-level"))):
        labels, vals, errs, cols, hat = [], [], [], [], []
        for mag in MAGS:
            for mm in ("ResNet-50", "ResQ-50"):
                r = rep[(rep.table == tbl) & (rep.magnification == mag) & (rep.model == mm)].iloc[0]; labels.append(f"{mm}\n{mag}\n[reported]"); vals.append(r.acc_mean); errs.append(r.acc_std); cols.append("#999999"); hat.append("//")
            d = DF[(DF.setting == "frozen") & (DF.protocol == prot) & (DF.bb == "resnet50") & (DF.mag == mag) & (DF.model == "RFRKM-final")]
            if len(d): labels.append(f"RFRKM-final\n{mag}\n[our run]"); vals.append(d.accuracy.mean()); errs.append(d.accuracy.std()); cols.append("#D55E00"); hat.append("")
        b = ax.bar(range(len(vals)), vals, yerr=errs, color=cols, capsize=2, edgecolor="k")
        for bar, h in zip(b, hat): bar.set_hatch(h)
        ax.set_xticks(range(len(vals))); ax.set_xticklabels(labels, fontsize=6); ax.set_ylim(60, 101); ax.set_ylabel("BreakHis accuracy (%)"); ax.set_title(f"{mine}: ResQ {tbl} (reported) vs our run (frozen ResNet-50 features)", fontsize=9)
    done(n, fig, "BreakHis accuracy: ResQ-paper numbers (hatched grey, label reported_in_paper; Table 4 = patient-wise split, Table 2 = random image-level split, fine-tuned networks, their own splits) next to our RFRKM-final on frozen ResNet-50 features (orange; patient-wise: our patient split, 5 splits; image-level: 3 random splits). Different splits and training, not like-for-like.")


@figure("FB18_error_analysis")
def _(n):
    from PIL import Image
    r = sel("frozen", "patient", "resnet50", "RFRKM-final"); r = r[r.run == "100X_split0"].iloc[0]; y, s, p, rows = scores(r); wrong = np.where(p != y)[0]; order = wrong[np.argsort(-np.abs(s[wrong]))][:8]
    fig, axs = plt.subplots(2, 4, figsize=(12, 5.5)); axs = axs.ravel()
    for a in axs: a.axis("off")
    for a, i in zip(axs, order):
        rr = IDX[IDX.row == rows[i]].iloc[0]; a.imshow(Image.open(f"{BH_ROOT}/{rr.path}").convert("RGB")); a.set_title(f"true {rr.cls}\nscore {s[i]:+.2f}, patient {rr.patient_id}", fontsize=8)
    fig.suptitle(f"BreakHis 100X (patient split 0, frozen ResNet-50): {len(wrong)} of {len(y)} test images misclassified by RFRKM-final; the 8 most confident errors are shown", fontsize=9.5)
    done(n, fig, f"The eight test images misclassified by RFRKM-final with the largest |score| (BreakHis 100X, patient-wise split 0, frozen ResNet-50 features); {len(wrong)} of {len(y)} test images are misclassified in this run. File names/patients are in the title. No clinical interpretation is attempted.")


if CAP:
    old = {}
    if os.path.exists(f"{FIG}/captions.md"):
        for blk in open(f"{FIG}/captions.md", encoding="utf-8").read().split("\n### ")[1:]: old[blk.split("\n", 1)[0].strip()] = blk.split("\n", 1)[1]
    for k, v in CAP.items(): old[k] = f"**Caption:** {v}\n\n**Files:** figures/{k}.png, figures/{k}.pdf (300 dpi)\n"
    open(f"{FIG}/captions.md", "w", encoding="utf-8").write("# Figure captions and notes\n\n" + "\n".join(f"### {k}\n{old[k]}" for k in sorted(old)))
if SKIP:
    prev = open(f"{FIG}/SKIPPED.md", encoding="utf-8").read().split("\n") if os.path.exists(f"{FIG}/SKIPPED.md") else ["# Skipped / partial figures", ""]
    open(f"{FIG}/SKIPPED.md", "w", encoding="utf-8").write("\n".join(prev + [f"- {s}" for s in SKIP if f"- {s}" not in prev]) + "\n")
