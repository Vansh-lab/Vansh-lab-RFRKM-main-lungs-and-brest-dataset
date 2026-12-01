"""Lung figures (frozen features, own 35/35/30 split). PNG+PDF at 300 dpi in figures/, captions upserted into figures/captions.md (safe to re-run).
FL1 grouped bars of the TEST ERROR (100 - accuracy, %) per backbone (bars start at 0; accuracies are all > 99% so an accuracy axis would hide or exaggerate differences),
FL2 reported-vs-ours dot plot (their fully trained/distilled CNNs vs our frozen-feature RFRKM-final; different split; x axis does not start at 0 and says so), FL3 CD diagram over 9 blocks.
All numbers from results/Lung_summary.csv, Lung_notebook_output.csv, Lung_paper_reported.csv, stats_lung_cd.csv. Usage: python src/figures_lung.py"""
import os, sys, re
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); sys.path.insert(0, HERE)
R = lambda f: pd.read_csv(f"{ROOT}/results/{f}")
FIG = f"{ROOT}/figures"; os.makedirs(FIG, exist_ok=True)
plt.rcParams.update({"font.size": 10, "axes.titlesize": 10, "axes.labelsize": 10, "legend.fontsize": 9, "xtick.labelsize": 8.5, "ytick.labelsize": 9, "savefig.dpi": 300, "axes.spines.top": False, "axes.spines.right": False, "font.family": "DejaVu Sans"})
BBN = {"resnet50": "ResNet-50", "efficientnet_b0": "EfficientNet-B0", "densenet121": "DenseNet-121"}
BASE = ["SVM-RBF", "SVM-linear", "LogReg", "RandomForest", "KNN", "Ridge", "RVFL"]
M8 = ["RFRKM-final"] + BASE
COL = {"RFRKM-final": "#D55E00", "SVM-RBF": "#0072B2", "SVM-linear": "#56B4E9", "LogReg": "#009E73", "RandomForest": "#E69F00", "KNN": "#CC79A7", "Ridge": "#000000", "RVFL": "#999999"}
CAP = {}


def done(name, fig, cap): fig.savefig(f"{FIG}/{name}.png", bbox_inches="tight"); fig.savefig(f"{FIG}/{name}.pdf", bbox_inches="tight"); plt.close(fig); CAP[name] = cap; print("saved", name, flush=True)


def fl1(s):
    fig, axs = plt.subplots(1, 3, figsize=(13, 3.7), sharey=True); top = 0.0
    for b in ["resnet50", "efficientnet_b0", "densenet121"]:
        g = s[s.backbone == b].set_index("model"); top = max(top, max(100 - g.loc[m].accuracy_mean + np.nan_to_num(g.loc[m].accuracy_std) for m in M8))
    for ax, b in zip(axs, ["resnet50", "efficientnet_b0", "densenet121"]):
        g = s[s.backbone == b].set_index("model"); x = np.arange(len(M8)); err = [100 - g.loc[m].accuracy_mean for m in M8]; sd = [float(np.nan_to_num(g.loc[m].accuracy_std)) for m in M8]  # std is NaN if only one seed has finished
        ax.bar(x, err, yerr=sd, color=[COL[m] for m in M8], capsize=2, edgecolor="white")
        for xi, e, d in zip(x, err, sd): ax.text(xi, e + d + 0.012 * top, f"{e:.2f}", ha="center", va="bottom", fontsize=7.5)
        ax.set_xticks(x); ax.set_xticklabels(M8, rotation=45, ha="right"); ax.set_title(f"{BBN[b]} (frozen features)"); ax.set_ylim(0, top * 1.18)
    axs[0].set_ylabel("Test error (100 $-$ accuracy, %)")
    fig.tight_layout(); done("FL1_lung_grouped_bars", fig, "Lung, frozen features, own 35/35/30 split: test error (100 - accuracy, %) of RFRKM-final and the seven baselines; bars = mean over the three seeds, whiskers = std over seeds, bars start at 0. One test image is 0.019 percentage points.")


def fl2(s):
    nb = R("Lung_notebook_output.csv"); nb = nb[nb.notebook.str.startswith("01")].copy(); nb["acc"] = nb.test_acc * 100
    pr = R("Lung_paper_reported.csv"); dist = pr[pr['item'].str.contains("distilled student")].value
    rep = sorted(list(zip(nb.model, nb.acc)) + ([("distilled student (paper)", float(dist.iloc[0]))] if len(dist) else []), key=lambda t: t[1])
    ours = sorted([(f"RFRKM-final, frozen {BBN[b]}", float(s[(s.backbone == b) & (s.model == "RFRKM-final")].accuracy_mean.iloc[0])) for b in ["resnet50", "efficientnet_b0", "densenet121"]], key=lambda t: t[1])
    y1 = np.arange(len(rep)); y2 = np.arange(len(ours)) + len(rep) + 1
    lo = np.floor(min([v for _, v in rep] + [v for _, v in ours]) * 2) / 2 - 0.5; hi = 100.6
    fig, ax = plt.subplots(figsize=(6.6, 0.33 * (len(rep) + len(ours) + 1) + 1.3))
    ax.scatter([v for _, v in rep], y1, marker="s", s=38, color="#9970AB", label="reported (fully trained / distilled, notebook split)", zorder=3)
    ax.scatter([v for _, v in ours], y2, marker="o", s=38, color="#D55E00", label="our RFRKM-final (frozen features, our split)", zorder=3)
    for yy, (_, v) in zip(list(y1) + list(y2), rep + ours): ax.text(v + 0.09, yy, f"{v:.2f}", va="center", fontsize=7.5)
    ax.set_yticks(list(y1) + list(y2)); ax.set_yticklabels([n for n, _ in rep] + [n for n, _ in ours], fontsize=7.5)
    ax.set_xlim(lo, hi); ax.grid(axis="x", color="#dddddd", lw=0.6, zorder=0); ax.set_xlabel(f"Test accuracy (%)   [x axis starts at {lo:.1f}, not 0]")
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.45, -0.22), fontsize=7.5, ncol=1); ax.set_title("Reported CNNs (their split) vs our frozen-feature heads (our split): not like-for-like", fontsize=8.5)
    fig.tight_layout(); done("FL2_lung_reported_vs_ours", fig, "Lung accuracy: numbers reported in the Distill-FusionNet notebooks/paper (squares; fully trained or distilled networks on the notebooks' split) next to our frozen-feature RFRKM-final (circles; our own 35/35/30 split, mean over three seeds). Different protocols, not comparable. The x axis does not start at 0.")


def fl3():
    try: cd = R("stats_lung_cd.csv")
    except Exception: return
    if not len(cd): return
    cd = cd.sort_values("avg_rank"); CDv = cd.CD_alpha05.iloc[0]; k = len(cd); best = cd.avg_rank.min()
    fig, ax = plt.subplots(figsize=(8, 2.6)); ax.set_xlim(k + 0.5, 0.5); ax.set_ylim(0, 1); ax.axis("off")
    ax.plot([0.5, k + 0.5], [0.8, 0.8], "k", lw=1)
    for r in range(1, k + 1): ax.plot([r, r], [0.78, 0.82], "k", lw=1); ax.text(r, 0.86, str(r), ha="center", fontsize=8)
    for i, (_, row) in enumerate(cd.iterrows()):
        y = 0.6 - 0.07 * i; c = COL.get(row.model, "#444"); ax.plot([row.avg_rank, row.avg_rank], [0.8, y], color=c, lw=1.3); ax.plot([row.avg_rank, 0.7 if i < k / 2 else k + 0.3], [y, y], color=c, lw=1.3)
        ax.text(0.65 if i < k / 2 else k + 0.35, y, f"{row.model} ({row.avg_rank:.2f})", va="center", ha="right" if i < k / 2 else "left", fontsize=8, color=c)
    ax.plot([best, best + CDv], [0.93, 0.93], "k", lw=2.5); ax.text((best + best + CDv) / 2, 0.96, f"CD = {CDv:.2f}", ha="center", fontsize=8)
    ax.set_title("Lung (frozen), average accuracy rank over 9 blocks (3 seeds x 3 backbones, not independent)", fontsize=9)
    done("FL3_lung_cd_diagram", fig, "Lung, frozen features: average accuracy rank of RFRKM-final and the seven baselines over the 9 (seed x backbone) blocks (rank 1 = best, right). Blocks are not independent (shared images, overlapping training data), so the Nemenyi bar is indicative.")


def upsert_captions():
    p = f"{FIG}/captions.md"; txt = open(p, encoding="utf-8").read() if os.path.exists(p) else ""
    for n in CAP: txt = re.sub(rf"### {re.escape(n)}\n.*?(?=\n### |\Z)", "", txt, flags=re.S)
    txt = txt.rstrip() + "\n\n" + "".join(f"### {n}\n{c}\n\n**Files:** figures/{n}.png, figures/{n}.pdf (300 dpi)\n\n" for n, c in CAP.items())
    open(p, "w", encoding="utf-8").write(txt)


def main():
    s = R("Lung_summary.csv"); fl1(s); fl2(s); fl3(); upsert_captions()
    print("Lung figures done:", list(CAP))


if __name__ == "__main__":
    main()
