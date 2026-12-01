"""Frozen vs fine-tuned (paper-style protocol only). Reads existing CSVs only:
results/BI_summary.csv + BI_ranks.csv (frozen), results/BI_ft_summary.csv + BI_ft_ranks.csv (fine-tuned), BI_ft_cnn_head_*.csv, BI_paper_reported.csv.
Outputs results/BI_ft_vs_frozen{SUF}.md and .csv. Rank = accuracy rank among 9 models (RFRKM, RFRKM-scaled, 7 baselines); RFRKM-final (*) is ranked among 7 baselines + RFRKM-final."""
import os, sys, warnings, numpy as np, pandas as pd
from scipy.stats import wilcoxon
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R = lambda f: pd.read_csv(f"{ROOT}/results/{f}")
fs, fr, ts, tr = R("BI_summary.csv"), R("BI_ranks.csv"), R("BI_ft_summary.csv"), R("BI_ft_ranks.csv")
rep = R("BI_paper_reported.csv")
BBS = [("resnet50", "ResNet-50", "ft-resnet50"), ("densenet121", "DenseNet-121", "ft-densenet121")]
MODELS = ["RFRKM", "RFRKM-scaled", "RFRKM-final", "SVM-RBF", "SVM-linear", "LogReg", "RandomForest", "KNN", "Ridge", "RVFL"]
P = sys.argv[1] if len(sys.argv) > 1 else "paper"          # "paper" (default) or "robust"
SUF = "" if P == "paper" else "_robust"
PDESC = "paper-style protocol: given split 249/36, seeds 0-4" if P == "paper" else "robust protocol: 5x2 repeated stratified CV, 10 outer folds (pooled 285 images), fine-tuning redone inside every fold"

def rank(rk, bb, m):
    st = "with_RFRKM-final" if m == "RFRKM-final" else "all_variants"
    return int(rk[(rk.protocol == P) & (rk.backbone == bb) & (rk.set == st) & (rk.model == m)]["rank"].iloc[0])

def row(sm, bb, m):
    return sm[(sm.protocol == P) & (sm.backbone == bb) & (sm.model == m)].iloc[0]

md = [f"# BI: frozen vs fine-tuned features ({PDESC})\n",
      "Frozen = Step 4 (ImageNet weights, no training). Fine-tuned = CNN fine-tuned on train data only (20% of it held out as validation, early stopping), penultimate-layer features, then the same 9 models, same tuning, same 60-config budget.",
      ("mean ± std over 5 seeds; the seeds change only the tuning CV folds and RF/RVFL randomness. The CNN was fine-tuned once (seed 0) per backbone, so fine-tuning variance is NOT in the std. The 36 test images are the same in every seed (1 image = 2.78 points)."
       if P == "paper" else "mean ± std over the 10 outer folds (identical folds for frozen and fine-tuned). Each fold has its own fine-tuned CNN trained only on that fold's outer-train images, so fine-tuning variance IS inside the std. The 10 folds overlap in training data and are not independent."),
      "Rank = accuracy rank among 9 models (ties share the better rank); * = RFRKM-final ranked among the 7 baselines + RFRKM-final.\n"]
long, avg = [], {}
for bb, bt, ftb in BBS:
    md += [f"## {bt}\n", "| Model | Frozen acc | Frozen AUC | Frozen MCC | Frozen rank | Fine-tuned acc | Fine-tuned AUC | Fine-tuned MCC | Fine-tuned rank | Δ acc (ft − frozen) |", "|---|---|---|---|---|---|---|---|---|---|"]
    for m in MODELS:
        a, b = row(fs, bb, m), row(ts, ftb, m); ra, rb = rank(fr, bb, m), rank(tr, ftb, m)
        star = "*" if m == "RFRKM-final" else ""
        md.append(f"| {m} | {a.accuracy_mean:.2f} ± {a.accuracy_std:.2f} | {a.roc_auc_mean:.3f} ± {a.roc_auc_std:.3f} | {a.mcc_mean:.3f} ± {a.mcc_std:.3f} | {ra}{star} | "
                  f"{b.accuracy_mean:.2f} ± {b.accuracy_std:.2f} | {b.roc_auc_mean:.3f} ± {b.roc_auc_std:.3f} | {b.mcc_mean:.3f} ± {b.mcc_std:.3f} | {rb}{star} | {b.accuracy_mean - a.accuracy_mean:+.2f} |")
        long.append(dict(backbone=bt, model=m, frozen_acc_mean=a.accuracy_mean, frozen_acc_std=a.accuracy_std, frozen_auc_mean=a.roc_auc_mean, frozen_mcc_mean=a.mcc_mean, frozen_rank=ra,
                         ft_acc_mean=b.accuracy_mean, ft_acc_std=b.accuracy_std, ft_auc_mean=b.roc_auc_mean, ft_mcc_mean=b.mcc_mean, ft_rank=rb, delta_acc=b.accuracy_mean - a.accuracy_mean))
        avg.setdefault(m, []).append((ra, rb))
    if P == "paper":
        h = R(f"BI_ft_cnn_head_{bb}.csv"); t = h[h.split == "test"].iloc[0]
        md.append(f"| *Fine-tuned CNN, own linear head (reference, 1 run)* | - | - | - | - | {t.accuracy:.2f} (single run) | {t.roc_auc:.3f} | {t.mcc:.3f} | - | - |")
    if bb == "resnet50":
        for mm in ("ResNet-50", "ResQ-50"):
            r = rep[rep.model == mm].iloc[0]
            md.append(f"| *{mm}, reported in paper (ResQ Table 3, 5-fold CV, different protocol)* | - | - | - | - | {r.acc_mean:.2f} ± {r.acc_std:.2f} | - | {r.mcc:.2f} | - | - |")
    md.append("")
if P == "robust":
    md += ["## Paired test, fine-tuned minus frozen accuracy over the same 10 folds (Wilcoxon, raw p, no multiplicity correction)\n", "| Backbone | Model | mean Δ acc | folds ft better / tie / worse | p |", "|---|---|---|---|---|"]
    for bb, bt, ftb in BBS:
        a_ = pd.read_csv(f"{ROOT}/results/BI_robust_{bb}.csv").drop_duplicates(["run", "model"]); b_ = pd.read_csv(f"{ROOT}/results/BI_robust_{ftb}.csv").drop_duplicates(["run", "model"])
        pa, pb = a_.pivot(index="run", columns="model", values="accuracy"), b_.pivot(index="run", columns="model", values="accuracy")
        for m in MODELS:          # RFRKM-final has no raw rows (it is a per-run copy), so it is skipped here
            if m not in pa or m not in pb: continue
            d = pb[m] - pa[m]
            with warnings.catch_warnings():
                warnings.simplefilter("ignore"); p_ = wilcoxon(d, zero_method="wilcox").pvalue if (d != 0).any() else 1.0
            md.append(f"| {bt} | {m} | {d.mean():+.2f} | {int((d>0).sum())} / {int((d==0).sum())} / {int((d<0).sum())} | {p_:.3f} |")
    md.append("")
md += ["## Average accuracy rank over ResNet-50 and DenseNet-121\n", "| Model | Frozen | Fine-tuned |", "|---|---|---|"]
for m, v in sorted(avg.items(), key=lambda kv: sum(x[1] for x in kv[1])):
    fa, fb = sum(x[0] for x in v) / len(v), sum(x[1] for x in v) / len(v)
    md.append(f"| {m}{'*' if m == 'RFRKM-final' else ''} | {fa:.2f} | {fb:.2f} |"); long.append(dict(backbone="AVERAGE(ResNet-50,DenseNet-121)", model=m, frozen_rank=fa, ft_rank=fb))
md.append("\n(Rows sorted by the fine-tuned average rank. * = rank among 8 models.)\n")
md.append("## Where RFRKM is ahead and where not (from the tables above)\n")
for bb, bt, ftb in BBS:
    for lab, sm, rk, b in (("frozen", fs, fr, bb), ("fine-tuned", ts, tr, ftb)):
        g = rk[(rk.protocol == P) & (rk.backbone == b) & (rk.set == "all_variants")].sort_values("rank"); top = g[g["rank"] == g["rank"].min()]
        md.append(f"- {bt}, {lab}: 1st = " + ", ".join(f"{r.model} ({r.accuracy_mean:.2f})" for _, r in top.iterrows()) +
                  f"; RFRKM rank {rank(rk, b, 'RFRKM')}, RFRKM-scaled {rank(rk, b, 'RFRKM-scaled')} (of 9), RFRKM-final {rank(rk, b, 'RFRKM-final')} (of 8).")
open(f"{ROOT}/results/BI_ft_vs_frozen{SUF}.md", "w", encoding="utf-8").write("\n".join(md))
pd.DataFrame(long).to_csv(f"{ROOT}/results/BI_ft_vs_frozen{SUF}.csv", index=False)
print("\n".join(md))
