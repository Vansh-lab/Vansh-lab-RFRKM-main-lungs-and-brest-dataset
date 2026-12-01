"""Formats BI results into one set of tables. Reads ONLY results/BI_summary.csv and results/BI_ranks.csv (nothing is re-run or re-estimated).
Rank = rank by mean accuracy (ties share the lower rank number). RFRKM, RFRKM-scaled and the 7 baselines are ranked together (9 models, 'all_variants').
RFRKM-final is a per-run copy of one of the two RFRKM variants, so it is NOT ranked inside that set; its rank is shown as its position among
the 7 baselines + RFRKM-final (8 models, 'with_RFRKM-final')."""
import os, pandas as pd
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
s = pd.read_csv(f"{ROOT}/results/BI_summary.csv"); rk = pd.read_csv(f"{ROOT}/results/BI_ranks.csv")
PROT = [("robust", "Robust protocol: 5x2 repeated stratified CV, 10 outer folds (pooled 285 images)"),
        ("paper", "Paper-style protocol: given split 249/36, seeds 0-4 (test set = same 36 images in every seed)")]
BBS = [("resnet50", "ResNet-50"), ("efficientnet_b0", "EfficientNet-B0"), ("densenet121", "DenseNet-121")]
MODELS = ["RFRKM", "RFRKM-scaled", "RFRKM-final", "SVM-RBF", "SVM-linear", "LogReg", "RandomForest", "KNN", "Ridge", "RVFL"]
COLS = [("accuracy", "Accuracy", 2), ("balanced_acc", "Balanced Acc", 2), ("precision", "Precision", 2), ("recall", "Recall", 2),
        ("specificity", "Specificity", 2), ("f1", "F1", 2), ("gmean", "G-mean", 2), ("mcc", "MCC", 3), ("roc_auc", "ROC-AUC", 3), ("pr_auc", "PR-AUC", 3)]

def rank_of(p, b, m):
    st = "with_RFRKM-final" if m == "RFRKM-final" else "all_variants"
    return int(rk[(rk.protocol == p) & (rk.backbone == b) & (rk.set == st) & (rk.model == m)]["rank"].iloc[0])

long, md = [], ["# BI full results (Step 4)\n",
    "All numbers come from `results/BI_summary.csv` / `results/BI_ranks.csv`. mean ± std over runs (robust: 10 folds; paper-style: 5 seeds). Percent metrics in %, MCC/AUC/PR-AUC in [0,1]. Positive class = malignant.",
    "Rank = by mean accuracy among 9 models (RFRKM, RFRKM-scaled, 7 baselines); RFRKM-final's rank (marked *) is among the 7 baselines + RFRKM-final (8 models), because it is a copy of one RFRKM variant chosen on validation data only. Ties share the better rank.\n"]
avg = {}
for p, ptitle in PROT:
    md.append(f"## {ptitle}\n")
    for b, bt in BBS:
        md.append(f"### {bt}\n"); md.append("| Model | " + " | ".join(c[1] for c in COLS) + " | Rank (acc) |"); md.append("|---" * (len(COLS) + 2) + "|")
        for m in MODELS:
            r = s[(s.protocol == p) & (s.backbone == b) & (s.model == m)].iloc[0]
            cells = [f"{r[c+'_mean']:.{d}f} ± {r[c+'_std']:.{d}f}" for c, _, d in COLS]
            rr = rank_of(p, b, m); md.append(f"| {m} | " + " | ".join(cells) + f" | {rr}{'*' if m == 'RFRKM-final' else ''} |")
            row = dict(protocol=p, backbone=b, model=m, n_runs=int(r.n_runs), rank_accuracy=rr, rank_set="8 models (7 baselines + RFRKM-final)" if m == "RFRKM-final" else "9 models")
            for c, name, d in COLS: row[f"{c}_mean"], row[f"{c}_std"] = r[c + "_mean"], r[c + "_std"]
            long.append(row); avg.setdefault((p, m), []).append(rr)
        md.append("")
md.append("## Average accuracy rank over the three backbones\n")
for p, ptitle in PROT:
    md.append(f"**{ptitle}**\n"); md.append("| Model | ResNet-50 | EfficientNet-B0 | DenseNet-121 | Average rank |"); md.append("|---|---|---|---|---|")
    t = sorted(((sum(v) / len(v), m, v) for (pp, m), v in avg.items() if pp == p), key=lambda x: (x[0], x[1]))
    for a, m, v in t: md.append(f"| {m}{'*' if m == 'RFRKM-final' else ''} | {v[0]} | {v[1]} | {v[2]} | {a:.2f} |")
    md.append("")
    for a, m, v in t: long.append(dict(protocol=p, backbone="AVERAGE_OVER_BACKBONES", model=m, rank_accuracy=a, rank_set="8 models" if m == "RFRKM-final" else "9 models"))
md.append("(* = ranked among 7 baselines + RFRKM-final only; see note above.)\n")
md.append("## Where RFRKM is 1st and where it is not (from the ranks above)\n")
for p, ptitle in PROT:
    md.append(f"**{ptitle}**\n")
    for b, bt in BBS:
        g = rk[(rk.protocol == p) & (rk.backbone == b) & (rk.set == "all_variants")].sort_values("rank")
        top = g[g["rank"] == g["rank"].min()]; a = {m: int(g[g.model == m]["rank"].iloc[0]) for m in ("RFRKM", "RFRKM-scaled")}
        fin = rank_of(p, b, "RFRKM-final")
        best = ", ".join(f"{r.model} ({r.accuracy_mean:.2f})" for _, r in top.iterrows())
        md.append(f"- {bt}: 1st = {best}. RFRKM rank {a['RFRKM']}, RFRKM-scaled rank {a['RFRKM-scaled']} (of 9); RFRKM-final rank {fin} (of 8). " +
                  ("An RFRKM variant is 1st." if any(x.startswith("RFRKM") for x in top.model) else "No RFRKM variant is 1st."))
    md.append("")
open(f"{ROOT}/results/BI_full_tables.md", "w", encoding="utf-8").write("\n".join(md))
pd.DataFrame(long).to_csv(f"{ROOT}/results/BI_full_tables.csv", index=False)
print("\n".join(md))
