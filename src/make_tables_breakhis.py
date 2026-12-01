"""BreakHis tables (T1 update, T4, T6b, T7b, T8b, T9b, T10b) as CSV + Markdown + LaTeX in results/tables/. Reads existing CSVs only. Takeaway lines are computed from the data.
Image-level (patients overlap) and patient-wise numbers are always in separate rows/labels; reported-in-paper numbers keep their own label."""
import os, sys, glob, json
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); sys.path.insert(0, HERE)
from make_tables import save, f2, tex_escape      # reuses the writer (importing make_tables re-creates T1-T10 for BI; harmless, deterministic)
from breakhis_data import load_index, patient_split, MAGS
R = lambda f: pd.read_csv(f"{ROOT}/results/{f}")
S, RK, PO, BO, FR, CD = R("BreakHis_summary.csv"), R("BreakHis_ranks.csv"), R("stats_breakhis_posthoc.csv"), R("stats_breakhis_bootstrap.csv"), R("stats_breakhis_friedman.csv"), R("stats_breakhis_cd.csv")
BBN = {"resnet50": "ResNet-50", "efficientnet_b0": "EfficientNet-B0", "densenet121": "DenseNet-121"}
ORDER = ["RFRKM", "RFRKM-scaled", "RFRKM-final", "SVM-RBF", "SVM-linear", "LogReg", "RandomForest", "KNN", "Ridge", "RVFL"]
idx = load_index(); PENDING = "[PENDING: dataset not run]"
LAB = {"patient": "patient-wise 3:1:1 (zero patient overlap)", "image": "image-level random 3:1:1 (patients overlap)"}

# ---- T1 (all datasets) ----
ps = patient_split(idx, 0); pt = idx.assign(split=ps).drop_duplicates("patient_id")
t1 = pd.DataFrame([
    dict(dataset="Bioimaging2015 (BI)", modality="H&E histology 200x", task="benign vs malignant", images="285 (124+18 B, 125+18 M)", patients="n/a (no IDs)", split="given 249/36; 5x2 CV on 285", status="run"),
    dict(dataset="BreakHis (40X/100X/200X/400X)", modality="H&E histology", task="benign vs malignant", images="7,909 (2,480 B / 5,429 M; 40X 1,995, 100X 2,081, 200X 2,013, 400X 1,820)", patients="82 (24 benign, 58 malignant)",
         split=f"patient-wise 60/20/20 % of patients, 5 seeds (split 0: {pt[pt.split=='train'].shape[0]}/{pt[pt.split=='val'].shape[0]}/{pt[pt.split=='test'].shape[0]} patients); image-level random 3:1:1 as a separate protocol", status="run"),
    dict(dataset="Lung (CT + histopathology, 4 sources combined)", modality="CT / histopathology", task="non-cancerous vs cancerous", images=PENDING, patients=PENDING, split="notebook 35/35/30 (decided)", status="paused: required two-class Kaggle data not available")])
save("T1_datasets", t1, "Dataset summary", "BI and BreakHis were run; the Lung dataset was not (the supplied 1,000-image 4-class CT set is a different dataset).", "BreakHis counts are from the files on disk; the patient-wise split is ours and differs from the ResQ authors' split.")

# ---- T4 BreakHis results ----
rows = []
for (setting, prot, bbs) in (("frozen", "patient", list(BBN)), ("ft", "patient", ["ft-resnet50"]), ("frozen", "image", ["resnet50"])):
    for bb in bbs:
        for mag in MAGS:
            for m in ORDER:
                r = S[(S.protocol == prot) & (S.backbone == bb) & (S.mag == mag) & (S.model == m)]
                if r.empty: continue
                r = r.iloc[0]; st = "with_RFRKM-final" if m == "RFRKM-final" else "all_variants"; rk = RK[(RK.protocol == prot) & (RK.backbone == bb) & (RK.mag == mag) & (RK.set == st) & (RK.model == m)]["rank"]
                rows.append({"protocol": LAB[prot], "setting": "fine-tuned" if bb.startswith("ft-") else "frozen", "backbone": BBN[bb.replace("ft-", "")], "magnification": mag, "model": m, "n_runs": int(r.n_runs),
                             "accuracy": f2(r.accuracy_mean, 0 if np.isnan(r.accuracy_std) else r.accuracy_std) if r.n_runs > 1 else f"{r.accuracy_mean:.2f} (single run)", "F1": f"{r.f1_mean:.2f}", "ROC-AUC": f"{r.roc_auc_mean:.3f}", "MCC": f"{r.mcc_mean:.3f}", "rank (acc)": f"{int(rk.iloc[0])}{'*' if m == 'RFRKM-final' else ''}" if len(rk) else ""})
T4 = pd.DataFrame(rows)
lead = []
for (prot, bb, mag), g in RK[RK.set == "all_variants"].groupby(["protocol", "backbone", "mag"]):
    top = g[g["rank"] == g["rank"].min()].model.tolist()
    if any(x.startswith("RFRKM") for x in top): lead.append(f"{prot}/{bb}/{mag}")
ngroups = RK[RK.set == "all_variants"].groupby(["protocol", "backbone", "mag"]).ngroups
sigpos = PO[PO.significant_after_holm_005 & (PO.mean_diff_acc > 0)].groupby(["protocol", "backbone"]).other.apply(list); signeg = PO[PO.significant_after_holm_005 & (PO.mean_diff_acc < 0)].groupby(["protocol", "backbone"]).other.apply(list)
tk4 = (f"By mean accuracy an RFRKM variant is first in {len(lead)} of {ngroups} (protocol, backbone, magnification) groups ({', '.join(lead) if lead else 'none'}). After Holm correction (blocks = magnification x split, not independent) RFRKM-final is significantly better than: "
       + ("; ".join(f"{k[0]}/{k[1]}: {', '.join(v)}" for k, v in sigpos.items()) or "no baseline") + "; significantly worse than: " + ("; ".join(f"{k[0]}/{k[1]}: {', '.join(v)}" for k, v in signeg.items()) or "no baseline") + ".")
save("T4_BreakHis_results", T4, "BreakHis results (patient-wise and image-level protocols are separate; frozen and fine-tuned separate)", tk4,
     "Patient-wise: mean±std over 5 patient-wise splits (60/20/20 % of the 82 patients); the test split has about 17 patients, so results depend strongly on which patients are in it. Fine-tuned: one split (split 0), one run per magnification (no std). Image-level: 3 random splits, ResNet-50 features only, patients overlap between train and test. * = RFRKM-final ranked among 7 baselines + itself.")

# ---- T6b reported vs ours ----
rep = R("BreakHis_paper_reported.csv"); rows = []
for _, r in rep.iterrows():
    rows.append(dict(source_label="reported_in_paper", source=f"ResQ {r.table}: {r.protocol_in_paper}", magnification=r.magnification, model=r.model, accuracy=f2(r.acc_mean, r.acc_std), F1=f2(r.f1_mean, r.f1_std), MCC=f"{r.mcc:.2f}"))
for prot, bbs in (("patient", ["resnet50", "ft-resnet50"]), ("image", ["resnet50"])):
    for bb in bbs:
        for mag in MAGS:
            for m in ("RFRKM-final", "SVM-RBF"):
                r = S[(S.protocol == prot) & (S.backbone == bb) & (S.mag == mag) & (S.model == m)]
                if r.empty: continue
                r = r.iloc[0]; rows.append(dict(source_label="our_run", source=f"{LAB[prot]}, {'fine-tuned' if bb.startswith('ft-') else 'frozen'} ResNet-50 features", magnification=mag, model=m,
                                                accuracy=f2(r.accuracy_mean, 0 if np.isnan(r.accuracy_std) else r.accuracy_std) if r.n_runs > 1 else f"{r.accuracy_mean:.2f} (single run)", F1=f"{r.f1_mean:.2f}", MCC=f"{r.mcc_mean:.3f}"))
save("T6b_BreakHis_reported_vs_ours", pd.DataFrame(rows), "BreakHis: reported in paper (ResQ Tables 2, 4, 5) vs our run (labels kept separate)",
     "Our frozen-feature runs are not like-for-like with ResQ's numbers (fine-tuned ResNet/ResQ networks, their own splits, their own cross-validation); no superiority claim in either direction.",
     "ResQ Table 4 is a patient-wise split of theirs; our patient-wise split differs. Image-level random splits leak patients across train and test in both ResQ Table 2 and our image-level runs.")

# ---- T7b time ----
if os.path.exists(f"{ROOT}/results/timing_breakhis.csv"):
    T = R("timing_breakhis.csv"); t7 = T[["backbone", "model", "dim", "n_train", "fit_s_median", "fit_s_min", "fit_s_max", "infer_ms_per_image", "params_kept_at_inference"]].copy(); t7["backbone"] = t7.backbone.map(BBN)
    for c in ("fit_s_median", "fit_s_min", "fit_s_max"): t7[c] = t7[c].map(lambda v: f"{v:.3f}")
    t7["infer_ms_per_image"] = t7.infer_ms_per_image.map(lambda v: f"{v:.3f}")
    mt = T.groupby("model").fit_s_median.mean().sort_values()
    save("T7b_BreakHis_time_params", t7, "BreakHis timing (100X, patient split 0, about 1,290 training images; each model's selected config; single thread, median of repeated fits)",
         "Mean fit time over backbones, fastest to slowest: " + ", ".join(f"{m} {v:.3f}s" for m, v in mt.items()) + ".", "Measured with src/timing_breakhis.py in one process with a single BLAS thread, nothing else running.")
# ---- T8b ablation ----
fa = [f for f in glob.glob(f"{ROOT}/results/ablation_breakhis_*.csv")]
if fa:
    ab = pd.concat([pd.read_csv(f) for f in fa], ignore_index=True); rows = []; names = {"RFRKM": "sum (original)", "RFRKM-scaled": "sum, scaled", "RFRKM-rbfonly": "RBF only", "RFRKM-rbfonly-scaled": "RBF only, scaled", "RFRKM-linonly": "linear only"}
    for setting, bb in (("frozen", "resnet50"), ("fine-tuned", "ft-resnet50")):
        for mag in MAGS:
            row = {"setting": setting, "backbone": "ResNet-50", "magnification": mag}
            for k, lab in names.items():
                if k in ("RFRKM", "RFRKM-scaled"): r = S[(S.protocol == "patient") & (S.backbone == bb) & (S.mag == mag) & (S.model == k)]; v = (f2(r.accuracy_mean.iloc[0], r.accuracy_std.iloc[0]) if r.n_runs.iloc[0] > 1 else f"{r.accuracy_mean.iloc[0]:.2f}") if len(r) else ""
                else: g = ab[(ab.backbone == bb) & (ab.mag == mag) & (ab.model == k)].accuracy; v = (f2(g.mean(), g.std()) if len(g) > 1 else f"{g.mean():.2f}") if len(g) else ""
                row[lab] = v
            rows.append(row)
    save("T8b_BreakHis_ablation", pd.DataFrame(rows), "BreakHis ablation: kernel parts and feature scaling (test accuracy %, patient-wise, ResNet-50)", "Kernel-part variants compared under the same protocol; see the table for which variant has the highest mean in each magnification (frozen: mean±std over 5 splits; fine-tuned: single run).")
# ---- T9b stats ----
rows = []
for (prot, bb), f in FR.groupby(["protocol", "backbone"]):
    f = f.iloc[0]; c = CD[(CD.protocol == prot) & (CD.backbone == bb)]; rf = c[c.model == "RFRKM-final"].iloc[0]; best = c.loc[c.avg_rank.idxmin()]; w = PO[(PO.protocol == prot) & (PO.backbone == bb)]
    rows.append({"protocol": LAB[prot], "backbone": BBN[bb], "blocks": int(f.n_blocks), "Friedman p": f"{f.friedman_p:.4f}", "best avg-rank model": f"{best.model} ({best.avg_rank:.2f})", "RFRKM-final avg rank": f"{rf.avg_rank:.2f}", "CD (0.05)": f"{rf.CD_alpha05:.2f}",
                 "RFRKM-final within CD of best": "yes" if rf.within_CD_of_best else "no", "baselines beaten (Holm)": ", ".join(w[w.significant_after_holm_005 & (w.mean_diff_acc > 0)].other) or "none", "baselines better (Holm)": ", ".join(w[w.significant_after_holm_005 & (w.mean_diff_acc < 0)].other) or "none"})
if rows: save("T9b_BreakHis_stats", pd.DataFrame(rows), "BreakHis: Friedman, Nemenyi CD and Holm-corrected Wilcoxon (RFRKM-final vs baselines)", "See the last two columns for where RFRKM-final is significantly better or worse after Holm correction.", "Blocks = magnification x split; magnifications share the same patients, so blocks are not independent: descriptive/indicative. Fine-tuned runs have too few blocks for tests.")
# ---- T10b overall rank ----
g = RK[RK.set == "with_RFRKM-final"].groupby(["protocol", "backbone", "model"])["rank"].mean().reset_index(); rows = []
for (prot, bb), h in g.groupby(["protocol", "backbone"]):
    h = h.sort_values("rank")
    for _, r in h.iterrows(): rows.append({"protocol": LAB[prot], "setting": "fine-tuned" if bb.startswith("ft-") else "frozen", "backbone": BBN[bb.replace("ft-", "")], "model": r.model, "mean rank over magnifications (8 models)": f"{r['rank']:.2f}"})
T10 = pd.DataFrame(rows); pos = []
for (p_, b_), h in T10.groupby(["protocol", "backbone"], sort=False):
    hh = h.reset_index(drop=True); pos.append(f"{p_.split(' ')[0]}/{b_}: {int(hh[hh.model == 'RFRKM-final'].index[0]) + 1}")
save("T10b_BreakHis_overall_rank", T10, "BreakHis: mean accuracy rank over the four magnifications (7 baselines + RFRKM-final)", "RFRKM-final position among 8 (by mean rank over magnifications): " + "; ".join(pos) + ".", "Ranks are per magnification by mean accuracy over splits, then averaged over magnifications.")
print("BreakHis tables written")
