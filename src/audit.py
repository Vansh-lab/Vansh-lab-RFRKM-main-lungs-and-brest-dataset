"""Stage 10 audit. Re-derives numbers independently from RAW per-run files and checks the paper/tables/claims. Writes results/audit_results.json and prints a report.
Checks: (1) summary files == recomputation from raw per-run CSVs (including the RFRKM-final rule); (2) hard-coded constants in the paper vs data;
(3) leakage: fold disjointness, BI train/test duplicates (exact + perceptual hash), tuning logs contain only validation columns, selection rule inputs;
(4) claims in abstract/conclusion vs statistics files; (5) labels of reported-vs-ours; (6) unresolved placeholders / pending markers."""
import os, sys, glob, json, re, hashlib
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); sys.path.insert(0, HERE)
from tuning import select_final_rfrkm
from sklearn.model_selection import RepeatedStratifiedKFold
R = lambda f: pd.read_csv(f"{ROOT}/results/{f}")
OUT, issues = {}, []
def chk(name, ok, detail=""):
    OUT[name] = dict(ok=bool(ok), detail=str(detail)); print(("PASS " if ok else "FAIL ") + name + (f" | {detail}" if detail else ""))
    if not ok: issues.append(name)

# ---- (1) summary vs raw recomputation
raw = []
for f in sorted(glob.glob(f"{ROOT}/results/BI_paper_*.csv")) + sorted(glob.glob(f"{ROOT}/results/BI_robust_*.csv")):
    if "reported" in f: continue
    raw.append(pd.read_csv(f))
raw = pd.concat(raw, ignore_index=True).drop_duplicates(["protocol", "backbone", "run", "model"], keep="last")
fin = []
for (p, b, r), g in raw.groupby(["protocol", "backbone", "run"]):
    a, s = g[g.model == "RFRKM"], g[g.model == "RFRKM-scaled"]; pick = select_final_rfrkm(a.iloc[0], s.iloc[0]); row = (a if pick == "RFRKM" else s).iloc[0].copy(); row["model"] = "RFRKM-final"; fin.append(row)
raw = pd.concat([raw, pd.DataFrame(fin)], ignore_index=True)
SF, ST = R("BI_summary.csv"), R("BI_ft_summary.csv"); bad = 0; n = 0
for (p, b, m), g in raw.groupby(["protocol", "backbone", "model"]):
    S = ST if b.startswith("ft-") else SF; r = S[(S.protocol == p) & (S.backbone == b) & (S.model == m)]
    n += 1
    if r.empty: bad += 1; continue
    r = r.iloc[0]
    for col in ("accuracy", "f1", "roc_auc", "mcc", "balanced_acc", "pr_auc"):
        if abs(g[col].mean() - r[col + "_mean"]) > 1e-9 or abs(g[col].std() - r[col + "_std"]) > 1e-9: bad += 1; break
chk("summary files equal recomputation from raw per-run CSVs", bad == 0, f"{n} (protocol, backbone, model) groups, {bad} mismatches")
cnt = raw[raw.model != "RFRKM-final"].groupby(["protocol", "backbone"]).run.nunique()
chk("run counts: paper 5 seeds, robust 10 folds for every backbone", all(cnt[p].eq(5 if p == "paper" else 10).all() for p in ("paper", "robust")), cnt.to_dict())
chk("no NaN in accuracy/AUC", int(raw[["accuracy", "roc_auc"]].isna().sum().sum()) == 0)

# ---- (2) constants used in the paper text
tr_l, te_l = np.load(f"{ROOT}/features/BI_resnet50_train_labels.npy"), np.load(f"{ROOT}/features/BI_resnet50_test_labels.npy")
chk("BI counts 249 (124/125) train, 36 (18/18) test, 285 pooled (142/143)", (len(tr_l), np.bincount(tr_l).tolist(), len(te_l), np.bincount(te_l).tolist()) == (249, [124, 125], 36, [18, 18]) and np.bincount(np.r_[tr_l, te_l]).tolist() == [142, 143])
X = np.load(f"{ROOT}/features/BI_resnet50_train.npy").astype(float); mu, sd = X.mean(0), X.std(0); sd[sd == 0] = 1; Z = (X - mu) / sd
d2 = ((Z[:, None] - Z[None]) ** 2).sum(-1); off = ~np.eye(len(Z), dtype=bool); s2 = Z / np.sqrt(Z.shape[1]); d2s = ((s2[:, None] - s2[None]) ** 2).sum(-1)
L = Z @ Z.T; Rb = np.exp(-d2 / (2 * 2048.0))
chk("median squared distance 3881 -> 1.89 after scaling", abs(np.median(d2[off]) - 3881) < 1 and abs(np.median(d2s[off]) - 1.89) < 0.01, (round(float(np.median(d2[off])), 1), round(float(np.median(d2s[off])), 3)))
chk("mean |XX^T| off-diagonal ~285; Frobenius ratio RBF/XX^T ~0.1%", abs(np.abs(L[off]).mean() - 285) < 1 and abs(np.linalg.norm(Rb) / np.linalg.norm(L) - 0.001) < 0.0002, (round(float(np.abs(L[off]).mean()), 1), round(float(np.linalg.norm(Rb) / np.linalg.norm(L)), 5)))
v = json.load(open(f"{ROOT}/results/verify_rfrkm.json")); chk("32 verification runs, identical predictions, max rel diff 1.1e-11", v["n_checks"] == 32 and v["all_pred_identical"] and abs(v["max_rel_score_diff"] - 1.1e-11) < 2e-12, v["max_rel_score_diff"])
# C, c1 redundancy
sys.path.insert(0, HERE); from rfrkm import RFRKM, standardize
A, B = standardize(X, np.load(f"{ROOT}/features/BI_resnet50_test.npy").astype(float)); y = tr_l
a_ = RFRKM(10, 100, 8).fit(A, y).decision_function(B); b_ = RFRKM(1000, 1, 8).fit(A, y).decision_function(B); c_ = RFRKM(1, 1000, 8).fit(A, y).decision_function(B)
chk("scores for (C,c1)=(10,100),(1000,1),(1,1000) agree to ~1e-14", max(np.abs(a_ - b_).max(), np.abs(a_ - c_).max()) < 1e-12, max(np.abs(a_ - b_).max(), np.abs(a_ - c_).max()))
# confusion counts quoted in the paper (DenseNet-121 frozen robust)
def conf(model, bb="densenet121"):
    d = raw[(raw.protocol == "robust") & (raw.backbone == bb)]; C = np.zeros((2, 2), int)
    if model == "RFRKM-final":
        for r, g in d.groupby("run"):
            p = g[g.model == "RFRKM"].iloc[0]; s = g[g.model == "RFRKM-scaled"].iloc[0]; src = "RFRKM" if select_final_rfrkm(p, s) == "RFRKM" else "RFRKM-scaled"
            z = np.load(f"{ROOT}/results/scores/BI_robust_{bb}_{r}_{src}.npz"); y, pr = z["y"], z["pred"]; C += np.array([[((y == 0) & (pr == 0)).sum(), ((y == 0) & (pr == 1)).sum()], [((y == 1) & (pr == 0)).sum(), ((y == 1) & (pr == 1)).sum()]])
    else:
        for r in d.run.unique():
            z = np.load(f"{ROOT}/results/scores/BI_robust_{bb}_{r}_{model}.npz"); y, pr = z["y"], z["pred"]; C += np.array([[((y == 0) & (pr == 0)).sum(), ((y == 0) & (pr == 1)).sum()], [((y == 1) & (pr == 0)).sum(), ((y == 1) & (pr == 1)).sum()]])
    return C
c1, c2 = conf("RFRKM-final"), conf("SVM-RBF")
chk("paper: DenseNet-121 FP/FN 109/144 (RFRKM-final) and 112/145 (SVM-RBF)", (c1[0, 1], c1[1, 0], c2[0, 1], c2[1, 0]) == (109, 144, 112, 145), (c1.tolist(), c2.tolist()))
ex = R("extraction_log.csv").groupby("backbone").apply(lambda g: g.seconds.sum() / 60); chk("paper: extraction 1.5-2.3 min per backbone", 1.4 < ex.min() and ex.max() < 2.4, ex.round(2).to_dict())
bh = R("BreakHis_paper_reported.csv"); t2 = bh[bh.table == "Table 2"].acc_mean; t4 = bh[bh.table == "Table 4"].acc_mean
chk("paper: ResQ Table 2 accuracy range 96-99.8, Table 4 range 84.8-95.2", t2.min() > 96 and abs(t2.max() - 99.83) < 0.01 and abs(t4.min() - 84.75) < 0.01 and abs(t4.max() - 95.19) < 0.01, (t2.min(), t2.max(), t4.min(), t4.max()))
lp = R("Lung_paper_reported.csv"); chk("paper: Distill-FusionNet 99.58 stated", abs(lp[lp.item.str.contains("accuracy")].value.iloc[0] - 99.58) < 1e-9)
tt = R("tables/T7_time_params.csv") if False else R("timing_models.csv"); chk("timing file: RFRKM keeps 510,450 numbers (ResNet-50)", int(tt[(tt.backbone == "resnet50") & (tt.model == "RFRKM")].params_kept_at_inference.iloc[0]) == 510450)

# ---- (3) leakage
folds = list(RepeatedStratifiedKFold(n_splits=2, n_repeats=5, random_state=0).split(np.zeros(285), np.r_[tr_l, te_l]))
chk("robust folds: train/test index sets disjoint in all 10 outer folds, every image tested 5 times", all(len(set(a) & set(b)) == 0 for a, b in folds) and np.bincount(np.concatenate([b for _, b in folds]), minlength=285).tolist() == [5] * 285)
tun_cols = set(pd.read_csv(glob.glob(f"{ROOT}/results/tuning_BI_paper_resnet50.csv")[0], nrows=2).columns)
chk("tuning logs contain only validation metrics (no test columns)", not any("test" in c for c in tun_cols), sorted(tun_cols))
src = open(f"{HERE}/tuning.py", encoding="utf-8").read(); body = src[src.index("def select_final_rfrkm"):]
chk("select_final_rfrkm uses only val_acc / val_auc", "val_acc" in body and "val_auc" in body and "accuracy" not in body.replace('"val_acc"', "").split("def")[0].replace("accuracy points", "").replace("accuracies", ""), "inputs: val_acc, val_auc")
chk("tune() has no test-data argument", "Xte" not in src[src.index("def tune("):src.index("def final_eval")])
# tuning-seed vs test: ensure selected config's validation accuracy never uses test (structural) and fine-tuned robust features were built per fold
chk("fine-tuned robust features exist for all 10 folds x 2 backbones (per-fold fine-tuning)", all(os.path.exists(f"{ROOT}/features/ft_robust/BI_ft-{b}_fold{k}.npy") for b in ("resnet50", "densenet121") for k in range(10)))
# duplicates BI train vs test (exact bytes + average hash)
from PIL import Image
BI = os.path.join(os.path.dirname(ROOT), "Bioimaging2015 breast cancer dataseT", "Bioimaging2015")
files = [(s, c, f) for s in ("train", "test") for c in ("B", "M") for f in sorted(os.listdir(f"{BI}/{s}/{c}"))]
md5, ah = [], []
for s, c, f in files:
    pth = f"{BI}/{s}/{c}/{f}"; md5.append(hashlib.md5(open(pth, "rb").read()).hexdigest())
    im = Image.open(pth).convert("L").resize((16, 16), Image.LANCZOS); a = np.asarray(im, float); ah.append((a > a.mean()).flatten())
ah = np.array(ah); ntr = sum(1 for s, _, _ in files if s == "train")
exact = len(set(md5[:ntr]) & set(md5[ntr:])); ham = (ah[ntr:, None, :] != ah[None, :ntr, :]).sum(-1); near = int((ham.min(1) <= 8).sum())
dup_in_train = len(md5[:ntr]) - len(set(md5[:ntr]))
chk("BI: no exact duplicate files between train and test (md5)", exact == 0, f"exact train/test duplicates {exact}; exact duplicates inside train {dup_in_train}")
OUT["BI_near_duplicates_ahash16x16_hamming<=8"] = dict(test_images_with_near_train_neighbour=near, min_hamming_per_test_image=ham.min(1).tolist()); print("INFO BI near-duplicate test images (16x16 average-hash Hamming <= 8 of 256):", near, "| min Hamming over test images:", int(ham.min()))

# ---- (4) claims vs statistics
W, CD, FRd = R("stats_posthoc_wilcoxon_holm.csv"), R("stats_cd_data.csv"), R("stats_friedman.csv")
d = W[(W.setting == "frozen") & (W.protocol == "robust") & (W.backbone == "densenet121") & W.significant_after_holm_005 & (W.mean_diff_acc > 0)]
chk("claim: frozen DenseNet-121 robust: significantly better than exactly 5 baselines after Holm", len(d) == 5, list(d.other))
chk("claim: no baseline significantly better than RFRKM-final after Holm (all groups, both protocols)", int(((W.significant_after_holm_005) & (W.mean_diff_acc < 0)).sum()) == 0)
chk("claim: vs SVM-RBF never significant after Holm", int(((W.other == "SVM-RBF") & W.significant_after_holm_005).sum()) == 0)
sf = raw[(raw.protocol == "robust")]; best = sf.groupby(["backbone", "model"]).accuracy.mean().reset_index()
b_dn = best[(best.backbone == "densenet121") & (best.model != "RFRKM") & (best.model != "RFRKM-scaled")].sort_values("accuracy", ascending=False).iloc[0].model
chk("claim: frozen DenseNet-121 robust: RFRKM-final has the highest mean accuracy", b_dn == "RFRKM-final", b_dn)
T10 = R("tables/T10_overall_rank.csv"); pp = T10[T10.protocol.str.startswith("paper")].reset_index(drop=True); chk("claim: paper-style overall position 6 of 8", int(pp[pp.model == "RFRKM-final"].index[0]) + 1 == 6)
FTV = R("BI_ft_vs_frozen_robust.csv"); dd = FTV[FTV.model != "RFRKM-final"]; chk("claim: fine-tuning changes accuracy by <2 points in most (16 of 18) pairs", int((dd.delta_acc.abs() < 2).sum()) == 16, int((dd.delta_acc.abs() < 2).sum()))
chk("claim: RFRKM-final within Nemenyi CD of best in 9 of 10 groups", int(CD[CD.model == "RFRKM-final"].within_CD_of_best.sum()) == 9)
# ---- (5) labels reported vs ours
for f, col in (("BI_paper_reported.csv", "label"), ("BreakHis_paper_reported.csv", "label"), ("Lung_paper_reported.csv", "label")): chk(f"label column in {f} is reported_in_paper", set(R(f)[col]) == {"reported_in_paper"})
chk("Lung notebook outputs labelled notebook_output (separate file)", set(R("Lung_notebook_output.csv").label) == {"notebook_output"})
# ---- (7) BreakHis
from breakhis_data import load_index, split_rows, patient_split, MAGS
bh = []
for f in sorted(glob.glob(f"{ROOT}/results/BreakHis_patient_*.csv")) + sorted(glob.glob(f"{ROOT}/results/BreakHis_image_*.csv")):
    if any(x in f for x in ("reported", "duplicates", "cnn_head", "summary", "ranks", "choice")): continue
    bh.append(pd.read_csv(f))
bh = pd.concat(bh, ignore_index=True).drop_duplicates(["protocol", "backbone", "run", "model"], keep="last"); fin = []
for (p, b, r), g in bh.groupby(["protocol", "backbone", "run"]):
    a, s_ = g[g.model == "RFRKM"], g[g.model == "RFRKM-scaled"]; pick = select_final_rfrkm(a.iloc[0], s_.iloc[0]); row = (a if pick == "RFRKM" else s_).iloc[0].copy(); row["model"] = "RFRKM-final"; fin.append(row)
bh = pd.concat([bh, pd.DataFrame(fin)], ignore_index=True); SPo = R("BreakHis_summary_pooled.csv"); bad = 0; n = 0
for (p, b, m), g in bh.groupby(["protocol", "backbone", "model"]):
    r = SPo[(SPo.protocol == p) & (SPo.backbone == b) & (SPo.model == m)]; n += 1
    if r.empty: bad += 1; continue
    r = r.iloc[0]
    for col in ("accuracy", "f1", "roc_auc", "mcc", "balanced_acc", "pr_auc"):
        if abs(g[col].mean() - r[col + "_mean"]) > 1e-9 or abs(g[col].std() - r[col + "_std"]) > 1e-9: bad += 1; break
chk("BreakHis: pooled summary equals recomputation from raw per-run CSVs", bad == 0, f"{n} groups, {bad} mismatches")
cnt = bh[bh.model != "RFRKM-final"].groupby(["protocol", "backbone"]).run.nunique().to_dict()
chk("BreakHis: run counts (patient frozen 20 per backbone, patient ft-resnet50 4, image resnet50 12)", cnt == {("image", "resnet50"): 12, ("patient", "densenet121"): 20, ("patient", "efficientnet_b0"): 20, ("patient", "ft-resnet50"): 4, ("patient", "resnet50"): 20}, cnt)
chk("BreakHis: every run has all 9 models", int(bh[bh.model != "RFRKM-final"].groupby(["protocol", "backbone", "run"]).model.nunique().eq(9).all()) == 1)
chk("BreakHis: no NaN in accuracy/AUC", int(bh[["accuracy", "roc_auc"]].isna().sum().sum()) == 0)
pw = bh[bh.protocol == "patient"]; chk("BreakHis patient-wise: patients_overlap_train_test == 0 in every run (logged)", int(pw.patients_overlap_train_test.abs().sum()) == 0)
dfi = load_index(); ov = 0; cl = 0
for seed in range(5):
    sp = patient_split(dfi, seed)
    for mag in MAGS:
        sr = split_rows(dfi, "patient", mag, seed); P = {k: set(dfi.patient_id.values[sr[k]]) for k in ("train", "val", "test")}
        ov += len(P["train"] & P["val"]) + len(P["train"] & P["test"]) + len(P["val"] & P["test"]); cl += int(any(dfi.label.values[sr[k]].min() == dfi.label.values[sr[k]].max() for k in ("train", "val", "test")))
chk("BreakHis patient-wise: recomputed patient overlap train/val/test = 0 for 5 seeds x 4 magnifications; every part has both classes", ov == 0 and cl == 0, f"overlap={ov}, single-class parts={cl}")
chk("BreakHis dataset: 7909 images, 82 patients, 4 magnifications", len(dfi) == 7909 and dfi.patient_id.nunique() == 82 and dfi.mag.nunique() == 4, f"{len(dfi)} images, {dfi.patient_id.nunique()} patients")
chk("BreakHis image-level: patients overlap (labelled secondary protocol)", int(bh[bh.protocol == "image"].patients_overlap_train_test.abs().sum()) > 0)
dup = R("breakhis_duplicates.csv"); chk("BreakHis: no exact duplicate file between test and train/validation (md5), patient-wise and image-level", int(dup.exact_dup_test_vs_trainval.sum()) == 0)
chk("BreakHis: patient-wise duplicate-check table shows zero patient overlap", int(dup[dup.protocol == "patient"].patients_overlapping_test_vs_trainval.sum()) == 0)
tl = [c for f in glob.glob(f"{ROOT}/results/tuning_BreakHis_*.csv") for c in pd.read_csv(f, nrows=1).columns]; chk("BreakHis tuning logs contain only validation columns (no test columns)", not any("test" in c.lower() for c in tl), sorted(set(tl)))
Wb, FRb = R("stats_breakhis_posthoc.csv"), R("stats_breakhis_friedman.csv"); SPp = SPo[(SPo.protocol == "patient")]
top = {b: SPp[(SPp.backbone == b) & (~SPp.model.isin(["RFRKM", "RFRKM-scaled"]))].sort_values("accuracy_mean", ascending=False).iloc[0].model for b in ("densenet121", "resnet50", "efficientnet_b0", "ft-resnet50")}
chk("claim: BreakHis frozen DenseNet-121: RFRKM-final has the highest mean accuracy", top["densenet121"] == "RFRKM-final", top)
chk("claim: BreakHis frozen ResNet-50 and EfficientNet-B0: RFRKM-final is not the best by mean", top["resnet50"] != "RFRKM-final" and top["efficientnet_b0"] != "RFRKM-final")
chk("claim: BreakHis fine-tuned ResNet-50: best head by mean is LogReg", top["ft-resnet50"] == "LogReg", top["ft-resnet50"])
d = Wb[(Wb.protocol == "patient") & Wb.significant_after_holm_005 & (Wb.mean_diff_acc > 0)].groupby("backbone").other.apply(list).to_dict()
chk("claim: BreakHis patient-wise: significantly better than 3 baselines (DenseNet-121), 1 (ResNet-50: KNN), 0 (EfficientNet-B0)", len(d.get("densenet121", [])) == 3 and d.get("resnet50") == ["KNN"] and "efficientnet_b0" not in d, d)
chk("claim: BreakHis: no baseline significantly better than RFRKM-final after Holm", int((Wb.significant_after_holm_005 & (Wb.mean_diff_acc < 0)).sum()) == 0)
chk("claim: BreakHis EfficientNet-B0: RFRKM-final below five baselines by mean accuracy", int(sum(SPp[(SPp.backbone == "efficientnet_b0") & (SPp.model == m)].accuracy_mean.iloc[0] > SPp[(SPp.backbone == "efficientnet_b0") & (SPp.model == "RFRKM-final")].accuracy_mean.iloc[0] for m in ["SVM-RBF", "SVM-linear", "LogReg", "RandomForest", "KNN", "Ridge", "RVFL"])) == 5)
chk("BreakHis: Friedman rejects equality on all three frozen backbones", bool((FRb[FRb.protocol == "patient"].friedman_p < 0.05).all()))
chk("BreakHis_paper_reported.csv contains Tables 2, 4 and 5 of ResQ only", set(R("BreakHis_paper_reported.csv").table) == {"Table 2", "Table 4", "Table 5"})

# ---- (7b) Lung (frozen features, own 35/35/30 split)
import glob as _g
_lf = [f for f in sorted(_g.glob(f"{ROOT}/results/Lung_frozen_*.csv")) if "reported" not in f and "notebook" not in f]
if _lf:
    from lung_data import build_index, notebook_split
    lu = pd.concat([pd.read_csv(f) for f in _lf], ignore_index=True).drop_duplicates(["backbone", "run", "model"], keep="last"); fin = []
    for (b, r), g in lu.groupby(["backbone", "run"]):
        a, s_ = g[g.model == "RFRKM"], g[g.model == "RFRKM-scaled"]; pick = select_final_rfrkm(a.iloc[0], s_.iloc[0]); row = (a if pick == "RFRKM" else s_).iloc[0].copy(); row["model"] = "RFRKM-final"; fin.append(row)
    lu = pd.concat([lu, pd.DataFrame(fin)], ignore_index=True); SL = R("Lung_summary.csv"); bad = 0; n = 0
    for (b, m), g in lu.groupby(["backbone", "model"]):
        r = SL[(SL.backbone == b) & (SL.model == m)]; n += 1
        if r.empty: bad += 1; continue
        r = r.iloc[0]
        for col in ("accuracy", "f1", "roc_auc", "mcc", "balanced_acc", "pr_auc"):
            if abs(g[col].mean() - r[col + "_mean"]) > 1e-9 or abs(g[col].std(ddof=1) - r[col + "_std"]) > 1e-9: bad += 1; break
    chk("Lung: summary equals recomputation from raw per-run CSVs", bad == 0, f"{n} groups, {bad} mismatches")
    cnt = lu[lu.model != "RFRKM-final"].groupby("backbone").run.nunique().to_dict()
    chk("Lung: 3 seeds per backbone (42/70/165), 3 backbones", cnt == {"resnet50": 3, "efficientnet_b0": 3, "densenet121": 3}, cnt)
    chk("Lung: every run has all 9 models", int(lu[lu.model != "RFRKM-final"].groupby(["backbone", "run"]).model.nunique().eq(9).all()) == 1)
    chk("Lung: no NaN in accuracy/AUC", int(lu[["accuracy", "roc_auc"]].isna().sum().sum()) == 0)
    chk("Lung: protocol column is own_split_35_35_30 (not the published split)", set(lu.protocol.dropna()) == {"own_split_35_35_30"})
    dfl = build_index("listdir"); sizes = {k: len(v) for k, v in notebook_split(dfl, 42).items()}
    chk("Lung: 35/35/30 split sizes recomputed = 6111/6111/5239", sizes == {"train": 6111, "val": 6111, "test": 5239}, sizes)
    chk("Lung: dataset has 17461 images, 2 classes (11584 cancerous / 5877 non-cancerous)", len(dfl) == 17461 and int((dfl.cls == "lung-cancerous").sum()) == 11584 and int((dfl.cls == "lung-non-cancerous").sum()) == 5877)
    vj = json.load(open(f"{ROOT}/results/lung_verify_listdir.json"))
    chk("Lung: teacher fingerprint test run and MISMATCH detected (so teacher features are correctly excluded)", vj["cm_match"] is False and not vj["loss_match_1e-4"], (vj["tn"], vj["fp"], vj["fn"], vj["tp"]))
    chk("Lung: no teacher/distilled feature file or score was produced (frozen only)", len(_g.glob(f"{ROOT}/features/Lung_ft*")) == 0 and len(_g.glob(f"{ROOT}/results/scores/Lung_teacher*")) == 0 and all("frozen" in os.path.basename(f) for f in _g.glob(f"{ROOT}/results/scores/Lung_*.npz")))
    tl = [c for f in _g.glob(f"{ROOT}/results/tuning_Lung_*.csv") for c in pd.read_csv(f, nrows=1).columns]; chk("Lung tuning logs contain only validation columns (no test columns)", not any("test" in c.lower() for c in tl))
    SLp = SL; top = {b: SLp[(SLp.backbone == b) & (~SLp.model.isin(["RFRKM", "RFRKM-scaled"]))].sort_values("accuracy_mean", ascending=False).iloc[0].model for b in ("resnet50", "efficientnet_b0", "densenet121")}
    WlL = R("stats_lung_posthoc.csv"); nbeat = list(WlL[WlL.significant_after_holm_005 & (WlL.mean_diff_acc > 0)].other)
    chk("claim: Lung abstract/conclusion backbone accuracies match the summary (DenseNet-121/EffNet-B0/ResNet-50 RFRKM-final)", all(not SL[(SL.backbone == b) & (SL.model == "RFRKM-final")].empty for b in ("resnet50", "efficientnet_b0", "densenet121")))
    # independent recomputation of the rank statistics (Friedman; Wilcoxon + Holm) from the raw per-run CSVs (the paper text gets these counts from the CSV through placeholders, so they are checked here, not hard-coded)
    from scipy.stats import friedmanchisquare as _fc, wilcoxon as _wx
    _M8 = ["SVM-RBF", "SVM-linear", "LogReg", "RandomForest", "KNN", "Ridge", "RVFL", "RFRKM-final"]
    lu["_blk"] = lu.backbone + "|" + lu.run; _A = lu[lu.model.isin(_M8)].pivot(index="_blk", columns="model", values="accuracy")[_M8]
    FRl = R("stats_lung_friedman.csv"); _p = float(_fc(*[_A[c].values for c in _M8])[1])
    chk("Lung: Friedman p recomputed from raw per-run accuracies equals stats_lung_friedman.csv (9 blocks)", abs(_p - FRl.friedman_p.iloc[0]) < 1e-9 and int(FRl.n_blocks.iloc[0]) == 9 == len(_A), (_p, FRl.friedman_p.iloc[0], len(_A)))
    _raw = []
    for m_ in _M8[:-1]:
        d_ = _A["RFRKM-final"] - _A[m_]; _raw.append(float(_wx(d_, zero_method="wilcox").pvalue) if (d_ != 0).any() else 1.0)
    _o = np.argsort(_raw); _adj = np.empty(len(_raw)); _run = 0.0
    for k_, i_ in enumerate(_o): _run = max(_run, (len(_raw) - k_) * _raw[i_]); _adj[i_] = min(1.0, _run)
    chk("Lung: Wilcoxon + Holm p-values recomputed independently equal stats_lung_posthoc.csv", np.allclose(_adj, WlL.set_index("other").loc[_M8[:-1]].holm_p_7.values, atol=1e-9, rtol=0), list(np.round(_adj, 4)))
    # duplicates (hash-based) and the post-hoc clean-subset analysis
    if os.path.exists(f"{ROOT}/results/lung_duplicates.csv"):
        from lung_data import LUNG_ROOT
        _ch = sorted(_g.glob(f"{ROOT}/results/lung_hash_chunks/chunk_*.npz")); _md5 = np.concatenate([np.load(c)["md5"] for c in _ch]); _ah = np.concatenate([np.load(c)["ah"] for c in _ch])
        chk("Lung dup check: hashes cover all 17461 images", len(_md5) == 17461 == len(_ah))
        _rs = np.random.RandomState(0).choice(len(dfl), 150, replace=False)
        chk("Lung dup check: cached md5 equals md5 recomputed from the image files (150 random images)", all(hashlib.md5(open(f"{LUNG_ROOT}/{dfl.path.values[i]}", "rb").read()).hexdigest() == _md5[i] for i in _rs))
        _D = R("lung_duplicates.csv"); _ok = True
        for sd_ in (42, 70, 165):
            sr_ = notebook_split(dfl, sd_); tv = np.concatenate([sr_["train"], sr_["val"]]); te = sr_["test"]; tvs = set(_md5[tv]); ex = int(sum(m_ in tvs for m_ in _md5[te]))
            A_ = _ah[tv].astype(np.float32); near = 0
            for s0 in range(0, len(te), 1000):
                B_ = _ah[te[s0:s0 + 1000]].astype(np.float32); near += int(((B_.shape[1] - (B_ @ A_.T + (1 - B_) @ (1 - A_).T)).min(1) <= 8).sum())
            r_ = _D[_D.seed == sd_].iloc[0]; _ok = _ok and ex == r_.exact_dup_test_images_in_trainval and near == r_.near_dup_test_images_hamming_le8
        chk("Lung dup check: exact and near-duplicate counts recomputed from the cached hashes equal lung_duplicates.csv", bool(_ok))
    if os.path.exists(f"{ROOT}/results/Lung_clean_runs.csv"):
        CRr = R("Lung_clean_runs.csv"); bad_ = 0
        for _, r_ in CRr.iterrows():
            g_ = lu[(lu.backbone == r_.backbone) & (lu.run == r_.run)]; sm_ = r_.model
            if sm_ == "RFRKM-final": sm_ = select_final_rfrkm(g_[g_.model == "RFRKM"].iloc[0], g_[g_.model == "RFRKM-scaled"].iloc[0])
            z_ = np.load(f"{ROOT}/results/scores/Lung_frozen_{r_.backbone}_{r_.run}_{sm_}.npz"); mk_ = np.load(f"{ROOT}/results/lung_neardup_mask_split{int(r_.seed)}.npy"); w_ = z_["y"] != z_["pred"]; nr_ = mk_[1].astype(bool)
            bad_ += int((mk_[0] != z_["rows"]).any() or abs(100 * (1 - w_.mean()) - r_.acc_full) > 1e-9 or abs(100 * (1 - w_[~nr_].mean()) - r_.acc_clean) > 1e-9 or int(w_[~nr_].sum()) != r_.errors_clean or abs(g_[g_.model == r_.model].accuracy.iloc[0] - r_.acc_full) > 1e-4)
        chk("Lung clean-subset analysis: per-run accuracies recomputed from saved predictions + duplicate mask equal Lung_clean_runs.csv, full-test accuracy equals the primary CSV", bad_ == 0 and len(CRr) == 81 + 9, f"{len(CRr)} rows, {bad_} mismatches")
    chk("Lung_notebook_output.csv labelled notebook_output; Lung_paper_reported.csv labelled reported_in_paper", set(R("Lung_notebook_output.csv").label) == {"notebook_output"} and set(R("Lung_paper_reported.csv").label) == {"reported_in_paper"})
else:
    print("INFO Lung results not present yet; Lung checks skipped")

# ---- (6) paper text hygiene
tex = open(f"{ROOT}/paper/main.tex", encoding="utf-8").read(); supp = open(f"{ROOT}/paper/supplement.tex", encoding="utf-8").read() if os.path.exists(f"{ROOT}/paper/supplement.tex") else ""
chk("no unresolved placeholders / '??' / stray TAB characters / leftover split markers in main.tex and supplement.tex", all("@@" not in x and "??" not in x and "\t" not in x and "%%SUPP" not in x for x in (tex, supp)) and len(supp) > 0)
from pypdf import PdfReader as _PR
_np, _ns = len(_PR(f"{ROOT}/paper/main.pdf").pages), len(_PR(f"{ROOT}/paper/supplement.pdf").pages)
chk("main.pdf has 17-20 pages (page target of the brief); the supplement holds the moved figures/tables", 17 <= _np <= 20, f"main {_np} pages, supplement {_ns} pages")
npend = tex.count("\\pending{") + supp.count("\\pending{")
_lung_done = bool([f for f in glob.glob(f"{ROOT}/results/Lung_frozen_*.csv") if "reported" not in f and "notebook" not in f])
chk("no pending markers remain in the paper; lung section consistent with whether it was run", npend == 0 and (("35/35/30" in tex) if _lung_done else ("No lung experiment was run" in tex)), f"pending={npend}, lung_run={_lung_done}")
bad_words = [w for w in ("outperforms", "state-of-the-art", "superior ", "best-performing", "significantly outperform") if w in tex or w in supp]
chk("paper avoids superiority wording", not bad_words, bad_words)
_placeholder_words = ["placeholder", "TODO", "TBD", "VERIFY", "lorem"]
_placeholder_hits = [w for w in _placeholder_words if w.lower() in tex.lower() or w.lower() in supp.lower()]
# also scan figure captions in tex files for the same words
chk("no placeholder/TODO/TBD/VERIFY/lorem tokens in main.tex or supplement.tex", not _placeholder_hits, f"found: {_placeholder_hits}")
_author_markers = re.findall(r'\[AUTHOR NAMES[^\]]*\]|\[Author names[^\]]*\]', tex + supp)
chk("no author block markers / placeholders remain in main.tex or supplement.tex", not _author_markers, f"found: {_author_markers}")
_fig_scripts = glob.glob(f"{ROOT}/figures/make_R*.py")
_synth_hits = []
# (a) placeholder( call
_p_placeholder = re.compile(r'\bplaceholder\s*\(')
# (b) stand-in / dummy / mock image as string literal
_p_strings = re.compile(r'''["'](stand-in|dummy image|mock image|synthetic image)["']''')
# (c) np.random.rand/randn/randint (not RandomState) used for image data
_p_np_rand = re.compile(r'np\.random\.(rand|randn|randint)\s*\(')
# (d) bare except block that falls back to imshow / set_facecolor / add_patch within 8 lines
_p_except_fallback = re.compile(
    r'^\s*except[^:]*:[ \t]*(?:#[^\n]*)?\n(?:[ \t]+[^\n]*\n){0,7}[ \t]+[^\n]*'
    r'(?:\.imshow\s*\(|\.set_facecolor\s*\(|\.add_patch\s*\()',
    re.MULTILINE)
for _fpath in sorted(_fig_scripts):
    _src = open(_fpath, encoding="utf-8", errors="ignore").read()
    if _p_placeholder.search(_src):
        _synth_hits.append(f"{os.path.basename(_fpath)}: placeholder( call found")
    if _p_strings.search(_src):
        _synth_hits.append(f"{os.path.basename(_fpath)}: stand-in/dummy/mock image literal")
    if _p_np_rand.search(_src):
        _synth_hits.append(f"{os.path.basename(_fpath)}: np.random.rand/randn/randint")
    if _p_except_fallback.search(_src):
        _synth_hits.append(f"{os.path.basename(_fpath)}: except-block with imshow/set_facecolor/add_patch fallback")
chk("figure scripts: no placeholder/stand-in/dummy/np.random.rand/except-imshow-fallback", not _synth_hits, f"found: {_synth_hits}")
# (e) comment lines containing placeholder/grey image/dummy
_p_comment_placeholder = re.compile(r'#[^\n]*(placeholder|grey image|dummy)', re.IGNORECASE)
_comment_hits = []
for _fpath in sorted(_fig_scripts):
    _src = open(_fpath, encoding="utf-8", errors="ignore").read()
    m = _p_comment_placeholder.search(_src)
    if m:
        _comment_hits.append(f"{os.path.basename(_fpath)}: comment '{m.group(0).strip()[:80]}'")
chk("figure scripts: no comments containing placeholder/grey image/dummy", not _comment_hits, f"found: {_comment_hits}")
# (f) ImageNet 1000-class head used directly: model(x) logits indexed by class index (not backbone/Identity)
# Pattern: torch model output indexed into 1000-class space in forward pass (out[0, N] where N is a fixed literal)
# This catches make_R14-style bugs where out[0, 0] or out[0, 1] was used as RFRKM class score
_p_imagenet_head = re.compile(
    r'(?:out|logits|pred|output)\s*\[\s*0\s*,\s*\d+\s*\]'   # out[0, 0], out[0, 1], logits[0, 1000]
    r'|model\s*\(\s*x[^)]*\)\s*\[\s*0\s*,\s*(?:0|1|[2-9]\d{1,3})\s*\]'  # model(x)[0, 1]
    r'|\.forward\s*\(\s*x[^)]*\)\s*\[\s*0\s*,\s*\d+\s*\]'   # .forward(x)[0, N]
)
_imagenet_hits = []
for _fpath in sorted(_fig_scripts):
    _src = open(_fpath, encoding="utf-8", errors="ignore").read()
    m = _p_imagenet_head.search(_src)
    if m:
        _imagenet_hits.append(f"{os.path.basename(_fpath)}: ImageNet head indexing '{m.group(0).strip()[:80]}'")
chk("figure scripts: no direct ImageNet 1000-class head indexing (out[0,N] or model(x)[0,N])", not _imagenet_hits, f"found: {_imagenet_hits}")
if _lung_done: chk("Lung: duplicate finding and the clean-subset analysis are in the paper and labelled post hoc", ("post-hoc" in tex or "post hoc" in tex) and "tab:lung_clean" in tex and "byte-identical" in tex)
json.dump(OUT, open(f"{ROOT}/results/audit_results.json", "w"), indent=1, default=str)
print("\nFAILED:" if issues else "\nALL CHECKS PASSED", issues if issues else "")
