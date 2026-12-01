# REPORT.md - running log

## Step 0 - Inventory (2026-11-24)

### 0.1 Datasets present (counted from disk)

| Dataset | Status | Details |
|---|---|---|
| Bioimaging2015 (BI) | PRESENT | `Bioimaging2015 breast cancer dataseT/Bioimaging2015/{train,test}/{B,M}`; 285 PNG, all 2048x1536 RGB |
| BreakHis 40X/100X/200X/400X | MISSING | no image folders found. `ResQ-Hybrid-Classical-Quantum-main/data.py` only has placeholder paths |
| Lung (Kaggle `lung-cancer-two-class-dataset-combined-4`) | MISSING | only code, notebooks and 2 `.pth` checkpoints in `advanced-lung-cancer-detection-main/`; no images |

BI split (given folders, no validation split):

| Split | B | M | Total |
|---|---|---|---|
| train | 124 | 125 | 249 |
| test | 18 | 18 | 36 |

- The paper/master prompt says 251 train / 36 test. The folder has **249 / 36** (a 2-image difference). Use the folder numbers and mention this in the paper. Not yet verified against the PDF text.
- No duplicate or leakage check done yet.
- Nothing downloaded. BreakHis and Lung need to be supplied by the user before Steps 5 and 6.

Other files present: `Paper3_ResQ.pdf`, `1-s2.0-S0950705126011998-main.pdf` (Distill-FusionNet), `RFRKM-main/` (`RVFL_RKM.py`, `main.py`, `aus.csv` 690x15, labels -1/+1 = 383/307, `README.md`).

### 0.2 Machine

- Python 3.13.9, Windows 11, Intel i5-13500H, **no GPU / CUDA** (torch 2.11.0+cpu, `cuda.is_available()=False`)
- RAM 15.7 GB total. Only about 2.5 GB was free at check time. Close other apps before the Lung run.
- Disk: 14 GB free on C:
- Present: numpy 2.2.6, scipy 1.15.3, pandas 2.3.3, scikit-learn 1.8.0, matplotlib 3.10.8, seaborn 0.13.2, tqdm 4.68.2, torch/torchvision 2.11.0/0.26.0
- Installed now: timm 1.0.31, scikit-posthocs 0.18.0
- Consequence: feature extraction runs on CPU. Lung (about 17.5k images) x 3 backbones will take a long time (time to be measured in Step 1).

### 0.3 Reading of `RVFL_RKM.py` (no code changed)

a. **Labels.** `nclass=2` is hard-coded and `one_hot` maps column 0 = label 0, column 1 = label 1. `Evaluate` treats label 1 as positive. `main.py` converts -1 to 0. Plan: `RFRKM.fit` maps any two labels to {0,1} internally with an explicit `classes_` mapping. Positive = malignant/cancerous = 1. Predictions are mapped back. Anything other than 2 classes raises an error.

b. **Raw scores.** `rawScore` (N_test x 2) is already computed inside the function but not returned. Only `argmax` goes to `Evaluate`. The decision score for AUC/PR-AUC/ROC will be `rawScore[:,1] - rawScore[:,0]`. Hard predictions stay `argmax(rawScore)`, so a tie goes to class 0, same as original. `Evaluate` gives percentages, so the new `metrics.py` will add balanced accuracy, MCC, ROC-AUC and PR-AUC, and I will cross-check its Accuracy/Sens/Spec/F1/G-mean against `Evaluate`.

c. **sig mismatch: confirmed.** README says `sig = 2`. `main.py` sets `sig = 2**2 = 4`. The README also says "c_2 = 0.00001" but the code names it `c_1`, and passes `C = c_1 = 1e-5`. Also `calculate_kA` computes `exp(-d^2 / (2*sig))`, so `sig` acts as sigma^2, not sigma. We use the code as the reference (sig=4) and document the mismatch.

d. **Kernel and inverse.** K = RBF(X,X;sig) + X X^T, and `beta = inv((1/C) K + c1 I) @ Y_onehot`. Replace `inv(A) @ Y` with `solve(A, Y)`: same math, better stability. Other things to handle (flag, not yet changed):
   - `main.py` divides by the column std. CNN features can have zero-variance columns (dead ReLU units), which gives NaN. I will standardize with a guard (std=0 -> 1) and record it as a deviation.
   - `RVFL_RKM` is called with `train_data` that has the label as the last column. The new class will take (X, y) instead; the math is unchanged.
   - `X.shape[1]` is used for `eye`; it is the same as N because X is square.

e. **Memory for N x N.** Lung train is about 0.70 x 17,477 = 12,234 samples. One float64 N x N matrix = 12,234^2 x 8 B = **about 1.2 GB**.
   - The original code holds about 5 to 6 such matrices at once (`first_term`, `second_term`, `third_term` broadcast, `XX`, kernel, `inv` copy): about **6 to 7 GB peak**. With only about 2.5 GB free now, this would fail or swap.
   - Plan that keeps the math exact: build K in row blocks directly into one preallocated float64 matrix (about 1.2 GB), form `K/C + c1 I` in place, and call `scipy.linalg.solve(..., overwrite_a=True)`. Peak is about 2.5 GB. If this still does not fit, close other apps (needs about 4 GB free to be safe).
   - Tuning speed: one solve at N=12k is about 6e11 flops, so tens of seconds on this CPU. For the grid, K depends only on `sig`. An eigendecomposition of K per `sig` would make every (C, c1) pair cheap. That is the same exact solution, but a different algorithm. **I will do this only if you approve** (you said not to change the math without asking; this does not change it, but I am flagging it).
   - Test scores need an N_test x N block (about 0.26 GB for 2,622 test samples); it is computed in chunks.
   - BI (249 train) and BreakHis (about 1.5k to 1.9k train per magnification) are trivial.

### 0.4 Open items for you

1. BreakHis (4 magnifications, with train/validation/test folders) and the Lung dataset are missing. Please put them under `data/` or tell me the paths.
2. BI count is 249 train, not 251. OK to use the folder as is?
3. CPU only: Lung extraction will be slow. Fine to proceed, or can you run extraction on a GPU machine?
4. Approve the eigendecomposition speed-up for tuning, or keep one solve per config?

## Step 1 - Feature extraction, BI only (2026-11-24)

Decision from user: "BI only first". Folder counts (249 train / 36 test) are used as is. The BreakHis and Lung questions are still open.

- Code: `src/extract_features.py`. Frozen torchvision ImageNet weights (`IMAGENET1K_V1`), final classifier removed, global-pooled features. Preprocessing: Resize(256) -> CenterCrop(224) -> ToTensor -> ImageNet Normalize, the same for train and test. No augmentation. Labels: B=0, M=1 (positive = malignant). Resume: finished (dataset, backbone, split) outputs are skipped, and files are written atomically.
- Outputs: `features/BI_{backbone}_{split}.npy`, `_labels.npy`, `_files.csv` (gitignored). Timing log: `results/extraction_log.csv`.
- Re-checked from the saved files: no NaN or inf, no zero-variance columns, CSV labels match `.npy` labels.

| Backbone | Dim | Train shape (B/M) | Test shape (B/M) | Train time (s) | Test time (s) |
|---|---|---|---|---|---|
| ResNet-50 | 2048 | 249x2048 (124/125) | 36x2048 (18/18) | 114.28 | 10.11 |
| EfficientNet-B0 | 1280 | 249x1280 (124/125) | 36x1280 (18/18) | 85.05 | 8.27 |
| DenseNet-121 | 1024 | 249x1024 (124/125) | 36x1024 (18/18) | 122.00 | 17.87 |

Device: CPU (i5-13500H). Total time for 3 backbones is about 6 min, mostly image decoding of 2048x1536 PNGs.

Issue: `download.pytorch.org` reset connections several times (EfficientNet-B0 and DenseNet-121 weights failed in torchvision). I downloaded the same official torchvision weight files with `curl` retries into the torch hub cache, and then the normal extraction ran. The weights are the same official files that torchvision uses.
Not done: no leakage or duplicate check on BI yet.

## Step 2 - Clean RFRKM class and metrics (2026-11-24)

Files: `src/rfrkm.py` (class `RFRKM`: `fit`, `predict`, `raw_scores`, `decision_function`, `predict_proba_like`, plus `standardize`), `src/metrics.py`, `src/verify_rfrkm.py`. Verification output: `results/verify_rfrkm.csv`, `results/verify_rfrkm.json`.

Math preserved: K = RBF(X,X;sig) + X X^T, beta = (K/C + c1 I)^-1 Y_onehot, score = (1/C)(RBF(Xt,X)+Xt X^T) beta, label = argmax (ties -> class 0).
Changes vs original (only these): `scipy.linalg.solve` instead of `inv(A) @ Y`; two arbitrary labels mapped to {0,1} (`classes_[1]` is positive); raw scores returned; kernel built in row blocks into one preallocated matrix; `standardize()` uses std=1 for zero-std columns (main.py would give NaN).
`decision_function` = score[:,1] - score[:,0]. `predict_proba_like` is a softmax of the raw scores and is NOT a calibrated probability.
Convention: positive class = malignant / cancerous = label 1.

### Verification (32 checks, all from `results/verify_rfrkm.csv`)
- Synthetic: 6 random datasets x 5 (C, c1, sig) settings = 30 runs. Hard predictions of the original `RVFL_RKM()` (called as is, predictions captured via a wrapper on `Evaluate`) and of `RFRKM` are **identical in all 30**. Max relative difference of raw scores is 1.7e-13 (the original lines with `np.linalg.inv` were re-executed to get rawScore, because the original does not return it).
- `aus.csv`, main.py preprocessing copied exactly (seed 0, 70/30, 482 train / 208 test), original vs new:

| Setting | Original accuracy | RFRKM class accuracy | Prediction diffs | Max rel. score diff |
|---|---|---|---|---|
| C=c1=1e-5, sig=4 (what main.py runs) | 77.8846 | 77.8846 | 0 | 1.1e-11 |
| C=c1=1e-5, sig=2 (what README states) | 83.6538 | 83.6538 | 0 | 3.4e-12 |

- The README/main.py mismatch matters: the same code gives 77.88% with sig=4 and 83.65% with sig=2 on this one split. This is the authors' demo split, evaluated on the test part and not tuned by us, so it only shows the original numbers are reproduced and is not a result for the paper.
- `main.py` normalisation and `standardize()` give identical arrays on aus.csv (`allclose` True).
- `metrics.py` accuracy/sensitivity/specificity/precision/recall/F1/G-mean/tp/tn/fp/fn match the original `Evaluate` output (`allclose` True for both aus runs).
- Label mapping: labels {-1,+1} and {"B","M"} give the same predictions as {0,1}.

Metrics implemented: accuracy, balanced accuracy, precision, recall/sensitivity, specificity, F1, G-mean (all in %), MCC, ROC-AUC, PR-AUC (average precision), confusion counts, train/inference time (measured by the caller). Log-loss skipped (RFRKM scores are not probabilities).
Not done: memory-chunked fit was not tested at Lung scale (no Lung data); the eigendecomposition speed-up question is still open.

## Step 3 - Baselines, tuning protocol and BI dry run (2026-11-24)

Files: `src/baselines.py` (8 models + search spaces), `src/tuning.py` (protocol), `src/dryrun_bi.py`. Outputs: `results/search_spaces.csv`, `results/tuning_BI_resnet50_dryrun_seed0.csv` (all 480 configs with validation scores), `results/dryrun_BI_resnet50_seed0.csv`.

### Protocol (identical for every model)
- Same standardized features (z-score with train statistics; inside CV, with each fold's train part).
- **60 configurations per model**, drawn with `ParameterSampler` (`SEARCH_SEED=12345`, same set for every data seed). Discrete grids are sampled without replacement; continuous ranges are log-uniform.
- BI: 5-fold stratified CV on the train set only (BI has no validation split). BreakHis/Lung: the given validation split (code path `protocol="val"` exists, not yet used).
- Selection: highest mean validation accuracy, ties broken by mean ROC-AUC, then lower config index. The test set is used once per model, after selection (`final_eval`).

### Search spaces (`results/search_spaces.csv`)
| Model | Space (60 configs sampled) |
|---|---|
| RFRKM | C in 10^[-6..4] (11), c1 in 10^[-6..2] (9), sig in 2^[-4..8] (13); 1287 grid points, as specified |
| SVM-RBF | C loguniform[1e-2,1e4], gamma loguniform[1e-6,1e-1] |
| SVM-linear | C loguniform[1e-6,1e2] |
| LogReg (L2, lbfgs) | C loguniform[1e-6,1e2] |
| RandomForest | n_estimators {100,200,300,500}, max_depth {None,5,10,20,40}, max_features {sqrt,log2,0.1,0.3}, min_samples_leaf {1,2,4} |
| KNN | k odd 1..31, weights {uniform,distance}, metric {euclidean,manhattan} |
| Ridge classifier | alpha loguniform[1e-3,1e6] |
| RVFL (own implementation, direct links + ridge) | n_hidden {64..2048}, activation {sigmoid,tanh,relu}, lambda 10^[-6..4]; W ~ U(-1,1)/sqrt(d) (my design choice) |

### BI + ResNet-50 dry run (seed 0, given split 249/36, 36 test images; ONE seed, not a result)
Values from `results/dryrun_BI_resnet50_seed0.csv`. `CV acc` is the selected config's mean 5-fold validation accuracy.

| Model | CV acc % | Test acc % | AUC | F1 % | MCC | Train s | Tuning s |
|---|---|---|---|---|---|---|---|
| RFRKM | 81.1 | 75.00 | 0.874 | 76.9 | 0.507 | 0.026 | 23.9 |
| SVM-RBF | 81.9 | 77.78 | 0.874 | 80.0 | 0.570 | 0.092 | 41.7 |
| SVM-linear | 80.7 | 72.22 | 0.858 | 75.0 | 0.456 | 0.064 | 28.9 |
| LogReg | 79.9 | 77.78 | 0.852 | 80.0 | 0.570 | 0.043 | 17.1 |
| RandomForest | 80.3 | 75.00 | 0.858 | 78.0 | 0.521 | 41.6 | 2152.7 |
| KNN | 80.0 | 69.44 | 0.690 | 74.4 | 0.422 | 0.002 | 25.7 |
| Ridge | 81.5 | 77.78 | 0.880 | 80.0 | 0.570 | 0.039 | 13.6 |
| RVFL | 81.5 | 75.00 | 0.883 | 76.9 | 0.507 | 0.215 | 37.2 |

One test image is 2.78 accuracy points, so differences of 1 to 3 images here mean nothing. RFRKM is not the best in this dry run (test accuracy 75.00, third from the bottom group; CV accuracy 81.1 vs best 81.9).

### Findings about RFRKM on these features (from validation logs and a check on train features only)
1. **C and c1 are redundant.** Since beta = C (K + C c1 I)^-1 Y and score = K (K + C c1 I)^-1 Y, only the product C*c1 matters. Checked numerically: (C=10,c1=100), (1000,1) and (1,1000) at sig=8 give scores that differ by at most 1.1e-14. Two of the 60 sampled configs tied exactly at the best validation score for this reason (C*c1 = 1000 in both). The user-specified grid therefore has only about 2 effective dimensions (C*c1 and sig).
2. **sig has almost no effect on 2048-d standardized features.** Median squared distance between train samples is 3881 (minimum 376). Mean off-diagonal RBF value is 4e-46 at sig=2, 2e-15 at sig=8, 1.6e-5 at sig=64, and 6.5e-3 at sig=256 (the top of the grid). So for most of the grid the RBF part is about the identity matrix and RFRKM acts like linear-kernel ridge regression with a shifted diagonal, which is why it lands close to Ridge. The sig grid 2^[-4..8] was designed for low-dimensional tabular data and does not reach the scale of these features (sig of order 1000 or more would be needed).
3. The selected c1=100 is at the upper edge of the c1 grid (and C*c1=1000 is inside the product range 1e-12..1e6).
- I have not changed the grid. Options are listed in the next-step question. Any change of the search space must be applied by rule 3 in the same way (same budget) and decided from validation data only.

### Other notes
- RandomForest tuning took 36 min (500 trees, up to 30% of 2048 features, 300 fits). This will be repeated per seed and backbone; budget for it in Step 4.
- Timing is CPU, multi-threaded BLAS for RFRKM/RVFL, single-thread RF. Timing comparisons (T7) will need a controlled re-timing.
- Not done: no BI seeds beyond seed 0, no other backbones, no BreakHis/Lung.

## Step 3b - Wider sig (decision: "keep grid, add wider sig") (2026-11-24)

Change: `baselines.py` RFRKM sig grid widened from 2^[-4..8] to **2^[-4..14]** (19 values; C and c1 grids unchanged; 11x9x19 = 1881 points, still 60 sampled configs, same SEARCH_SEED). Other models untouched. The decision was based on train-feature geometry and validation logs, not on test results. `results/search_spaces.csv` now shows the new space.
Note: the first dry-run table above used the old sig grid. Re-run of RFRKM only: `results/dryrun_widesig_BI_resnet50_seed0.csv`, tuning log `results/tuning_BI_resnet50_dryrun_widesig_seed0.csv`.

Result (seed 0, ResNet-50, still a dry run): selected C=1e4, c1=0.1, sig=1 (C*c1=1000), CV acc 81.1 (identical to before), test acc 75.00, AUC 0.8735, tp/tn/fp/fn = 15/12/6/3, identical to the old-grid run. 25 of the 60 sampled configs had sig>=256, none beat 81.1.

Diagnostic (train-only 5-fold CV, `results/diag_BI_resnet50_sig_lambda_cv.csv`, not used for selection): CV accuracy over sig in {16,64,256,1024,4096,16384} x C*c1 in 10^[-2..6]. For every sig from 16 to 16384 the best value is 0.811 at C*c1=1000, and each column of lambda is almost constant across sig (0.727 to 0.811). So sig does not change the result anywhere in the range.
Reason found: on 2048-d standardized features the linear part X X^T dominates. Its diagonal is 2048 and off-diagonal mean |.| is 285, while RBF values are in [0,1] (at sig=2048 off-diagonals 0.08 to 0.91, mean 0.39). The Frobenius norm of RBF is 0.1% of that of X X^T. So K is effectively the linear kernel and RFRKM behaves like linear kernel ridge regression (close to the Ridge classifier) on these features, whatever sig is.
Implication: a wide sig grid cannot fix this. It is a property of the unscaled sum K = RBF + X X^T on high-dimensional features. Any change that rebalances the two terms (for example scaling features by 1/sqrt(d)) is a change to the pipeline and is open for decision.

## Step 3c - RFRKM-scaled variant (2026-11-24)

Decision: "Add scaled variant". `RFRKMScaled` in `src/rfrkm.py`: RFRKM applied to standardized features multiplied by 1/sqrt(d). Same math and solver, only the input scale changes. Registered as model **"RFRKM-scaled"** in `baselines.py` with the same C, c1, sig grids and the same 60-config budget and SEARCH_SEED. Reported as a separate, labelled variant, never merged with the original RFRKM.
Checks: `RFRKMScaled` equals `RFRKM` on X/sqrt(d) (max score difference 1.7e-13, predictions identical, 3 settings). After scaling, the median squared distance between train samples is 1.89 (was 3881), so the RBF term is no longer degenerate.

Dry run (seed 0, BI + ResNet-50, given split; `results/dryrun_scaled_BI_resnet50_seed0.csv`, tuning log `results/tuning_BI_resnet50_dryrun_scaled_seed0.csv`):

| Model | CV acc % | CV AUC | Test acc % | Test AUC | F1 % | MCC | tp/tn/fp/fn | Selected (C, c1, sig) |
|---|---|---|---|---|---|---|---|---|
| RFRKM (wide sig grid) | 81.11 | 0.867 | 75.00 | 0.874 | 76.9 | 0.507 | 15/12/6/3 | 1e4, 0.1, 1 |
| RFRKM-scaled | 81.09 | 0.891 | 77.78 | 0.877 | 80.0 | 0.570 | 16/12/6/2 | 1, 1, 0.5 |

- Selected sig for the scaled variant is 0.5, i.e. the RBF term is active (exp(-d^2/(2 sig)) with d^2 about 1.9). CV accuracy is the same as unscaled to within 0.0002 (a difference far below one image), CV AUC is higher (0.891 vs 0.867). Validation accuracy across the 60 sampled configs ranges from 0.723 to 0.811 (median 0.779).
- Test accuracy 77.78 vs 75.00 is a difference of 1 image out of 36 (one seed). It is not evidence of a real difference, and it was not used for any choice.
- By the stated rule ("whichever is better on validation is the final RFRKM") the two are tied on CV accuracy (unscaled higher by 0.00016). A tie-break rule must be fixed before the real runs, using validation data only. Proposed: higher mean validation accuracy, ties within 0.5 points broken by higher validation ROC-AUC. Not applied yet; awaiting confirmation.
- Both variants will be run in Step 4 and shown in all tables.

## Step 3d - Rule for the final "RFRKM" (confirmed by user, 2026-11-24)

Implemented as `select_final_rfrkm` in `src/tuning.py`, fixed before any real run:
1. Run both RFRKM (original, unscaled) and RFRKM-scaled with the same protocol and budget.
2. The one with the higher mean validation accuracy is the final "RFRKM".
3. If the two validation accuracies differ by 0.5 points or less, the one with the higher mean validation ROC-AUC wins. An exact tie on both goes to the original RFRKM.
4. Test results are never an input. Both variants stay visible in every table; the rule only decides which one carries the label "RFRKM" in headline comparisons. Applied per dataset and backbone (and per seed/fold, on that run's validation data).
Applying it to the dry-run validation numbers (acc 0.8111 vs 0.8109, AUC 0.867 vs 0.891) selects RFRKM-scaled; the function was also checked on three synthetic cases (accuracy win either way, AUC tie-break, exact tie). The dry run is not a result.


## Step 4 - BI full run (finished 2026-11-24)

Code: `src/run_experiments.py` (resumable; tuning parallel over configs, single-thread BLAS everywhere), `src/summarize_bi.py`. 3 backbones x 9 models (RFRKM, RFRKM-scaled, SVM-RBF, SVM-linear, LogReg, RandomForest, KNN, Ridge, RVFL), 60 configs each, tuning on train only, one test evaluation per run.
- **paper protocol** (a): given split 249/36, seeds 0..4. The seed changes the 5-fold CV tuning split and the RF/RVFL randomness; the 36 test images are the same in all seeds, so the std here is NOT a data-sampling std (RFRKM and Ridge are deterministic given a config and often show std 0.00). One test image = 2.78 accuracy points.
- **robust protocol** (b): train+test pooled (285 images), 5 repeats of 2-fold stratified CV = 10 outer folds (each trains on about 142 images, tests on about 143), same folds for all models and backbones; nested 5-fold CV tuning inside each outer-train. I chose 5x2 over 10-fold x 5 repeats because nested tuning with RandomForest made 50 folds too slow on this CPU. The 10 folds overlap in training data and are not independent, so Wilcoxon p-values are only indicative.
- "RFRKM-final" = per run, the variant picked by the validation-only rule (Step 3d). It was RFRKM-scaled in 15/15 paper runs; in robust runs scaled was picked 10/10 (DenseNet-121), 8/10 (EfficientNet-B0), 6/10 (ResNet-50) (`results/BI_rfrkm_choice.csv`).
- Outputs: `results/BI_paper_{backbone}.csv`, `results/BI_robust_{backbone}.csv` (per-run, all metrics, selected config, times), `results/tuning_BI_*.csv` (every config's validation score), `results/scores/*.npz` (test scores for ROC/PR), `results/BI_summary.csv` (mean/std of all 12 metrics), `results/BI_ranks.csv`, `results/BI_wilcoxon_robust.csv`, `results/BI_paper_reported.csv` (ResQ Table 3, label reported_in_paper).
- Incident: for a while two robust processes ran at once and wrote duplicate rows to `results/BI_robust_resnet50.csv` (45 duplicate (run, model) pairs). I checked that all duplicate pairs have identical accuracy, AUC, MCC, validation accuracy and selected config (the runs are deterministic), and `summarize_bi.py` keeps one row per (protocol, backbone, run, model).

### Test accuracy (%), mean ± std — our runs (reproduced / our run)
**Robust protocol, 10 outer folds** (`results/BI_summary.csv`)

| Model | resnet50 | efficientnet_b0 | densenet121 |
|---|---|---|---|
| RFRKM | 76.42 ± 3.64 | 76.07 ± 1.80 | 80.57 ± 2.16 |
| RFRKM-scaled | 76.98 ± 3.58 | 76.77 ± 2.25 | 82.25 ± 2.48 |
| RFRKM-final | 76.77 ± 3.32 | 76.77 ± 2.25 | 82.25 ± 2.48 |
| SVM-RBF | 77.97 ± 2.58 | 76.91 ± 2.85 | 81.97 ± 2.26 |
| SVM-linear | 76.35 ± 3.89 | 75.09 ± 2.34 | 80.28 ± 1.78 |
| LogReg | 77.62 ± 2.83 | 76.56 ± 2.49 | 80.21 ± 2.72 |
| RandomForest | 74.46 ± 3.35 | 75.24 ± 3.96 | 77.62 ± 4.00 |
| KNN | 73.41 ± 4.06 | 71.09 ± 3.89 | 75.72 ± 3.76 |
| Ridge | 76.91 ± 3.51 | 76.49 ± 1.87 | 79.44 ± 2.71 |
| RVFL | 76.07 ± 3.48 | 76.77 ± 2.30 | 80.22 ± 2.40 |

**Paper protocol, given split, 5 seeds (36 test images)**

| Model | resnet50 | efficientnet_b0 | densenet121 |
|---|---|---|---|
| RFRKM | 76.67 ± 3.73 | 71.67 ± 1.24 | 83.33 ± 0.00 |
| RFRKM-scaled | 74.44 ± 3.04 | 69.44 ± 0.00 | 79.44 ± 1.52 |
| RFRKM-final | 74.44 ± 3.04 | 69.44 ± 0.00 | 79.44 ± 1.52 |
| SVM-RBF | 77.78 ± 0.00 | 72.22 ± 2.78 | 80.56 ± 1.96 |
| SVM-linear | 72.78 ± 3.04 | 72.22 ± 0.00 | 82.22 ± 2.48 |
| LogReg | 77.22 ± 1.24 | 72.22 ± 1.96 | 80.56 ± 0.00 |
| RandomForest | 72.78 ± 3.04 | 76.11 ± 5.41 | 75.00 ± 3.40 |
| KNN | 67.22 ± 3.04 | 73.89 ± 2.48 | 72.78 ± 3.04 |
| Ridge | 76.11 ± 1.52 | 71.67 ± 1.24 | 83.33 ± 0.00 |
| RVFL | 76.67 ± 3.73 | 71.11 ± 3.17 | 81.67 ± 1.52 |

### Where RFRKM stands (accuracy rank among the 7 baselines + RFRKM-final, 1 = best)
paper/densenet121: 6, paper/efficientnet_b0: 8, paper/resnet50: 5, robust/densenet121: 1, robust/efficientnet_b0: 3, robust/resnet50: 4.
- **Robust protocol:** the best model is RFRKM-scaled / RFRKM-final on DenseNet-121 (82.25), with SVM-RBF close (81.97). On EfficientNet-B0 and ResNet-50 SVM-RBF is best (76.91 and 77.97) and RFRKM-final is within about 0.15 and 1.2 points of it (76.77, 76.77). The margins to the best baseline are smaller than one std in every case.
- **Wilcoxon over 10 folds (RFRKM-final vs baseline, raw p, no multiplicity correction):** significantly better than KNN (all three backbones, p 0.004 to 0.02), SVM-linear on DenseNet-121 and EfficientNet-B0 (p 0.035, 0.023), and on DenseNet-121 also better than LogReg, Ridge, RandomForest, RVFL (p 0.002 to 0.016). No significant difference to SVM-RBF anywhere (p 0.58, 0.91, 0.38). On ResNet-50 and EfficientNet-B0 it is not significantly different from LogReg, Ridge, RVFL or RFRKM-scaled. Holm correction is not applied yet (Step 7).
- **Paper protocol (36 images, deterministic test set):** RFRKM-final ranks 6th, 8th, 5th of 8 (DenseNet-121, EfficientNet-B0, ResNet-50). The validation-only rule picked RFRKM-scaled in all 15 runs, but the original unscaled RFRKM scored higher on the test set for all three backbones (83.33 vs 79.44, 71.67 vs 69.44, 76.67 vs 74.44). So the validation choice did not transfer to this test set. The differences are 1 to 4 images, and I did not change the rule after seeing this. On DenseNet-121 unscaled RFRKM ties for first (83.33, same as Ridge).
- Do not read these as "RFRKM wins on BI": RFRKM-final is best only on one backbone in the robust protocol and only by 0.28 points over SVM-RBF.
- Selected hyperparameters (paper protocol): unscaled RFRKM chose sig between 1 and 4096, C in 10..1e4, c1 in {0.1, 1, 10}; RFRKM-scaled chose sig between 0.125 and 1 (a small range inside the grid). As found in Step 3, unscaled RFRKM is essentially linear-kernel ridge on these features.

### Reported in paper vs ours (not mixed)
`results/BI_paper_reported.csv` (ResQ paper, Table 3, PDF p.16, "5-fold cross validation" on BI, fine-tuned ResNet / ResQ networks): accuracy 82.41 to 88.96, e.g. ResNet-50 83.33 ± 4.24, ResQ-50 87.04 ± 1.60, ResQ-152 88.96 ± 2.71. Our frozen-feature runs are lower (best mean 82.25 robust, 83.33 on the single given split with DenseNet-121). The protocols differ (fine-tuned networks and their own CV split, vs frozen features with held-out folds, trained on half the data in the robust protocol), so this is not a like-for-like comparison and no superiority claim can be made in either direction.

### Not done / limits
- Statistical tests beyond Wilcoxon (Friedman, Holm, bootstrap CI) are Step 7. Timing numbers (train/inference) are in the CSVs but come from single-thread runs under parallel tuning load in other workers, so Step 7 needs a controlled re-timing before any T7 claim.
- BI duplicate/leakage check (perceptual hash) not done yet.


## Step 3e - Fine-tuned backbone + RFRKM head, BI, paper-style protocol (2026-11-24)

Frozen results (Step 4) are untouched and labelled "frozen". `results/BI_summary.csv` was not rewritten; the fine-tuned runs write `BI_ft_*.csv` (`summarize_bi.py --ft`).

### What was run
- `src/finetune.py` (resumable; checkpoint every epoch in `features/finetune/`): ResNet-50 and DenseNet-121, ImageNet init, full network trainable, new 2-class linear head, SGD lr 1e-3 momentum 0.9, StepLR(7, 0.1), cross-entropy, max 30 epochs, early stopping on validation loss (patience 5, best weights restored). Augmentation on train only: RandomResizedCrop(224) + horizontal flip. Validation = stratified 20% of the TRAIN set (50 images, B/M 25/25; seed 0); fine-tuning used the other 199 images (B/M 99/100). The test set was not read before training finished.
- Deviations from ResQ / from the spec: batch size 16 (ResQ uses 64; CPU and about 200 images); train/val images cached at short side 512 before cropping (instead of decoding full 2048x1536 PNGs each epoch); no other changes.
- Features: penultimate layer (ResNet-50 2048-d, DenseNet-121 1024-d) for all 249 train and 36 test images, from the ORIGINAL files with the Step-1 eval transform (Resize 256, CenterCrop 224). No NaN.
- Then the same 9 models, same 5-fold CV tuning on the train features, same 60-config budget, same selection rule, paper-style protocol with seeds 0..4 (`results/BI_paper_ft-resnet50.csv`, `results/BI_paper_ft-densenet121.csv`, tuning logs `results/tuning_BI_paper_ft-*.csv`, summary `results/BI_ft_summary.csv`, ranks `results/BI_ft_ranks.csv`, comparison `results/BI_ft_vs_frozen.md/.csv`, script `src/make_bi_ft_tables.py`).
- Fine-tuning logs (`results/finetune_log_*_paper_seed0.csv`, per-epoch time printed and logged): ResNet-50 stopped after 10 epochs (best val loss 0.513 at epoch 5), 8.6 min total, mean 51.3 s/epoch. DenseNet-121 stopped after 21 epochs (best val loss 0.4895 at epoch 16), 15.2 min total, mean 43.5 s/epoch.
- The fine-tuned CNN with its own linear head (reference only, `results/BI_ft_cnn_head_*.csv`): test accuracy 75.00% (ResNet-50, AUC 0.824) and 72.22% (DenseNet-121, AUC 0.861); on the 249 train images 92.37% and 95.58%.

### Limits that apply to this setting
- The CNN was fine-tuned ONCE per backbone (seed 0). The 5 seeds only change the tuning CV folds (and RF/RVFL randomness), so the std does not include fine-tuning variance, and the 36 test images are identical in every seed. One image = 2.78 points.
- The classifiers are tuned by CV on train features that come from a CNN trained on (199 of) those same images. The selected configs score 91.8% (ResNet-50) and 95.8% (DenseNet-121) mean CV accuracy on these features, versus 81.9% and 85.0% on frozen features, while test accuracy is 66.7 to 81.7%. The train-side CV scores are therefore optimistic and choose configs for a feature distribution that differs from the unseen test features. This is inherent to the requested design (fine-tune on train, then tune on train features).

### Frozen vs fine-tuned (all from the CSVs listed above)

Frozen = Step 4 (ImageNet weights, no training). Fine-tuned = CNN fine-tuned on 199 train images (50 held out as validation, seed 0, early stopping), penultimate-layer features, then the same 9 models, same tuning, same 60-config budget.
mean ± std over 5 seeds; the seeds change only the tuning CV folds and RF/RVFL randomness. The CNN was fine-tuned once (seed 0) per backbone, so fine-tuning variance is NOT in the std. The 36 test images are the same in every seed (1 image = 2.78 points).
Rank = accuracy rank among 9 models (ties share the better rank); * = RFRKM-final ranked among the 7 baselines + RFRKM-final.

## ResNet-50

| Model | Frozen acc | Frozen AUC | Frozen MCC | Frozen rank | Fine-tuned acc | Fine-tuned AUC | Fine-tuned MCC | Fine-tuned rank | Δ acc (ft − frozen) |
|---|---|---|---|---|---|---|---|---|---|
| RFRKM | 76.67 ± 3.73 | 0.871 ± 0.006 | 0.540 ± 0.073 | 3 | 72.22 ± 0.00 | 0.812 ± 0.000 | 0.444 ± 0.000 | 3 | -4.44 |
| RFRKM-scaled | 74.44 ± 3.04 | 0.883 ± 0.006 | 0.501 ± 0.062 | 6 | 69.44 ± 2.78 | 0.809 ± 0.015 | 0.390 ± 0.055 | 7 | -5.00 |
| RFRKM-final | 74.44 ± 3.04 | 0.883 ± 0.006 | 0.501 ± 0.062 | 5* | 70.56 ± 2.48 | 0.811 ± 0.014 | 0.412 ± 0.049 | 5* | -3.89 |
| SVM-RBF | 77.78 ± 0.00 | 0.872 ± 0.003 | 0.570 ± 0.000 | 1 | 75.00 ± 3.40 | 0.854 ± 0.013 | 0.503 ± 0.067 | 1 | -2.78 |
| SVM-linear | 72.78 ± 3.04 | 0.855 ± 0.004 | 0.466 ± 0.056 | 7 | 72.22 ± 2.78 | 0.823 ± 0.021 | 0.447 ± 0.054 | 5 | -0.56 |
| LogReg | 77.22 ± 1.24 | 0.859 ± 0.010 | 0.557 ± 0.028 | 2 | 66.67 ± 1.96 | 0.804 ± 0.012 | 0.336 ± 0.040 | 9 | -10.56 |
| RandomForest | 72.78 ± 3.04 | 0.844 ± 0.021 | 0.481 ± 0.054 | 7 | 70.56 ± 3.17 | 0.793 ± 0.022 | 0.412 ± 0.063 | 6 | -2.22 |
| KNN | 67.22 ± 3.04 | 0.768 ± 0.071 | 0.382 ± 0.056 | 9 | 73.33 ± 5.41 | 0.818 ± 0.012 | 0.468 ± 0.107 | 2 | +6.11 |
| Ridge | 76.11 ± 1.52 | 0.876 ± 0.010 | 0.532 ± 0.034 | 5 | 68.33 ± 1.52 | 0.807 ± 0.007 | 0.368 ± 0.030 | 8 | -7.78 |
| RVFL | 76.67 ± 3.73 | 0.873 ± 0.008 | 0.540 ± 0.073 | 3 | 72.22 ± 0.00 | 0.810 ± 0.003 | 0.444 ± 0.000 | 3 | -4.44 |
| *Fine-tuned CNN, own linear head (reference, 1 run)* | - | - | - | - | 75.00 (single run) | 0.824 | 0.501 | - | - |
| *ResNet-50, reported in paper (ResQ Table 3, 5-fold CV, different protocol)* | - | - | - | - | 83.33 ± 4.24 | - | 0.67 | - | - |
| *ResQ-50, reported in paper (ResQ Table 3, 5-fold CV, different protocol)* | - | - | - | - | 87.04 ± 1.60 | - | 0.74 | - | - |

## DenseNet-121

| Model | Frozen acc | Frozen AUC | Frozen MCC | Frozen rank | Fine-tuned acc | Fine-tuned AUC | Fine-tuned MCC | Fine-tuned rank | Δ acc (ft − frozen) |
|---|---|---|---|---|---|---|---|---|---|
| RFRKM | 83.33 ± 0.00 | 0.898 ± 0.000 | 0.667 ± 0.000 | 1 | 77.22 ± 4.56 | 0.890 ± 0.012 | 0.546 ± 0.090 | 7 | -6.11 |
| RFRKM-scaled | 79.44 ± 1.52 | 0.910 ± 0.006 | 0.591 ± 0.029 | 7 | 78.89 ± 3.73 | 0.893 ± 0.009 | 0.579 ± 0.074 | 4 | -0.56 |
| RFRKM-final | 79.44 ± 1.52 | 0.910 ± 0.006 | 0.591 ± 0.029 | 6* | 78.89 ± 3.73 | 0.893 ± 0.009 | 0.579 ± 0.074 | 4* | -0.56 |
| SVM-RBF | 80.56 ± 1.96 | 0.897 ± 0.011 | 0.615 ± 0.040 | 5 | 81.67 ± 1.52 | 0.896 ± 0.004 | 0.636 ± 0.032 | 1 | +1.11 |
| SVM-linear | 82.22 ± 2.48 | 0.902 ± 0.047 | 0.646 ± 0.051 | 3 | 78.33 ± 1.24 | 0.898 ± 0.001 | 0.567 ± 0.025 | 6 | -3.89 |
| LogReg | 80.56 ± 0.00 | 0.909 ± 0.003 | 0.612 ± 0.000 | 5 | 81.67 ± 1.52 | 0.890 ± 0.004 | 0.635 ± 0.031 | 1 | +1.11 |
| RandomForest | 75.00 ± 3.40 | 0.812 ± 0.020 | 0.501 ± 0.068 | 8 | 77.22 ± 2.32 | 0.856 ± 0.008 | 0.548 ± 0.044 | 8 | +2.22 |
| KNN | 72.78 ± 3.04 | 0.727 ± 0.029 | 0.460 ± 0.061 | 9 | 70.56 ± 1.52 | 0.868 ± 0.023 | 0.411 ± 0.030 | 9 | -2.22 |
| Ridge | 83.33 ± 0.00 | 0.910 ± 0.011 | 0.667 ± 0.002 | 1 | 80.00 ± 1.24 | 0.891 ± 0.002 | 0.601 ± 0.025 | 3 | -3.33 |
| RVFL | 81.67 ± 1.52 | 0.902 ± 0.003 | 0.634 ± 0.030 | 4 | 78.89 ± 3.73 | 0.890 ± 0.008 | 0.579 ± 0.074 | 4 | -2.78 |
| *Fine-tuned CNN, own linear head (reference, 1 run)* | - | - | - | - | 72.22 (single run) | 0.861 | 0.456 | - | - |

## Average accuracy rank over ResNet-50 and DenseNet-121

| Model | Frozen | Fine-tuned |
|---|---|---|
| SVM-RBF | 3.00 | 1.00 |
| RVFL | 3.50 | 3.50 |
| RFRKM-final* | 5.50 | 4.50 |
| RFRKM | 2.00 | 5.00 |
| LogReg | 3.50 | 5.00 |
| RFRKM-scaled | 6.50 | 5.50 |
| SVM-linear | 5.00 | 5.50 |
| KNN | 9.00 | 5.50 |
| Ridge | 3.00 | 5.50 |
| RandomForest | 7.50 | 7.00 |

(Rows sorted by the fine-tuned average rank. * = rank among 8 models.)

## Where RFRKM is ahead and where not (from the tables above)

- ResNet-50, frozen: 1st = SVM-RBF (77.78); RFRKM rank 3, RFRKM-scaled 6 (of 9), RFRKM-final 5 (of 8).
- ResNet-50, fine-tuned: 1st = SVM-RBF (75.00); RFRKM rank 3, RFRKM-scaled 7 (of 9), RFRKM-final 5 (of 8).
- DenseNet-121, frozen: 1st = RFRKM (83.33), Ridge (83.33); RFRKM rank 1, RFRKM-scaled 7 (of 9), RFRKM-final 6 (of 8).
- DenseNet-121, fine-tuned: 1st = LogReg (81.67), SVM-RBF (81.67); RFRKM rank 7, RFRKM-scaled 4 (of 9), RFRKM-final 4 (of 8).

### Straight reading
- Fine-tuning did not help on this test set: of the 18 (model, backbone) pairs, 14 have lower test accuracy after fine-tuning and 4 are higher (KNN on ResNet-50 +6.11; SVM-RBF, LogReg, RandomForest on DenseNet-121 +1.11, +1.11, +2.22). RFRKM-final dropped by 3.89 (ResNet-50) and 0.56 (DenseNet-121) points.
- RFRKM is not ahead in the fine-tuned setting: ResNet-50 best is SVM-RBF (75.00), RFRKM rank 3 (72.22), RFRKM-final rank 5 of 8; DenseNet-121 best is LogReg and SVM-RBF (81.67), RFRKM rank 7, RFRKM-scaled and RFRKM-final rank 4. The one place RFRKM led was the frozen DenseNet-121 run (83.33, tied with Ridge), which fine-tuning lowered to 77.22.
- Average rank over the two backbones, fine-tuned: SVM-RBF 1.00, RVFL 3.50, RFRKM-final 4.50 (among 8), RFRKM 5.00, RFRKM-scaled 5.50. Frozen: RFRKM 2.00, SVM-RBF 3.00, Ridge 3.00 (see table). With 36 test images and one fine-tuning run these rank differences are 1 to 5 images and should not be read as a ranking.
- Reported in paper (`results/BI_paper_reported.csv`, ResQ Table 3, 5-fold CV, different protocol and their own training): ResNet-50 83.33 ± 4.24, ResQ-50 87.04 ± 1.60. Our fine-tuned ResNet-50 runs are at or below 75.00 on the given 36-image test split. This is not a like-for-like comparison and supports no claim either way.

### Robust 5x2 CV with fine-tuning: NOT run; time estimate for your decision
Fine-tuning must be redone inside every outer fold (on that fold's train part, with its own 20% validation split), and the features of the outer-test fold taken from that fold's model, otherwise test information leaks. 10 folds x 2 backbones = 20 fine-tunings. Estimate, built from the measured numbers above and two assumptions (epoch time scales linearly with the number of training images, and the epoch count stays near what was observed, 10 for ResNet-50 and 21 for DenseNet-121; both can differ per fold):
- Outer-train has about 142 images, so about 113 for fine-tuning: about 29 s/epoch (ResNet-50) and 25 s/epoch (DenseNet-121) -> about 4.9 min and 8.6 min per fold.
- Extracting features of all 285 images from each fold model: about 83 s (ResNet-50) and 78 s (DenseNet-121), from the measured extraction times.
- Fine-tuning + extraction: about 6.3 min (ResNet-50) and 9.9 min (DenseNet-121) per fold, about 2.7 hours for 10 folds of both.
- The 9 classical models with nested CV tuning per fold: the frozen robust run took about 2.6 min per (fold, backbone), so about 50 min for 20 of them.
- Total about 3.5 hours (plausibly 3 to 5 hours, depending on how many epochs early stopping allows). Not started; waiting for your decision.


## Step 3e (continued) - Robust 5x2 CV with per-fold fine-tuning (finished 2026-11-24)

Run after the user said "Yes, run it" to the 3.5-hour estimate. Script `src/run_ft_robust.py` (resumable at three levels: epoch checkpoints, cached fold features, per-(fold, model) rows). Same 10 outer folds as the frozen robust run (`RepeatedStratifiedKFold(2, 5, random_state=0)` on the pooled 285 images). For each fold: the CNN is fine-tuned ONLY on that fold's outer-train images (about 142; inner stratified 20% validation, `random_state=fold`, early stopping on it), features of all 285 images are taken from that fold's best model, then the 9 models are tuned by 5-fold CV inside outer-train (60 configs) and evaluated once on the outer-test fold. The code asserts that train and test indices of each fold are disjoint. Same fine-tuning settings as the paper-style run (SGD 1e-3, momentum 0.9, StepLR(7, 0.1), max 30 epochs, patience 5, batch 16, RandomResizedCrop + flip). Checkpoints of finished folds were deleted to save disk; per-fold training logs are in `results/finetune_log_*_robust_fold*.csv`.
Outputs: `results/BI_robust_ft-resnet50.csv`, `results/BI_robust_ft-densenet121.csv` (90 rows each, no duplicates, no NaN), `results/tuning_BI_robust_ft-*.csv`, `results/scores/BI_robust_ft-*.npz`, `results/BI_ft_summary.csv` (both protocols), `results/BI_ft_ranks.csv`, `results/BI_ft_wilcoxon_robust.csv`, `results/BI_ft_rfrkm_choice.csv`, comparison `results/BI_ft_vs_frozen_robust.md/.csv` (`src/make_bi_ft_tables.py robust`). The frozen `results/BI_summary.csv` was not rewritten.

Measured cost (from the logs): fine-tuning 61.0 min (ResNet-50) and 61.7 min (DenseNet-121) for 10 folds each, 14.1 and 15.1 epochs per fold on average (range 8 to 26 and 8 to 23, so early stopping ran longer than in the paper-style single runs for ResNet-50); feature extraction 5.2 min in total; classical tuning 20.4 and 14.1 min. About 2.7 hours in total versus my estimate of 3.5 hours.

In every fold the validation rule picked: ResNet-50 RFRKM-scaled in 8 and RFRKM in 2 folds; DenseNet-121 RFRKM-scaled in 7 and RFRKM in 3 folds.

### Frozen vs fine-tuned, robust protocol (10 folds, identical folds; from the CSVs above)

Frozen = Step 4 (ImageNet weights, no training). Fine-tuned = CNN fine-tuned on train data only (20% of it held out as validation, early stopping), penultimate-layer features, then the same 9 models, same tuning, same 60-config budget.
mean ± std over the 10 outer folds (identical folds for frozen and fine-tuned). Each fold has its own fine-tuned CNN trained only on that fold's outer-train images, so fine-tuning variance IS inside the std. The 10 folds overlap in training data and are not independent.
Rank = accuracy rank among 9 models (ties share the better rank); * = RFRKM-final ranked among the 7 baselines + RFRKM-final.

## ResNet-50

| Model | Frozen acc | Frozen AUC | Frozen MCC | Frozen rank | Fine-tuned acc | Fine-tuned AUC | Fine-tuned MCC | Fine-tuned rank | Δ acc (ft − frozen) |
|---|---|---|---|---|---|---|---|---|---|
| RFRKM | 76.42 ± 3.64 | 0.853 ± 0.043 | 0.531 ± 0.073 | 5 | 76.64 ± 4.31 | 0.851 ± 0.032 | 0.536 ± 0.086 | 4 | +0.22 |
| RFRKM-scaled | 76.98 ± 3.58 | 0.852 ± 0.036 | 0.543 ± 0.072 | 3 | 76.29 ± 4.68 | 0.849 ± 0.038 | 0.529 ± 0.091 | 7 | -0.70 |
| RFRKM-final | 76.77 ± 3.32 | 0.854 ± 0.039 | 0.539 ± 0.067 | 4* | 76.29 ± 4.88 | 0.849 ± 0.039 | 0.529 ± 0.096 | 6* | -0.48 |
| SVM-RBF | 77.97 ± 2.58 | 0.862 ± 0.025 | 0.563 ± 0.051 | 1 | 78.18 ± 3.87 | 0.865 ± 0.025 | 0.566 ± 0.077 | 1 | +0.21 |
| SVM-linear | 76.35 ± 3.89 | 0.845 ± 0.035 | 0.529 ± 0.078 | 6 | 77.83 ± 3.43 | 0.852 ± 0.027 | 0.559 ± 0.068 | 2 | +1.47 |
| LogReg | 77.62 ± 2.83 | 0.861 ± 0.028 | 0.555 ± 0.056 | 2 | 76.15 ± 5.63 | 0.847 ± 0.039 | 0.526 ± 0.111 | 8 | -1.47 |
| RandomForest | 74.46 ± 3.35 | 0.838 ± 0.031 | 0.496 ± 0.073 | 8 | 76.43 ± 4.40 | 0.849 ± 0.036 | 0.532 ± 0.087 | 6 | +1.97 |
| KNN | 73.41 ± 4.06 | 0.822 ± 0.038 | 0.471 ± 0.082 | 9 | 77.06 ± 3.66 | 0.859 ± 0.032 | 0.551 ± 0.068 | 3 | +3.65 |
| Ridge | 76.91 ± 3.51 | 0.856 ± 0.039 | 0.540 ± 0.070 | 4 | 76.15 ± 4.89 | 0.848 ± 0.040 | 0.526 ± 0.095 | 9 | -0.76 |
| RVFL | 76.07 ± 3.48 | 0.850 ± 0.043 | 0.524 ± 0.070 | 7 | 76.56 ± 3.86 | 0.851 ± 0.032 | 0.535 ± 0.076 | 5 | +0.49 |
| *ResNet-50, reported in paper (ResQ Table 3, 5-fold CV, different protocol)* | - | - | - | - | 83.33 ± 4.24 | - | 0.67 | - | - |
| *ResQ-50, reported in paper (ResQ Table 3, 5-fold CV, different protocol)* | - | - | - | - | 87.04 ± 1.60 | - | 0.74 | - | - |

## DenseNet-121

| Model | Frozen acc | Frozen AUC | Frozen MCC | Frozen rank | Fine-tuned acc | Fine-tuned AUC | Fine-tuned MCC | Fine-tuned rank | Δ acc (ft − frozen) |
|---|---|---|---|---|---|---|---|---|---|
| RFRKM | 80.57 ± 2.16 | 0.881 ± 0.025 | 0.613 ± 0.044 | 3 | 81.41 ± 2.00 | 0.883 ± 0.016 | 0.630 ± 0.043 | 3 | +0.84 |
| RFRKM-scaled | 82.25 ± 2.48 | 0.901 ± 0.033 | 0.647 ± 0.051 | 1 | 82.04 ± 1.81 | 0.892 ± 0.019 | 0.643 ± 0.038 | 1 | -0.21 |
| RFRKM-final | 82.25 ± 2.48 | 0.901 ± 0.033 | 0.647 ± 0.051 | 1* | 82.04 ± 1.81 | 0.891 ± 0.019 | 0.643 ± 0.038 | 1* | -0.21 |
| SVM-RBF | 81.97 ± 2.26 | 0.897 ± 0.035 | 0.642 ± 0.045 | 2 | 81.97 ± 2.37 | 0.892 ± 0.013 | 0.642 ± 0.049 | 2 | +0.00 |
| SVM-linear | 80.28 ± 1.78 | 0.878 ± 0.025 | 0.609 ± 0.036 | 4 | 81.34 ± 2.37 | 0.884 ± 0.016 | 0.629 ± 0.048 | 4 | +1.05 |
| LogReg | 80.21 ± 2.72 | 0.882 ± 0.032 | 0.606 ± 0.055 | 6 | 81.20 ± 1.99 | 0.886 ± 0.013 | 0.627 ± 0.041 | 5 | +0.98 |
| RandomForest | 77.62 ± 4.00 | 0.856 ± 0.042 | 0.556 ± 0.083 | 8 | 79.24 ± 3.47 | 0.871 ± 0.025 | 0.587 ± 0.068 | 9 | +1.62 |
| KNN | 75.72 ± 3.76 | 0.808 ± 0.048 | 0.518 ± 0.076 | 9 | 80.78 ± 2.33 | 0.892 ± 0.018 | 0.620 ± 0.046 | 6 | +5.05 |
| Ridge | 79.44 ± 2.71 | 0.872 ± 0.032 | 0.591 ± 0.056 | 7 | 80.63 ± 1.83 | 0.885 ± 0.019 | 0.615 ± 0.039 | 7 | +1.19 |
| RVFL | 80.22 ± 2.40 | 0.881 ± 0.029 | 0.606 ± 0.049 | 5 | 80.35 ± 1.32 | 0.882 ± 0.015 | 0.610 ± 0.028 | 8 | +0.14 |

## Paired test, fine-tuned minus frozen accuracy over the same 10 folds (Wilcoxon, raw p, no multiplicity correction)

| Backbone | Model | mean Δ acc | folds ft better / tie / worse | p |
|---|---|---|---|---|
| ResNet-50 | RFRKM | +0.22 | 5 / 0 / 5 | 0.922 |
| ResNet-50 | RFRKM-scaled | -0.70 | 4 / 1 / 5 | 0.820 |
| ResNet-50 | SVM-RBF | +0.21 | 5 / 0 / 5 | 0.941 |
| ResNet-50 | SVM-linear | +1.47 | 5 / 1 / 4 | 0.496 |
| ResNet-50 | LogReg | -1.47 | 3 / 2 / 5 | 0.742 |
| ResNet-50 | RandomForest | +1.97 | 6 / 0 / 4 | 0.139 |
| ResNet-50 | KNN | +3.65 | 8 / 0 / 2 | 0.064 |
| ResNet-50 | Ridge | -0.76 | 3 / 3 / 4 | 0.562 |
| ResNet-50 | RVFL | +0.49 | 4 / 0 / 6 | 1.000 |
| DenseNet-121 | RFRKM | +0.84 | 6 / 1 / 3 | 0.098 |
| DenseNet-121 | RFRKM-scaled | -0.21 | 3 / 2 / 5 | 0.773 |
| DenseNet-121 | SVM-RBF | +0.00 | 5 / 0 / 5 | 1.000 |
| DenseNet-121 | SVM-linear | +1.05 | 7 / 0 / 3 | 0.389 |
| DenseNet-121 | LogReg | +0.98 | 6 / 0 / 4 | 0.361 |
| DenseNet-121 | RandomForest | +1.62 | 6 / 1 / 3 | 0.094 |
| DenseNet-121 | KNN | +5.05 | 9 / 0 / 1 | 0.004 |
| DenseNet-121 | Ridge | +1.19 | 7 / 1 / 2 | 0.098 |
| DenseNet-121 | RVFL | +0.14 | 4 / 0 / 6 | 0.861 |

## Average accuracy rank over ResNet-50 and DenseNet-121

| Model | Frozen | Fine-tuned |
|---|---|---|
| SVM-RBF | 1.50 | 1.50 |
| SVM-linear | 5.00 | 3.00 |
| RFRKM | 4.00 | 3.50 |
| RFRKM-final* | 2.50 | 3.50 |
| RFRKM-scaled | 2.00 | 4.00 |
| KNN | 9.00 | 4.50 |
| LogReg | 4.00 | 6.50 |
| RVFL | 6.00 | 6.50 |
| RandomForest | 8.00 | 7.50 |
| Ridge | 5.50 | 8.00 |

(Rows sorted by the fine-tuned average rank. * = rank among 8 models.)

## Where RFRKM is ahead and where not (from the tables above)

- ResNet-50, frozen: 1st = SVM-RBF (77.97); RFRKM rank 5, RFRKM-scaled 3 (of 9), RFRKM-final 4 (of 8).
- ResNet-50, fine-tuned: 1st = SVM-RBF (78.18); RFRKM rank 4, RFRKM-scaled 7 (of 9), RFRKM-final 6 (of 8).
- DenseNet-121, frozen: 1st = RFRKM-scaled (82.25); RFRKM rank 3, RFRKM-scaled 1 (of 9), RFRKM-final 1 (of 8).
- DenseNet-121, fine-tuned: 1st = RFRKM-scaled (82.04); RFRKM rank 3, RFRKM-scaled 1 (of 9), RFRKM-final 1 (of 8).

### Straight reading
- Fine-tuning changed little in the robust protocol. Of the 18 (model, backbone) pairs, mean accuracy is higher after fine-tuning in 13, equal in 1 (SVM-RBF on DenseNet-121) and lower in 4. The paired Wilcoxon (same folds) is significant (raw p < 0.05) for only one pair, KNN on DenseNet-121 (+5.05, p 0.004). No RFRKM variant changes significantly: RFRKM-scaled -0.70 (ResNet-50, p 0.82) and -0.21 (DenseNet-121, p 0.77); original RFRKM +0.22 (p 0.92) and +0.84 (p 0.098). RFRKM-final: 76.77 -> 76.29 (ResNet-50) and 82.25 -> 82.04 (DenseNet-121). (This differs from the paper-style single-run result, where 14 of 18 pairs got worse; that setting had one fine-tuning run, one 36-image test set, and one tuning on train features of the same images.)
- Where RFRKM stands, fine-tuned, robust: ResNet-50: SVM-RBF is best (78.18); RFRKM-final 76.29 ranks 6th of 8, and it is significantly worse than SVM-RBF over the 10 folds (mean difference -1.89, p 0.047, raw). DenseNet-121: RFRKM-scaled / RFRKM-final is first (82.04), with SVM-RBF at 81.97 (difference 0.07, p 0.97, no difference); RFRKM-final is better than RandomForest (p 0.021), Ridge (p 0.016) and RVFL (p 0.039) and not different from SVM-RBF, SVM-linear, LogReg or KNN (p 0.080 for KNN). So RFRKM leads only on DenseNet-121 and only by a margin far below the fold std (1.8 to 2.4).
- Average accuracy rank over the two backbones, fine-tuned: SVM-RBF 1.50, SVM-linear 3.00, RFRKM 3.50, RFRKM-final 3.50 (among 8), RFRKM-scaled 4.00; frozen: SVM-RBF 1.50, RFRKM-scaled 2.00, RFRKM-final 2.50, RFRKM 4.00. So fine-tuning did not improve RFRKM's standing relative to the baselines.
- Optimism of tuning on train features: the selected configs reach a mean CV accuracy of 87.3% (ResNet-50) and 87.5% (DenseNet-121) on fine-tuned features versus 78.7% and 80.7% on frozen features, while test-fold accuracy is about the same for both (76 to 82%). The CV accuracy on fine-tuned features is inflated because each fold's CNN was trained on those same images. It did not turn into a test gain.
- Reported in paper (`results/BI_paper_reported.csv`, ResQ Table 3, 5-fold CV, fine-tuned networks, their own protocol): ResNet-50 83.33 ± 4.24, ResQ-50 87.04 ± 1.60. Our fine-tuned runs give 76.29 (ResNet-50) and 82.04 (DenseNet-121) with RFRKM-final. This is not like-for-like (different folds, 142 training images per fold here instead of 4/5 of the data, different training details); no claim is made in either direction.

### Limits
- 10 folds from 5x2 CV share training data and are not independent; Wilcoxon p-values are raw, uncorrected for the many comparisons, and only indicative.
- Fine-tuning used batch 16 (not ResQ's 64) and 512-pixel cached images, as in the paper-style run. The folds train on about 113 images after the inner validation split.

## Stage 0 / 5 / 6 status (run-to-end instruction, 2026-11-24)

**Stage 0 - data check.** `data/` is empty. BreakHis (any magnification) and Lung images were not found in the project folder, `rfrkm_medical/data/`, or Downloads/Desktop/Documents. Listed in `DATA_NEEDED.md` (folder structures, original file-name requirement for patient IDs). Nothing downloaded, no synthetic data.
**Stage 5 (BreakHis experiments): SKIPPED, data missing.** Not skipped: the ResQ reported numbers, extracted by code (`src/extract_reported_resq.py`, no data needed): `results/BreakHis_paper_reported.csv` (label reported_in_paper; 40 rows from Table 2 (random 3:1:1, ResNet/ResQ-18/34/50/101/152, 4 magnifications), 8 rows from Table 4 (patient-wise, ResNet-50/ResQ-50), 8 rows from Table 5 (patient records uniformly distributed); PDF pages 15 and 17). Values copied verbatim from the PDF text layer.
**Stage 6 (Lung experiments): SKIPPED, data missing.** Done without data: `src/extract_reported_lung.py` writes `results/Lung_notebook_output.csv` (label notebook_output: values printed in the saved outputs of repo notebooks 01/02/03: EfficientNet-B2 99.75, EfficientNet-B0 99.71, ResNet-50 99.08, DenseNet-121 98.95, VGG16 92.21; CNN1..CNN5 students 97.38, 96.26, 98.64, 98.72, 99.26; KD-CNN3 98.89, all test accuracy %) and `results/Lung_paper_reported.csv` (label reported_in_paper: the PDF states 99.58% unseen-test accuracy, 99.60% sensitivity, 99.55% specificity, 99.92% validation AUC, 0.105 M parameters; split 70/15/15, seeds 42/70/165). The paper's 99.58 and the notebook outputs are kept separate; the PDF text I extracted does not say which CNN index the 99.58 student is, so no CNN-4 label is attached to it.
**Split discrepancy found (needs your attention before Lung is run):** the repo notebooks split 35/35/30, not 70/15/15 (see `DATA_NEEDED.md`). The teacher checkpoint was trained on the 35% split, so teacher features on a 70/15/15 split would leak. I did not run anything on Lung.

## Stage 7 - Statistics, ablation, timing, master tables (BI only, 2026-11-24)

Scripts: `src/stats.py`, `src/ablation_kernel.py`, `src/timing.py`, `src/make_tables.py`. Outputs: `results/stats_*.csv`, `results/ablation_kernel_*.csv`, `results/timing_models.csv`, `results/tables/T1..T10` (CSV, Markdown, LaTeX; T4/T5 are placeholders "[PENDING: dataset not run]"; T6b/T6c hold reported-in-paper / notebook-output numbers only).
- **Statistics (7 baselines + RFRKM-final per group; 10 groups = frozen 3 backbones + fine-tuned 2 backbones, each paper-style and robust... 5 groups per protocol).** Friedman, Nemenyi CD (alpha 0.05), Wilcoxon + Holm (7 comparisons), paired bootstrap 95% CI (robust: resample the 10 folds; paper-style: resample the 36 test images, per-image correctness averaged over seeds). Paper-style blocks are seeds on one fixed 36-image test set (not independent data samples), so those rows are descriptive; robust folds overlap.
- **Where RFRKM-final is significantly better after Holm (robust):** frozen DenseNet-121 vs LogReg, RandomForest, KNN, Ridge, RVFL (Holm p 0.023, 0.014, 0.023, 0.023, 0.047), and frozen EfficientNet-B0 vs KNN (0.027). Not significant vs SVM-RBF in any group (Holm p 0.58 to 1.0). Significantly worse than any baseline after Holm: none (fine-tuned ResNet-50 vs SVM-RBF: raw p 0.047, Holm 0.33, bootstrap CI -3.71 to -0.42 points). Paper-style: nothing significant after Holm.
- **Friedman p:** frozen robust 0.040 (ResNet-50), 0.0019 (EfficientNet-B0), <0.0001 (DenseNet-121); fine-tuned robust 0.196 (ResNet-50), 0.052 (DenseNet-121). RFRKM-final is within the Nemenyi CD of the best-ranked model in 9 of 10 groups (not in frozen paper-style EfficientNet-B0).
- **Overall rank (T10):** robust: SVM-RBF 3.08, RFRKM-final 3.47 (2nd of 8), LogReg 4.20, ...; paper-style: SVM-RBF 3.08, RVFL 3.98, Ridge 4.00, LogReg 4.20, SVM-linear 4.38, RFRKM-final 5.12 (6th of 8).
- **Ablation (T8; rerun with the same protocol, folds and 60-config budget; consistency check: recomputing RFRKM reproduced the stored paper-style ResNet-50 seed-0 result exactly: accuracy 75.0, AUC 0.87346, same config):** the original sum kernel has the highest mean accuracy in only 1 of 10 groups; RBF-only (unscaled) is highest in 4, RBF-only scaled in 3, sum-scaled in 2. Linear-only minus sum: mean -0.19 points (range -1.67 to +0.14). In 6 of 10 groups the spread across the five variants is smaller than the std of the original sum variant. So the data do not show that the linear term is needed, and differences are mostly within noise. These variants were NOT used for the RFRKM-final selection (the rule is unchanged) and no variant is promoted on the basis of test results.
- **Timing (T7; one process, single BLAS thread, nothing else running, median of 7 fits on 249 samples, each model's own selected config):** RFRKM fit 0.037 s (ResNet-50 features), 0.026 s (EfficientNet-B0), 0.021 s (DenseNet-121); mean over backbones, fastest to slowest: KNN 0.002, LogReg 0.020, RFRKM-scaled 0.027, RFRKM 0.028, Ridge 0.029, SVM-linear 0.053, SVM-RBF 0.058, RVFL 0.234, RandomForest 27.9 s. RFRKM keeps the N x d training matrix (510,450 numbers on ResNet-50 features) for inference; LogReg/Ridge keep 2049. CNN feature extraction and fine-tuning dominate the cost of every pipeline (results/timing_context.csv, finetune logs).
- Skipped: BreakHis and Lung statistics and tables (no data). The earlier "Friedman/Holm/bootstrap" items listed as not done in Step 4 are now done.

## Stage 8 - Figures (BI only, 2026-11-24)
`src/figures.py` makes F1-F18 (PNG + PDF, 300 dpi, Okabe-Ito colours, font >= 9 pt) in `figures/`; captions with key numbers in `figures/captions.md`; skipped parts in `figures/SKIPPED.md`. Per-sample test scores came from `results/scores/*.npz` saved during the runs (no re-tuning). Partial: F3, F4, F10, F15, F17 (BreakHis/Lung panels and CT-vs-histopathology colouring missing because the data is missing). Looked at F2, F7, F9, F12, F14 visually; the CD diagrams are crowded (labels near each other) but readable.

## Stage 9 - Paper draft (2026-11-24)
`paper/` : `main_template.tex` (text with `@@kind|args@@` placeholders), `build_paper.py` (fills every number/table from `results/*.csv` and compiles with pdflatex), `refs.tex` (47 references), `extra_tables.py`, `main.tex` (generated), `main.pdf`. IEEEtran journal style, **17 pages** (target 17-18), abstract about 285 words, 47 references.
- All results numbers in the text and tables are generated from CSVs (no hand-typed result values except a few constants that the audit script re-verifies: dataset counts, the 3881/1.89 distances, 285/0.1%, the 109/144/112/145 confusion counts, the reported-in-paper ranges, extraction minutes).
- BreakHis and Lung: placeholders "[PENDING: dataset not run]" in the abstract, introduction, setup, results, limitations, conclusion; no numbers of ours for them. Reported (ResQ, Distill-FusionNet) numbers appear only under the labels `reported_in_paper` / notebook output.
- References: only ones whose title/authors/venue/year I am sure of; two are marked [VERIFY] in the bibliography (Tanveer et al. TWSVM review: volume/year; Quadir et al.: volume/pages, citation taken from the public repo README). Numbering follows ascending year (your rule); in-text citation order is therefore not sequential. The user text asks for "year ascending" and "citation order" together; both cannot hold, year ascending was chosen.
- Honest limitations included (36-image test, frozen vs ResQ's fine-tuned, one fine-tuning seed, RFRKM-scaled is our preprocessing choice, 5x2 folds not independent, ResQ numbers from their own protocol, public code reduces to kernel ridge regression, and that the widened sigma grid and RFRKM-scaled followed a dry run in which a test accuracy had been printed, so strict pre-registration of those two choices cannot be claimed).
- Wording: no "best"/"outperforms" claims; "competitive", "statistically tied", "significantly better than <list> after Holm" only where the stats files support it.

## Stage 10 - Audit (2026-11-24)
`src/audit.py` -> `results/audit_results.json`; narrative in `../AUDIT.md`; `README.md` and `run_all.sh` written. All automated checks pass: summaries equal recomputation from raw per-run files (100 groups, 0 mismatches), run counts (5 seeds / 10 folds), constants quoted in the paper, no test data in tuning code/logs, robust folds disjoint (each image tested 5 times), per-fold fine-tuned features exist, no exact or near duplicates between BI train and test (md5, average hash; patient-level leakage not excludable), claims in abstract/conclusion match the statistics files, labels of reported-vs-ours correct, no unresolved placeholders, no superiority wording. One wording fix during the audit: a Discussion sentence with "outperforms" was rewritten as a negated claim of superiority.
Open items: BreakHis and Lung data (Stages 5, 6), the Lung split discrepancy (35/35/30 in notebooks vs 70/15/15 in the paper), two [VERIFY] references, author names in the paper.

## Stage 5 / 6 restart with data (2026-11-24, afternoon)
**Data found** (after the user moved it into `rfrkm_medical/data/`):
- `data/archive (1)/BreaKHis_v1/BreaKHis_v1/histology_slides/breast/...` = original unsplit BreakHis: 7,909 PNG, parsed by `src/breakhis_data.py`: 82 patients (58 malignant, 24 benign; asserted: every patient has one class), 40X 1995 (625 B / 1370 M), 100X 2081 (644 / 1437), 200X 2013 (623 / 1390), 400X 1820 (588 / 1232), the standard BreakHis counts. `Folds.csv` (authors' folds) is present but not used.
- `data/archive/Data/{train,valid,test}/...` = a **different** lung dataset: 1,000 chest-CT images in 4 classes (adenocarcinoma, large cell carcinoma, normal, squamous cell carcinoma; train 613, valid 72, test 315). It is not the Kaggle two-class combined dataset (about 17.5k images, CT + histopathology) of Distill-FusionNet and the repo notebooks, so the notebook split (35/35/30 via `train_test_split` on that folder) cannot be reproduced or compared image-by-image, and the released teacher checkpoint was not trained on it. **Per your rule (stop if the split cannot be matched), Stage 6 (Lung) is paused, nothing was run on it.**

**Stage 5 plan (BreakHis).**
- Patient ID parsed from the file name (`SOB_B_A-14-22549AB-40-001.png` -> `A-14-22549AB`); **patient-wise 3:1:1 split** (60/20/20 % of patients, stratified by class at patient level, same patient assignment in all four magnifications, 5 seeds = 5 different patient splits), with an assert that no patient appears in two of train/validation/test (`patient_split`). This differs from the ResQ authors' own split, which we do not have (to be stated in the paper). A second protocol, **image-level random 3:1:1** (per magnification, stratified, patients overlap), is run as a separate labelled protocol for comparison with ResQ Table 2; image-level and patient-wise numbers are never mixed.
- Tuning on the given validation split (60 configs, same grids/seed as BI), one test evaluation per run. Frozen features: ResNet-50, EfficientNet-B0, DenseNet-121.
- Time estimate, frozen feature extraction (measured on 128 images, CPU): ResNet-50 about 0.18 s/image, DenseNet-121 about 0.14 s/image, EfficientNet-B0 not measured separately (assumed similar, about 0.1 to 0.15 s/image) -> 7,909 images: ResNet-50 about 24 min, DenseNet-121 about 18 min, EfficientNet-B0 roughly 15 to 20 min; total about 1 hour. Estimates for the classifier runs and fine-tuning are added below once measured.

### Stage 5 time estimates (written BEFORE launching the BreakHis chain, 2026-11-24 15:10)
Measured: frozen feature extraction (finished): ResNet-50 1139 s, EfficientNet-B0 506 s, DenseNet-121 876 s for all 7,909 images (about 40 min). One classifier run (ResNet-50 features, 100X, patient split 0, 1290 train / 385 val / 406 test images, 9 models x 60 configs): **982 s**, of which RandomForest 668 s; SVM-RBF 109 s, KNN 57 s, RFRKM 47 s, RFRKM-scaled 26 s, SVM-linear 32 s, RVFL 30 s, Ridge 9 s, LogReg 5 s. Fine-tuning ResNet-50 (batch 16, CPU): **0.425 s per training image** (20-batch timing on 100X), i.e. about 9 to 10 min per epoch with 1290 training images.
Estimates (not measured, from the numbers above; EfficientNet-B0 and DenseNet-121 costs scaled by feature dimension, about 0.6x and 0.5x of ResNet-50):
- Frozen, patient-wise, 3 backbones x 4 magnifications x 5 splits = 60 runs: about 2,080 s per (magnification, split) over the three backbones -> **about 11.5 h**.
- Fine-tuning ResNet-50, 4 magnifications (epochs unknown; BI stopped after 10 to 21 epochs, so 10 to 15 assumed): 1.6 to 2.4 h per magnification -> **about 6.5 to 9.5 h**, plus feature extraction (about 5 min per magnification) and 4 classifier runs (about 16 min each) = about 1.1 h. The fine-tuned part is about 8 to 11 h, **below the 20 h threshold, so all four magnifications are fine-tuned** (100X and 400X first, so the most important ones finish first).
- Frozen image-level random split (secondary protocol): reduced to ResNet-50 features and 3 splits (12 runs, about 3.3 h) to bound the time; this reduction is stated in the paper (it is not 5 seeds x 3 backbones).
- Decisions made to bound time (documented): (i) fine-tuned BreakHis is run for the patient-wise split 0 only, with ONE classifier run per magnification (tuning on the fixed validation split is deterministic for most models, so extra seeds would not add information); there is no seed std for fine-tuned BreakHis, only the spread across magnifications; (ii) the 60-configuration budget and the model list are unchanged (RandomForest is not shrunk).
- **Total about 24 h (22 to 27 h)**, run as one sequential chain in the background (`run_breakhis_all.sh`).

### Lung decision (2026-11-24 15:20)
The user chose "Pause Lung": `data/archive` (1,000-image, 4-class chest CT) is not the Distill-FusionNet dataset and is not used. Stage 6 stays pending until the two-class Kaggle data is supplied (see `DATA_NEEDED.md`). The BreakHis chain (`run_breakhis_all.sh`) was launched at about 15:10 and runs in the background; Stage 7-10 are re-run for BreakHis after it finishes (estimated about 24 h).

## Stage 5 - BreakHis results (finished 2026-11-29; run on CPU, one heavy job at a time)
**What was run (all numbers in `results/BreakHis_*.csv`, summaries `BreakHis_summary*.csv`, `BreakHis_ranks.csv`, `BreakHis_rfrkm_choice.csv`):**
- Frozen patient-wise (primary): 3 backbones x 4 magnifications x 5 patient splits = 60 runs, 9 models each (RFRKM, RFRKM-scaled + 7 baselines, 60 configs each, tuned on the validation split, test used once). RFRKM-final = per run the variant chosen on validation data by the fixed rule.
- Fine-tuned ResNet-50 (patient split 0, one run per magnification, 4 runs): no std, no tests.
- Frozen image-level random 3:1:1 (secondary, patients overlap): ResNet-50 only, 3 splits x 4 magnifications = 12 runs (reduced for time, stated in the paper).
- Leakage checks: `src/breakhis_dupcheck.py` -> `results/breakhis_duplicates.csv` (patient overlap 0 for all patient-wise splits; no exact duplicate files; the coarse perceptual hash flags visually similar tissue, reported as a warning only).
**Result (mean accuracy over 20 blocks; blocks share patients, tests are indicative):** DenseNet-121: RFRKM-final 89.36 (highest; best baseline Ridge 89.18, difference +0.18, CI [-0.69, +1.01]); significantly better than LogReg, RandomForest, KNN after Holm. ResNet-50: RFRKM-final 85.20 vs best RVFL 86.29; only KNN significantly beaten. EfficientNet-B0: RFRKM-final 83.23, rank 6 of 8 (best SVM-RBF 84.90), nothing significant. Fine-tuned ResNet-50: best head LogReg 90.82, RFRKM-final 89.65. Image-level ResNet-50: RFRKM-final 93.10 vs SVM-RBF 92.75 (tied), but patients overlap. **RFRKM is not best overall; it is competitive and never significantly different from the best baseline.**
**Incidents (documented, no number affected):** (i) the laptop slept several times (tuning-time columns in the CSV include suspended wall-clock time, e.g. one RandomForest tuning shows >100,000 s; the paper reports no tuning times); (ii) an out-of-memory crash (loky worker terminated) and a "No space left on device" crash during DenseNet-121 100X split 3; each time the chain was restarted (jobs 14 -> 6) and resumed; only completed runs are kept (resume skips existing (run, model) rows); (iii) an unrelated `run_finegrid3.py` process of the user was running on the same machine.

## Stages 7-9 (BreakHis added, 2026-11-30)
- `run_breakhis_post.sh` executed: `ablation_breakhis.py` (kernel-part ablation, ResNet-50), `timing_breakhis.py` (controlled timing, nothing else running at the time), `stats_breakhis.py` (Friedman, Nemenyi CD, Wilcoxon+Holm, paired bootstrap), `make_tables_breakhis.py` (T4, T6b_BreakHis_reported_vs_ours, T7b-T10b), `figures_breakhis.py` (FB3-FB18).
- Paper: `paper/bh_extra.py` (BreakHis placeholders/tables from CSVs), `patch_bh.py` / `patch_bh2.py` (one-off template edits) -> `paper/main.tex`, `main.pdf` rebuilt (20 pages): abstract, intro, datasets, features, protocols, BreakHis results (patient-wise, fine-tuned, image-level, duplicate check, comparison with ResQ Tables 2/4/5 in separate labelled table), ablation, statistics, cost, discussion, limitations (incl. 70/15/15 vs 35/35/30 for Lung), conclusion.
- Audit (`src/audit.py`) extended with BreakHis checks (recomputation from raw rows, run counts, patient overlap recomputed from the split code, duplicate check, tuning logs have no test columns, claims vs statistics, reported-label checks).
- Lung (Stage 6): still not run (paused by the user; supplied data is a different dataset). The paper says so and states the 70/15/15 vs 35/35/30 discrepancy.

## Stage 6 - Lung (restarted 2026-11-30)
**Data:** the user supplied the Kaggle dataset `talatmahmudtomal/lung-cancer-two-class-dataset-combined-4-tomal` (1.14 GB zip, downloaded with the Kaggle CLI, unzipped to `data/Lung/lung-cancer-two-class-dataset-combined-4/`): 17,461 PNG, `lung-cancerous` 11,584 and `lung-non-cancerous` 5,877 (the notebooks' folder names). Zip kept in `data/Lung_zip/` (not in git).
**Notebook facts (from the repo notebooks, read, not run):** label 0 = `lung-cancerous`, label 1 = `lung-non-cancerous` (`classes = ['lung-cancerous','lung-non-cancerous']`); file order from `os.listdir`; `train_test_split(test_size=0.30, stratify, random_state=42)` then `test_size=0.50` (35/35/30), batch 48; transform Resize((224,224)) + ImageNet normalisation. Notebook-printed test confusion matrix of the EfficientNet-B0 teacher: TN 3462, FP 14, FN 1, TP 1762 (5,239 test images), test loss 0.012136, AUC 0.999587. **Observation:** the notebook prints these as "Non-Cancerous"/"Cancerous", but the class with 3,476 test images has index 0 = `lung-cancerous` (0.30 x 11,584 = 3,475), so the notebook's printed class names for the confusion matrix and per-class metrics appear swapped; reported in the paper as a note, not corrected silently.
**Plan:** (1) `src/lung_data.py` builds the file list and the 35/35/30 split exactly as the notebook does; (2) `src/lung_verify_split.py` checks my split against the notebook: class counts per part, and a fingerprint test: the released teacher checkpoint (`01-best_EfficientNetB0-seed42.pth`) evaluated on my test part must reproduce the notebook's printed test confusion matrix, test loss and AUC (the notebook's own `os.listdir` order on Kaggle is not recoverable, so the image lists cannot be compared directly). If it does not match, STOP (per the user's rule) and report. (3) then frozen features (3 backbones) + teacher features, 9 models, 60 configs, class-weighted variants, 5 seeds where random.
**Time estimate (written before running):** verification: teacher forward on 5,239 images at 224 px on CPU, about 5 to 10 min. Frozen feature extraction of 17,461 images: about 0.05 to 0.18 s/image per backbone (BreakHis timings were 0.14 to 0.18 s/image at larger input) -> about 25 to 50 min per backbone, about 1.5 to 2.5 h for three backbones plus about 15 min for the teacher. Classifier runs on about 6,100 training images: the 9 models with 60 configs each took about 15 to 25 min per BreakHis run (1,300 train images), kernel/SVM cost grows about N^2 to N^3, so roughly 2 to 6 h per backbone with the 35/35/30 validation protocol (one split; 5 seeds only change tuning/random parts). **Total about 10 to 20 h**, to be confirmed after the first measured run.

### Lung split verification result (2026-11-30) - MISMATCH, STOPPED
`src/lung_verify_split.py listdir` (local file order equals sorted order, checked): our 35/35/30 split has the notebook's sizes (6111/6111/5239; test 3476 label-0 + 1763 label-1 = the notebook's TN+FP and FN+TP), but the released teacher (`01-best_EfficientNetB0-seed42.pth`; the notebook loads this best checkpoint before testing, checked in the code) gives on our test part TN 3469, FP 7, FN 3, TP 1760, loss 0.007184, AUC 0.999921, whereas the notebook printed TN 3462, FP 14, FN 1, TP 1762, loss 0.012136, AUC 0.999587 (`results/lung_verify_listdir.json`). The differences are far beyond CPU/GPU float noise, so **our test part is not the notebook's test part**: the notebook split depends on the Kaggle `os.listdir` order, which cannot be recovered. A lower test loss than the notebook's is also what one expects if part of our test images were in the teacher's training part. Consequence: teacher features on our split would leak; per the user's rule Stage 6 is stopped here until the user decides.

### Lung decision after the mismatch (2026-11-30): "Frozen only, own split"
User decision: run only FROZEN ImageNet features (ResNet-50, EfficientNet-B0, DenseNet-121) on OUR OWN 35/35/30 stratified split (same code/sizes as the notebooks, different image assignment); no teacher/distilled features (leakage). Split seeds 42 (notebook seed, primary), 70, 165 (the paper's seeds); tuning on the validation part (60 configs), test once; positive class = cancerous. Class imbalance (2:1) is handled by reporting balanced accuracy, F1, MCC, AUC; no class-weighted variants are added (same-budget rule). Chain: `run_lung_all.sh` (extract -> split 42 x 3 backbones -> splits 70/165). Parallel jobs 4 (kernel matrices of 6,111 training samples are large). Time estimate as written above (about 10 to 20 h in total; split 42 first, so the primary result is available early); will be re-estimated after the first measured model run.

### Lung chain launched + post-scripts prepared (2026-11-30, "Frozen only, own split")
- `run_lung_all.sh` launched under the managed background runner (features: ResNet-50 and EfficientNet-B0 done, DenseNet-121 extracting). The first nohup launch died silently after 3 DenseNet chunks; relaunched under the managed runner (resumable, chunk cache reused).
- Memory guard added to `src/run_lung.py`: for the large lung training set (~6111 samples, ~300 MB per kernel matrix) the heavy kernel models (RFRKM, RFRKM-scaled, SVM-RBF, SVM-linear) are capped at 2 parallel jobs to avoid the OOM that hit the BreakHis chain; the light models keep 4.
- Prepared (ready to run when LUNG_CHAIN_DONE appears): `src/summarize_lung.py`, `src/stats_lung.py` (bootstrap on seed-42 test images + Friedman/CD/Wilcoxon over 9 non-independent blocks), `src/make_tables_lung.py` (TL1-TL3), `src/figures_lung.py` (FL1-FL3), `run_lung_post.sh`, `paper/lung_extra.py` + `paper/patch_lung.py` (Lung section; patch verified to apply cleanly on a template copy, then reverted so it runs once post-chain), Lung checks added to `src/audit.py`, and `run_all.sh` updated.

### Lung status + duplicate finding (2026-11-30, afternoon)
**Progress (measured, not estimated):** the lung chain finished all 27 seed-42 model runs (3 backbones x 9 models, 10.09 h of tuning wall-clock, from `tune_seconds` in `results/Lung_frozen_*.csv`); seed 70 has started. Seeds 70 and 165 need about 10 h each, so about **19.6 h remain** (the earlier "6-12 h" estimate was too low). RAM is the limit (3.6 GB free of 15.7 GB, 2 heavy kernel workers use about 1.3 GB), so parallelism was NOT raised.
**Interim, seed 42 only (NOT final, not used in the paper; the final run overwrites all lung summaries):** every head is between 99.37% and 99.90% test accuracy; RFRKM-final 99.90/99.79/99.81% (DenseNet-121/EfficientNet-B0/ResNet-50) vs SVM-RBF 99.90/99.89/99.83%; one test image = 0.019 points, so differences between the top heads are 1-5 images.
**Duplicate check (new, `src/lung_dupcheck.py`, `results/lung_duplicates*.csv`; same md5 + 16x16 aHash/Hamming <= 8 rule as BreakHis):** 1,882 of 17,461 images sit in 879 groups of byte-identical files (none spans both classes). In our splits 426/408/411 of 5,239 test images (seeds 42/70/165; 8.1/7.8/7.8%) have a byte-identical copy in train+val and 743/707/730 (14.2/13.5/13.9%) a near duplicate; in all cases the nearest train/val image has the same label. There are no patient IDs, so the split cannot be made patient-wise. This is a leakage risk for the headline lung numbers and is reported in the paper.
**Post-hoc sensitivity analysis (new, `src/lung_clean_subset.py`):** re-scores the SAVED predictions on the test images without a (near) duplicate in train+val; nothing is re-tuned or re-selected, the full-test results stay primary and the paper labels this analysis post hoc. Interim seed 42: RFRKM-final on DenseNet-121 makes 5 errors, all on the clean part (none on the duplicate part), i.e. the duplicates barely move the accuracy because errors are so rare.
**Bugs found while rehearsing the post-processing on a scratch copy (all fixed before the final run):**
1. `paper/build_paper.py` only resolved placeholders that contain `|`; `@@lgfried@@`, `@@lgcd@@`, `@@lgnsig@@`, `@@lgsigbeat@@` (no arguments) would have stayed as raw `@@...@@` in the PDF. Regex now allows keys without arguments (the audit's "no unresolved placeholders" check would have caught it).
2. `src/stats_lung.py`: a block with a missing model gives NaN Wilcoxon p-values and `stats.holm` turns NaN into 0.0 ("significant"). Now restricted to complete blocks and asserts no NaN. (`stats.holm` itself is unchanged, the finished BI/BreakHis analyses never had NaN.)
3. Paper text and `make_tables_lung.py` TL2 takeaway said our frozen-feature heads were "well below" the notebooks' ~99% and that the classes are "nearly separable"; the data say 99.4-99.9%, i.e. the same range, so both statements were removed and replaced by numbers read from the CSVs. The hard-coded "no baseline significantly better" claim in the text and audit was replaced by CSV-driven counts plus an independent recomputation of Friedman/Wilcoxon/Holm in the audit.
4. FL1 now shows test error (100 - accuracy) with bars from 0 and FL2 a dot plot with an axis note (an accuracy axis from 60 would hide every difference, an axis from 99 would exaggerate them); `figures/captions.md` is now upserted instead of appended (safe to re-run).
**Rehearsal result:** with the lung section patched in (interim data), the paper compiles to 22 pages (20 before lung; target 17-18), so a trimming pass is still needed after the final numbers are in. The real template `paper/main_template.tex` is untouched; `paper/patch_lung.py` is applied once after the chain.
**Post-chain order:** `bash run_lung_post.sh` -> `python paper/patch_lung.py` -> `python paper/build_paper.py` -> `python src/audit.py` -> `python src/write_audit_md.py`.

### Paper page budget, references, template fixes (2026-11-30, afternoon)
- **Page target:** with the lung section the rehearsal build was 22 pages (target 17-18). Figures and tables that carry no main result were moved to a separate `paper/supplement.pdf` (6 pages): ROC/PR curves + score distribution, confusion matrices, radar chart, t-SNE + error analysis + sample images + class balance, the five full ten-metric tables, the pairwise-tests table, the selected-hyperparameter table, and the lung reported-vs-ours dot plot (FL2). `main.pdf` keeps all result tables, statistics, BreakHis, lung, ablation, cost, discussion, limitations, conclusion and the reproducibility appendix. Measured on the rehearsal copy: main = 18 pages with the last page 16% full (about 17.2 pages of content). The real tree currently builds main = 16 pages (pre-lung) + supplement 6 pages. `src/audit.py` now fails if main.pdf is not 17-18 pages. Nothing was deleted: the moved items are in `supplement.tex` and the main text points to them (`@@SREF|label@@` resolves to the supplement figure number).
- **References:** the two [VERIFY] items are resolved as far as the web allows. Tanveer et al. (twin SVM review) is Ann. Oper. Res. 339(3), 1223-1268, Aug. 2024, doi 10.1007/s10479-022-04575-w (IDEAS/RePEc and a library catalogue agree). Quadir/Tanveer/Mitra (the RFRKM paper): venue and year (IEEE Trans. Consum. Electron., 2026) are only what the public code's README states; no published record with that title could be found. The only related record found is arXiv:2503.05837 "Randomized based restricted kernel machine for hyperspectral image classification" by A. Quadir and M. Tanveer (v1, 6 Mar 2025, no journal reference, no comments), so the bibliography entry now says that the venue/year come from the README, that volume/pages could not be verified, and cites the arXiv preprint as a related record without claiming it is the same paper. Author list and title differ from the README, so this is flagged for the authors to check.
- **Template bugs fixed:** (1) two `texttt` commands in the error-analysis paragraph had been corrupted into a TAB character plus "exttt", so the PDF printed the literal text "exttt" (a leftover of an earlier patch script); repaired, and the audit now fails on any TAB character in main.tex/supplement.tex. (2) A heatmap caption still said "Dataset columns for BreakHis and Lung are not available" although BreakHis had been run; it and four more stale "lung not run" sentences (Discussion, Limitations, literature comparison, error analysis) are rewritten by `paper/patch_lung.py` when the lung section goes in.
- **Rehearsal audit on a scratch copy (interim seed-42 data):** 69 checks pass; the only failures are the three that need the finished lung run (3 seeds per backbone, 9 Friedman blocks, 90 clean-subset rows). The new independent lung checks (Friedman, Wilcoxon + Holm, md5 sample, exact/near duplicate counts, clean-subset re-scoring) all execute and agree with the CSVs.
- **Cost of my own checks:** the rehearsal runs competed with the chain for CPU (seed-70 RFRKM-scaled on ResNet-50 took 2,833 s against 2,124 s at seed 42), so further rehearsals are avoided while the chain runs.

### QA workflow findings + paper fixes (2026-11-30, evening)
**QA workflow (wf_feb161ea-e01):** 5 of 14 reviewer agents completed (rest failed with OAuth error); 2 adversarial skeptic agents also completed; 20+ actionable findings applied to `paper/main_template.tex` and supporting scripts. The failed agents were verification-only and do not invalidate reviewer findings.
**Fixes applied to `paper/main_template.tex`:**
- Title changed: "...Controlled Evaluation for Breast Histopathology Classification" → "...Controlled Evaluation for Medical Image Classification"
- Abstract: added DenseNet-121 comparison with SVM-RBF (statistically tied) for lung results
- Method §RFRKM-final: added 120-config note; changed "Both variants are shown in every table" to "in the main accuracy tables"
- Method §Linear dominance: added BI qualifier about RBF term ablation
- Method §Complexity: updated N≤249 bound to cover BI+BreakHis and added memory note for N=12,000
- Setup §Features: added lung resize note (direct resize 224×224, no centre crop)
- BreakHis image-level: clarified "7 baselines after Holm correction (all but SVM-RBF)"
- ResQ comparison: clarified only their patient-wise Table 4 is comparable
- Discussion §scaled variant: replaced unsupported "did not produce significant gain" with post-hoc bootstrap CIs (BI DenseNet-121 CI [0.77, 2.73]; BreakHis EfficientNet-B0 CI [1.95, 5.30])
- Discussion §BreakHis: removed dangling "We did not run the lung dataset" sentence; added "after Holm correction"
- Conclusion: fixed attribution of RFRKM-final results to RFRKM-scaled; updated significance wording
- Limitations (i): added BI patient-ID caveat; updated for three datasets; added 120-config note to (viii)
- Reproducibility: expanded seeds to include BreakHis and lung
- Intro section list: removed "error analysis" from range description
- Entry 29 (intro): "fine-tuned networks" → "trained networks" (ResQ + Distill-FusionNet are trained, not fine-tuned per se)
**Fixes applied to `paper/patch_lung.py`:**
- Abstract: added SVM-RBF comparison for DenseNet-121
- Datasets: removed duplicate sentence; added seed clarification
- Fingerprint test: fixed overclaiming; added matrix label note (TN/FP/FN/TP)
- Duplicates paragraph: "clean subset" → "hash-filtered subset"; "many of which" → "some of which"; added "not settled by the analysis below"
- FL2 reference: "FL1 and FL2 in main paper" → "FL1 in main, FL2 in supplement"
- Table I lung status: "run (frozen)" → "run" (column width)
- Conclusion paragraph: added `\textbf{Lung.}` lead-in; added "of them" after @@lgsigworse@@
- **Critical fix:** broken anchor "We did not run the lung dataset..." was not in main_template.tex (removed in earlier session); updated to anchor on "BreakHis cannot rank heads that differ by a point or less." and append new Lung paragraph
- Discussion subsection: "significantly worse than @@lgsigworse@@" → "...of them"
**Fixes applied to `paper/refs.tex`:** removed two never-cited entries (VGG, t-SNE); fixed quadir2026 to cite arXiv:2503.05837
**Fixes applied to `paper/extra_tables.py`:** fixed median formatting (`:0f` → `:g`), range separator (`..` → ` to `), negative numbers use `$-$`
**Lung chain status (2026-11-30 evening):** seed 42 fully done; seed 70 running (5/27 models done on resnet50); seed 165 not started. ~49/54 remaining models at ~20-30 min each (SVM-RBF/RFRKM/KNN are longest). Estimated 20+ h remaining.
**Post-chain order (unchanged):** `bash run_lung_post.sh` → `python paper/patch_lung.py` → `python paper/build_paper.py` → `python src/audit.py` → `python src/write_audit_md.py`.
**Still pending after chain:** F1 figure update (BI-only boxes → BI/BreakHis/lung), FB8 legend overlap fix, supplement BI definition, paper author names.

### Lung chain complete + post-chain run (2026-12-02)
**Chain:** All 3 seeds (42, 70, 165) × 3 backbones × 9 models = 81 runs. LUNG_CHAIN_DONE confirmed.
**post-chain:** run_lung_post.sh → patch_lung.py → build_paper.py → audit.py → write_audit_md.py all passed.
**Paper:** main.pdf = 18 pages ✅ (target 17-18), supplement = 6 pages. ALL AUDIT CHECKS PASSED (103 checks).
**Final lung results (mean over 3 seeds):**
- DenseNet-121: RFRKM-final 99.911% vs SVM-RBF 99.936% (statistically tied, avg rank 2.28/8, Friedman p=1.6e-7)
- EfficientNet-B0: RFRKM-final 99.879% vs SVM-RBF 99.924%
- ResNet-50: RFRKM-final 99.860% vs SVM-RBF 99.892%
- Significantly better than 4/7 baselines (SVM-linear, LogReg, RandomForest, Ridge) after Holm; tied with SVM-RBF and KNN.
- Hash-filtered subset (no near-duplicates): RFRKM-final avg rank 2.28/8, results stable.
