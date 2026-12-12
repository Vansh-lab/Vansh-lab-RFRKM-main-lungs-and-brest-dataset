# BREAST paper: pre-registered variants and protocol (written BEFORE any new run)

Scope: breast only (BreakHis patient-wise, Bioimaging2015). Lung is a separate paper and is not touched.
Old results (results/*, paper/) stay unchanged. New outputs go to new files (results/breast2_*, features/breast2/).

## Disclosure (to be stated in the paper)
Test results of the current RFRKM runs (frozen features, and fine-tuned ResNet-50 on split 0 only) were already seen
before these variants were designed. So every variant below is a post-hoc improvement attempt, not a blind pre-test hypothesis.
The only protection is: every setting is chosen on validation data only, all variants are reported (win or lose), and the
"best" wording follows results/SAMEPROTOCOL_RULES.md without change.

## Comparators (same data, same splits)
- BreakHis: kaggle_package/splits/breakhis_patient_splits.csv (patient-wise, seeds 0-4, 4 magnifications = 20 runs per model).
  - ResQ classical ResNet-50 (`ClassicalResNet50`) and hybrid ResQ-50 (1-qubit VQC, H -> RY(theta) -> measure, 100 shots, parameter-shift shift = pi/2).
- Bioimaging2015: ResQ paper protocol = 5-fold cross-validation. Assumption (paper gives no fold list): all 285 images (249 train + 36 test folders pooled),
  StratifiedKFold(5, shuffle, seed 0). Inside each training part, 20% stratified holdout = validation (early stopping / tuning). Same folds for every model.
- Training settings of ResQ models (from ResQ training.py): SGD lr 1e-3, momentum 0.9, StepLR(7, 0.1), batch 64, cross-entropy on log_softmax.
  Deviation 1: 500 epochs replaced by early stopping on validation loss (patience 20, min_delta 1e-4, max 100 epochs).
  Reason: after StepLR decays 10x every 7 epochs the lr is below 1e-8 after about 56 epochs, so later epochs change nothing. Both ResQ models get the identical budget.
  Deviation 2: mixed precision (fp16 autocast) for the classical ResNet part only (speed). The quantum layer runs in fp32.
  Deviation 3: fast quantum simulator (see below), only used if tests/test_fast_quantum.py passes.

## Fast quantum simulator (condition for use)
Circuit is 1 qubit: |0> -H-> RY(theta) -> measure. Exact: P(1) = (1 + sin theta)/2. Qiskit-Aer sampling with 100 shots = Binomial(100, P(1)).
The fast version draws Binomial(100, P(1)) in torch, vectorized over the batch (no Aer calls). It is used ONLY if the test shows:
(1) the analytic P(1) matches Aer's counts distribution (chi-square p > 0.01 over a theta grid), and
(2) the parameter-shift gradient mean equals cos(theta)/2. Random draws are not bit-identical to Aer (different RNG); equality is in distribution. This is stated in the paper.

## RFRKM variants (all give the SAME features to RFRKM and the 7 baseline classifiers; 9 models tuned with the same 60-config budget, on validation only)
- V0  : frozen ResNet-50 / EfficientNet-B0 / DenseNet-121 (existing runs, reference).
- Va  : fine-tune ResNet-50 and DenseNet-121 on EVERY split (seed 0-4 x 4 mags), existing recipe (RandomResizedCrop(224) + horizontal flip, SGD 1e-3, StepLR(7, 0.1), early stopping on val loss, patience 5, max 30 epochs); penultimate features.
- Va+c: same as Va but with stronger training augmentation (H+V flip, random 90-degree rotation, RandomResizedCrop(224, scale 0.5-1), ColorJitter(0.2,0.2,0.2,0.02)).
- Vb  : concatenation of frozen ResNet-50 + EfficientNet-B0 + DenseNet-121 features (2048+1280+1024 = 4352 dims), each block standardized with train statistics.
- Vab : concatenation of fine-tuned ResNet-50 + fine-tuned DenseNet-121 (augmentation setting of Va or Va+c, whichever has the higher mean validation accuracy of RFRKM-final, chosen on validation) + frozen EfficientNet-B0.
Fusion of 3 fine-tuned CNNs is not done (EfficientNet-B0 is not fine-tuned, to limit GPU time).

## Selection rule for the "RFRKM headline variant" (validation only)
Per dataset, the headline variant = the variant with the highest mean VALIDATION accuracy of RFRKM-final over all runs of that dataset
(BreakHis: 20 runs; BI: 5 folds). Test accuracy is never used to choose. All variants are still reported in a table.
Within a variant, RFRKM-final = existing rule (scaled vs plain chosen on validation).

## Statistics (as in SAMEPROTOCOL_RULES.md, unchanged)
Paired bootstrap 95% CI (10,000 resamples, test-image-wise, pooled over runs), exact McNemar on pooled predictions, Holm correction across comparators.
Comparators for the headline test: ResQ classical ResNet-50, hybrid ResQ-50 (and, for context, the 7 baseline classifiers on the same features).
"best" / "highest" is allowed only if SAMEPROTOCOL_RULES.md Rule 1 passes. Otherwise the wording follows the results.

## Known issue carried over
Figure R19 panel (d) used a wrong RFRKM formula and stays removed in paper_breast unless recomputed correctly.

## Amendment A1 (before any new run): compute scope of the 7 baseline classifiers
Measured on the existing BreakHis runs: RandomForest (60 configs) costs about 80% of the CPU time of one run (807 s of 1054 s; the other 8 models together 247 s).
The CPU-only machine cannot afford it for every variant. Therefore:
- RFRKM, RFRKM-scaled (-> RFRKM-final) and the 6 baselines KNN, LogReg, Ridge, RVFL, SVM-RBF, SVM-linear run on EVERY variant, same features, same 60-config budget, same validation-only selection.
- RandomForest runs on V0 (existing runs) and on the headline variant of each dataset (chosen by the validation rule above, which does not involve RandomForest).
  For all other variants RandomForest is reported as "not run (cost)". This is a cost limit, stated openly in the paper, not a result-based omission.
