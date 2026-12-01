### T2_search_spaces: Hyperparameter search spaces (60 configs per model, same SEARCH_SEED; tuning on train/validation only)

| model | space | n_configs_evaluated |
|---|---|---|
| RFRKM | C: [1e-06, 1e-05, 0.0001, 0.001, 0.01, 0.1, 1.0, 10.0, 100.0, 1000.0, 10000.0]; c1: [1e-06, 1e-05, 0.0001, 0.001, 0.01, 0.1, 1.0, 10.0, 100.0]; sig: [0.0625, 0.125, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0, 128.0, 256.0, 512.0, 1024.0, 2048.0, 4096.0, 8192.0, 16384.0] | 60 |
| RFRKM-scaled | C: [1e-06, 1e-05, 0.0001, 0.001, 0.01, 0.1, 1.0, 10.0, 100.0, 1000.0, 10000.0]; c1: [1e-06, 1e-05, 0.0001, 0.001, 0.01, 0.1, 1.0, 10.0, 100.0]; sig: [0.0625, 0.125, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0, 128.0, 256.0, 512.0, 1024.0, 2048.0, 4096.0, 8192.0, 16384.0] | 60 |
| SVM-RBF | C: loguniform[1e-02, 1e+04]; gamma: loguniform[1e-06, 1e-01] | 60 |
| SVM-linear | C: loguniform[1e-06, 1e+02] | 60 |
| LogReg | C: loguniform[1e-06, 1e+02] | 60 |
| RandomForest | n_estimators: [100, 200, 300, 500]; max_depth: [None, 5, 10, 20, 40]; max_features: ['sqrt', 'log2', 0.1, 0.3]; min_samples_leaf: [1, 2, 4] | 60 |
| KNN | n_neighbors: [1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31]; weights: ['uniform', 'distance']; metric: ['euclidean', 'manhattan'] | 60 |
| Ridge | alpha: loguniform[1e-03, 1e+06] | 60 |
| RVFL | n_hidden: [64, 128, 256, 512, 1024, 2048]; activation: ['sigmoid', 'tanh', 'relu']; lam: [1e-06, 1e-05, 0.0001, 0.001, 0.01, 0.1, 1.0, 10.0, 100.0, 1000.0, 10000.0] | 60 |
| RFRKM-final | per run: RFRKM or RFRKM-scaled, chosen on validation accuracy (ties within 0.5 points: validation ROC-AUC) | 120 |
| Kernel ablation variants (RFRKM-rbfonly, -rbfonly-scaled, -linonly) | same grid as RFRKM | 60 |
| CNN fine-tuning (fine-tuned setting) | fixed, not searched: SGD lr 1e-3, momentum 0.9, StepLR(7,0.1), batch 16, max 30 epochs, early stopping patience 5 on a 20% validation split | 1 |

**Takeaway:** All models get the same budget of 60 configurations; RFRKM's C and c1 are redundant (only C*c1 matters), so its effective search is two-dimensional (C*c1, sig).

*Notes:* RFRKM sig grid was widened from 2^[-4..8] to 2^[-4..14] before the main runs (Step 3b); the validation-only selection rule is fixed (select_final_rfrkm).
