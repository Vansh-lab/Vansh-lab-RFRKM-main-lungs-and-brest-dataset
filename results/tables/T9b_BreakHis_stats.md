### T9b_BreakHis_stats: BreakHis: Friedman, Nemenyi CD and Holm-corrected Wilcoxon (RFRKM-final vs baselines)

| protocol | backbone | blocks | Friedman p | best avg-rank model | RFRKM-final avg rank | CD (0.05) | RFRKM-final within CD of best | baselines beaten (Holm) | baselines better (Holm) |
|---|---|---|---|---|---|---|---|---|---|
| image-level random 3:1:1 (patients overlap) | ResNet-50 | 12 | 0.0000 | RFRKM-final (1.67) | 1.67 | 3.03 | yes | SVM-linear, LogReg, RandomForest, KNN, Ridge, RVFL | none |
| patient-wise 3:1:1 (zero patient overlap) | DenseNet-121 | 20 | 0.0000 | Ridge (2.65) | 3.08 | 2.35 | yes | LogReg, RandomForest, KNN | none |
| patient-wise 3:1:1 (zero patient overlap) | EfficientNet-B0 | 20 | 0.0000 | SVM-RBF (3.17) | 4.70 | 2.35 | yes | none | none |
| patient-wise 3:1:1 (zero patient overlap) | ResNet-50 | 20 | 0.0000 | RVFL (2.75) | 4.42 | 2.35 | yes | KNN | none |

**Takeaway:** See the last two columns for where RFRKM-final is significantly better or worse after Holm correction.

*Notes:* Blocks = magnification x split; magnifications share the same patients, so blocks are not independent: descriptive/indicative. Fine-tuned runs have too few blocks for tests.
