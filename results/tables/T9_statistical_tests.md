### T9_statistical_tests: Friedman test, Nemenyi critical difference and Holm-corrected Wilcoxon (RFRKM-final vs each baseline)

| setting | protocol | backbone | blocks | Friedman p | best avg-rank model | RFRKM-final avg rank | Nemenyi CD (0.05) | RFRKM-final within CD of best | baselines beaten (Holm p<0.05) | baselines better (Holm p<0.05) |
|---|---|---|---|---|---|---|---|---|---|---|
| frozen | robust | ResNet-50 | 10 | 0.0403 | SVM-RBF (3.30) | 3.85 | 3.32 | yes | none | none |
| frozen | robust | EfficientNet-B0 | 10 | 0.0019 | RVFL (3.35) | 3.65 | 3.32 | yes | KNN | none |
| frozen | robust | DenseNet-121 | 10 | 0.0000 | RFRKM-final (1.95) | 1.95 | 3.32 | yes | LogReg, RandomForest, KNN, Ridge, RVFL | none |
| frozen | paper | ResNet-50 | 5 | 0.0008 | SVM-RBF (2.10) | 4.60 | 4.70 | yes | none | none |
| frozen | paper | EfficientNet-B0 | 5 | 0.0699 | RandomForest (2.30) | 7.00 | 4.70 | no | none | none |
| frozen | paper | DenseNet-121 | 5 | 0.0003 | Ridge (1.70) | 5.10 | 4.70 | yes | none | none |
| fine-tuned | robust | ResNet-50 | 10 | 0.1964 | SVM-RBF (3.00) | 4.75 | 3.32 | yes | none | none |
| fine-tuned | robust | DenseNet-121 | 10 | 0.0521 | SVM-RBF (3.15) | 3.15 | 3.32 | yes | none | none |
| fine-tuned | paper | ResNet-50 | 5 | 0.0160 | SVM-RBF (2.40) | 4.70 | 4.70 | yes | none | none |
| fine-tuned | paper | DenseNet-121 | 5 | 0.0007 | SVM-RBF (2.20) | 4.20 | 4.70 | yes | none | none |

**Takeaway:** RFRKM-final is within the Nemenyi critical difference of the best-ranked model in 9 of 10 groups; it is significantly better than specific baselines after Holm correction in the groups where the last column is not 'none', and significantly worse than none.

*Notes:* Paper-style blocks are 5 seeds on one fixed 36-image test set (not independent data samples), so those rows are descriptive; robust blocks are 10 overlapping 5x2-CV folds (indicative). Bootstrap CIs of paired differences: results/stats_paired_bootstrap.csv.
