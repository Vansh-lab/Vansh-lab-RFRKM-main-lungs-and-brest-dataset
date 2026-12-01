### TL3_Lung_stats: Lung statistics (frozen features; blocks = 3 seeds x 3 backbones = 9, not independent)

| quantity | value |
|---|---|
| Friedman p (8 models, 9 blocks) | 0.0000 |
| Nemenyi CD (alpha 0.05) | 3.50 |
| RFRKM-final average rank (of 8) | 2.28 |
| RFRKM-final within CD of best | yes |
| baselines RFRKM-final significantly beats (Holm) | SVM-linear, LogReg, RandomForest, Ridge, RVFL |
| baselines significantly better than RFRKM-final | none |

**Takeaway:** Rank test over 9 non-independent blocks; see results/stats_lung_bootstrap_seed42.csv for per-image bootstrap CIs on the primary split.

*Notes:* p-values are indicative (blocks share images and training data).
