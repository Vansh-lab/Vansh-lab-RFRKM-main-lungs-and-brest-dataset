### T10_overall_rank: Overall average rank by accuracy (mean over the groups of the block-averaged ranks among 7 baselines + RFRKM-final)

| protocol | model | mean_of_group_avg_ranks | best_group | worst_group | n_groups |
|---|---|---|---|---|---|
| robust 5x2 CV | SVM-RBF | 3.08 | 2.45 | 3.50 | 5 |
| robust 5x2 CV | RFRKM-final | 3.47 | 1.95 | 4.75 | 5 |
| robust 5x2 CV | LogReg | 4.20 | 3.55 | 5.00 | 5 |
| robust 5x2 CV | Ridge | 4.49 | 3.70 | 5.00 | 5 |
| robust 5x2 CV | RVFL | 4.57 | 3.35 | 5.25 | 5 |
| robust 5x2 CV | SVM-linear | 4.63 | 3.25 | 5.75 | 5 |
| robust 5x2 CV | KNN | 5.78 | 4.60 | 7.25 | 5 |
| robust 5x2 CV | RandomForest | 5.78 | 4.75 | 6.45 | 5 |
| paper-style (5 seeds, 36 test images) | SVM-RBF | 3.08 | 2.10 | 4.50 | 5 |
| paper-style (5 seeds, 36 test images) | RVFL | 3.98 | 3.30 | 5.50 | 5 |
| paper-style (5 seeds, 36 test images) | Ridge | 4.00 | 1.70 | 6.30 | 5 |
| paper-style (5 seeds, 36 test images) | LogReg | 4.20 | 2.50 | 7.10 | 5 |
| paper-style (5 seeds, 36 test images) | SVM-linear | 4.38 | 2.60 | 5.80 | 5 |
| paper-style (5 seeds, 36 test images) | RFRKM-final | 5.12 | 4.20 | 7.00 | 5 |
| paper-style (5 seeds, 36 test images) | RandomForest | 5.14 | 2.30 | 6.70 | 5 |
| paper-style (5 seeds, 36 test images) | KNN | 6.10 | 3.20 | 8.00 | 5 |

**Takeaway:** Robust protocol: RFRKM-final is position 2 of 8 (mean rank 3.47); paper-style: position 6 of 8 (mean rank 5.12). Top mean-rank model: robust SVM-RBF, paper-style SVM-RBF; see T9 for which differences are significant.

*Notes:* Groups: robust = 5 (3 frozen backbones, 2 fine-tuned), paper-style = 5. Frozen and fine-tuned groups are pooled only for this summary; protocols are never mixed.
