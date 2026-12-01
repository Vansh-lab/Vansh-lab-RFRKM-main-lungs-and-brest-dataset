# BI: frozen vs fine-tuned features (paper-style protocol: given split 249/36, seeds 0-4)

Frozen = Step 4 (ImageNet weights, no training). Fine-tuned = CNN fine-tuned on train data only (20% of it held out as validation, early stopping), penultimate-layer features, then the same 9 models, same tuning, same 60-config budget.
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