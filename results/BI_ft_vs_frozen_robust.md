# BI: frozen vs fine-tuned features (robust protocol: 5x2 repeated stratified CV, 10 outer folds (pooled 285 images), fine-tuning redone inside every fold)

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