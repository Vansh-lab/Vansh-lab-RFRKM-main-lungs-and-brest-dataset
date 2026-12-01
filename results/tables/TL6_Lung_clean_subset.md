### TL6_Lung_clean_subset: Lung, POST-HOC sensitivity: accuracy on the full test part vs on the clean subset (test images with no exact/near duplicate in train+validation)

| backbone | model | accuracy full test (%) | accuracy clean subset (%) | mean errors in duplicate part | mean n_clean | n_seeds |
|---|---|---|---|---|---|---|
| ResNet-50 | RFRKM-final | 99.86 ± 0.06 | 99.88 ± 0.06 | 2.0 | 4512 | 3 |
| ResNet-50 | SVM-RBF | 99.89 ± 0.06 | 99.89 ± 0.04 | 0.7 | 4512 | 3 |
| ResNet-50 | SVM-linear | 99.76 ± 0.08 | 99.78 ± 0.06 | 2.7 | 4512 | 3 |
| ResNet-50 | LogReg | 99.76 ± 0.01 | 99.79 ± 0.03 | 3.0 | 4512 | 3 |
| ResNet-50 | RandomForest | 99.57 ± 0.19 | 99.63 ± 0.12 | 5.7 | 4512 | 3 |
| ResNet-50 | KNN | 99.83 ± 0.08 | 99.87 ± 0.02 | 3.0 | 4512 | 3 |
| ResNet-50 | Ridge | 99.82 ± 0.06 | 99.85 ± 0.03 | 3.0 | 4512 | 3 |
| ResNet-50 | RVFL | 99.82 ± 0.03 | 99.84 ± 0.02 | 2.3 | 4512 | 3 |
| EfficientNet-B0 | RFRKM-final | 99.88 ± 0.08 | 99.90 ± 0.06 | 1.7 | 4512 | 3 |
| EfficientNet-B0 | SVM-RBF | 99.92 ± 0.04 | 99.91 ± 0.04 | 0.0 | 4512 | 3 |
| EfficientNet-B0 | SVM-linear | 99.84 ± 0.04 | 99.85 ± 0.07 | 1.7 | 4512 | 3 |
| EfficientNet-B0 | LogReg | 99.83 ± 0.07 | 99.85 ± 0.08 | 2.0 | 4512 | 3 |
| EfficientNet-B0 | RandomForest | 99.67 ± 0.14 | 99.72 ± 0.11 | 4.7 | 4512 | 3 |
| EfficientNet-B0 | KNN | 99.83 ± 0.04 | 99.90 ± 0.01 | 4.0 | 4512 | 3 |
| EfficientNet-B0 | Ridge | 99.79 ± 0.07 | 99.81 ± 0.07 | 2.3 | 4512 | 3 |
| EfficientNet-B0 | RVFL | 99.78 ± 0.13 | 99.80 ± 0.12 | 2.3 | 4512 | 3 |
| DenseNet-121 | RFRKM-final | 99.91 ± 0.03 | 99.91 ± 0.02 | 0.7 | 4512 | 3 |
| DenseNet-121 | SVM-RBF | 99.94 ± 0.03 | 99.93 ± 0.03 | 0.0 | 4512 | 3 |
| DenseNet-121 | SVM-linear | 99.80 ± 0.08 | 99.82 ± 0.07 | 2.0 | 4512 | 3 |
| DenseNet-121 | LogReg | 99.82 ± 0.06 | 99.84 ± 0.07 | 2.3 | 4512 | 3 |
| DenseNet-121 | RandomForest | 99.71 ± 0.18 | 99.82 ± 0.10 | 6.7 | 4512 | 3 |
| DenseNet-121 | KNN | 99.85 ± 0.06 | 99.89 ± 0.02 | 2.7 | 4512 | 3 |
| DenseNet-121 | Ridge | 99.72 ± 0.12 | 99.74 ± 0.13 | 3.0 | 4512 | 3 |
| DenseNet-121 | RVFL | 99.85 ± 0.02 | 99.87 ± 0.02 | 2.0 | 4512 | 3 |

**Takeaway:** Re-scoring of the saved predictions on the clean subset; no re-tuning, the full-test results remain the primary ones.

*Notes:* Mean ± std over seeds 42/70/165; clean subset = Hamming > 8 to every train/validation image.
