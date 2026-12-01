### T10b_BreakHis_overall_rank: BreakHis: mean accuracy rank over the four magnifications (7 baselines + RFRKM-final)

| protocol | setting | backbone | model | mean rank over magnifications (8 models) |
|---|---|---|---|---|
| image-level random 3:1:1 (patients overlap) | frozen | ResNet-50 | RFRKM-final | 1.25 |
| image-level random 3:1:1 (patients overlap) | frozen | ResNet-50 | SVM-RBF | 1.75 |
| image-level random 3:1:1 (patients overlap) | frozen | ResNet-50 | RVFL | 3.75 |
| image-level random 3:1:1 (patients overlap) | frozen | ResNet-50 | LogReg | 4.25 |
| image-level random 3:1:1 (patients overlap) | frozen | ResNet-50 | Ridge | 4.25 |
| image-level random 3:1:1 (patients overlap) | frozen | ResNet-50 | SVM-linear | 5.75 |
| image-level random 3:1:1 (patients overlap) | frozen | ResNet-50 | KNN | 7.00 |
| image-level random 3:1:1 (patients overlap) | frozen | ResNet-50 | RandomForest | 8.00 |
| patient-wise 3:1:1 (zero patient overlap) | frozen | DenseNet-121 | Ridge | 1.50 |
| patient-wise 3:1:1 (zero patient overlap) | frozen | DenseNet-121 | RFRKM-final | 2.75 |
| patient-wise 3:1:1 (zero patient overlap) | frozen | DenseNet-121 | SVM-RBF | 3.50 |
| patient-wise 3:1:1 (zero patient overlap) | frozen | DenseNet-121 | RVFL | 3.50 |
| patient-wise 3:1:1 (zero patient overlap) | frozen | DenseNet-121 | LogReg | 4.75 |
| patient-wise 3:1:1 (zero patient overlap) | frozen | DenseNet-121 | SVM-linear | 5.75 |
| patient-wise 3:1:1 (zero patient overlap) | frozen | DenseNet-121 | RandomForest | 6.25 |
| patient-wise 3:1:1 (zero patient overlap) | frozen | DenseNet-121 | KNN | 8.00 |
| patient-wise 3:1:1 (zero patient overlap) | frozen | EfficientNet-B0 | SVM-RBF | 2.50 |
| patient-wise 3:1:1 (zero patient overlap) | frozen | EfficientNet-B0 | RVFL | 2.75 |
| patient-wise 3:1:1 (zero patient overlap) | frozen | EfficientNet-B0 | Ridge | 3.25 |
| patient-wise 3:1:1 (zero patient overlap) | frozen | EfficientNet-B0 | LogReg | 3.75 |
| patient-wise 3:1:1 (zero patient overlap) | frozen | EfficientNet-B0 | SVM-linear | 3.75 |
| patient-wise 3:1:1 (zero patient overlap) | frozen | EfficientNet-B0 | RFRKM-final | 5.50 |
| patient-wise 3:1:1 (zero patient overlap) | frozen | EfficientNet-B0 | KNN | 7.25 |
| patient-wise 3:1:1 (zero patient overlap) | frozen | EfficientNet-B0 | RandomForest | 7.25 |
| patient-wise 3:1:1 (zero patient overlap) | fine-tuned | ResNet-50 | LogReg | 1.50 |
| patient-wise 3:1:1 (zero patient overlap) | fine-tuned | ResNet-50 | Ridge | 2.25 |
| patient-wise 3:1:1 (zero patient overlap) | fine-tuned | ResNet-50 | RFRKM-final | 4.00 |
| patient-wise 3:1:1 (zero patient overlap) | fine-tuned | ResNet-50 | SVM-RBF | 4.25 |
| patient-wise 3:1:1 (zero patient overlap) | fine-tuned | ResNet-50 | RandomForest | 4.75 |
| patient-wise 3:1:1 (zero patient overlap) | fine-tuned | ResNet-50 | SVM-linear | 4.75 |
| patient-wise 3:1:1 (zero patient overlap) | fine-tuned | ResNet-50 | RVFL | 5.25 |
| patient-wise 3:1:1 (zero patient overlap) | fine-tuned | ResNet-50 | KNN | 8.00 |
| patient-wise 3:1:1 (zero patient overlap) | frozen | ResNet-50 | RVFL | 1.75 |
| patient-wise 3:1:1 (zero patient overlap) | frozen | ResNet-50 | Ridge | 2.00 |
| patient-wise 3:1:1 (zero patient overlap) | frozen | ResNet-50 | SVM-RBF | 3.75 |
| patient-wise 3:1:1 (zero patient overlap) | frozen | ResNet-50 | RFRKM-final | 4.50 |
| patient-wise 3:1:1 (zero patient overlap) | frozen | ResNet-50 | SVM-linear | 4.50 |
| patient-wise 3:1:1 (zero patient overlap) | frozen | ResNet-50 | LogReg | 5.50 |
| patient-wise 3:1:1 (zero patient overlap) | frozen | ResNet-50 | RandomForest | 6.00 |
| patient-wise 3:1:1 (zero patient overlap) | frozen | ResNet-50 | KNN | 8.00 |

**Takeaway:** RFRKM-final position among 8 (by mean rank over magnifications): image-level/ResNet-50: 1; patient-wise/DenseNet-121: 2; patient-wise/EfficientNet-B0: 6; patient-wise/ResNet-50: 3.

*Notes:* Ranks are per magnification by mean accuracy over splits, then averaged over magnifications.
