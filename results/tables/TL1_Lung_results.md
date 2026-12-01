### TL1_Lung_results: Lung (frozen ImageNet features, our own 35/35/30 split; mean ± std over seeds 42/70/165)

| backbone | model | accuracy (%) | balanced_acc | F1 | ROC_AUC | MCC | n_seeds |
|---|---|---|---|---|---|---|---|
| ResNet-50 | RFRKM | 99.85 ± 0.09 | 99.84 | 99.89 | 1.0000 | 0.997 | 3 |
| ResNet-50 | RFRKM-scaled | 99.86 ± 0.06 | 99.84 | 99.89 | 1.0000 | 0.997 | 3 |
| ResNet-50 | RFRKM-final | 99.86 ± 0.06 | 99.84 | 99.89 | 1.0000 | 0.997 | 3 |
| ResNet-50 | SVM-RBF | 99.89 ± 0.06  (best) | 99.87 | 99.92 | 1.0000 | 0.998 | 3 |
| ResNet-50 | SVM-linear | 99.76 ± 0.08 | 99.75 | 99.82 | 0.9999 | 0.995 | 3 |
| ResNet-50 | LogReg | 99.76 ± 0.01 | 99.73 | 99.82 | 0.9999 | 0.995 | 3 |
| ResNet-50 | RandomForest | 99.57 ± 0.19 | 99.53 | 99.68 | 0.9999 | 0.990 | 3 |
| ResNet-50 | KNN | 99.83 ± 0.08 | 99.80 | 99.87 | 0.9984 | 0.996 | 3 |
| ResNet-50 | Ridge | 99.82 ± 0.06 | 99.81 | 99.86 | 0.9997 | 0.996 | 3 |
| ResNet-50 | RVFL | 99.82 ± 0.03 | 99.82 | 99.87 | 0.9997 | 0.996 | 3 |
| EfficientNet-B0 | RFRKM | 99.89 ± 0.08 | 99.87 | 99.91 | 0.9999 | 0.997 | 3 |
| EfficientNet-B0 | RFRKM-scaled | 99.90 ± 0.05 | 99.90 | 99.92 | 1.0000 | 0.998 | 3 |
| EfficientNet-B0 | RFRKM-final | 99.88 ± 0.08 | 99.87 | 99.91 | 1.0000 | 0.997 | 3 |
| EfficientNet-B0 | SVM-RBF | 99.92 ± 0.04  (best) | 99.91 | 99.94 | 1.0000 | 0.998 | 3 |
| EfficientNet-B0 | SVM-linear | 99.84 ± 0.04 | 99.85 | 99.88 | 0.9997 | 0.996 | 3 |
| EfficientNet-B0 | LogReg | 99.83 ± 0.07 | 99.84 | 99.88 | 0.9997 | 0.996 | 3 |
| EfficientNet-B0 | RandomForest | 99.67 ± 0.14 | 99.64 | 99.75 | 0.9999 | 0.993 | 3 |
| EfficientNet-B0 | KNN | 99.83 ± 0.04 | 99.78 | 99.88 | 0.9978 | 0.996 | 3 |
| EfficientNet-B0 | Ridge | 99.79 ± 0.07 | 99.81 | 99.84 | 0.9998 | 0.995 | 3 |
| EfficientNet-B0 | RVFL | 99.78 ± 0.13 | 99.79 | 99.84 | 0.9995 | 0.995 | 3 |
| DenseNet-121 | RFRKM | 99.91 ± 0.03 | 99.91 | 99.93 | 1.0000 | 0.998 | 3 |
| DenseNet-121 | RFRKM-scaled | 99.90 ± 0.02 | 99.90 | 99.93 | 1.0000 | 0.998 | 3 |
| DenseNet-121 | RFRKM-final | 99.91 ± 0.03 | 99.91 | 99.93 | 1.0000 | 0.998 | 3 |
| DenseNet-121 | SVM-RBF | 99.94 ± 0.03  (best) | 99.91 | 99.95 | 1.0000 | 0.999 | 3 |
| DenseNet-121 | SVM-linear | 99.80 ± 0.08 | 99.80 | 99.85 | 0.9999 | 0.996 | 3 |
| DenseNet-121 | LogReg | 99.82 ± 0.06 | 99.82 | 99.86 | 0.9999 | 0.996 | 3 |
| DenseNet-121 | RandomForest | 99.71 ± 0.18 | 99.69 | 99.78 | 0.9999 | 0.994 | 3 |
| DenseNet-121 | KNN | 99.85 ± 0.06 | 99.84 | 99.89 | 0.9984 | 0.997 | 3 |
| DenseNet-121 | Ridge | 99.72 ± 0.12 | 99.74 | 99.79 | 0.9999 | 0.994 | 3 |
| DenseNet-121 | RVFL | 99.85 ± 0.02 | 99.87 | 99.88 | 0.9999 | 0.997 | 3 |

**Takeaway:** ResNet-50: best SVM-RBF 99.89%, RFRKM-final 99.86%; EfficientNet-B0: best SVM-RBF 99.92%, RFRKM-final 99.88%; DenseNet-121: best SVM-RBF 99.94%, RFRKM-final 99.91%

*Notes:* Positive class = cancerous. NOT the Distill-FusionNet teacher/distilled numbers (different split; see TL2). Our split sizes match the notebooks (6111/6111/5239) but not the image assignment.
