### T3_BI_results: BI results, frozen and fine-tuned, robust 5x2 CV and paper-style (mean ± std)

| setting | protocol | backbone | model | accuracy | F1 | ROC-AUC | MCC | rank (acc) |
|---|---|---|---|---|---|---|---|---|
| frozen | robust 5x2 CV | ResNet-50 | RFRKM | 76.42 ± 3.64 | 76.19 ± 3.85 | 0.853 ± 0.043 | 0.531 ± 0.073 | 5 |
| frozen | robust 5x2 CV | ResNet-50 | RFRKM-scaled | 76.98 ± 3.58 | 76.65 ± 4.05 | 0.852 ± 0.036 | 0.543 ± 0.072 | 3 |
| frozen | robust 5x2 CV | ResNet-50 | RFRKM-final | 76.77 ± 3.32 | 76.30 ± 3.73 | 0.854 ± 0.039 | 0.539 ± 0.067 | 4* |
| frozen | robust 5x2 CV | ResNet-50 | SVM-RBF | 77.97 ± 2.58 | 77.86 ± 3.11 | 0.862 ± 0.025 | 0.563 ± 0.051 | 1 |
| frozen | robust 5x2 CV | ResNet-50 | SVM-linear | 76.35 ± 3.89 | 76.33 ± 4.22 | 0.845 ± 0.035 | 0.529 ± 0.078 | 6 |
| frozen | robust 5x2 CV | ResNet-50 | LogReg | 77.62 ± 2.83 | 77.46 ± 3.23 | 0.861 ± 0.028 | 0.555 ± 0.056 | 2 |
| frozen | robust 5x2 CV | ResNet-50 | RandomForest | 74.46 ± 3.35 | 73.50 ± 2.66 | 0.838 ± 0.031 | 0.496 ± 0.073 | 8 |
| frozen | robust 5x2 CV | ResNet-50 | KNN | 73.41 ± 4.06 | 74.50 ± 4.02 | 0.822 ± 0.038 | 0.471 ± 0.082 | 9 |
| frozen | robust 5x2 CV | ResNet-50 | Ridge | 76.91 ± 3.51 | 76.83 ± 3.79 | 0.856 ± 0.039 | 0.540 ± 0.070 | 4 |
| frozen | robust 5x2 CV | ResNet-50 | RVFL | 76.07 ± 3.48 | 75.88 ± 3.77 | 0.850 ± 0.043 | 0.524 ± 0.070 | 7 |
| frozen | robust 5x2 CV | EfficientNet-B0 | RFRKM | 76.07 ± 1.80 | 75.88 ± 2.07 | 0.839 ± 0.019 | 0.522 ± 0.036 | 6 |
| frozen | robust 5x2 CV | EfficientNet-B0 | RFRKM-scaled | 76.77 ± 2.25 | 76.36 ± 2.40 | 0.845 ± 0.024 | 0.537 ± 0.045 | 3 |
| frozen | robust 5x2 CV | EfficientNet-B0 | RFRKM-final | 76.77 ± 2.25 | 76.41 ± 2.31 | 0.845 ± 0.023 | 0.537 ± 0.045 | 3* |
| frozen | robust 5x2 CV | EfficientNet-B0 | SVM-RBF | 76.91 ± 2.85 | 76.63 ± 2.79 | 0.851 ± 0.027 | 0.540 ± 0.058 | 1 |
| frozen | robust 5x2 CV | EfficientNet-B0 | SVM-linear | 75.09 ± 2.34 | 74.76 ± 2.46 | 0.833 ± 0.021 | 0.503 ± 0.047 | 8 |
| frozen | robust 5x2 CV | EfficientNet-B0 | LogReg | 76.56 ± 2.49 | 76.30 ± 2.61 | 0.844 ± 0.020 | 0.532 ± 0.050 | 4 |
| frozen | robust 5x2 CV | EfficientNet-B0 | RandomForest | 75.24 ± 3.96 | 73.83 ± 4.65 | 0.819 ± 0.041 | 0.509 ± 0.078 | 7 |
| frozen | robust 5x2 CV | EfficientNet-B0 | KNN | 71.09 ± 3.89 | 71.05 ± 4.12 | 0.744 ± 0.059 | 0.424 ± 0.077 | 9 |
| frozen | robust 5x2 CV | EfficientNet-B0 | Ridge | 76.49 ± 1.87 | 76.10 ± 1.76 | 0.845 ± 0.021 | 0.531 ± 0.038 | 5 |
| frozen | robust 5x2 CV | EfficientNet-B0 | RVFL | 76.77 ± 2.30 | 76.49 ± 2.17 | 0.841 ± 0.021 | 0.536 ± 0.046 | 2 |
| frozen | robust 5x2 CV | DenseNet-121 | RFRKM | 80.57 ± 2.16 | 80.16 ± 2.49 | 0.881 ± 0.025 | 0.613 ± 0.044 | 3 |
| frozen | robust 5x2 CV | DenseNet-121 | RFRKM-scaled | 82.25 ± 2.48 | 81.87 ± 2.44 | 0.901 ± 0.033 | 0.647 ± 0.051 | 1 |
| frozen | robust 5x2 CV | DenseNet-121 | RFRKM-final | 82.25 ± 2.48 | 81.87 ± 2.44 | 0.901 ± 0.033 | 0.647 ± 0.051 | 1* |
| frozen | robust 5x2 CV | DenseNet-121 | SVM-RBF | 81.97 ± 2.26 | 81.54 ± 2.72 | 0.897 ± 0.035 | 0.642 ± 0.045 | 2 |
| frozen | robust 5x2 CV | DenseNet-121 | SVM-linear | 80.28 ± 1.78 | 79.83 ± 1.98 | 0.878 ± 0.025 | 0.609 ± 0.036 | 4 |
| frozen | robust 5x2 CV | DenseNet-121 | LogReg | 80.21 ± 2.72 | 79.97 ± 2.90 | 0.882 ± 0.032 | 0.606 ± 0.055 | 6 |
| frozen | robust 5x2 CV | DenseNet-121 | RandomForest | 77.62 ± 4.00 | 76.81 ± 4.01 | 0.856 ± 0.042 | 0.556 ± 0.083 | 8 |
| frozen | robust 5x2 CV | DenseNet-121 | KNN | 75.72 ± 3.76 | 75.23 ± 4.22 | 0.808 ± 0.048 | 0.518 ± 0.076 | 9 |
| frozen | robust 5x2 CV | DenseNet-121 | Ridge | 79.44 ± 2.71 | 78.98 ± 3.01 | 0.872 ± 0.032 | 0.591 ± 0.056 | 7 |
| frozen | robust 5x2 CV | DenseNet-121 | RVFL | 80.22 ± 2.40 | 79.94 ± 2.70 | 0.881 ± 0.029 | 0.606 ± 0.049 | 5 |
| frozen | paper-style (given split, 5 seeds) | ResNet-50 | RFRKM | 76.67 ± 3.73 | 78.38 ± 3.26 | 0.871 ± 0.006 | 0.540 ± 0.073 | 3 |
| frozen | paper-style (given split, 5 seeds) | ResNet-50 | RFRKM-scaled | 74.44 ± 3.04 | 77.00 ± 2.74 | 0.883 ± 0.006 | 0.501 ± 0.062 | 6 |
| frozen | paper-style (given split, 5 seeds) | ResNet-50 | RFRKM-final | 74.44 ± 3.04 | 77.00 ± 2.74 | 0.883 ± 0.006 | 0.501 ± 0.062 | 5* |
| frozen | paper-style (given split, 5 seeds) | ResNet-50 | SVM-RBF | 77.78 ± 0.00 | 80.00 ± 0.00 | 0.872 ± 0.003 | 0.570 ± 0.000 | 1 |
| frozen | paper-style (given split, 5 seeds) | ResNet-50 | SVM-linear | 72.78 ± 3.04 | 75.42 ± 2.12 | 0.855 ± 0.004 | 0.466 ± 0.056 | 7 |
| frozen | paper-style (given split, 5 seeds) | ResNet-50 | LogReg | 77.22 ± 1.24 | 79.38 ± 1.38 | 0.859 ± 0.010 | 0.557 ± 0.028 | 2 |
| frozen | paper-style (given split, 5 seeds) | ResNet-50 | RandomForest | 72.78 ± 3.04 | 76.60 ± 1.99 | 0.844 ± 0.021 | 0.481 ± 0.054 | 7 |
| frozen | paper-style (given split, 5 seeds) | ResNet-50 | KNN | 67.22 ± 3.04 | 73.10 ± 1.81 | 0.768 ± 0.071 | 0.382 ± 0.056 | 9 |
| frozen | paper-style (given split, 5 seeds) | ResNet-50 | Ridge | 76.11 ± 1.52 | 78.15 ± 1.69 | 0.876 ± 0.010 | 0.532 ± 0.034 | 5 |
| frozen | paper-style (given split, 5 seeds) | ResNet-50 | RVFL | 76.67 ± 3.73 | 78.38 ± 3.26 | 0.873 ± 0.008 | 0.540 ± 0.073 | 3 |
| frozen | paper-style (given split, 5 seeds) | EfficientNet-B0 | RFRKM | 71.67 ± 1.24 | 71.11 ± 2.48 | 0.834 ± 0.004 | 0.434 ± 0.022 | 6 |
| frozen | paper-style (given split, 5 seeds) | EfficientNet-B0 | RFRKM-scaled | 69.44 ± 0.00 | 68.57 ± 0.00 | 0.841 ± 0.010 | 0.389 ± 0.000 | 9 |
| frozen | paper-style (given split, 5 seeds) | EfficientNet-B0 | RFRKM-final | 69.44 ± 0.00 | 68.57 ± 0.00 | 0.841 ± 0.010 | 0.389 ± 0.000 | 8* |
| frozen | paper-style (given split, 5 seeds) | EfficientNet-B0 | SVM-RBF | 72.22 ± 2.78 | 72.73 ± 3.53 | 0.833 ± 0.006 | 0.446 ± 0.057 | 5 |
| frozen | paper-style (given split, 5 seeds) | EfficientNet-B0 | SVM-linear | 72.22 ± 0.00 | 72.22 ± 0.00 | 0.836 ± 0.008 | 0.444 ± 0.000 | 3 |
| frozen | paper-style (given split, 5 seeds) | EfficientNet-B0 | LogReg | 72.22 ± 1.96 | 70.61 ± 1.47 | 0.838 ± 0.003 | 0.448 ± 0.042 | 3 |
| frozen | paper-style (given split, 5 seeds) | EfficientNet-B0 | RandomForest | 76.11 ± 5.41 | 74.09 ± 6.73 | 0.791 ± 0.039 | 0.528 ± 0.107 | 1 |
| frozen | paper-style (given split, 5 seeds) | EfficientNet-B0 | KNN | 73.89 ± 2.48 | 72.76 ± 3.41 | 0.748 ± 0.011 | 0.479 ± 0.048 | 2 |
| frozen | paper-style (given split, 5 seeds) | EfficientNet-B0 | Ridge | 71.67 ± 1.24 | 71.17 ± 1.61 | 0.836 ± 0.008 | 0.434 ± 0.025 | 6 |
| frozen | paper-style (given split, 5 seeds) | EfficientNet-B0 | RVFL | 71.11 ± 3.17 | 70.68 ± 4.18 | 0.833 ± 0.012 | 0.423 ± 0.063 | 8 |
| frozen | paper-style (given split, 5 seeds) | DenseNet-121 | RFRKM | 83.33 ± 0.00 | 83.33 ± 0.00 | 0.898 ± 0.000 | 0.667 ± 0.000 | 1 |
| frozen | paper-style (given split, 5 seeds) | DenseNet-121 | RFRKM-scaled | 79.44 ± 1.52 | 78.80 ± 2.18 | 0.910 ± 0.006 | 0.591 ± 0.029 | 7 |
| frozen | paper-style (given split, 5 seeds) | DenseNet-121 | RFRKM-final | 79.44 ± 1.52 | 78.80 ± 2.18 | 0.910 ± 0.006 | 0.591 ± 0.029 | 6* |
| frozen | paper-style (given split, 5 seeds) | DenseNet-121 | SVM-RBF | 80.56 ± 1.96 | 79.52 ± 2.14 | 0.897 ± 0.011 | 0.615 ± 0.040 | 5 |
| frozen | paper-style (given split, 5 seeds) | DenseNet-121 | SVM-linear | 82.22 ± 2.48 | 81.83 ± 2.32 | 0.902 ± 0.047 | 0.646 ± 0.051 | 3 |
| frozen | paper-style (given split, 5 seeds) | DenseNet-121 | LogReg | 80.56 ± 0.00 | 80.00 ± 0.00 | 0.909 ± 0.003 | 0.612 ± 0.000 | 5 |
| frozen | paper-style (given split, 5 seeds) | DenseNet-121 | RandomForest | 75.00 ± 3.40 | 74.49 ± 4.00 | 0.812 ± 0.020 | 0.501 ± 0.068 | 8 |
| frozen | paper-style (given split, 5 seeds) | DenseNet-121 | KNN | 72.78 ± 3.04 | 72.74 ± 4.19 | 0.727 ± 0.029 | 0.460 ± 0.061 | 9 |
| frozen | paper-style (given split, 5 seeds) | DenseNet-121 | Ridge | 83.33 ± 0.00 | 83.51 ± 0.39 | 0.910 ± 0.011 | 0.667 ± 0.002 | 1 |
| frozen | paper-style (given split, 5 seeds) | DenseNet-121 | RVFL | 81.67 ± 1.52 | 81.33 ± 1.83 | 0.902 ± 0.003 | 0.634 ± 0.030 | 4 |
| fine-tuned | robust 5x2 CV | ResNet-50 | RFRKM | 76.64 ± 4.31 | 76.50 ± 4.73 | 0.851 ± 0.032 | 0.536 ± 0.086 | 4 |
| fine-tuned | robust 5x2 CV | ResNet-50 | RFRKM-scaled | 76.29 ± 4.68 | 75.87 ± 5.95 | 0.849 ± 0.038 | 0.529 ± 0.091 | 7 |
| fine-tuned | robust 5x2 CV | ResNet-50 | RFRKM-final | 76.29 ± 4.88 | 75.89 ± 6.07 | 0.849 ± 0.039 | 0.529 ± 0.096 | 6* |
| fine-tuned | robust 5x2 CV | ResNet-50 | SVM-RBF | 78.18 ± 3.87 | 78.02 ± 3.86 | 0.865 ± 0.025 | 0.566 ± 0.077 | 1 |
| fine-tuned | robust 5x2 CV | ResNet-50 | SVM-linear | 77.83 ± 3.43 | 77.84 ± 3.28 | 0.852 ± 0.027 | 0.559 ± 0.068 | 2 |
| fine-tuned | robust 5x2 CV | ResNet-50 | LogReg | 76.15 ± 5.63 | 75.64 ± 6.61 | 0.847 ± 0.039 | 0.526 ± 0.111 | 8 |
| fine-tuned | robust 5x2 CV | ResNet-50 | RandomForest | 76.43 ± 4.40 | 76.41 ± 4.86 | 0.849 ± 0.036 | 0.532 ± 0.087 | 6 |
| fine-tuned | robust 5x2 CV | ResNet-50 | KNN | 77.06 ± 3.66 | 76.39 ± 4.55 | 0.859 ± 0.032 | 0.551 ± 0.068 | 3 |
| fine-tuned | robust 5x2 CV | ResNet-50 | Ridge | 76.15 ± 4.89 | 75.90 ± 6.11 | 0.848 ± 0.040 | 0.526 ± 0.095 | 9 |
| fine-tuned | robust 5x2 CV | ResNet-50 | RVFL | 76.56 ± 3.86 | 76.46 ± 4.43 | 0.851 ± 0.032 | 0.535 ± 0.076 | 5 |
| fine-tuned | robust 5x2 CV | DenseNet-121 | RFRKM | 81.41 ± 2.00 | 81.39 ± 2.23 | 0.883 ± 0.016 | 0.630 ± 0.043 | 3 |
| fine-tuned | robust 5x2 CV | DenseNet-121 | RFRKM-scaled | 82.04 ± 1.81 | 81.95 ± 2.16 | 0.892 ± 0.019 | 0.643 ± 0.038 | 1 |
| fine-tuned | robust 5x2 CV | DenseNet-121 | RFRKM-final | 82.04 ± 1.81 | 81.95 ± 2.16 | 0.891 ± 0.019 | 0.643 ± 0.038 | 1* |
| fine-tuned | robust 5x2 CV | DenseNet-121 | SVM-RBF | 81.97 ± 2.37 | 81.82 ± 2.79 | 0.892 ± 0.013 | 0.642 ± 0.049 | 2 |
| fine-tuned | robust 5x2 CV | DenseNet-121 | SVM-linear | 81.34 ± 2.37 | 81.28 ± 2.66 | 0.884 ± 0.016 | 0.629 ± 0.048 | 4 |
| fine-tuned | robust 5x2 CV | DenseNet-121 | LogReg | 81.20 ± 1.99 | 81.07 ± 2.75 | 0.886 ± 0.013 | 0.627 ± 0.041 | 5 |
| fine-tuned | robust 5x2 CV | DenseNet-121 | RandomForest | 79.24 ± 3.47 | 78.75 ± 4.09 | 0.871 ± 0.025 | 0.587 ± 0.068 | 9 |
| fine-tuned | robust 5x2 CV | DenseNet-121 | KNN | 80.78 ± 2.33 | 79.89 ± 2.79 | 0.892 ± 0.018 | 0.620 ± 0.046 | 6 |
| fine-tuned | robust 5x2 CV | DenseNet-121 | Ridge | 80.63 ± 1.83 | 80.60 ± 2.36 | 0.885 ± 0.019 | 0.615 ± 0.039 | 7 |
| fine-tuned | robust 5x2 CV | DenseNet-121 | RVFL | 80.35 ± 1.32 | 80.34 ± 1.49 | 0.882 ± 0.015 | 0.610 ± 0.028 | 8 |
| fine-tuned | paper-style (given split, 5 seeds) | ResNet-50 | RFRKM | 72.22 ± 0.00 | 72.22 ± 0.00 | 0.812 ± 0.000 | 0.444 ± 0.000 | 3 |
| fine-tuned | paper-style (given split, 5 seeds) | ResNet-50 | RFRKM-scaled | 69.44 ± 2.78 | 70.31 ± 1.90 | 0.809 ± 0.015 | 0.390 ± 0.055 | 7 |
| fine-tuned | paper-style (given split, 5 seeds) | ResNet-50 | RFRKM-final | 70.56 ± 2.48 | 71.07 ± 1.71 | 0.811 ± 0.014 | 0.412 ± 0.049 | 5* |
| fine-tuned | paper-style (given split, 5 seeds) | ResNet-50 | SVM-RBF | 75.00 ± 3.40 | 76.21 ± 2.96 | 0.854 ± 0.013 | 0.503 ± 0.067 | 1 |
| fine-tuned | paper-style (given split, 5 seeds) | ResNet-50 | SVM-linear | 72.22 ± 2.78 | 72.86 ± 1.77 | 0.823 ± 0.021 | 0.447 ± 0.054 | 5 |
| fine-tuned | paper-style (given split, 5 seeds) | ResNet-50 | LogReg | 66.67 ± 1.96 | 68.74 ± 1.87 | 0.804 ± 0.012 | 0.336 ± 0.040 | 9 |
| fine-tuned | paper-style (given split, 5 seeds) | ResNet-50 | RandomForest | 70.56 ± 3.17 | 71.37 ± 2.76 | 0.793 ± 0.022 | 0.412 ± 0.063 | 6 |
| fine-tuned | paper-style (given split, 5 seeds) | ResNet-50 | KNN | 73.33 ± 5.41 | 74.02 ± 4.55 | 0.818 ± 0.012 | 0.468 ± 0.107 | 2 |
| fine-tuned | paper-style (given split, 5 seeds) | ResNet-50 | Ridge | 68.33 ± 1.52 | 69.53 ± 1.01 | 0.807 ± 0.007 | 0.368 ± 0.030 | 8 |
| fine-tuned | paper-style (given split, 5 seeds) | ResNet-50 | RVFL | 72.22 ± 0.00 | 72.22 ± 0.00 | 0.810 ± 0.003 | 0.444 ± 0.000 | 3 |
| fine-tuned | paper-style (given split, 5 seeds) | DenseNet-121 | RFRKM | 77.22 ± 4.56 | 76.88 ± 5.75 | 0.890 ± 0.012 | 0.546 ± 0.090 | 7 |
| fine-tuned | paper-style (given split, 5 seeds) | DenseNet-121 | RFRKM-scaled | 78.89 ± 3.73 | 78.98 ± 4.69 | 0.893 ± 0.009 | 0.579 ± 0.074 | 4 |
| fine-tuned | paper-style (given split, 5 seeds) | DenseNet-121 | RFRKM-final | 78.89 ± 3.73 | 78.98 ± 4.69 | 0.893 ± 0.009 | 0.579 ± 0.074 | 4* |
| fine-tuned | paper-style (given split, 5 seeds) | DenseNet-121 | SVM-RBF | 81.67 ± 1.52 | 82.33 ± 1.71 | 0.896 ± 0.004 | 0.636 ± 0.032 | 1 |
| fine-tuned | paper-style (given split, 5 seeds) | DenseNet-121 | SVM-linear | 78.33 ± 1.24 | 78.44 ± 1.48 | 0.898 ± 0.001 | 0.567 ± 0.025 | 6 |
| fine-tuned | paper-style (given split, 5 seeds) | DenseNet-121 | LogReg | 81.67 ± 1.52 | 82.16 ± 1.51 | 0.890 ± 0.004 | 0.635 ± 0.031 | 1 |
| fine-tuned | paper-style (given split, 5 seeds) | DenseNet-121 | RandomForest | 77.22 ± 2.32 | 78.33 ± 1.75 | 0.856 ± 0.008 | 0.548 ± 0.044 | 8 |
| fine-tuned | paper-style (given split, 5 seeds) | DenseNet-121 | KNN | 70.56 ± 1.52 | 71.05 ± 1.07 | 0.868 ± 0.023 | 0.411 ± 0.030 | 9 |
| fine-tuned | paper-style (given split, 5 seeds) | DenseNet-121 | Ridge | 80.00 ± 1.24 | 80.42 ± 1.48 | 0.891 ± 0.002 | 0.601 ± 0.025 | 3 |
| fine-tuned | paper-style (given split, 5 seeds) | DenseNet-121 | RVFL | 78.89 ± 3.73 | 78.98 ± 4.69 | 0.890 ± 0.008 | 0.579 ± 0.074 | 4 |

**Takeaway:** By mean accuracy an RFRKM variant is first in 3 of 10 groups (frozen/robust/DenseNet-121; frozen/paper/DenseNet-121; fine-tuned/robust/DenseNet-121); in the others a baseline is first (RandomForest, SVM-RBF). After Holm correction RFRKM-final is significantly better than some baselines only in: frozen/robust/densenet121 (vs LogReg, RandomForest, KNN, Ridge, RVFL); frozen/robust/efficientnet_b0 (vs KNN); significantly worse than a baseline after Holm in 0 comparisons. Against SVM-RBF: 0 of 10 group comparisons are significant after Holm.

*Notes:* Paper-style: test set = the same 36 images in every seed (1 image = 2.78 points), std reflects tuning-fold/seed randomness only; fine-tuned paper-style used ONE fine-tuning run per backbone. Robust folds overlap in training data. * = RFRKM-final ranked among 7 baselines + itself (8 models); other ranks among 9 models.
