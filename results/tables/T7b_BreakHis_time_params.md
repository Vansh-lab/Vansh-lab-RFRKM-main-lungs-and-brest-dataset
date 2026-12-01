### T7b_BreakHis_time_params: BreakHis timing (100X, patient split 0, about 1,290 training images; each model's selected config; single thread, median of repeated fits)

| backbone | model | dim | n_train | fit_s_median | fit_s_min | fit_s_max | infer_ms_per_image | params_kept_at_inference |
|---|---|---|---|---|---|---|---|---|
| ResNet-50 | RFRKM | 2048 | 1290 | 1.184 | 1.154 | 1.236 | 2.763 | 2644500 |
| ResNet-50 | RFRKM-scaled | 2048 | 1290 | 1.179 | 1.171 | 1.198 | 2.754 | 2644500 |
| ResNet-50 | SVM-RBF | 2048 | 1290 | 5.075 | 5.005 | 5.124 | 9.158 | 1624858 |
| ResNet-50 | SVM-linear | 2048 | 1290 | 5.040 | 5.020 | 5.061 | 6.295 | 1602319 |
| ResNet-50 | LogReg | 2048 | 1290 | 0.222 | 0.221 | 0.223 | 0.019 | 2049 |
| ResNet-50 | RandomForest | 2048 | 1290 | 6.213 | 6.189 | 6.269 | 0.592 | 82665 |
| ResNet-50 | KNN | 2048 | 1290 | 0.011 | 0.011 | 0.011 | 12.241 | 2641920 |
| ResNet-50 | Ridge | 2048 | 1290 | 0.619 | 0.618 | 0.638 | 0.023 | 2049 |
| ResNet-50 | RVFL | 2048 | 1290 | 1.124 | 1.118 | 1.135 | 0.617 | 1051649 |
| EfficientNet-B0 | RFRKM | 1280 | 1290 | 0.869 | 0.866 | 0.876 | 1.818 | 1653780 |
| EfficientNet-B0 | RFRKM-scaled | 1280 | 1290 | 0.878 | 0.863 | 0.931 | 1.896 | 1653780 |
| EfficientNet-B0 | SVM-RBF | 1280 | 1290 | 2.162 | 1.735 | 2.236 | 3.214 | 800626 |
| EfficientNet-B0 | SVM-linear | 1280 | 1290 | 0.868 | 0.809 | 2.268 | 0.815 | 778849 |
| EfficientNet-B0 | LogReg | 1280 | 1290 | 0.126 | 0.125 | 0.156 | 0.012 | 1281 |
| EfficientNet-B0 | RandomForest | 1280 | 1290 | 3.500 | 3.273 | 3.793 | 0.287 | 63527 |
| EfficientNet-B0 | KNN | 1280 | 1290 | 0.004 | 0.003 | 0.004 | 0.456 | 1651200 |
| EfficientNet-B0 | Ridge | 1280 | 1290 | 0.295 | 0.291 | 0.309 | 0.007 | 1281 |
| EfficientNet-B0 | RVFL | 1280 | 1290 | 0.322 | 0.313 | 0.323 | 0.059 | 165377 |
| DenseNet-121 | RFRKM | 1024 | 1290 | 0.483 | 0.436 | 0.535 | 0.787 | 1323540 |
| DenseNet-121 | RFRKM-scaled | 1024 | 1290 | 0.453 | 0.440 | 0.456 | 0.791 | 1323540 |
| DenseNet-121 | SVM-RBF | 1024 | 1290 | 0.821 | 0.815 | 0.848 | 1.601 | 770801 |
| DenseNet-121 | SVM-linear | 1024 | 1290 | 0.606 | 0.589 | 0.617 | 0.743 | 761576 |
| DenseNet-121 | LogReg | 1024 | 1290 | 0.031 | 0.030 | 0.031 | 0.006 | 1025 |
| DenseNet-121 | RandomForest | 1024 | 1290 | 7.979 | 7.947 | 8.001 | 0.599 | 146570 |
| DenseNet-121 | KNN | 1024 | 1290 | 0.004 | 0.003 | 0.004 | 4.117 | 1320960 |
| DenseNet-121 | Ridge | 1024 | 1290 | 0.200 | 0.197 | 0.200 | 0.006 | 1025 |
| DenseNet-121 | RVFL | 1024 | 1290 | 0.872 | 0.870 | 0.907 | 0.644 | 2102273 |

**Takeaway:** Mean fit time over backbones, fastest to slowest: KNN 0.006s, LogReg 0.126s, Ridge 0.371s, RVFL 0.773s, RFRKM-scaled 0.836s, RFRKM 0.845s, SVM-linear 2.171s, SVM-RBF 2.686s, RandomForest 5.898s.

*Notes:* Measured with src/timing_breakhis.py in one process with a single BLAS thread, nothing else running.
