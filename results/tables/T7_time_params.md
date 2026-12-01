### T7_time_params: Controlled timing of fit/inference and kept parameters (BI, ResNet/EfficientNet/DenseNet features, each model's selected config, seed 0)

| backbone | model | dim | n_train | fit_s_median | fit_s_min | fit_s_max | infer_ms_per_image | params_kept_at_inference | iterative_training | backprop |
|---|---|---|---|---|---|---|---|---|---|---|
| ResNet-50 | RFRKM | 2048 | 249 | 0.0371 | 0.0355 | 0.0376 | 0.662 | 510450 | no (closed form) | no |
| ResNet-50 | RFRKM-scaled | 2048 | 249 | 0.0363 | 0.0347 | 0.0380 | 0.655 | 510450 | no (closed form) | no |
| ResNet-50 | SVM-RBF | 2048 | 249 | 0.0792 | 0.0686 | 0.1057 | 0.970 | 405703 | yes (solver/ensemble) | no |
| ResNet-50 | SVM-linear | 2048 | 249 | 0.0724 | 0.0582 | 0.1569 | 0.439 | 356527 | yes (solver/ensemble) | no |
| ResNet-50 | LogReg | 2048 | 249 | 0.0209 | 0.0191 | 0.0278 | 0.024 | 2049 | yes (solver/ensemble) | no |
| ResNet-50 | RandomForest | 2048 | 249 | 43.1515 | 36.3459 | 44.4716 | 4.982 | 18650 | yes (solver/ensemble) | no |
| ResNet-50 | KNN | 2048 | 249 | 0.0025 | 0.0019 | 0.0033 | 0.396 | 509952 | no training (lazy) | no |
| ResNet-50 | Ridge | 2048 | 249 | 0.0357 | 0.0343 | 0.0397 | 0.036 | 2049 | no (closed form) | no |
| ResNet-50 | RVFL | 2048 | 249 | 0.3678 | 0.3037 | 0.4761 | 1.877 | 4200449 | no (closed form) | no |
| EfficientNet-B0 | RFRKM | 1280 | 249 | 0.0257 | 0.0227 | 0.0279 | 0.414 | 319218 | no (closed form) | no |
| EfficientNet-B0 | RFRKM-scaled | 1280 | 249 | 0.0248 | 0.0225 | 0.0284 | 0.397 | 319218 | no (closed form) | no |
| EfficientNet-B0 | SVM-RBF | 1280 | 249 | 0.0498 | 0.0471 | 0.0529 | 0.654 | 275416 | yes (solver/ensemble) | no |
| EfficientNet-B0 | SVM-linear | 1280 | 249 | 0.0544 | 0.0512 | 0.0612 | 0.397 | 260044 | yes (solver/ensemble) | no |
| EfficientNet-B0 | LogReg | 1280 | 249 | 0.0214 | 0.0200 | 0.0227 | 0.024 | 1281 | yes (solver/ensemble) | no |
| EfficientNet-B0 | RandomForest | 1280 | 249 | 16.6382 | 15.4439 | 18.2189 | 3.293 | 11052 | yes (solver/ensemble) | no |
| EfficientNet-B0 | KNN | 1280 | 249 | 0.0017 | 0.0014 | 0.0039 | 1.131 | 318720 | no training (lazy) | no |
| EfficientNet-B0 | Ridge | 1280 | 249 | 0.0329 | 0.0281 | 0.0406 | 0.029 | 1281 | no (closed form) | no |
| EfficientNet-B0 | RVFL | 1280 | 249 | 0.1783 | 0.1660 | 0.2750 | 0.941 | 2626817 | no (closed form) | no |
| DenseNet-121 | RFRKM | 1024 | 249 | 0.0211 | 0.0191 | 0.0237 | 0.340 | 255474 | no (closed form) | no |
| DenseNet-121 | RFRKM-scaled | 1024 | 249 | 0.0202 | 0.0180 | 0.0241 | 0.301 | 255474 | no (closed form) | no |
| DenseNet-121 | SVM-RBF | 1024 | 249 | 0.0444 | 0.0409 | 0.0579 | 0.636 | 221401 | yes (solver/ensemble) | no |
| DenseNet-121 | SVM-linear | 1024 | 249 | 0.0336 | 0.0300 | 0.0427 | 0.178 | 149651 | yes (solver/ensemble) | no |
| DenseNet-121 | LogReg | 1024 | 249 | 0.0163 | 0.0149 | 0.0187 | 0.022 | 1025 | yes (solver/ensemble) | no |
| DenseNet-121 | RandomForest | 1024 | 249 | 23.8330 | 20.3394 | 30.5301 | 5.101 | 19628 | yes (solver/ensemble) | no |
| DenseNet-121 | KNN | 1024 | 249 | 0.0016 | 0.0012 | 0.0030 | 0.316 | 254976 | no training (lazy) | no |
| DenseNet-121 | Ridge | 1024 | 249 | 0.0173 | 0.0155 | 0.0178 | 0.018 | 1025 | no (closed form) | no |
| DenseNet-121 | RVFL | 1024 | 249 | 0.1550 | 0.1507 | 0.1971 | 0.891 | 2102273 | no (closed form) | no |

**Takeaway:** Fit time on 249 samples (single thread, median of 7): RFRKM ResNet-50 0.037s, EfficientNet-B0 0.026s, DenseNet-121 0.021s; it needs no iterative training or back-propagation, but it keeps the whole N x d training matrix for inference (parameter count in the table). Mean fit time over the three backbones, fastest to slowest: KNN 0.002s, LogReg 0.020s, RFRKM-scaled 0.027s, RFRKM 0.028s, Ridge 0.029s, SVM-linear 0.053s, SVM-RBF 0.058s, RVFL 0.234s, RandomForest 27.874s.

*Notes:* Measured with src/timing.py in one process with a single BLAS thread and no other heavy job running. Feature extraction and CNN fine-tuning costs are in results/timing_context.csv and results/finetune_log_*.csv (CPU i5-13500H); they dominate the cost of every pipeline.
