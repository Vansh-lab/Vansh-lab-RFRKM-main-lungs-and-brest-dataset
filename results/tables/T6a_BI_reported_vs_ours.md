### T6a_BI_reported_vs_ours: BI: reported in paper (ResQ) vs our run (labels kept separate)

| source_label | source | model | accuracy | precision | recall | F1 | MCC |
|---|---|---|---|---|---|---|---|
| reported_in_paper | ResQ Table 3 (5-fold CV, fine-tuned networks) | ResNet-18 | 87.04 ± 3.21 | 87.78 ± 2.36 | 87.04 ± 3.21 | 86.95 ± 3.36 | 0.76 |
| reported_in_paper | ResQ Table 3 (5-fold CV, fine-tuned networks) | ResQ-18 | 86.11 ± 0.00 | 86.22 ± 0.00 | 86.11 ± 0.00 | 86.10 ± 0.00 | 0.71 |
| reported_in_paper | ResQ Table 3 (5-fold CV, fine-tuned networks) | ResNet-34 | 82.41 ± 4.24 | 83.37 ± 3.98 | 82.41 ± 4.24 | 82.27 ± 4.35 | 0.66 |
| reported_in_paper | ResQ Table 3 (5-fold CV, fine-tuned networks) | ResQ-34 | 85.18 ± 1.60 | 85.40 ± 1.43 | 85.18 ± 1.60 | 85.16 ± 1.63 | 0.70 |
| reported_in_paper | ResQ Table 3 (5-fold CV, fine-tuned networks) | ResNet-50 | 83.33 ± 4.24 | 85.06 ± 3.99 | 83.33 ± 4.24 | 83.13 ± 4.41 | 0.67 |
| reported_in_paper | ResQ Table 3 (5-fold CV, fine-tuned networks) | ResQ-50 | 87.04 ± 1.60 | 87.42 ± 1.35 | 87.04 ± 1.60 | 87.00 ± 1.64 | 0.74 |
| reported_in_paper | ResQ Table 3 (5-fold CV, fine-tuned networks) | ResNet-101 | 85.18 ± 1.61 | 85.40 ± 1.43 | 85.18 ± 1.61 | 85.16 ± 1.63 | 0.71 |
| reported_in_paper | ResQ Table 3 (5-fold CV, fine-tuned networks) | ResQ-101 | 85.18 ± 3.21 | 85.32 ± 3.10 | 85.18 ± 3.21 | 85.17 ± 3.22 | 0.70 |
| reported_in_paper | ResQ Table 3 (5-fold CV, fine-tuned networks) | ResNet-152 | 87.96 ± 1.60 | 88.16 ± 1.70 | 87.96 ± 1.60 | 87.95 ± 1.60 | 0.77 |
| reported_in_paper | ResQ Table 3 (5-fold CV, fine-tuned networks) | ResQ-152 | 88.96 ± 2.71 | 88.58 ± 3.38 | 88.96 ± 2.71 | 87.99 ± 2.36 | 0.79 |
| our_run | frozen features, robust 5x2 CV, ResNet-50 | RFRKM-final | 76.77 ± 3.32 | 78.26 ± 4.56 | 74.83 ± 6.40 | 76.30 ± 3.73 | 0.539 |
| our_run | frozen features, robust 5x2 CV, ResNet-50 | SVM-RBF | 77.97 ± 2.58 | 78.64 ± 4.11 | 77.63 ± 6.92 | 77.86 ± 3.11 | 0.563 |
| our_run | frozen features, robust 5x2 CV, EfficientNet-B0 | RFRKM-final | 76.77 ± 2.25 | 77.99 ± 2.90 | 74.97 ± 3.09 | 76.41 ± 2.31 | 0.537 |
| our_run | frozen features, robust 5x2 CV, EfficientNet-B0 | SVM-RBF | 76.91 ± 2.85 | 78.03 ± 3.95 | 75.39 ± 3.38 | 76.63 ± 2.79 | 0.540 |
| our_run | frozen features, robust 5x2 CV, DenseNet-121 | RFRKM-final | 82.25 ± 2.48 | 84.13 ± 3.77 | 79.87 ± 3.63 | 81.87 ± 2.44 | 0.647 |
| our_run | frozen features, robust 5x2 CV, DenseNet-121 | SVM-RBF | 81.97 ± 2.26 | 83.70 ± 2.55 | 79.74 ± 5.68 | 81.54 ± 2.72 | 0.642 |
| our_run | fine-tuned features, robust 5x2 CV, ResNet-50 | RFRKM-final | 76.29 ± 4.88 | 77.22 ± 5.41 | 75.13 ± 9.01 | 75.89 ± 6.07 | 0.529 |
| our_run | fine-tuned features, robust 5x2 CV, ResNet-50 | SVM-RBF | 78.18 ± 3.87 | 79.19 ± 5.38 | 77.22 ± 5.40 | 78.02 ± 3.86 | 0.566 |
| our_run | fine-tuned features, robust 5x2 CV, DenseNet-121 | RFRKM-final | 82.04 ± 1.81 | 82.61 ± 2.52 | 81.55 ± 5.27 | 81.95 ± 2.16 | 0.643 |
| our_run | fine-tuned features, robust 5x2 CV, DenseNet-121 | SVM-RBF | 81.97 ± 2.37 | 82.68 ± 2.76 | 81.28 ± 6.10 | 81.82 ± 2.79 | 0.642 |

**Takeaway:** Our frozen-feature RFRKM-final reaches 76 to 82% accuracy in the robust protocol while ResQ reports 82 to 89% with fine-tuned networks and its own 5-fold CV; the protocols differ, so no superiority claim in either direction is made.

*Notes:* Different protocols: ResQ = 5-fold CV with fine-tuned classical/hybrid networks (their split details); ours = 5x2 CV (about 142 training images per fold) with frozen or fine-tuned features.
