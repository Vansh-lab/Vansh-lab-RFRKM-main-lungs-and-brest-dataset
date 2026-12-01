### T8_ablation_kernel: Ablation: kernel parts and feature scaling (test accuracy, mean ± std)

| setting | protocol | backbone | kernel_variant | accuracy | n_runs |
|---|---|---|---|---|---|
| frozen | robust | ResNet-50 | sum (RBF + linear), original | 76.42 ± 3.64 | 10 |
| frozen | robust | ResNet-50 | sum, features x 1/sqrt(d) | 76.98 ± 3.58 | 10 |
| frozen | robust | ResNet-50 | RBF only | 77.89 ± 2.94 | 10 |
| frozen | robust | ResNet-50 | RBF only, features x 1/sqrt(d) | 77.97 ± 3.78 | 10 |
| frozen | robust | ResNet-50 | linear only | 76.42 ± 3.64 | 10 |
| frozen | robust | EfficientNet-B0 | sum (RBF + linear), original | 76.07 ± 1.80 | 10 |
| frozen | robust | EfficientNet-B0 | sum, features x 1/sqrt(d) | 76.77 ± 2.25 | 10 |
| frozen | robust | EfficientNet-B0 | RBF only | 76.71 ± 3.07 | 10 |
| frozen | robust | EfficientNet-B0 | RBF only, features x 1/sqrt(d) | 76.15 ± 2.53 | 10 |
| frozen | robust | EfficientNet-B0 | linear only | 75.65 ± 1.50 | 10 |
| frozen | robust | DenseNet-121 | sum (RBF + linear), original | 80.57 ± 2.16 | 10 |
| frozen | robust | DenseNet-121 | sum, features x 1/sqrt(d) | 82.25 ± 2.48 | 10 |
| frozen | robust | DenseNet-121 | RBF only | 81.76 ± 3.94 | 10 |
| frozen | robust | DenseNet-121 | RBF only, features x 1/sqrt(d) | 81.27 ± 4.16 | 10 |
| frozen | robust | DenseNet-121 | linear only | 80.57 ± 2.16 | 10 |
| frozen | paper-style | ResNet-50 | sum (RBF + linear), original | 76.67 ± 3.73 | 5 |
| frozen | paper-style | ResNet-50 | sum, features x 1/sqrt(d) | 74.44 ± 3.04 | 5 |
| frozen | paper-style | ResNet-50 | RBF only | 77.22 ± 2.32 | 5 |
| frozen | paper-style | ResNet-50 | RBF only, features x 1/sqrt(d) | 78.33 ± 2.32 | 5 |
| frozen | paper-style | ResNet-50 | linear only | 75.00 ± 0.00 | 5 |
| frozen | paper-style | EfficientNet-B0 | sum (RBF + linear), original | 71.67 ± 1.24 | 5 |
| frozen | paper-style | EfficientNet-B0 | sum, features x 1/sqrt(d) | 69.44 ± 0.00 | 5 |
| frozen | paper-style | EfficientNet-B0 | RBF only | 73.33 ± 2.48 | 5 |
| frozen | paper-style | EfficientNet-B0 | RBF only, features x 1/sqrt(d) | 71.67 ± 1.24 | 5 |
| frozen | paper-style | EfficientNet-B0 | linear only | 71.67 ± 1.24 | 5 |
| frozen | paper-style | DenseNet-121 | sum (RBF + linear), original | 83.33 ± 0.00 | 5 |
| frozen | paper-style | DenseNet-121 | sum, features x 1/sqrt(d) | 79.44 ± 1.52 | 5 |
| frozen | paper-style | DenseNet-121 | RBF only | 77.78 ± 0.00 | 5 |
| frozen | paper-style | DenseNet-121 | RBF only, features x 1/sqrt(d) | 77.78 ± 0.00 | 5 |
| frozen | paper-style | DenseNet-121 | linear only | 83.33 ± 0.00 | 5 |
| fine-tuned | robust | ResNet-50 | sum (RBF + linear), original | 76.64 ± 4.31 | 10 |
| fine-tuned | robust | ResNet-50 | sum, features x 1/sqrt(d) | 76.29 ± 4.68 | 10 |
| fine-tuned | robust | ResNet-50 | RBF only | 77.83 ± 5.06 | 10 |
| fine-tuned | robust | ResNet-50 | RBF only, features x 1/sqrt(d) | 77.69 ± 3.30 | 10 |
| fine-tuned | robust | ResNet-50 | linear only | 76.64 ± 4.31 | 10 |
| fine-tuned | robust | DenseNet-121 | sum (RBF + linear), original | 81.41 ± 2.00 | 10 |
| fine-tuned | robust | DenseNet-121 | sum, features x 1/sqrt(d) | 82.04 ± 1.81 | 10 |
| fine-tuned | robust | DenseNet-121 | RBF only | 82.53 ± 2.54 | 10 |
| fine-tuned | robust | DenseNet-121 | RBF only, features x 1/sqrt(d) | 82.46 ± 2.93 | 10 |
| fine-tuned | robust | DenseNet-121 | linear only | 81.55 ± 2.16 | 10 |
| fine-tuned | paper-style | ResNet-50 | sum (RBF + linear), original | 72.22 ± 0.00 | 5 |
| fine-tuned | paper-style | ResNet-50 | sum, features x 1/sqrt(d) | 69.44 ± 2.78 | 5 |
| fine-tuned | paper-style | ResNet-50 | RBF only | 76.11 ± 1.52 | 5 |
| fine-tuned | paper-style | ResNet-50 | RBF only, features x 1/sqrt(d) | 76.11 ± 1.52 | 5 |
| fine-tuned | paper-style | ResNet-50 | linear only | 72.22 ± 0.00 | 5 |
| fine-tuned | paper-style | DenseNet-121 | sum (RBF + linear), original | 77.22 ± 4.56 | 5 |
| fine-tuned | paper-style | DenseNet-121 | sum, features x 1/sqrt(d) | 78.89 ± 3.73 | 5 |
| fine-tuned | paper-style | DenseNet-121 | RBF only | 79.44 ± 2.48 | 5 |
| fine-tuned | paper-style | DenseNet-121 | RBF only, features x 1/sqrt(d) | 81.67 ± 1.52 | 5 |
| fine-tuned | paper-style | DenseNet-121 | linear only | 77.22 ± 4.56 | 5 |

**Takeaway:** Variant with the highest mean accuracy per group (10 groups): {'RBF only': 4, 'RBF only, features x 1/sqrt(d)': 3, 'sum, features x 1/sqrt(d)': 2, 'sum (RBF + linear), original': 1}. Linear-only minus original sum: mean -0.19 points (range -1.67 to +0.14). In 6 of 10 groups the spread of mean accuracy across the five variants is smaller than the standard deviation of the original sum variant.

*Notes:* Same protocol, folds and 60-config budget as the main runs. 'sum' rows are the main results (RFRKM, RFRKM-scaled). Frozen vs fine-tuned differences are in results/BI_ft_vs_frozen*.md.
