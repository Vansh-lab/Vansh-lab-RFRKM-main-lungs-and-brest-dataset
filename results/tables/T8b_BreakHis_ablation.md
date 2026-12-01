### T8b_BreakHis_ablation: BreakHis ablation: kernel parts and feature scaling (test accuracy %, patient-wise, ResNet-50)

| setting | backbone | magnification | sum (original) | sum, scaled | RBF only | RBF only, scaled | linear only |
|---|---|---|---|---|---|---|---|
| frozen | ResNet-50 | 40X | 85.87 ± 3.66 | 87.45 ± 3.58 | 87.80 ± 3.89 | 88.07 ± 4.24 | 83.49 ± 3.82 |
| frozen | ResNet-50 | 100X | 84.30 ± 2.75 | 85.08 ± 2.81 | 86.82 ± 1.44 | 83.80 ± 5.18 | 79.13 ± 2.13 |
| frozen | ResNet-50 | 200X | 86.16 ± 2.22 | 84.57 ± 5.07 | 85.57 ± 4.85 | 86.40 ± 5.19 | 81.56 ± 3.52 |
| frozen | ResNet-50 | 400X | 81.78 ± 4.68 | 84.61 ± 4.58 | 84.72 ± 4.66 | 85.37 ± 3.55 | 79.07 ± 4.04 |
| fine-tuned | ResNet-50 | 40X | 88.06 | 87.81 | 88.81 | 88.31 | 78.36 |
| fine-tuned | ResNet-50 | 100X | 90.64 | 94.83 | 93.60 | 94.83 | 84.48 |
| fine-tuned | ResNet-50 | 200X | 86.95 | 90.08 | 91.12 | 88.51 | 81.46 |
| fine-tuned | ResNet-50 | 400X | 85.88 | 85.88 | 83.86 | 87.61 | 78.67 |

**Takeaway:** Kernel-part variants compared under the same protocol; see the table for which variant has the highest mean in each magnification (frozen: mean±std over 5 splits; fine-tuned: single run).
