# RFRKM Final-Pass Verification Report

Generated: 2026-12-02

---

## Check 2: R14 Numeric Verification

Compared R14 saliency-pipeline decision scores vs `src/rfrkm.py` actual decision scores on 10 Lung test images.

Model: RFRKM-scaled, seed=42, params: sig=1.0, C=1e-05, c1=10.0

| i | R14 pipeline   | rfrkm.py       | \|diff\|   |
|---|----------------|----------------|-----------|
| 0 |  0.70350380    |  0.70350380    | 7.59e-12  |
| 1 | -1.12931889    | -1.12931889    | 9.37e-12  |
| 2 |  0.58091784    |  0.58091784    | 6.20e-12  |
| 3 |  0.22995248    |  0.22995248    | 3.41e-12  |
| 4 |  0.33272886    |  0.33272886    | 6.90e-11  |
| 5 | -1.19521546    | -1.19521546    | 8.99e-12  |
| 6 | -1.31831641    | -1.31831641    | 3.27e-11  |
| 7 | -1.47364802    | -1.47364802    | 4.79e-12  |
| 8 |  0.67140765    |  0.67140765    | 9.69e-12  |
| 9 |  0.34557632    |  0.34557632    | 7.04e-12  |

**Max abs diff: 6.9e-11 < 1e-4 → PASS**

Both pipelines use identical standardization (train mean/std), identical kernel formula
K = exp(-||a-b||²/(2*sig)) + a·b^T, and identical solve (K/C + c1*I)^{-1} Y.
Numerical difference is floating-point rounding only.

---

## Check 4: Lung Duplicate Check

Perceptual-hash (MD5 exact + 16×16 average-hash Hamming ≤ 8) results from `results/lung_dupcheck.log`:

**Dataset level:**
- 17,461 total images; 16,458 unique MD5 hashes
- 1,882 images in 879 exact-duplicate groups (no group spans both classes)

**Per-split test overlap:**

| seed | n_test | exact_dup_in_trainval | exact_dup_pct | near_dup_hamming8 | near_dup_pct |
|------|--------|-----------------------|---------------|-------------------|--------------|
| 42   | 5239   | 426                   | 8.13%         | 743               | 14.18%       |
| 70   | 5239   | 408                   | 7.79%         | 707               | 13.49%       |
| 165  | 5239   | 411                   | 7.84%         | 730               | 13.93%       |

All near-duplicate nearest-training-label matches agree (0 conflicts).

**Status:** Already reported in main.tex (line 645) and in paper Limitations. ✓

---

## Task 1g: BI and BreakHis Hash Check (test vs train)

Exact MD5 hash check for BI (Bioimaging2015) and BreakHis datasets.

### BI (Bioimaging2015) dataset
- Dataset comes with a pre-defined train/test split (directory structure: `train/B`, `train/M`, `test/B`, `test/M`)
- Train: 249 images, Test: 36 images
- All 285 images have unique MD5 hashes (0 duplicates within dataset)
- **Test-train exact MD5 overlap: 0/36 (0.00%)**

### BreakHis dataset
- 7,909 images total; 7,909 unique MD5 hashes (0 duplicates within dataset)
- Benign: 2,480 | Malignant: 5,429
- Random stratified 70/30 split for each of 5 seeds (0–4)

| seed | test | overlap |
|------|------|---------|
| 0 | 2373 | 0 (0.00%) |
| 1 | 2373 | 0 (0.00%) |
| 2 | 2373 | 0 (0.00%) |
| 3 | 2373 | 0 (0.00%) |
| 4 | 2373 | 0 (0.00%) |

**Result: BI and BreakHis have ZERO exact test-train overlap. No duplicate contamination in breast cancer experiments.**

---

## Task 1c: Lung Dedup Sensitivity Analysis

Full-test vs dedup-test (exact MD5 dups removed from test set).

### Dedup mask stats
| seed | test_n | exact_dups | dup_pct | dedup_test_n |
|------|--------|------------|---------|--------------|
| 42   | 5239   | 428        | 8.17%   | 4811         |
| 70   | 5239   | 436        | 8.32%   | 4803         |
| 165  | 5239   | 423        | 8.07%   | 4816         |

Val exact dups in train: seed42=257, seed70=251, seed165=263

### Rank comparison: full-test vs dedup-test (by accuracy, mean over 3 seeds)

#### DenseNet-121
| Model | Full acc | Dedup acc | Full rank | Dedup rank |
|-------|----------|-----------|-----------|------------|
| SVM-RBF | 99.936±0.029 | 99.931±0.032 | 1 | 1 |
| RFRKM | 99.911±0.029 | 99.917±0.021 | 2 | 2 |
| RFRKM-scaled | 99.905±0.019 | 99.910±0.012 | 3 | 3 |
| RFRKM-final | 99.905±0.019 | 99.910±0.012 | 4 | 4 |

#### EfficientNet-B0
| Model | Full acc | Dedup acc | Full rank | Dedup rank |
|-------|----------|-----------|-----------|------------|
| SVM-RBF | 99.924±0.038 | 99.917±0.042 | 1 | 1 |
| RFRKM-final | 99.898±0.048 | 99.889±0.052 | 2 | 2 |

#### ResNet-50
| Model | Full acc | Dedup acc | Full rank | Dedup rank |
|-------|----------|-----------|-----------|------------|
| SVM-RBF | 99.892±0.058 | 99.882±0.064 | 1 | 1 |
| RFRKM-final | 99.860±0.058 | 99.868±0.079 | 2 | 2 |

### Statistical tests (dedup set)
Friedman: DenseNet chi2=15.2 p=0.0005; EfficientNet chi2=13.4 p=0.0012; ResNet chi2=16.2 p=0.0003

Wilcoxon-Holm RFRKM-final vs SVM-RBF: adj p=1.0 (all backbones) — not significant (n=3 seeds too few).

### Conclusion: **RFRKM-final RANK DID NOT CHANGE** on dedup-test vs full-test.
- Accuracy delta: <0.03 pp across all backbones
- Rankings identical for EfficientNet and ResNet (rank 2 both conditions)
- DenseNet: RFRKM-final = RFRKM-scaled (rank 4 on dense because base RFRKM outperforms scaled variant there)
- Paper conclusion unchanged: RFRKM competitive with SVM-RBF (differences not significant)


---

## Cosine-NN Near-Duplicate Sensitivity (DenseNet-121 features, 2026-12-02)

Nearest-neighbour cosine similarity of each test image to all train+val images
(DenseNet-121 frozen features, L2-normalised). Same fitted params; nothing re-tuned.
Only RFRKM-final and SVM-RBF on DenseNet-121 (3 seeds).

Feature median NN cosine similarity: ~0.974 (seeds 42/70/165).

### Results (mean±std over 3 seeds, DenseNet-121)

| Threshold | Removed | Test N | RFRKM-final acc | SVM-RBF acc |
|-----------|---------|--------|-----------------|-------------|
| full      | 0%      | 5239   | 99.905±0.019%   | 99.936±0.029% |
| ≥0.999    | 8%      | ~4810  | 99.910±0.012%   | 99.931±0.032% |
| ≥0.98     | 35%     | ~3389  | 99.911±0.001%   | 99.941±0.000% |
| ≥0.95     | 86%     | ~732   | 99.772±0.079%   | 99.863±0.138% |

Note: thr=0.999 coincides with exact MD5 dups (8% removal); thr=0.95 removes 86% 
leaving only ~732 images — high variance, low reliability.

### Conclusion
Rankings unchanged at all thresholds. At thr=0.98 (35% removed) RFRKM-final 
99.91% vs SVM-RBF 99.94% — same gap as full test. At the most aggressive thr=0.95 
(86% removed, ~732 imgs) both models still above 99.7%, but n is too small for 
reliable rank statements. Paper conclusion unchanged.
