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

