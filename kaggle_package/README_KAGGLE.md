# Kaggle Package — Same-Protocol Baseline Reruns

This package runs ClassicalResNet50 (BreakHis) and Distill-FusionNet CNN3 student (Lung)
on the **exact same splits** used in the main paper experiments, so results are directly comparable.

Decision rules for claim language are pre-registered in `../results/SAMEPROTOCOL_RULES.md`
(committed before any results were obtained; amended 2026-12-02 to replace infeasible Wilcoxon
with bootstrap CI + McNemar, referencing original commit 0d15774).

---

## Contents

```
splits/
  breakhis_patient_splits.csv   — BreakHis patient-wise, seeds 0-4, all magnifications
  lung_splits.csv               — Lung 35/35/30, seeds 42/70/165
  bi_split.csv                  — BI given 249 train / 36 test (reference only)
run_resq.py                     — ClassicalResNet50 (default) or ResQ 1-qubit VQC on BreakHis
run_distill.py                  — EfficientNet-B0 teacher + CNN3 student KD on Lung
run_all_kaggle.py               — Single entry point: --quick (smoke test) or --full
ingest_baselines.py             — Merge results, bootstrap CI + McNemar + Holm, decision rule
README_KAGGLE.md                — This file
```

---

## Before You Start — Kaggle Constraints

| Constraint | Detail |
|---|---|
| **Internet ON** | Required in notebook settings — pretrained ImageNet weights (ResNet-50, EfficientNet-B0) download from torchvision on first run (~100 MB). Turn on in Notebook Settings → Internet. |
| **GPU accelerator** | Settings → Accelerator → GPU T4 x2 (or P100). CPU-only is 10–20× slower. |
| **Session time limit** | Kaggle GPU notebooks run up to **12 hours** per session. The full run takes ~10–12 h; if it times out, re-run — `--full` skips already-completed rows. |
| **Weekly GPU quota** | ~30 GPU hours/week (free tier). The full run uses ~10–12 h; leave quota for one retry. |
| **Always run `--quick` first** | Smoke test catches dataset path errors in ~15 min before spending GPU quota. |

## Quickstart (Kaggle GPU notebook)

```bash
# 1. ALWAYS smoke test first (~10-15 min on GPU): catches path errors early
!python run_all_kaggle.py --quick \
    --breakhis_root /kaggle/input/breakhis-dataset/ \
    --lung_root     /kaggle/input/lung-dataset/

# 2. Full run if smoke test passes (~10-12 hours on GPU):
!python run_all_kaggle.py --full \
    --breakhis_root /kaggle/input/breakhis-dataset/ \
    --lung_root     /kaggle/input/lung-dataset/
```

**Resumable**: if the notebook times out or crashes, re-run the exact same `--full` command.
Completed (seed, mag, model) rows are skipped — no re-training.

---

## Step-by-step (manual)

### 0. Prerequisites

- Kaggle notebook with **GPU accelerator** enabled
- Python ≥ 3.9, PyTorch ≥ 2.0 installed (default on Kaggle)
- For ResQ quantum circuit: `pip install qiskit qiskit-aer` (slow; see note below)

### 1. Upload datasets to Kaggle

Upload these two datasets as Kaggle datasets. The expected **folder structure** is:

**BreakHis** (mount path e.g. `/kaggle/input/breakhis-dataset/`):
```
/kaggle/input/breakhis-dataset/
└── BreaKHis_v1/
    └── histology_slides/
        └── breast/
            ├── benign/
            │   └── SOB/
            │       └── adenosis/SOB_B_A.../100X/SOB_B_A-...png
            └── malignant/
                └── SOB/
                    └── ductal_carcinoma/SOB_M_DC.../...png
```
Pass the path to the `breast/` directory (or any parent that the split CSV `filepath` column resolves against). The splits CSV uses relative paths like `benign/SOB/adenosis/.../file.png`, joined with `--data_root`.

**Lung** (mount path e.g. `/kaggle/input/lung-dataset/`):
```
/kaggle/input/lung-dataset/
├── lung-cancerous/
│   ├── adenocarcinoma-test_1.png
│   └── ...
└── lung-non-cancerous/
    ├── normal-test_1.png
    └── ...
```
The splits CSV uses relative paths like `lung-cancerous/adenocarcinoma-test_1.png`, joined with `--lung_root`.

### 2. Upload this package

Upload `kaggle_package/` as a dataset or directly in the notebook.

### 3. Run ClassicalResNet50 (BreakHis)

```bash
# Default: ClassicalResNet50 only (~2-4 hours on GPU, 5 seeds × 4 mags)
python run_resq.py \
  --data_root /kaggle/input/breakhis-v1/BreaKHis_v1/.../breast/ \
  --splits splits/breakhis_patient_splits.csv

# OPTIONAL: also run 1-qubit VQC ResQ (~40-400 hours extra, CPU-bound quantum sim)
python run_resq.py \
  --data_root /kaggle/input/breakhis-v1/BreaKHis_v1/.../breast/ \
  --splits splits/breakhis_patient_splits.csv \
  --quantum
```

Output: `results/breakhis_resq.csv`, `results/breakhis_resq_preds.csv`

**Resumable**: already-completed (seed, mag, model) rows are skipped. Re-run after interruption.

**Time estimates (GPU):**
- ClassicalResNet50: ~25 min/seed/mag × 5 seeds × 4 mags = **~8 hours**
- ResQ quantum VQC: Qiskit Aer is CPU-bound. With a 1-qubit circuit at 100 shots:
  - Per batch (64 samples): ~192 Aer circuit calls ≈ 1-10 min/epoch depending on CPU
  - 500 epochs × 5 seeds × 4 mags = **estimated 40-400 hours** (highly variable)

### 4. Run Distill-FusionNet CNN3 student (Lung)

```bash
python run_distill.py \
  --data_root /kaggle/input/lung-dataset/ \
  --splits splits/lung_splits.csv
```

Output: `results/lung_distill.csv`, `results/lung_distill_preds.csv`

**Time estimates (GPU):**
- Teacher EfficientNet-B0: ~15-30 min/seed × 3 seeds = **~1 hour**
- CNN3 student KD: ~5-10 min/seed × 3 seeds = **~0.5 hours**
- **Total: ~1.5-2 hours**

**Note**: The published Distill-FusionNet accuracy (99.58%) uses a different image assignment
and possibly different split. Results here are labelled "same-protocol rerun (our split)"
and are NOT directly comparable to the published number. See `../results/SAMEPROTOCOL_RULES.md`.

### 5. Download results and run ingest

After both scripts complete, download the four CSVs:
```
results/breakhis_resq.csv
results/breakhis_resq_preds.csv
results/lung_distill.csv
results/lung_distill_preds.csv
```
Place them in the main project's `results/` folder. Then:

```bash
# Schema/unit test first (no results/ writes)
python kaggle_package/ingest_baselines.py --test

# Full ingest (writes results/sameprotocol_*_summary.json)
python kaggle_package/ingest_baselines.py \
  --breakhis_metrics results/breakhis_resq.csv \
  --breakhis_preds   results/breakhis_resq_preds.csv \
  --rfrkm_breakhis   results/BreakHis_rfrkm_preds.csv \
  --lung_metrics     results/lung_distill.csv \
  --lung_preds       results/lung_distill_preds.csv \
  --rfrkm_lung       results/Lung_rfrkm_preds.csv
```

### 6. Finalize paper

```bash
python finalize_after_kaggle.py
```

This generates the same-protocol section with wording chosen by the pre-registered decision rule.

---

## Decision rule (pre-registered)

Claim language is determined by three conditions (all three must hold for "best/highest"):

1. **Condition i**: RFRKM-final mean accuracy is highest among all same-protocol models
2. **Condition ii**: Bootstrap 95% CI of accuracy difference above zero (10,000 resamples, Holm-corrected across comparators)
3. **Condition iii**: McNemar exact test Holm-corrected p < 0.05 for each comparator

If **all three** hold: `BEST_ALLOWED=true` → wording uses "best" / "highest"
Otherwise: `BEST_ALLOWED=false` → wording uses "competitive" / "comparable" / "statistically tied"

See `../results/SAMEPROTOCOL_RULES.md` for the full pre-registered rule.

---

## Important warnings

1. **Same split, no re-tuning**: The splits in `splits/` are fixed. Do NOT use a different split.
2. **Validation for model selection only**: Both scripts use validation accuracy/loss to select the best epoch. The test set is accessed once per run, at the very end.
3. **ClassicalResNet50 is NOT the same as RFRKM-final**: ClassicalResNet50 is a fine-tuned ResNet-50 head, while RFRKM-final uses frozen features + closed-form solver. They are separate comparison points.
4. **Quantum VQC caveat**: The 1-qubit VQC in ResQ uses `Aer.get_backend("aer_simulator")`, which is CPU-bound. A Kaggle GPU does not speed it up. The classical ResNet-50 backbone forward pass uses GPU, but the quantum backward pass iterates sample-by-sample on CPU.
5. **Distill-FusionNet student architecture**: Our CNN3 implementation has **10,514 parameters** (verified: `sum(p.numel() for p in CNN3().parameters()) == 10514`). The user requirement originally quoted 10,967 — that figure likely comes from a different layer configuration or batch-norm inclusion. The paper's CNN4 student (~105K params) is NOT used here. Architecture is exactly: Conv(3→8,3×3)+ReLU+MaxPool, Conv(8→16,3×3)+ReLU+MaxPool, Conv(16→32,3×3)+ReLU+AdaptiveAvgPool(1) → Flatten → Linear(32→128)+ReLU+Dropout(0.5) → Linear(128→2). See CNN3 class in run_distill.py.
6. **Published numbers**: ResQ (BreakHis) and Distill-FusionNet (Lung) published numbers are reproduced from the respective papers and labelled "reported in paper, protocol alag". They are NOT from this same-protocol rerun.
