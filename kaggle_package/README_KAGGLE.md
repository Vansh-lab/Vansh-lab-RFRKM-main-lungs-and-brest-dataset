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

## Quickstart (Kaggle GPU notebook)

```bash
# 1. Smoke test first (~10-20 min): 1 seed, 1 mag, 2 epochs
!python run_all_kaggle.py --quick \
    --breakhis_root /kaggle/input/breakhis-dataset/ \
    --lung_root     /kaggle/input/lung-dataset/

# 2. Full run if smoke test passes (~10-12 hours):
!python run_all_kaggle.py --full \
    --breakhis_root /kaggle/input/breakhis-dataset/ \
    --lung_root     /kaggle/input/lung-dataset/
```

**Resumable**: re-run the same command after interruption; completed rows are skipped.

---

## Step-by-step (manual)

### 0. Prerequisites

- Kaggle notebook with **GPU accelerator** enabled
- Python ≥ 3.9, PyTorch ≥ 2.0 installed (default on Kaggle)
- For ResQ quantum circuit: `pip install qiskit qiskit-aer` (slow; see note below)

### 1. Upload datasets to Kaggle

Upload these two datasets as Kaggle datasets:
- **BreakHis**: `BreaKHis_v1/` directory (see BreakHis website)
- **Lung**: directory containing `lung-cancerous/` and `lung-non-cancerous/`

Note the dataset mount paths (e.g. `/kaggle/input/breakhis-v1/` and `/kaggle/input/lung-dataset/`).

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
5. **Distill-FusionNet student architecture**: The paper specifies CNN3 (~10,967 params in original; our implementation: 3-conv CNN ~10,514 params). The paper's CNN4 architecture (~105K params) is not used here. See run_distill.py for the exact CNN3 definition.
6. **Published numbers**: ResQ (BreakHis) and Distill-FusionNet (Lung) published numbers are reproduced from the respective papers and labelled "reported in paper, protocol alag". They are NOT from this same-protocol rerun.
