# Kaggle Package — Same-Protocol Baseline Reruns

This package runs ResQ-50 / ClassicalResNet50 (BreakHis) and Distill-FusionNet (Lung)
on the **exact same splits** used in the main paper experiments, so results are directly comparable.

Decision rules for claim language are pre-registered in `../results/SAMEPROTOCOL_RULES.md`
(committed before any results were obtained).

---

## Contents

```
splits/
  breakhis_patient_splits.csv   — BreakHis patient-wise, seeds 0-4, all magnifications
  lung_splits.csv               — Lung 35/35/30, seeds 42/70/165
  bi_split.csv                  — BI given 249 train / 36 test (reference only)
run_resq.py                     — ResQ-50 + ClassicalResNet50 on BreakHis splits
run_distill.py                  — EfficientNet-B0 teacher + student KD on Lung splits
ingest_baselines.py             — Merge results, Wilcoxon+Holm, B0 rule check
README_KAGGLE.md                — This file
```

---

## Step-by-step (Kaggle GPU notebook)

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

### 3. Run ResQ / ClassicalResNet50 (BreakHis)

```bash
# RECOMMENDED: ClassicalResNet50 only (~2-4 hours on GPU, 5 seeds × 4 mags)
python run_resq.py \
  --data_root /kaggle/input/breakhis-v1/BreaKHis_v1/.../breast/ \
  --splits splits/breakhis_patient_splits.csv \
  --no_quantum

# OPTIONAL: include 1-qubit VQC ResQ (~10-50 hours extra, CPU-bound quantum sim)
python run_resq.py \
  --data_root /kaggle/input/breakhis-v1/BreaKHis_v1/.../breast/ \
  --splits splits/breakhis_patient_splits.csv
  # (omit --no_quantum)
```

Output: `results/breakhis_resq.csv`

**Resumable**: already-completed (seed, mag, model) rows are skipped. Re-run after interruption.

**Time estimates (GPU):**
- ClassicalResNet50: ~25 min/seed/mag × 5 seeds × 4 mags = **~8 hours**
- ResQ quantum VQC: Qiskit Aer is CPU-bound. With a 1-qubit circuit at 100 shots:
  - Per batch (64 samples): ~192 Aer circuit calls ≈ 1-10 min/epoch depending on CPU
  - 500 epochs × 5 seeds × 4 mags = **estimated 15-100+ hours** (highly variable)
  - If using all magnifications, consider `--mags 40X` for a single-mag comparison

### 4. Run Distill-FusionNet (Lung)

```bash
python run_distill.py \
  --data_root /kaggle/input/lung-dataset/ \
  --splits splits/lung_splits.csv
```

Output: `results/lung_distill.csv`

**Time estimates (GPU):**
- Teacher EfficientNet-B0: ~15-30 min/seed × 3 seeds = **~1 hour**
- Student KD: ~5-10 min/seed × 3 seeds = **~0.5 hours**
- **Total: ~1.5-2 hours**

**Note**: The published Distill-FusionNet accuracy (99.58%) uses a different image assignment
and possibly different split from ours. Results here are labelled "same-protocol rerun (our split)"
and are NOT directly comparable to the published number. See `../results/SAMEPROTOCOL_RULES.md`.

### 5. Download results and run ingest

After both scripts complete, download `results/breakhis_resq.csv` and `results/lung_distill.csv`
and place them in the main project's `results/` folder. Then:

```bash
# Schema/unit test first (no results/ writes)
python kaggle_package/ingest_baselines.py --test

# Full ingest (writes results/sameprotocol_*_summary.json)
python kaggle_package/ingest_baselines.py
```

The ingest script applies B0 decision rules automatically:
- If RFRKM-final has highest mean AND Holm p<0.05 vs all models: claim = "best"
- Otherwise: claim = "competitive" (no "best"/"outperforms" allowed)

---

## Important warnings

1. **Same split, no re-tuning**: The splits in `splits/` are fixed. Do NOT use a different split.
2. **Validation for model selection only**: Both scripts use validation accuracy/loss to select the best epoch. The test set is accessed once per run, at the very end.
3. **ClassicalResNet50 is NOT the same as RFRKM-final**: ClassicalResNet50 is a fine-tuned ResNet-50 head, while RFRKM-final uses frozen features + closed-form solver. They are separate comparison points.
4. **Quantum VQC caveat**: The 1-qubit VQC in ResQ uses `Aer.get_backend("aer_simulator")`, which is CPU-bound. A Kaggle GPU does not speed it up. The classical ResNet-50 backbone forward pass uses GPU, but the quantum backward pass iterates sample-by-sample on CPU.
5. **Distill-FusionNet student architecture**: The paper does not specify the exact student CNN architecture. We use a 3-block CNN (see StudentCNN in run_distill.py). If the actual architecture differs, results may differ.
