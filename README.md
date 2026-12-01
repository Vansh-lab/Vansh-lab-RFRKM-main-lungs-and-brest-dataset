# RFRKM on CNN features for breast histopathology (BI) - reproducible study

Everything here is produced by code in `src/` from the per-run files in `results/`. **Bioimaging2015 (BI) and BreakHis are finished; the lung dataset is run with frozen features only on our own 35/35/30 split** (the released teacher's split cannot be recovered, so no teacher/distilled features; `REPORT.md` has the current status, `run_lung_all.sh` + `run_lung_post.sh` the commands). BreakHis: patient-wise 3:1:1 split (zero patient overlap, 5 splits, 4 magnifications, frozen ResNet-50/EfficientNet-B0/DenseNet-121; fine-tuned ResNet-50 on split 0), plus a separate random image-level protocol (ResNet-50, 3 splits). Results in `results/BreakHis_*.csv`, tables `results/tables/*BreakHis*`, figures `figures/FB*`.

## Layout
- `src/` scripts: feature extraction, `rfrkm.py` (RFRKM), `baselines.py`, `tuning.py`, `run_experiments.py`, `finetune.py`, `run_ft_robust.py`, `stats.py`, `ablation_kernel.py`, `timing.py`, `make_tables.py`, `figures.py`, `audit.py`.
- `results/`: per-run CSVs (`BI_paper_*`, `BI_robust_*`, `BI_ft_*`), tuning logs (`tuning_*`), saved test scores (`scores/`), statistics (`stats_*`), ablation, timing, tables (`tables/T1..T10` as CSV/MD/TeX), reported-in-paper numbers (`*_paper_reported.csv`, `Lung_notebook_output.csv`), `audit_results.json`.
- `figures/`: F1-F18 (PNG + PDF, 300 dpi), `captions.md`, `SKIPPED.md`.
- `paper/`: `main_template.tex`, `build_paper.py`, `refs.tex`, generated `main.tex`/`main.pdf` (IEEEtran, page target 17-18) and `supplement.tex`/`supplement.pdf` (figures and tables moved out of the main paper: ROC/PR curves, confusion matrices, radar chart, t-SNE and error analysis, full ten-metric tables, pairwise tests, hyperparameters). Blocks between `%%SUPP_BEGIN name` and `%%SUPP_END` in `main_template.tex` go to the supplement; `@@SREF|label@@` points to a supplement figure.
- `REPORT.md` step-by-step log with decisions and numbers; `../AUDIT.md` audit; `../DATA_NEEDED.md` missing data.
- Large files (`data/`, `features/`, `*.pt`) are listed in `.gitignore` and must not be committed.

## Run everything
`bash run_all.sh` (Git Bash, from this folder; every step is resumable). The order and measured durations are in the script. Run one heavy job at a time.

## Protocol in one paragraph
Frozen ImageNet features (ResNet-50, EfficientNet-B0, DenseNet-121), or features of ResNet-50 / DenseNet-121 fine-tuned on training data only; z-score with train statistics; 9 models (RFRKM, RFRKM-scaled, 7 baselines) x 60 random configurations each (search seed 12345); tuning by 5-fold CV on the training data (BI has no validation split); one test evaluation per run. RFRKM-final = RFRKM or RFRKM-scaled chosen per run by `tuning.select_final_rfrkm` (validation accuracy; ties within 0.5 points broken by validation AUC). Protocols: paper-style (given 249/36 split, seeds 0-4) and robust (5x2 repeated stratified CV over the 285 pooled images, `random_state=0`, fine-tuning repeated inside every fold).

## Seeds
Tuning seeds 0-4 (paper-style), fold index // 2 (robust); fine-tuning seed 0 (paper-style) and fold index (robust), with the inner validation split `random_state` equal to that seed; bootstrap seed 0 (10,000 resamples); t-SNE seed 0.

## Software (as used)
Python 3.13.9, NumPy 2.2.6, SciPy 1.15.3, scikit-learn 1.8.0, pandas 2.3.3, PyTorch 2.11.0 (CPU), torchvision 0.26.0, timm 1.0.31 (installed, not used for results), matplotlib 3.10.8, scikit-posthocs 0.18.0, pypdf, MiKTeX pdflatex. Hardware: Intel i5-13500H, 15.7 GB RAM, no GPU, Windows 11.

## Known limits (details in REPORT.md and the paper)
36-image BI test set; the folds of 5x2 CV overlap; the fine-tuned paper-style runs use one fine-tuning seed; RFRKM-scaled and the widened sigma grid followed a dry run in which a test accuracy had been printed (no strict pre-registration); reported-in-paper numbers come from other protocols; the Lung repo notebooks split 35/35/30 while the paper says 70/15/15; our lung split has the notebooks' sizes but not their image assignment, and the lung data contain duplicate images (about 8% of the test images have a byte-identical copy in train+val; `src/lung_dupcheck.py`) and no patient IDs, which the paper reports together with a post-hoc clean-subset analysis (`src/lung_clean_subset.py`).
