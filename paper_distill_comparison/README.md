# RFRKM vs Distill-FusionNet: same-data lung comparison paper

Final paper (19 pages in the PDF, six heads) comparing RFRKM-final on frozen ResNet-50 / EfficientNet-B0 / DenseNet-121 features with Distill-FusionNet (Tomal et al., Knowl.-Based Syst. 349 (2026) 116473) on the four pooled public lung data sets.

- `RFRKM vs Distill-FusionNet Lung Same Data Comparison.docx` – editable Word version (native equations)
- `RFRKM vs Distill-FusionNet Lung Same Data Comparison.pdf` – PDF version
- `distill/lung_distill_metrics.csv` – measured metrics of our re-training of Distill-FusionNet (teacher, CNN3, CNN4; seeds 42/70/165; same 35/35/30 split and 5,239 test images per seed). Also copied to `results/Lung_distill_rerun_metrics.csv`.
- `build/`, `figs/`, `data/`, `t/` – scripts, figure files (matplotlib figures f*.png, Gemini diagrams g*.png), result tables and Word template used to build the paper.
- `Gemini prompts lung 6 heads redo.md` – prompts for the five diagrams that must be redrawn for six heads.

Notes on the re-training: the students were trained on 35% of the images (6,111), not the ~70% of the original paper; the focal-loss parameters (beta = 0.9999, gamma = 2) are our assumption; the public notebook distils a 10,967-parameter CNN3, the paper text states a 105,344-parameter CNN4, so both are reported. Image-level predictions were not used (paired tests not possible); error counts are compared with Fisher's exact test. Rows marked "(ours)" are measured here; rows marked "*" / "printed" are taken from the original paper and use a different split.
Placeholders left for the supervisor: competing interest, acknowledgments/funding, affiliation.

Six-head version (current): the kernel-SVM heads are retired, as in `src/baselines.py`. The paper compares RFRKM-final with KNN, RVFL, LogReg, Ridge and RandomForest. All tables are ranked and RFRKM-final is highlighted. `data6/` holds the six-head result tables (Friedman, CD, Wilcoxon/Holm recomputed by `build/prep6.py`; the seed-42 bootstrap file is the earlier one with the retired heads removed). `data/` is the older eight-head data and is no longer used by the paper. The paper states in its threats-to-validity paragraph that kernel-SVM heads were run in preliminary experiments and are not part of the reported comparison.

Figures: `build/figs6.py` (run from this folder) regenerates f08, f09, f10, f11, f13, f14. Diagrams g01, g05, g08, g09, g13 still show the old eight-head text until they are redrawn; prompts are in `Gemini prompts lung 6 heads redo.md`.

Rebuild: `cd build && python3 mkeqs.py && OUT=paper.docx WOV='<widths json in try.sh>' python3 build.py`.
