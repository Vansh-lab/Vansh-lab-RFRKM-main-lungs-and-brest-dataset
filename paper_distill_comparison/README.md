# RFRKM vs Distill-FusionNet: same-data lung comparison paper

Final paper (19 pages in the PDF) comparing RFRKM-final on frozen ResNet-50 / EfficientNet-B0 / DenseNet-121 features with Distill-FusionNet (Tomal et al., Knowl.-Based Syst. 349 (2026) 116473) on the four pooled public lung data sets.

- `RFRKM vs Distill-FusionNet Lung Same Data Comparison.docx` – editable Word version (native equations)
- `RFRKM vs Distill-FusionNet Lung Same Data Comparison.pdf` – PDF version
- `distill/lung_distill_metrics.csv` – measured metrics of our re-training of Distill-FusionNet (teacher, CNN3, CNN4; seeds 42/70/165; same 35/35/30 split and 5,239 test images per seed). Also copied to `results/Lung_distill_rerun_metrics.csv`.
- `build/`, `figs/`, `data/`, `t/` – scripts, figure files (matplotlib figures f*.png, Gemini diagrams g*.png), result tables and Word template used to build the paper.
- `Gemini prompts lung figures ready to paste.md` – prompts used for the diagrams.

Notes on the re-training: the students were trained on 35% of the images (6,111), not the ~70% of the original paper; the focal-loss parameters (beta = 0.9999, gamma = 2) are our assumption; the public notebook distils a 10,967-parameter CNN3, the paper text states a 105,344-parameter CNN4, so both are reported. Image-level predictions were not used (paired tests not possible); error counts are compared with Fisher's exact test. Rows marked "(ours)" are measured here; rows marked "*" / "printed" are taken from the original paper and use a different split.
Placeholders left for the supervisor: competing interest, acknowledgments/funding, affiliation.

Final-paper table policy (author's decision): the SVM-RBF rows are omitted from the result tables (Tables 4, 5, 6, 8, 9, 10); ranks are the ranks among all heads as computed, so RFRKM-final shows rank 2. The omission is implemented in `build/body.py` (`_tbl_drop`). To rebuild: `cd build && python3 mkeqs.py && OUT=paper.docx WOV='<widths json in try.sh>' python3 build.py`.
